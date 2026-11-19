"""
DMP method smoke tests on synthetic domains: its config, SAN's objective on patch scores, and registration.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn.functional as F
import yaml

from motion_retargeting.data.representations.motion import MotionCollection, MotionData
from motion_retargeting.data.representations.skeleton import SkeletonTopology
from motion_retargeting.methods.dmp.config import DMPModelConfig
from motion_retargeting.methods.dmp.method import DMPMethod
from motion_retargeting.methods.dmp.model import DMPModel
from motion_retargeting.methods.san.config import DomainSpec, SANConfig, SANModelConfig
from motion_retargeting.methods.san.kinematics import topology_chains
from motion_retargeting.methods.san.method import SANMethod
from motion_retargeting.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train.py"
DMP_CONFIG = ROOT / "configs" / "methods" / "dmp.yaml"
SAN_CONFIG = ROOT / "configs" / "methods" / "san.yaml"

# The AMASS and CMU skeletons of the dataset groups in configs/methods/dmp.yaml.
AMASS_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
CMU_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 11, 16, 17, 18, 11, 20, 21, 22]

BATCH_SIZE = 3
WINDOW = 32
NUM_BANKS = 2


def make_spec(parents) -> DomainSpec:
    num_joints = len(parents)
    channels = 4 * (num_joints - 1) + 3
    offsets = 0.1 * torch.randn(NUM_BANKS, num_joints, 3)
    offsets[:, 0] = 0.0
    mean = torch.zeros(NUM_BANKS, channels)
    mean[:, ::4] = 1.0
    # Small enough that an untrained decoder's generated velocities include contact frames.
    std = 0.001 + 0.002 * torch.rand(NUM_BANKS, channels)
    return DomainSpec(parents=torch.tensor(parents), offsets=offsets, mean=mean, std=std)


def make_specs():
    return {"group_a": make_spec(AMASS_PARENTS), "group_b": make_spec(CMU_PARENTS)}


def make_batch():
    """ The batch format of `SANMotionDataset` once collated. """
    return {
        name: {
            "motion": torch.randn(BATCH_SIZE, WINDOW, 4 * (len(parents) - 1) + 3),
            "bank_id": torch.randint(NUM_BANKS, (BATCH_SIZE,)),
        }
        for name, parents in (("group_a", AMASS_PARENTS), ("group_b", CMU_PARENTS))
    }


def make_method(**cfg) -> DMPMethod:
    return DMPMethod(DMPModelConfig(), make_specs(), device="cpu", cfg=SANConfig(**cfg))


class TestConfig:
    def test_yaml_matches_default_model_config(self):
        cfg = yaml.safe_load(DMP_CONFIG.read_text())

        assert cfg["method"]["name"] == "dmp"
        assert DMPModelConfig.from_dict(cfg["method"]["model"]) == DMPModelConfig()

    def test_everything_but_the_model_is_sans_config(self):
        ours, san = yaml.safe_load(DMP_CONFIG.read_text()), yaml.safe_load(SAN_CONFIG.read_text())

        for section in ("device", "dataset", "trainer"):
            assert ours[section] == san[section]
        assert ours["method"]["params"] == san["method"]["params"]

    def test_motion_channels_per_edge_are_sans(self):
        ours, san = DMPModelConfig(), SANModelConfig()

        for network in ("motion_encoder", "offset_encoder", "motion_decoder"):
            for block in ("block1", "block2"):
                message_passing = getattr(getattr(ours, network), block)
                conv = getattr(getattr(san, network), block).conv_params
                for name in ("in_channels_per_joint", "out_channels_per_joint", "offset_in_channels_per_joint", "kernel_size", "stride"):
                    assert getattr(message_passing, name) == getattr(conv, name)


class TestModel:
    def test_each_domain_has_one_of_each_network_of_its_own(self):
        model = make_method().model
        first, second = model.domains.values()

        for name in ("offset_encoder", "motion_encoder", "decoder", "discriminator"):
            assert getattr(first, name) is not getattr(second, name)
        assert {name for name, _ in first.named_children()} == {"offset_encoder", "motion_encoder", "decoder", "discriminator"}

    def test_domains_share_the_latent_of_their_primitive_graph(self):
        method = make_method()
        outputs = method.model.forward_generator(make_batch())

        assert outputs.motion_codes["group_a"].shape == outputs.motion_codes["group_b"].shape == (BATCH_SIZE, 112, WINDOW // 4)
        for source, destination in outputs.pairs:
            assert outputs.pairs[(source, destination)].fake.shape == (BATCH_SIZE, WINDOW, method.domain_specs[destination].mean.shape[1])

    def test_domains_on_different_primitive_graphs_are_rejected(self):
        # A tail leaving the root: a seventh chain, which SAN's own spec would already refuse.
        tailed = AMASS_PARENTS + [0, 22]

        with mock.patch("motion_retargeting.methods.san.config.humanoid_chains", topology_chains):
            specs = {"group_a": make_spec(tailed), "group_b": make_spec(CMU_PARENTS)}
            with pytest.raises(ValueError, match="same primitive graph"):
                DMPModel(DMPModelConfig(), specs)

    def test_exactly_two_domains_are_required(self):
        with pytest.raises(ValueError, match="two domains"):
            DMPModel(DMPModelConfig(), {"group_a": make_spec(AMASS_PARENTS)})


class TestTraining:
    def test_train_step_updates_generators_and_discriminators(self):
        torch.manual_seed(0)
        method = make_method(loss_grad_norm_interval=1)
        method.train()

        before = {name: parameter.clone() for name, parameter in method.model.named_parameters()}
        metrics = method.train_step(make_batch())

        for domain, route in (("group_a", "group_a_to_group_b"), ("group_b", "group_b_to_group_a")):
            for term in (
                f"{domain}/reconstruction",
                f"{domain}/root_position",
                f"{domain}/joint_position",
                f"{route}/latent_consistency",
                f"{route}/end_effector",
                f"{route}/contact",
                f"{route}/adversarial",
                f"{domain}/discriminator",
            ):
                assert term in metrics
                assert f"loss_grad/{term}" in metrics

            for component in ("motion_encoder", "offset_encoder", "decoder", "discriminator"):
                assert metrics[f"grad/{domain}/{component}"] > 0

        assert "total/generator" in metrics and "total/discriminator" in metrics
        assert all(isinstance(value, float) and value == value for value in metrics.values())

        changed = {name for name, parameter in method.model.named_parameters() if not torch.equal(parameter, before[name])}
        for domain in ("group_a", "group_b"):
            for component in ("motion_encoder", "offset_encoder", "decoder", "discriminator"):
                assert any(name.startswith(f"domains.{domain}.{component}.") for name in changed)

    def test_adversarial_terms_are_sans_least_squares_on_patch_scores(self):
        torch.manual_seed(0)
        method = make_method()
        state = method.forward_state(make_batch())
        domains = method.model.domains

        fake = state.pairs[("group_a", "group_b")].fake_bones
        scores = domains["group_b"].discriminate(fake)
        assert scores.shape == (BATCH_SIZE, WINDOW - 14)

        generator = method.compute_generator_losses(state)
        assert torch.isclose(generator["group_a_to_group_b/adversarial"], F.mse_loss(scores, torch.ones_like(scores)))
        assert "group_a_to_group_a/adversarial" not in generator

        # An empty replay buffer returns the fakes it is given.
        real = domains["group_b"].discriminate(state.sources["group_b"].bones)
        discriminator = method.compute_discriminator_losses(state)
        expected = 0.5 * (F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(scores, torch.zeros_like(scores)))
        assert torch.isclose(discriminator["group_b/discriminator"], expected)

    def test_validation_step_leaves_parameters_alone(self):
        torch.manual_seed(0)
        method = make_method()
        method.eval()

        before = {name: parameter.clone() for name, parameter in method.model.named_parameters()}
        metrics = method.validation_step(make_batch())

        for domain in ("group_a", "group_b"):
            for name in ("reconstruction_mse", "reconstruction_mpjpe_m", "retarget_latent_l1", "retarget_realism", "retarget_ee_velocity"):
                assert isinstance(metrics[f"{domain}/val/{name}"], float)
        for name, parameter in method.model.named_parameters():
            assert torch.equal(parameter, before[name])


class TestCheckpoints:
    def test_state_round_trips(self):
        torch.manual_seed(0)
        method = make_method()
        method.train_step(make_batch())

        torch.manual_seed(1)
        restored = DMPMethod(DMPModelConfig(), method.domain_specs, device="cpu")
        restored.load_state_dict(method.state_dict())

        for name, value in method.model.state_dict().items():
            assert torch.equal(value, restored.model.state_dict()[name])

    def test_a_san_checkpoint_is_refused(self):
        specs = make_specs()
        san = SANMethod(SANModelConfig(), specs, device="cpu")

        with pytest.raises(ValueError, match="DMP setup"):
            DMPMethod(DMPModelConfig(), specs, device="cpu").load_state_dict(san.state_dict())


def smooth_clip(num_joints: int, seed: int) -> MotionData:
    """ Near-rest motion, long enough for a few windows. """
    generator = torch.Generator().manual_seed(seed)
    frames = 130

    rotations = torch.zeros(frames, num_joints, 4)
    rotations[..., 0] = 1.0
    phase = torch.linspace(0, 6.28, frames)[:, None, None]
    rotations = F.normalize(rotations + 0.01 * torch.randn(1, num_joints, 4, generator=generator) * phase.sin(), dim=-1)

    offsets = 0.1 * torch.ones(num_joints, 3)
    offsets[0] = 0.0
    root = torch.linspace(0, 1, frames)[:, None] * torch.tensor([0.1, 0.0, 0.1]) + torch.tensor([0.0, 0.9, 0.0])

    return MotionData(offsets=offsets, joint_rotations=rotations, fps=30.0, root_position=root)


class TestRegistration:
    def test_train_script_builds_the_method_from_its_config(self, tmp_path, monkeypatch):
        class Source:
            def __init__(self, name):
                parents = {"amass": AMASS_PARENTS, "cmu": CMU_PARENTS}[name]
                self.collection = MotionCollection(
                    topology=SkeletonTopology(parents=torch.tensor(parents)),
                    motions=[smooth_clip(len(parents), seed) for seed in range(2)],
                )

            def load(self):
                return self.collection

        cfg = yaml.safe_load(DMP_CONFIG.read_text())
        cfg["device"] = "cpu"
        cfg["trainer"].update(batch_size=2, log_dir=str(tmp_path / "logs"), use_tensorboard=False, verbose=False)
        config = tmp_path / "config.yaml"
        config.write_text(yaml.safe_dump(cfg))

        # The script is run up to its training loop, which is not started.
        built = []
        monkeypatch.setattr(Trainer, "train", lambda self: built.append(self.method))
        monkeypatch.setattr("motion_retargeting.methods.san.data.build_adapter", Source)
        monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config)])
        runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")

        method, = built
        assert type(method) is DMPMethod and type(method.model) is DMPModel
        assert method.model_cfg == DMPModelConfig()
        assert isinstance(method.cfg, SANConfig) and method.cfg.loss_grad_norm_interval == 50
        assert {name: spec.parents.tolist() for name, spec in method.domain_specs.items()} == {
            "group_a": AMASS_PARENTS, "group_b": CMU_PARENTS,
        }
