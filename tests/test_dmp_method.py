"""
DMP's data view and method on synthetic domains: its rows and kinematics, the shared model, the objective,
checkpoints and registration.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
import yaml
from torch import nn

from motion_retargeting.data.representations.motion import MotionCollection, MotionData
from motion_retargeting.data.representations.skeleton import SkeletonTopology
from motion_retargeting.kinematics import ForwardKinematics
from motion_retargeting.methods.dmp.config import DMPConfig, DMPModelConfig, DomainSpec
from motion_retargeting.methods.dmp.data import (
    DMPDataConfig,
    build_from_collections,
    fit_statistics,
    resample_indices,
    split_holdout,
    to_rows,
)
from motion_retargeting.methods.dmp.kinematics import root_relative, world_positions
from motion_retargeting.methods.dmp.method import DMPMethod
from motion_retargeting.methods.dmp.model import DMPModel
from motion_retargeting.training.trainer import Trainer

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SCRIPT = ROOT / "scripts" / "train.py"
DMP_CONFIG = ROOT / "configs" / "methods" / "dmp.yaml"

# The AMASS and CMU skeletons of the dataset groups in configs/methods/dmp.yaml.
AMASS_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
CMU_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 11, 16, 17, 18, 11, 20, 21, 22]

NETWORKS = ("offset_encoder", "motion_encoder", "decoder", "discriminator")

BATCH_SIZE = 3
WINDOW = 32
NUM_BANKS = 2


def clip(num_joints: int, scale: float = 1.0, seed: int = 0, frames: int = 130) -> MotionData:
    generator = torch.Generator().manual_seed(seed)
    rotations = F.normalize(torch.randn(frames, num_joints, 4, generator=generator), dim=-1)
    offsets = scale * 0.1 * torch.ones(num_joints, 3)
    offsets[0] = 0.0
    root = torch.randn(frames, 3, generator=generator)
    return MotionData(offsets=offsets, joint_rotations=rotations, fps=30.0, root_position=root)


def collection_for(parents, scales=(1.0, 1.0, 1.5)) -> MotionCollection:
    return MotionCollection(
        topology=SkeletonTopology(parents=torch.tensor(parents)),
        motions=[clip(len(parents), scale, seed) for seed, scale in enumerate(scales)],
    )


def make_spec(parents) -> DomainSpec:
    num_joints = len(parents)
    offsets = 0.1 * torch.randn(NUM_BANKS, num_joints, 3)
    offsets[:, 0] = 0.0
    mean = torch.zeros(NUM_BANKS, num_joints + 1, 4)
    mean[:, :-1, 0] = 1.0
    std = 0.05 + 0.1 * torch.rand(NUM_BANKS, num_joints + 1, 4)
    return DomainSpec(parents=torch.tensor(parents), offsets=offsets, mean=mean, std=std)


def make_specs():
    return {"group_a": make_spec(AMASS_PARENTS), "group_b": make_spec(CMU_PARENTS)}


def make_batch(specs=None, window: int = WINDOW, batch_size: int = BATCH_SIZE):
    """ The batch format of `DMPMotionDataset` once collated. """
    specs = specs if specs is not None else make_specs()
    return {
        name: {
            "motion": torch.randn(batch_size, window, spec.num_joints + 1, 4),
            "bank_id": torch.randint(NUM_BANKS, (batch_size,)),
        }
        for name, spec in specs.items()
    }


def make_method(specs=None, **cfg) -> DMPMethod:
    return DMPMethod(DMPModelConfig(), specs if specs is not None else make_specs(), device="cpu", cfg=DMPConfig(**cfg))


def generator_terms(metrics):
    """ The generator's terms among a train step's metrics: all but the discriminator's and the totals. """
    return {
        name: value for name, value in metrics.items()
        if not name.startswith("total/") and not name.endswith("/discriminator")
    }


class TestData:
    def test_rows_are_the_edges_then_the_global_rotation_then_the_global_position(self):
        motion = clip(len(CMU_PARENTS))
        rows = to_rows(motion.joint_rotations, motion.root_position)

        assert rows.shape == (130, len(CMU_PARENTS) + 1, 4)
        # Edge e carries the rotation of the joint it ends at, joint e + 1.
        assert torch.equal(rows[:, :-2], motion.joint_rotations[:, 1:])
        assert torch.equal(rows[:, -2], motion.joint_rotations[:, 0])
        assert torch.equal(rows[:, -1, :3], motion.root_position)
        assert torch.equal(rows[:, -1, 3], torch.zeros(130))

    def test_resampling_takes_the_nearest_frame_of_each_target_timestamp(self):
        assert resample_indices(9, fps=120.0, target_fps=30.0).tolist() == [0, 4, 8]
        assert resample_indices(8, fps=60.0, target_fps=30.0).tolist() == [0, 2, 4, 6]
        assert resample_indices(10, fps=100.0, target_fps=30.0).tolist() == [0, 3, 7]

    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_windows_banks_and_statistics(self, parents):
        dataset = build_from_collections([collection_for(parents)], DMPDataConfig())
        num_rows = len(parents) + 1

        # 130 frames give 3 windows of 64 at stride 32; the two clips with equal offsets share a bank.
        assert dataset.motion.shape == (9, 64, num_rows, 4)
        assert dataset.bank_ids.tolist() == [0] * 6 + [1] * 3
        assert dataset.offsets.shape == (2, len(parents), 3)
        assert dataset.mean.shape == dataset.std.shape == (2, num_rows, 4)
        assert torch.equal(dataset.parents, torch.tensor(parents))

        # Every channel of a bank is normalized with that bank's own statistics.
        for bank in range(2):
            windows = torch.stack([dataset[index]["motion"] for index in range(9) if dataset[index]["bank_id"] == bank])
            assert torch.allclose(windows.mean(dim=(0, 1)), torch.zeros(num_rows, 4), atol=1e-4)
            assert torch.allclose(windows.std(dim=(0, 1))[:, :3], torch.ones(num_rows, 3), atol=1e-4)
        # The global position's fourth channel is constant, so it is left unscaled.
        assert torch.equal(dataset.std[:, -1, 3], torch.ones(2)) and torch.equal(dataset.mean[:, -1, 3], torch.zeros(2))

    def test_holdout_takes_each_banks_last_windows(self):
        dataset = build_from_collections([collection_for(CMU_PARENTS)], DMPDataConfig())
        train, holdout = split_holdout(dataset, holdout_percent=34)

        assert train.bank_ids.tolist() == [0] * 3 + [1] and holdout.bank_ids.tolist() == [0] * 3 + [1] * 2
        assert train.offsets is dataset.offsets

    def test_statistics_are_fit_on_the_training_windows_alone(self):
        dataset = build_from_collections([collection_for(CMU_PARENTS)], DMPDataConfig())
        train, holdout = split_holdout(dataset, holdout_percent=34)
        mean, std = fit_statistics(train.motion, train.bank_ids, dataset.num_banks)
        assert torch.equal(train.mean, mean) and torch.equal(train.std, std)
        assert holdout.mean is train.mean and holdout.std is train.std

        # Changing a held-out window changes nothing.
        dataset.motion[-1] += 100.0
        changed_train, _ = split_holdout(dataset, holdout_percent=34)
        assert torch.equal(changed_train.mean, train.mean) and torch.equal(changed_train.std, train.std)

    def test_a_single_window_bank_trains_on_its_window(self):
        dataset = build_from_collections([collection_for(CMU_PARENTS)], DMPDataConfig())
        dataset = dataset.subset(torch.tensor([0, 1, 2, 3, 4, 5, 6]))
        train, holdout = split_holdout(dataset, holdout_percent=5)
        assert torch.equal(train.motion[train.bank_ids == 1], dataset.motion[6:])
        assert (holdout.bank_ids != 1).all()
        assert torch.isfinite(train.mean).all() and torch.isfinite(train.std).all()

    def test_a_bank_without_windows_is_rejected(self):
        dataset = build_from_collections([collection_for(CMU_PARENTS)], DMPDataConfig())
        with pytest.raises(ValueError, match="Skeleton bank 2 has 0 window"):
            fit_statistics(dataset.motion, dataset.bank_ids, dataset.num_banks + 1)

    def test_a_group_must_share_one_topology(self):
        with pytest.raises(ValueError, match="one skeleton topology"):
            build_from_collections([collection_for(AMASS_PARENTS), collection_for(CMU_PARENTS)], DMPDataConfig())

    def test_spec_takes_the_banks_of_its_dataset(self):
        dataset = build_from_collections([collection_for(AMASS_PARENTS)], DMPDataConfig())
        spec = DomainSpec.from_dataset(dataset)

        assert (spec.num_joints, spec.num_banks) == (22, 2)
        assert spec.offsets is dataset.offsets and spec.mean is dataset.mean and spec.std is dataset.std

    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_world_positions_are_the_joint_forward_kinematics_of_the_rows(self, parents):
        motions = [clip(len(parents), scale, seed, frames=8) for seed, scale in enumerate((1.0, 1.5))]
        rows = torch.stack([to_rows(motion.joint_rotations, motion.root_position) for motion in motions])
        offsets = torch.stack([motion.offsets for motion in motions])

        positions = world_positions(rows, offsets, torch.tensor(parents))
        assert positions.shape == (2, 8, len(parents), 3)

        for index, motion in enumerate(motions):
            joint_fk = ForwardKinematics(torch.tensor(parents), motion.offsets.expand(8, -1, -1))
            expected, _ = joint_fk(motion.joint_rotations, motion.root_position)
            assert torch.allclose(positions[index], expected, atol=1e-6)

        relative = root_relative(positions)
        assert torch.equal(relative[:, :, 0], positions[:, :, 0])
        assert torch.allclose(relative[:, :, 1:], positions[:, :, 1:] - positions[:, :, :1])


class TestConfig:
    def test_yaml_matches_the_defaults(self):
        cfg = yaml.safe_load(DMP_CONFIG.read_text())
        params = cfg["method"]["params"]

        assert cfg["method"]["name"] == "dmp"
        assert DMPModelConfig.from_dict(cfg["method"]["model"]) == DMPModelConfig()
        assert DMPConfig(**{**params, "betas": tuple(params["betas"])}) == DMPConfig()

    def test_offset_channels_are_the_offset_encoders_channels_at_each_blocks_stage(self):
        cfg = DMPModelConfig()
        raw, pooled = cfg.offset_encoder.block1.in_channels, cfg.offset_encoder.block1.out_channels

        assert (cfg.motion_encoder.block1.offset_channels, cfg.motion_encoder.block2.offset_channels) == (raw, pooled)
        assert (cfg.motion_decoder.block1.offset_channels, cfg.motion_decoder.block2.offset_channels) == (pooled, raw)
        # The decoder ends on the 4 channels of a row.
        assert cfg.motion_decoder.block2.out_channels == cfg.motion_encoder.block1.in_channels == 4


class TestModel:
    def test_every_domain_shares_one_of_each_network(self):
        model = make_method().model

        assert type(model) is DMPModel
        assert tuple(name for name, _ in model.named_children()) == NETWORKS
        assert not any(isinstance(module, (nn.ModuleDict, nn.ModuleList)) for module in model.modules())

    def test_the_networks_do_not_grow_with_the_domains(self):
        one = make_method({"group_a": make_spec(AMASS_PARENTS)}).model
        two = make_method().model

        shapes = lambda model: [parameter.shape for parameter in model.generator_parameters()]
        assert shapes(one) == shapes(two)
        # Only the discriminator's condition has an entry per domain.
        assert (one.discriminator.domain.num_embeddings, two.discriminator.domain.num_embeddings) == (1, 2)

    def test_domains_share_the_latent_of_their_primitive_graph(self):
        method = make_method()
        state = method.forward_state(make_batch(method.domain_specs))

        for source in state.sources.values():
            assert source.latent.shape == (BATCH_SIZE, 16, 8, WINDOW // 4)
        assert set(state.routes) == {(source, destination) for source in state.sources for destination in state.sources}
        for (source, destination), route in state.routes.items():
            assert route.fake.shape == (BATCH_SIZE, WINDOW, method.domain_specs[destination].num_joints + 1, 4)
            assert route.fake_latent.shape == state.sources[source].latent.shape

    def test_a_retarget_is_posed_on_its_target_bank(self):
        method = make_method()
        state = method.forward_state(make_batch(method.domain_specs))
        spec = method.domain_specs["group_b"]
        route = state.routes[("group_a", "group_b")]

        # Bone lengths of the fake are the offsets of the bank drawn for each sample.
        positions = route.fake_positions
        parents = torch.tensor(CMU_PARENTS[1:])
        ends = torch.where(parents[:, None] == 0, torch.zeros(3), positions[:, :, parents])
        lengths = torch.linalg.vector_norm(positions[:, :, 1:] - ends, dim=-1)
        expected = torch.linalg.vector_norm(spec.offsets[route.target_ids][:, 1:], dim=-1)

        assert torch.allclose(lengths, expected[:, None].expand_as(lengths), atol=1e-5)

    def test_domains_on_different_primitive_graphs_are_rejected(self):
        # A tail leaving the root: a seventh chain.
        tailed = AMASS_PARENTS + [0, 22]

        with pytest.raises(ValueError, match="same primitive graph"):
            make_method({"group_a": make_spec(tailed), "group_b": make_spec(CMU_PARENTS)})


class TestTraining:
    def test_train_step_updates_every_network(self):
        torch.manual_seed(0)
        method = make_method()
        method.train()

        before = {name: parameter.clone() for name, parameter in method.model.named_parameters()}
        metrics = method.train_step(make_batch(method.domain_specs))

        for domain in ("group_a", "group_b"):
            for term in ("reconstruction", "position", "discriminator"):
                assert f"{domain}/{term}" in metrics
            for destination in ("group_a", "group_b"):
                for term in ("latent_consistency", "adversarial"):
                    assert f"{domain}_to_{destination}/{term}" in metrics
        assert "total/generator" in metrics and "total/discriminator" in metrics
        assert all(isinstance(value, float) and value == value for value in metrics.values())

        changed = {name for name, parameter in method.model.named_parameters() if not torch.equal(parameter, before[name])}
        for network in NETWORKS:
            assert any(name.startswith(f"{network}.") for name in changed)
        # The discriminator was trained under both conditions.
        assert not torch.isclose(method.model.discriminator.domain.weight, before["discriminator.domain.weight"]).all(dim=1).any()
        assert all(parameter.requires_grad for parameter in method.model.parameters())

    def test_a_retarget_is_judged_as_its_destination_domain(self):
        torch.manual_seed(0)
        method = make_method()
        state = method.forward_state(make_batch(method.domain_specs))
        discriminator = method.model.discriminator
        assert method.domain_ids == {"group_a": 0, "group_b": 1}

        judged = []
        discriminator.register_forward_pre_hook(lambda module, args: judged.append((args[0].shape[2], args[1].tolist())))

        generator = method.compute_generator_losses(state)
        # One call per route, in route order: the destination's joints under the destination's condition.
        assert judged == [(22, [0] * BATCH_SIZE), (24, [1] * BATCH_SIZE), (22, [0] * BATCH_SIZE), (24, [1] * BATCH_SIZE)]

        fake = state.routes[("group_a", "group_b")].fake_positions
        scores = discriminator(fake, torch.ones(BATCH_SIZE, dtype=torch.long))
        assert scores.shape == (BATCH_SIZE, WINDOW - 14)
        assert torch.isclose(generator["group_a_to_group_b/adversarial"], F.mse_loss(scores, torch.ones_like(scores)))

        # Real CMU motion against everything retargeted into CMU, all under CMU's condition.
        condition = torch.ones(BATCH_SIZE, dtype=torch.long)
        real = discriminator(state.sources["group_b"].positions, condition)
        fakes = discriminator(
            torch.cat([fake, state.routes[("group_b", "group_b")].fake_positions]), torch.cat([condition, condition]),
        )
        expected = 0.5 * (F.mse_loss(real, torch.ones_like(real)) + F.mse_loss(fakes, torch.zeros_like(fakes)))
        assert torch.isclose(method.compute_discriminator_losses(state)["group_b/discriminator"], expected)

    def test_generator_terms(self):
        torch.manual_seed(0)
        method = make_method(reconstruction_lambda=2.0, position_lambda=3.0, latent_consistency_lambda=5.0)
        state = method.forward_state(make_batch(method.domain_specs))
        losses = method.compute_generator_losses(state)

        source, route = state.sources["group_a"], state.routes[("group_a", "group_b")]
        assert torch.isclose(losses["group_a/reconstruction"], 2.0 * F.mse_loss(source.reconstruction, source.motion))
        assert torch.isclose(losses["group_a/position"], 3.0 * F.mse_loss(source.reconstruction_positions, source.positions))
        assert torch.isclose(
            losses["group_a_to_group_b/latent_consistency"], 5.0 * F.l1_loss(route.fake_latent, source.latent),
        )

    def test_end_effector_term(self):
        torch.manual_seed(0)
        method = make_method(end_effector_lambda=7.0)
        batch = make_batch(method.domain_specs)
        state = method.forward_state(batch)
        losses = method.compute_generator_losses(state)

        # The leaves in chain order: on both skeletons the feet, the head and the hands.
        ends = {"group_a": [10, 11, 15, 20, 21], "group_b": [4, 8, 15, 19, 23]}
        assert method.end_effectors == ends

        def velocity(domain, motion, bank_ids):
            """ World end-effector displacement per frame, over the longest bone path from the root to one. """
            spec = method.domain_specs[domain]
            lengths = torch.linalg.vector_norm(spec.offsets[bank_ids], dim=-1)
            paths = []
            for joint in ends[domain]:
                path = []
                while joint != 0:
                    path.append(joint)
                    joint = spec.parents[joint].item()
                paths.append(lengths[:, path].sum(dim=1))
            height = torch.stack(paths).amax(dim=0)

            world = method.world_positions(domain, motion, bank_ids)[:, :, ends[domain]]
            return (world[:, 1:] - world[:, :-1]) / height[:, None, None, None]

        source, route = state.sources["group_a"], state.routes[("group_a", "group_b")]
        expected = 7.0 * F.mse_loss(
            velocity("group_b", route.fake, route.target_ids), velocity("group_a", source.motion, source.bank_ids),
        )
        assert expected > 0
        assert torch.isclose(losses["group_a_to_group_b/end_effector"], expected, rtol=1e-4)

        # Identical motions: a retarget that is its source's own motion on its source's own banks.
        same = state.routes[("group_a", "group_a")]
        same.target_ids, same.fake_positions = source.bank_ids, source.positions
        assert method.compute_generator_losses(state)["group_a_to_group_a/end_effector"] == 0

        # Every route's term is in the objective the generator steps on.
        metrics = method.train_step(batch)
        terms = generator_terms(metrics)
        assert all(f"{origin}_to_{destination}/end_effector" in terms for origin in ends for destination in ends)
        assert metrics["total/generator"] == pytest.approx(sum(terms.values()), rel=1e-4)

    def test_root_position_term(self):
        torch.manual_seed(0)
        method = make_method(root_position_lambda=3.0)
        batch = make_batch(method.domain_specs)
        state = method.forward_state(batch)
        source, spec = state.sources["group_b"], method.domain_specs["group_b"]

        def root(motion):
            """ The global position row, denormalized, over the skeleton height of each sample's bank. """
            mean, std = spec.mean[source.bank_ids][:, None, -1, :3], spec.std[source.bank_ids][:, None, -1, :3]
            return (motion[:, :, -1, :3] * std + mean) / method.heights["group_b"][source.bank_ids][:, None, None]

        expected = 3.0 * F.mse_loss(root(source.reconstruction), root(source.motion))
        assert expected > 0
        assert torch.isclose(method.compute_generator_losses(state)["group_b/root_position"], expected, rtol=1e-4)

        # The reconstruction equal to the input.
        source.reconstruction, source.reconstruction_positions = source.motion, source.positions
        assert method.compute_generator_losses(state)["group_b/root_position"] == 0

        # Each domain's term is in the objective the generator steps on.
        metrics = method.train_step(batch)
        terms = generator_terms(metrics)
        assert "group_a/root_position" in terms and "group_b/root_position" in terms
        assert metrics["total/generator"] == pytest.approx(sum(terms.values()), rel=1e-4)

    def test_a_non_finite_update_is_skipped_with_a_warning(self):
        torch.manual_seed(0)
        method = make_method()
        method.train_step(make_batch(method.domain_specs))  # Leaves its gradients behind.

        batch = make_batch(method.domain_specs)
        batch["group_a"]["motion"][0, 0, 0, 0] = float("nan")

        before = {name: parameter.clone() for name, parameter in method.model.named_parameters()}
        with pytest.warns(UserWarning, match="Non-finite loss terms") as caught:
            method.train_step(batch)

        # One warning per skipped update, naming its terms.
        generator, discriminator = [str(w.message) for w in caught if "Non-finite loss terms" in str(w.message)]
        assert "total/generator step skipped" in generator and "group_a/reconstruction" in generator
        assert "total/discriminator step skipped" in discriminator and "group_a/discriminator" in discriminator

        for name, parameter in method.model.named_parameters():
            assert torch.equal(parameter, before[name])
            assert parameter.grad is None or not parameter.grad.any()

        # Training continues with the next batch.
        metrics = method.train_step(make_batch(method.domain_specs))
        assert all(value == value for value in metrics.values())
        changed = {name for name, parameter in method.model.named_parameters() if not torch.equal(parameter, before[name])}
        for network in NETWORKS:
            assert any(name.startswith(f"{network}.") for name in changed)

    @pytest.mark.parametrize("parents", [(AMASS_PARENTS,), (AMASS_PARENTS, CMU_PARENTS, CMU_PARENTS)], ids=["one", "three"])
    def test_any_number_of_domains_trains_on_the_same_model(self, parents):
        torch.manual_seed(0)
        specs = {f"group_{index}": make_spec(skeleton) for index, skeleton in enumerate(parents)}
        method = make_method(specs)

        metrics = method.train_step(make_batch(specs))
        assert sum(name.endswith("/adversarial") for name in metrics) == len(parents) ** 2
        assert sum(name.endswith("/discriminator") for name in metrics) == len(parents) + 1

    def test_validation_step_leaves_parameters_alone(self):
        torch.manual_seed(0)
        method = make_method()
        method.eval()

        before = {name: parameter.clone() for name, parameter in method.model.named_parameters()}
        metrics = method.validation_step(make_batch(method.domain_specs))

        for domain in ("group_a", "group_b"):
            for name in ("reconstruction_mse", "reconstruction_position_m"):
                assert isinstance(metrics[f"{domain}/val/{name}"], float)
            for name in ("latent_l1", "realism"):
                assert isinstance(metrics[f"{domain}_to_group_b/val/{name}"], float)
        for name, parameter in method.model.named_parameters():
            assert torch.equal(parameter, before[name])

    def test_visualize_writes_one_animation_per_cross_domain_route(self, tmp_path):
        method = make_method()
        method.eval()

        method.visualize(make_batch(method.domain_specs, window=16), tmp_path)

        assert sorted(path.name for path in tmp_path.iterdir()) == ["group_a_to_group_b.gif", "group_b_to_group_a.gif"]


class TestCheckpoints:
    def test_state_round_trips(self):
        torch.manual_seed(0)
        method = make_method()
        method.train_step(make_batch(method.domain_specs))

        torch.manual_seed(1)
        restored = make_method(method.domain_specs)
        restored.load_state_dict(method.state_dict())

        for name, value in method.model.state_dict().items():
            assert torch.equal(value, restored.model.state_dict()[name])

    def test_a_checkpoint_of_other_domains_is_refused(self):
        method = make_method()

        # The same domains in another order would swap the discriminator's conditions.
        swapped = make_method(dict(reversed(list(method.domain_specs.items()))))
        with pytest.raises(ValueError, match="DMP setup"):
            swapped.load_state_dict(method.state_dict())

        with pytest.raises(ValueError, match="DMP setup"):
            method.load_state_dict({"model": method.model.state_dict()})


class TestRegistration:
    def test_train_script_builds_the_method_from_its_config(self, tmp_path, monkeypatch):
        class Source:
            def __init__(self, name):
                self.collection = collection_for({"amass": AMASS_PARENTS, "cmu": CMU_PARENTS}[name])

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
        monkeypatch.setattr("motion_retargeting.methods.dmp.data.build_adapter", Source)
        monkeypatch.setattr(sys, "argv", ["train.py", "--config", str(config)])
        runpy.run_path(str(TRAIN_SCRIPT), run_name="__main__")

        method, = built
        assert type(method) is DMPMethod and type(method.model) is DMPModel
        assert method.model_cfg == DMPModelConfig()
        assert isinstance(method.cfg, DMPConfig) and method.cfg.position_lambda == 100.0
        assert {name: spec.parents.tolist() for name, spec in method.domain_specs.items()} == {
            "group_a": AMASS_PARENTS, "group_b": CMU_PARENTS,
        }
        assert method.model.discriminator.max_joints == len(CMU_PARENTS)
