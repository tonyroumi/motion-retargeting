"""
DMP's networks on synthetic banks: what each row aggregates, shapes across skeletons, and block order.
"""

from __future__ import annotations

import pytest
import torch
from torch import nn

from motion_retargeting.methods.dmp.config import DMPModelConfig
from motion_retargeting.methods.dmp.graph import global_rows
from motion_retargeting.methods.dmp.model import DMPDomain
from motion_retargeting.methods.dmp.networks import MessagePassing
from motion_retargeting.methods.san.config import DomainSpec
from motion_retargeting.methods.san.utils import select_banks
from motion_retargeting.modules.discriminators import MotionDiscriminator
from motion_retargeting.modules.skeletal import SkeletalPooling

AMASS_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
CMU_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 11, 16, 17, 18, 11, 20, 21, 22]

WINDOW = 64


def make_spec(parents, num_banks: int = 3, seed: int = 0) -> DomainSpec:
    generator = torch.Generator().manual_seed(seed)
    num_joints = len(parents)
    channels = 4 * (num_joints - 1) + 3
    offsets = 0.1 * torch.randn(num_banks, num_joints, 3, generator=generator)
    offsets[:, 0] = 0.0
    mean = torch.zeros(num_banks, channels)
    mean[:, ::4] = 1.0
    std = 0.01 + 0.1 * torch.rand(num_banks, channels, generator=generator)
    return DomainSpec(parents=torch.tensor(parents), offsets=offsets, mean=mean, std=std)


def make_domain(parents, seed: int = 0) -> DMPDomain:
    torch.manual_seed(seed)
    return DMPDomain(DMPModelConfig(), make_spec(parents))


def static_for(domain: DMPDomain, batch_size: int = 2):
    return select_banks(domain.encode_offsets(), torch.arange(batch_size))


def motion_for(parents, batch_size: int = 2, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(batch_size, WINDOW, 4 * (len(parents) - 1) + 3, generator=generator)


def capture(module: nn.Module) -> list:
    """ The outputs of every later forward of `module`. """
    outputs = []
    module.register_forward_hook(lambda module, args, output: outputs.append(output.detach()))
    return outputs


def changed_rows(before: torch.Tensor, after: torch.Tensor, channels: int) -> list:
    """ Whether each row of a [B, rows * channels, T] output differs anywhere. """
    changed = (before != after).any(dim=(0, 2))
    return changed.reshape(-1, channels).any(dim=1).tolist()


def message_passing_layers(domain: DMPDomain):
    """ (layer, edge list of the graph it runs on) of every message passing of a domain, static branches included. """
    edges = [[parent, joint] for joint, parent in enumerate(domain.fk.parents) if joint > 0]
    pooled = domain.motion_encoder.block1.pooled_edge_list

    blocks = [
        (domain.offset_encoder.block1, edges), (domain.offset_encoder.block2, pooled),
        (domain.motion_encoder.block1, edges), (domain.motion_encoder.block2, pooled),
        (domain.decoder.block1, pooled), (domain.decoder.block2, edges),
    ]
    for block, graph in blocks:
        for layer in block.message_passing.modules():
            yield layer, graph


class TestGlobalAggregation:
    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_every_row_of_every_layer_reads_the_root_position_and_root_rotation_rows(self, parents):
        layers = list(message_passing_layers(make_domain(parents)))
        # Two encoders and a decoder of two blocks each, the motion ones with a static branch.
        assert len(layers) == 10 and all(isinstance(layer, MessagePassing) for layer, _ in layers)

        for layer, graph in layers:
            rows = len(graph) + 1
            sources = global_rows(graph)
            assert sources[-1] == rows - 1 and len(sources) == 4

            # Which rows each row has an open weight on.
            reads = layer.mask.reshape(rows, layer.out_channels_per_joint, rows, -1).sum(dim=(1, 3)) > 0
            assert reads[:, sources].all()
            assert reads.sum(dim=1).tolist() == [len(neighbors) for neighbors in layer.neighbors]

    @pytest.mark.parametrize("parents, root_edges", [(AMASS_PARENTS, [0, 1, 2]), (CMU_PARENTS, [0, 4, 8])])
    def test_changing_the_root_position_or_rotation_changes_every_edge(self, parents, root_edges):
        domain = make_domain(parents)
        static = static_for(domain)
        outputs = capture(domain.motion_encoder.block1.message_passing)
        num_rows = len(parents)

        motion = motion_for(parents)
        domain.encode(motion, static)

        moved = motion.clone()
        moved[..., -3:] += 1.0
        domain.encode(moved, static)
        assert changed_rows(outputs[0], outputs[1], 8) == [True] * num_rows

        # Each edge leaving the root carries a copy of the root rotation.
        for edge in root_edges:
            turned = motion.clone()
            turned[..., 4 * edge:4 * edge + 4] += 1.0
            domain.encode(turned, static)
            assert changed_rows(outputs[0], outputs[-1], 8) == [True] * num_rows

    def test_changing_any_other_edge_changes_only_its_pooling_group(self):
        domain = make_domain(AMASS_PARENTS)
        static = static_for(domain)
        outputs = capture(domain.motion_encoder.block1.message_passing)

        motion = motion_for(AMASS_PARENTS)
        domain.encode(motion, static)

        # Edge 9 (7 -> 10), the left foot, is pooled with edge 6 (4 -> 7).
        bent = motion.clone()
        bent[..., 4 * 9:4 * 9 + 4] += 1.0
        domain.encode(bent, static)

        assert [0, 1, 2, 6, 9, 21] == domain.motion_encoder.block1.message_passing.neighbors[9]
        assert changed_rows(outputs[0], outputs[1], 8) == [row in (6, 9) for row in range(len(AMASS_PARENTS))]


class TestShapes:
    @pytest.mark.parametrize("parents, channels", [(AMASS_PARENTS, 87), (CMU_PARENTS, 95)])
    def test_latent_and_output(self, parents, channels):
        domain = make_domain(parents)
        static = static_for(domain)

        # 6 chains and the root-position row, 16 channels each, whatever the edge count.
        latent = domain.encode(motion_for(parents), static)
        assert latent.shape == (2, 112, WINDOW // 4)
        assert domain.decode(latent, static).shape == (2, WINDOW, channels)

    def test_a_latent_decodes_into_the_target_skeletons_edge_count(self):
        source, target = make_domain(AMASS_PARENTS), make_domain(CMU_PARENTS)
        assert source.motion_encoder.primitive_graph == target.motion_encoder.primitive_graph

        latent = source.encode(motion_for(AMASS_PARENTS), static_for(source))
        retargeted = target.decode(latent, static_for(target))

        assert retargeted.shape == (2, WINDOW, 4 * (len(CMU_PARENTS) - 1) + 3)
        assert target.encode(retargeted, static_for(target)).shape == latent.shape

    @pytest.mark.parametrize("parents, pooled_rows", [(AMASS_PARENTS, 12), (CMU_PARENTS, 13)])
    def test_offset_encoder_returns_every_stage(self, parents, pooled_rows):
        stages = make_domain(parents).encode_offsets()
        assert [stage.shape for stage in stages] == [
            (3, 3 * len(parents), 1), (3, 6 * pooled_rows, 1), (3, 12 * 7, 1),
        ]

    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_reverse_message_passing_is_as_wide_as_the_encoded_offsets_of_its_stage(self, parents):
        domain = make_domain(parents)
        raw, pooled, _ = domain.encode_offsets()

        first, second = domain.decoder.block1.message_passing, domain.decoder.block2.message_passing
        assert first.weight.shape[:2] == (8 * pooled.shape[1] // 6, 16 * pooled.shape[1] // 6)
        assert second.weight.shape[:2] == (4 * raw.shape[1] // 3, 8 * raw.shape[1] // 3)
        assert first.neighbors == domain.offset_encoder.block2.message_passing.neighbors
        assert second.neighbors == domain.offset_encoder.block1.message_passing.neighbors

    def test_static_rows_are_each_edges_own_offset_in_centimetres(self):
        domain = make_domain(CMU_PARENTS)
        rows = domain.encode_offsets()[0].reshape(3, len(CMU_PARENTS), 3)

        # Row e is edge e, ending at joint e + 1; the root-position row holds the root joint's offset.
        assert torch.equal(rows[:, :-1], domain.offsets[:, 1:] * 100)
        assert torch.equal(rows[:, -1], domain.offsets[:, 0] * 100)

    def test_bones_use_each_samples_bank(self):
        domain = make_domain(CMU_PARENTS)
        motion = torch.randn(1, 4, 95)
        one = domain.bones(motion, torch.tensor([0]))
        other = domain.bones(motion, torch.tensor([1]))

        assert one.shape == (1, 4, 24, 3)
        assert not torch.equal(one, other)


class TestBlockOrder:
    def test_encoder_blocks_pass_messages_then_pool_then_activate(self):
        domain = make_domain(AMASS_PARENTS)
        encoder = domain.motion_encoder
        calls = []
        for block in (encoder.block1, encoder.block2):
            for name in ("message_passing", "pool", "activation"):
                getattr(block, name).register_forward_hook(lambda module, args, output, name=name: calls.append(name))

        domain.encode(motion_for(AMASS_PARENTS), static_for(domain))

        assert calls == ["message_passing", "pool", "activation"] * 2
        for block in (encoder.block1, encoder.block2):
            assert isinstance(block.pool, SkeletalPooling)
            assert isinstance(block.activation, nn.LeakyReLU) and block.activation.negative_slope == 0.2

    def test_decoder_blocks_upsample_then_unpool_then_pass_messages(self):
        domain = make_domain(AMASS_PARENTS)
        decoder = domain.decoder
        calls = []
        for block in (decoder.block1, decoder.block2):
            for name in ("upsample", "unpool", "message_passing", "activation"):
                getattr(block, name).register_forward_hook(lambda module, args, output, name=name: calls.append(name))

        static = static_for(domain)
        domain.decode(domain.encode(motion_for(AMASS_PARENTS), static), static)

        assert calls == ["upsample", "unpool", "message_passing", "activation"] * 2

    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_the_final_decoder_layer_has_no_activation(self, parents):
        domain = make_domain(parents)
        decoder = domain.decoder
        assert isinstance(decoder.block1.activation, nn.LeakyReLU) and decoder.block1.activation.negative_slope == 0.2
        assert isinstance(decoder.block2.activation, nn.Identity)

        first, first_block = capture(decoder.block1.message_passing), capture(decoder.block1)
        last = capture(decoder.block2.message_passing)
        static = static_for(domain)
        decoded = domain.decode(domain.encode(motion_for(parents), static), static)

        # The decoded motion is the last message passing's output as it is, negative values included.
        assert torch.equal(decoded, last[0].transpose(1, 2)[..., :-1])
        assert (decoded < 0).any()
        # The earlier block's messages are activated before the last block reads them.
        assert torch.equal(first_block[0], nn.functional.leaky_relu(first[0], 0.2))
        assert not torch.equal(first_block[0], first[0])


class TestDiscriminator:
    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_scores_one_positional_patch_per_kernel_position(self, parents):
        domain = make_domain(parents)
        assert type(domain.discriminator) is MotionDiscriminator
        assert domain.discriminator.conv1.in_channels == 3 * len(parents)
        assert domain.discriminator.conv1.kernel_size == (15,)

        scores = domain.discriminate(torch.randn(2, WINDOW, len(parents), 3))
        assert scores.shape == (2, WINDOW - 14)
        assert ((scores >= 0) & (scores <= 1)).all()
