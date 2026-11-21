"""
DMP's networks: one instance of each on skeletons of different sizes, what a row aggregates, the order of
the blocks, where the offsets enter, and the discriminator.
"""

from __future__ import annotations

import inspect

import pytest
import torch
from torch import nn

from motion_retargeting.methods.dmp import model
from motion_retargeting.methods.dmp.config import DMPModelConfig
from motion_retargeting.methods.dmp.graph import (
    adjacency,
    edge_list,
    neighbor_weights,
    skeleton_graph,
)
from motion_retargeting.methods.dmp.model import DMPModel
from motion_retargeting.methods.dmp.networks import (
    DecoderBlock,
    GroupPool,
    GroupUnpool,
    MessageAggregation,
    PatchDiscriminator,
)

AMASS_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
CMU_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 11, 16, 17, 18, 11, 20, 21, 22]

BATCH_SIZE = 2
WINDOW = 64


def make_model(seed: int = 0) -> DMPModel:
    torch.manual_seed(seed)
    return DMPModel(DMPModelConfig(), max_joints=len(CMU_PARENTS))


def make_offsets(parents, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    offsets = 0.1 * torch.randn(BATCH_SIZE, len(parents), 3, generator=generator)
    offsets[:, 0] = 0.0
    return offsets


def make_motion(parents, seed: int = 1) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(BATCH_SIZE, WINDOW, len(parents) + 1, 4, generator=generator)


def capture_outputs(module: nn.Module) -> list:
    """ The outputs of every later forward of `module`. """
    outputs = []
    module.register_forward_hook(lambda module, args, output: outputs.append(output.detach()))
    return outputs


def capture_inputs(module: nn.Module) -> list:
    """ The positional arguments of every later forward of `module`. """
    inputs = []
    module.register_forward_pre_hook(lambda module, args: inputs.append(args))
    return inputs


def changed_rows(before: torch.Tensor, after: torch.Tensor) -> list:
    """ The rows of a [B, C, R, T] output that differ anywhere. """
    return (before != after).any(dim=(0, 1, 3)).nonzero().flatten().tolist()


class TestSharedModules:
    def test_one_aggregation_layer_takes_two_edge_counts_and_two_neighbor_sets(self):
        torch.manual_seed(0)
        layer = MessageAggregation(in_channels=4, out_channels=8, offset_channels=3, kernel_size=15, stride=2)
        weight = layer.conv.weight
        amass, cmu = skeleton_graph(AMASS_PARENTS).stages[0], skeleton_graph(CMU_PARENTS).stages[0]
        assert amass.neighbors.shape == (23, 23) and cmu.neighbors.shape == (25, 25)

        # 21 edges and 23 edges, each with its own neighbors, through the same instance.
        for neighbors, rows in ((amass.neighbors, 23), (cmu.neighbors, 25)):
            x, offset = torch.randn(BATCH_SIZE, 4, rows, WINDOW), torch.randn(BATCH_SIZE, 3, rows, 1)
            assert layer(x, neighbors, offset).shape == (BATCH_SIZE, 8, rows, WINDOW // 2)

        # Its weights are sized by channels alone: messages from [h_i, role_i, h_j, o_j, role_j], 8 wide, with one
        # 8-wide embedding per role, a self term as wide, then 15 frames.
        assert layer.roles.weight.shape == (2, 8)
        assert layer.receiver.weight.shape == (8, 12, 1, 1) and layer.sender.weight.shape == (8, 15, 1, 1)
        assert layer.self_term.weight.shape == (8, 15, 1, 1)
        assert layer.conv.weight is weight and weight.shape == (8, 8, 1, 15)
        assert list(layer.buffers()) == []

    def test_one_instance_of_each_network_runs_both_skeletons(self):
        dmp = make_model()
        assert [name for name, _ in dmp.named_children()] == [
            "offset_encoder", "motion_encoder", "decoder", "discriminator",
        ]
        parameters = {name: (parameter, parameter.shape) for name, parameter in dmp.named_parameters()}

        latents = {}
        for parents in (AMASS_PARENTS, CMU_PARENTS):
            stages = skeleton_graph(parents).stages
            offset_features = dmp.encode_offsets(make_offsets(parents), stages)
            latent = dmp.encode(make_motion(parents), stages, offset_features)

            # 6 chains and the two global rows, 64 channels each, whatever the edge count.
            assert latent.shape == (BATCH_SIZE, 64, 8, WINDOW // 4)
            assert dmp.decode(latent, stages, offset_features).shape == (BATCH_SIZE, WINDOW, len(parents) + 1, 4)
            latents[len(parents)] = latent

        assert not torch.equal(latents[22], latents[24])
        # Nothing was rebuilt or resized for either skeleton, and no graph was kept.
        for name, parameter in dmp.named_parameters():
            assert parameters[name][0] is parameter and parameters[name][1] == parameter.shape
        assert list(dmp.buffers()) == []

    def test_the_graph_is_computed_in_every_forward_pass(self, monkeypatch):
        dmp = make_model()
        computed = []

        def counting(parents, device=None):
            computed.append(list(parents))
            return skeleton_graph(parents, device)

        monkeypatch.setattr(model, "skeleton_graph", counting)

        dmp(make_motion(AMASS_PARENTS), AMASS_PARENTS, make_offsets(AMASS_PARENTS), CMU_PARENTS, make_offsets(CMU_PARENTS))
        dmp(make_motion(CMU_PARENTS), CMU_PARENTS, make_offsets(CMU_PARENTS), AMASS_PARENTS, make_offsets(AMASS_PARENTS))

        assert computed == [AMASS_PARENTS, CMU_PARENTS, CMU_PARENTS, AMASS_PARENTS]

    def test_forward_decodes_into_the_target_skeletons_edge_count(self):
        dmp = make_model()

        retargeted = dmp(
            make_motion(AMASS_PARENTS), AMASS_PARENTS, make_offsets(AMASS_PARENTS), CMU_PARENTS, make_offsets(CMU_PARENTS),
        )
        # CMU's 23 edges and the two global rows, from a motion on AMASS's 21 edges.
        assert retargeted.shape == (BATCH_SIZE, WINDOW, 25, 4)

    def test_forward_refuses_skeletons_on_different_primitive_graphs(self):
        # A tail leaving the root: a seventh chain.
        tailed = AMASS_PARENTS + [0, 22]

        with pytest.raises(ValueError, match="same primitive graph"):
            make_model()(
                make_motion(AMASS_PARENTS), AMASS_PARENTS, make_offsets(AMASS_PARENTS), tailed, make_offsets(tailed),
            )


class TestMessageAggregation:
    def test_changing_the_passed_neighbors_changes_the_aggregation(self):
        torch.manual_seed(0)
        layer = MessageAggregation(in_channels=4, out_channels=8, kernel_size=15)
        x = torch.randn(BATCH_SIZE, 4, 23, WINDOW)

        neighbors = adjacency(edge_list(AMASS_PARENTS))
        before = layer(x, neighbor_weights(neighbors))

        # Edge 3 now also receives from edge 9, two edges further along the leg.
        assert neighbors[3] == [0, 6, 22]
        neighbors[3] = [0, 6, 9, 22]
        after = layer(x, neighbor_weights(neighbors))

        # The same input through the same weights: only the row whose neighbors changed differs.
        assert changed_rows(before, after) == [3]

    @pytest.mark.parametrize("row, readers", [
        (9, [6, 9, 22]),                     # Edge 9 (7 -> 10) shares joint 7 with edge 6, and ends a leg
        (8, [5, 8, 11, 12, 13]),             # The spine's last edge (6 -> 9), and the edges leaving joint 9
        (21, [0, 1, 2, 21]),                 # The root rotation: the edges leaving the root
        (22, list(range(23))),               # The root position: every joint row
    ])
    def test_a_row_is_read_by_itself_and_its_neighbors(self, row, readers):
        torch.manual_seed(0)
        layer = MessageAggregation(in_channels=4, out_channels=8, kernel_size=15)
        neighbors = skeleton_graph(AMASS_PARENTS).stages[0].neighbors

        x = torch.randn(BATCH_SIZE, 4, 23, WINDOW)
        moved = x.clone()
        moved[:, :, row] += 1.0

        assert changed_rows(layer(x, neighbors), layer(moved, neighbors)) == readers

    def test_each_row_is_its_self_term_plus_the_mean_of_its_mlp_messages_then_the_convolution(self):
        torch.manual_seed(0)
        layer = MessageAggregation(in_channels=3, out_channels=5, offset_channels=2, kernel_size=3)
        # Row 3 has no neighbors: only its self term.
        neighbors = [[1, 2], [0], [0, 1], []]
        x, offset = torch.randn(2, 3, 4, 6), torch.randn(2, 2, 4, 1)

        # The MLP on the concatenated [h_i, role_i, h_j, o_j, role_j], one message at a time. Rows 0 to 2 are
        # joints, row 3 the root position.
        first = torch.cat([layer.receiver.weight, layer.sender.weight], dim=1)[:, :, 0, 0]
        role = layer.roles.weight[[0, 0, 0, 1]][None, :, :, None].expand(2, -1, -1, 6)  # [B, R, E, T]

        def message(i, j):
            pair = torch.cat([x[:, :, i], role[:, i], x[:, :, j], offset[:, :, j].expand(-1, -1, 6), role[:, j]], dim=1)
            hidden = nn.functional.leaky_relu(torch.einsum("hc,bct->bht", first, pair) + layer.receiver.bias[:, None], 0.2)
            return torch.einsum("oh,bht->bot", layer.message.weight[:, :, 0, 0], hidden) + layer.message.bias[:, None]

        def self_term(i):
            own = torch.cat([x[:, :, i], offset[:, :, i].expand(-1, -1, 6), role[:, i]], dim=1)
            return torch.einsum("hc,bct->bht", layer.self_term.weight[:, :, 0, 0], own) + layer.self_term.bias[:, None]

        updated = torch.stack([
            self_term(i) + (torch.stack([message(i, j) for j in rows]).mean(dim=0) if rows else 0.0)
            for i, rows in enumerate(neighbors)
        ], dim=2)
        expected = layer.conv(updated)

        assert torch.allclose(layer(x, neighbor_weights(neighbors), offset), expected, atol=1e-5)

    def test_rows_pooled_together_decode_to_different_motion(self):
        torch.manual_seed(0)
        block = DecoderBlock(in_channels=8, out_channels=4, kernel_size=15, time_scale=2, activation=False)
        stage = skeleton_graph(AMASS_PARENTS).stages[0]

        # Unpooling copies a row onto its whole group. With no offsets, only their neighbors tell edges 0 and 3
        # of one group apart.
        decoded = block(torch.randn(BATCH_SIZE, 8, 13, WINDOW // 2), stage)
        difference = decoded[:, :, 0] - decoded[:, :, 3]

        # Not the same motion up to a constant.
        assert difference.std(dim=-1).min() > 1e-3

    def test_motion_aggregation_is_convolutional_over_time_and_offset_aggregation_is_static(self):
        dmp = make_model()
        for block in (dmp.motion_encoder.block1, dmp.motion_encoder.block2, dmp.decoder.block1, dmp.decoder.block2):
            assert block.aggregation.conv.kernel_size == (1, 15)
        for block in (dmp.offset_encoder.block1, dmp.offset_encoder.block2):
            assert block.aggregation.conv.kernel_size == (1, 1)

        layer = dmp.motion_encoder.block1.aggregation
        neighbors = skeleton_graph(AMASS_PARENTS).stages[0].neighbors
        x, offset = torch.randn(1, 4, 23, WINDOW), torch.randn(1, 3, 23, 1)
        moved = x.clone()
        moved[..., 30] += 1.0

        # Output frame t reads input frames 2t - 7 to 2t + 7: the messages are per frame.
        changed = (layer(x, neighbors, offset) != layer(moved, neighbors, offset)).any(dim=(0, 1, 2))
        changed = changed.nonzero().flatten().tolist()
        assert changed == list(range(12, 19))


class TestBlockOrder:
    @pytest.mark.parametrize("network", ["offset_encoder", "motion_encoder"])
    def test_encoder_blocks_aggregate_then_pool_then_activate(self, network):
        dmp = make_model()
        encoder = getattr(dmp, network)
        calls = []
        for block in (encoder.block1, encoder.block2):
            for name in ("aggregation", "pool", "activation"):
                getattr(block, name).register_forward_hook(lambda module, args, output, name=name: calls.append(name))

        stages = skeleton_graph(AMASS_PARENTS).stages
        dmp.encode(make_motion(AMASS_PARENTS), stages, dmp.encode_offsets(make_offsets(AMASS_PARENTS), stages))

        # Two blocks, so exactly two pooling operations.
        assert calls == ["aggregation", "pool", "activation"] * 2
        for block in (encoder.block1, encoder.block2):
            assert isinstance(block.aggregation, MessageAggregation) and isinstance(block.pool, GroupPool)
            assert isinstance(block.activation, nn.LeakyReLU) and block.activation.negative_slope == 0.2

    def test_decoder_blocks_upsample_then_unpool_then_aggregate(self):
        dmp = make_model()
        decoder = dmp.decoder
        calls = []
        for block in (decoder.block1, decoder.block2):
            for name in ("upsample", "unpool", "aggregation", "activation"):
                getattr(block, name).register_forward_hook(lambda module, args, output, name=name: calls.append(name))

        stages = skeleton_graph(AMASS_PARENTS).stages
        offset_features = dmp.encode_offsets(make_offsets(AMASS_PARENTS), stages)
        dmp.decode(dmp.encode(make_motion(AMASS_PARENTS), stages, offset_features), stages, offset_features)

        assert calls == ["upsample", "unpool", "aggregation", "activation"] * 2
        for block in (decoder.block1, decoder.block2):
            assert isinstance(block.aggregation, MessageAggregation) and isinstance(block.unpool, GroupUnpool)

    def test_untrained_pooling_averages_a_group_and_unpooling_copies_it_back(self):
        torch.manual_seed(0)
        stage = skeleton_graph(AMASS_PARENTS).stages[0]
        x, offset = torch.randn(BATCH_SIZE, 3, 23, 4), torch.randn(BATCH_SIZE, 2, 23, 1)

        # The scorer's last layer starts at zero: every group's plain mean.
        pool = GroupPool(channels=3, offset_channels=2)
        pooled = pool(x, stage.groups, offset)
        assert pooled.shape == (BATCH_SIZE, 3, 13, 4)
        assert torch.allclose(pooled, torch.einsum("pr,bcrt->bcpt", stage.groups, x), atol=1e-6)
        # Edges 0 and 3 are the first group, and the spine's last edge 8 is alone in the sixth.
        assert torch.allclose(pooled[:, :, 0], (x[:, :, 0] + x[:, :, 3]) / 2)
        assert torch.equal(pooled[:, :, 5], x[:, :, 8])

        # Trained, a group's rows are weighted, one weight per row and window, still summing to one.
        nn.init.normal_(pool.scorer[-1].weight)
        weighted = pool(x, stage.groups, offset)
        assert not torch.allclose(weighted[:, :, 0], pooled[:, :, 0])
        assert torch.equal(weighted[:, :, 5], x[:, :, 8])

        unpooled = GroupUnpool()(pooled, stage.groups)
        assert unpooled.shape == x.shape
        assert torch.equal(unpooled[:, :, 0], pooled[:, :, 0]) and torch.equal(unpooled[:, :, 3], pooled[:, :, 0])

    @pytest.mark.parametrize("parents", [AMASS_PARENTS, CMU_PARENTS])
    def test_the_final_decoder_layer_has_no_activation(self, parents):
        dmp = make_model()
        decoder = dmp.decoder
        assert isinstance(decoder.block1.activation, nn.LeakyReLU) and decoder.block1.activation.negative_slope == 0.2
        assert isinstance(decoder.block2.activation, nn.Identity)
        # The only one left is inside the message MLP, between its two layers.
        activations = [module for module in decoder.block2.modules() if isinstance(module, nn.LeakyReLU)]
        assert activations == [decoder.block2.aggregation.activation]

        first, first_block = capture_outputs(decoder.block1.aggregation), capture_outputs(decoder.block1)
        last = capture_outputs(decoder.block2.aggregation)
        stages = skeleton_graph(parents).stages
        offset_features = dmp.encode_offsets(make_offsets(parents), stages)
        decoded = dmp.decode(dmp.encode(make_motion(parents), stages, offset_features), stages, offset_features)

        # The decoded motion is the last aggregation's output as it is, negative values included.
        assert torch.equal(decoded, last[0].permute(0, 3, 2, 1))
        assert (decoded < 0).any()
        # The earlier block's output is activated before the last block reads it.
        assert torch.equal(first_block[0], nn.functional.leaky_relu(first[0], 0.2))
        assert not torch.equal(first_block[0], first[0])


class TestOffsetInjection:
    def test_the_offset_encoder_returns_every_stage(self):
        dmp = make_model()
        offsets = make_offsets(CMU_PARENTS)
        raw, pooled, primitive = dmp.encode_offsets(offsets, skeleton_graph(CMU_PARENTS).stages)

        assert [stage.shape for stage in (raw, pooled, primitive)] == [
            (BATCH_SIZE, 3, 25, 1), (BATCH_SIZE, 16, 14, 1), (BATCH_SIZE, 32, 8, 1),
        ]
        # Stage 0 is each edge's own offset: edge e ends at joint e + 1. The global rows have none.
        assert torch.equal(raw[:, :, :-2, 0], offsets[:, 1:].transpose(1, 2))
        assert torch.equal(raw[:, :, -2:], torch.zeros(BATCH_SIZE, 3, 2, 1))

    def test_each_block_is_injected_the_offsets_of_its_own_stage(self):
        dmp = make_model()
        aggregated = {
            name: capture_inputs(block.aggregation)
            for name, block in (
                ("encoder1", dmp.motion_encoder.block1), ("encoder2", dmp.motion_encoder.block2),
                ("decoder1", dmp.decoder.block1), ("decoder2", dmp.decoder.block2),
            )
        }

        # Encoded on AMASS with its offsets, decoded on CMU with CMU's.
        source, target = skeleton_graph(AMASS_PARENTS).stages, skeleton_graph(CMU_PARENTS).stages
        source_features = dmp.encode_offsets(make_offsets(AMASS_PARENTS), source)
        target_features = dmp.encode_offsets(make_offsets(CMU_PARENTS, seed=1), target)
        dmp.decode(dmp.encode(make_motion(AMASS_PARENTS), source, source_features), target, target_features)

        # (offsets, the block's channels, frames): each block's own features, and the offsets of its stage.
        expected = {
            "encoder1": (source_features[0], 4, WINDOW),
            "encoder2": (source_features[1], 32, WINDOW // 2),
            "decoder1": (target_features[1], 64, WINDOW // 2),
            "decoder2": (target_features[0], 32, WINDOW),
        }
        for name, (features, channels, frames) in expected.items():
            (x, _, offset), = aggregated[name]
            assert x.shape == (BATCH_SIZE, channels, features.shape[2], frames)
            assert offset is features

    def test_the_reverse_aggregation_runs_on_the_rows_of_the_targets_encoded_offsets(self):
        dmp = make_model()
        first, second = capture_outputs(dmp.decoder.block1.aggregation), capture_outputs(dmp.decoder.block2.aggregation)

        source = skeleton_graph(AMASS_PARENTS).stages
        latent = dmp.encode(make_motion(AMASS_PARENTS), source, dmp.encode_offsets(make_offsets(AMASS_PARENTS), source))

        for parents, rows in ((AMASS_PARENTS, (13, 23)), (CMU_PARENTS, (14, 25))):
            target = skeleton_graph(parents).stages
            raw, pooled, _ = dmp.encode_offsets(make_offsets(parents), target)
            dmp.decode(latent, target, [raw, pooled, _])

            assert (pooled.shape[2], raw.shape[2]) == rows
            assert (first[-1].shape[2], second[-1].shape[2]) == rows

    def test_the_offsets_of_a_stage_change_the_blocks_they_are_injected_into(self):
        dmp = make_model()
        stages = skeleton_graph(AMASS_PARENTS).stages
        motion = make_motion(AMASS_PARENTS)
        features = dmp.encode_offsets(make_offsets(AMASS_PARENTS), stages)
        latent = dmp.encode(motion, stages, features)
        decoded = dmp.decode(latent, stages, features)

        for stage in (0, 1):
            other = [feature + 1.0 if index == stage else feature for index, feature in enumerate(features)]
            assert not torch.equal(dmp.encode(motion, stages, other), latent)
            assert not torch.equal(dmp.decode(latent, stages, other), decoded)

        # The last stage, on the primitive graph, has no block left to enter.
        other = [features[0], features[1], features[2] + 1.0]
        assert torch.equal(dmp.encode(motion, stages, other), latent)
        assert torch.equal(dmp.decode(latent, stages, other), decoded)


class TestDiscriminator:
    def test_one_discriminator_scores_the_patches_of_both_skeletons(self):
        discriminator = make_model().discriminator
        assert type(discriminator) is PatchDiscriminator
        assert discriminator.conv1.in_channels == 3 * len(CMU_PARENTS) and discriminator.conv1.kernel_size == (15,)
        # A single positional patch, not a graph module.
        assert not any(isinstance(module, (MessageAggregation, GroupPool)) for module in discriminator.modules())

        for parents in (AMASS_PARENTS, CMU_PARENTS):
            scores = discriminator(torch.randn(BATCH_SIZE, WINDOW, len(parents), 3))
            assert scores.shape == (BATCH_SIZE, WINDOW - 14)
            assert ((scores >= 0) & (scores <= 1)).all()

    def test_the_discriminator_has_no_condition(self):
        discriminator = make_model().discriminator
        assert list(inspect.signature(discriminator.forward).parameters) == ["positions"]
        assert not any(isinstance(module, nn.Embedding) for module in discriminator.modules())

        # Every sample is scored on its positions alone.
        positions = torch.randn(BATCH_SIZE, WINDOW, len(AMASS_PARENTS), 3)
        scores = discriminator(positions)
        assert torch.allclose(discriminator(positions[1:]), scores[1:], atol=1e-6)


class TestNoSkeletonInTheWeights:
    def test_no_network_holds_a_mask(self):
        dmp = make_model()

        assert not any("mask" in name for name, _ in list(dmp.named_parameters()) + list(dmp.named_buffers()))
        # No weight is sized by a skeleton: every one is the same for any number of rows.
        assert all(module.kernel_size[0] == 1 for module in dmp.modules() if isinstance(module, nn.Conv2d))
