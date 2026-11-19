"""
DMP's graph: the two-pool reduction to a primitive graph, and the rows each message-passing step aggregates.
"""

from __future__ import annotations

import pytest

from motion_retargeting.methods.dmp.graph import global_rows, pooled_edge_list, pooling_neighbors, primitive_graph
from motion_retargeting.methods.dmp.networks import MessagePassingConfig, MessagePassingEncoder
from motion_retargeting.modules.skeletal import SkeletalPooling, build_edge_list
from san_reference_support import FIXTURE_23, FIXTURE_28, local_parents

# The AMASS and CMU skeletons of configs/methods/dmp.yaml, then the reference Mixamo groups.
AMASS_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)
CMU_PARENTS = (-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 11, 16, 17, 18, 11, 20, 21, 22)

SKELETONS = {
    "amass": AMASS_PARENTS,
    "cmu": CMU_PARENTS,
    "mixamo_a": tuple(local_parents(FIXTURE_23).tolist()),
    "mixamo_b": tuple(local_parents(FIXTURE_28).tolist()),
}

# Two legs and a spine leaving the root, then a head and two arms leaving the spine's end.
HUMANOID = [[], [], [[], [], []]]
# A chain that branches twice, next to a single chain: nothing humanoid about it.
NESTED = [[[], [[], [], []]], []]


def tree(shape, lengths):
    """
    Parents of a rooted tree. `shape` nests the chains leaving each chain's end (those leaving the root at the
    top level) and `lengths` gives every chain's edge count, depth-first. With every length 1 the tree is its
    own primitive graph.
    """
    parents = [-1]
    lengths = iter(lengths)

    def grow(joint, chains):
        for children in chains:
            end = joint
            for _ in range(next(lengths)):
                parents.append(end)
                end = len(parents) - 1
            grow(end, children)

    grow(0, shape)
    return parents


def two_pools(parents):
    """ The graph an encoder's pooling operations leave, having checked there are exactly two of them. """
    encoder = MessagePassingEncoder(
        build_edge_list(parents),
        MessagePassingConfig(in_channels_per_joint=1, out_channels_per_joint=1),
        MessagePassingConfig(in_channels_per_joint=1, out_channels_per_joint=1),
    )
    assert sum(isinstance(module, SkeletalPooling) for module in encoder.modules()) == 2
    return encoder.primitive_graph


class TestTwoPoolHomeomorphism:
    @pytest.mark.parametrize("shape, small, large", [
        (HUMANOID, [2, 2, 1, 1, 2, 2], [9, 9, 6, 3, 8, 8]),
        (NESTED, [1, 1, 1, 1, 1, 1, 1], [7, 2, 5, 1, 4, 3, 6]),
    ], ids=["humanoid", "nested"])
    def test_constructed_graphs_of_different_sizes_reduce_to_the_same_primitive_graph(self, shape, small, large):
        primitive = build_edge_list(tree(shape, [1] * len(small)))
        assert len(tree(shape, small)) < len(tree(shape, large))

        assert two_pools(tree(shape, small)) == primitive
        assert two_pools(tree(shape, large)) == primitive

    @pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 8, 13])
    def test_any_chain_length_is_one_edge_after_two_pools(self, length):
        assert two_pools(tree([[]], [length])) == [[0, 1]]

    @pytest.mark.parametrize("name", SKELETONS)
    def test_trained_skeletons_reduce_to_the_humanoid_primitive_graph(self, name):
        assert two_pools(SKELETONS[name]) == [[0, 1], [0, 2], [0, 3], [3, 4], [3, 5], [3, 6]]

    def test_a_different_topology_reduces_to_a_different_primitive_graph(self):
        # A tail leaving the root is a seventh chain, however many joints the rest has.
        tailed = tree(HUMANOID + [[]], [4, 4, 3, 2, 4, 4, 2])
        assert two_pools(tailed) != two_pools(AMASS_PARENTS)

    def test_the_first_pool_alone_does_not_reach_the_primitive_graph(self):
        edges = build_edge_list(CMU_PARENTS)
        first = SkeletalPooling(edges, 1).pooled_info.pooled_edges
        assert len(pooled_edge_list(edges, first)) == 12

    def test_primitive_graph_renumbers_joints_in_order_of_appearance(self):
        assert primitive_graph([[0, 10], [0, 9], [9, 15], [9, 20]]) == [[0, 1], [0, 2], [2, 3], [2, 4]]


def levels(parents):
    """ (edge list, pooling groups) of the two graphs an encoder passes messages on. """
    edges = build_edge_list(parents)
    first = SkeletalPooling(edges, 1).pooled_info.pooled_edges
    pooled = pooled_edge_list(edges, first)
    second = SkeletalPooling(pooled, 1, last_pool=True).pooled_info.pooled_edges
    return (edges, first), (pooled, second)


class TestNeighbors:
    def test_global_rows_are_the_edges_leaving_the_root_and_the_root_position_row(self):
        # The root rotation sits on the edges whose parent is the root; the root position is the last row.
        assert global_rows(build_edge_list(AMASS_PARENTS)) == [0, 1, 2, 21]
        assert global_rows(build_edge_list(CMU_PARENTS)) == [0, 4, 8, 23]

    @pytest.mark.parametrize("name", SKELETONS)
    @pytest.mark.parametrize("level", [0, 1])
    def test_every_row_aggregates_its_pooling_group_and_the_global_rows(self, name, level):
        edges, groups = levels(SKELETONS[name])[level]
        neighbors = pooling_neighbors(edges, groups)
        sources = global_rows(edges)

        assert len(neighbors) == len(edges) + 1
        for group in groups:
            for row in group:
                assert neighbors[row] == sorted({*group, *sources})

    def test_neighbors_follow_the_pooling_groups_rather_than_graph_distance(self):
        (edges, groups), (pooled, chains) = levels(AMASS_PARENTS)

        # Edges 3 (1 -> 4) and 6 (4 -> 7) share a joint, but edge 3 is pooled with edge 0 and edge 6 with edge 9.
        assert [0, 3] in groups and [6, 9] in groups
        assert pooling_neighbors(edges, groups)[3] == [0, 1, 2, 3, 21]
        assert pooling_neighbors(edges, groups)[6] == [0, 1, 2, 6, 9, 21]

        # After the first pool the left leg is rows 0 and 1, and the second pool takes it whole.
        assert chains[0] == [0, 1]
        assert pooling_neighbors(pooled, chains)[1] == [0, 1, 2, 4, 11]
