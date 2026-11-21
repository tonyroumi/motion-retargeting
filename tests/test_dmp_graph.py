"""
DMP's graph: the two-pool reduction to a primitive graph, and every stage's neighbors.
"""

from __future__ import annotations

import pytest
import torch

from motion_retargeting.methods.dmp.graph import (
    adjacency,
    chains,
    edge_list,
    neighbor_weights,
    pooled_edges,
    pooling_groups,
    primitive_graph,
    skeleton_graph,
)

# The AMASS, CMU, BANDAI and LAFAN1 skeletons of configs/methods/dmp.yaml, then two Mixamo skeletons with odd chains.
AMASS_PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
CMU_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 11, 16, 17, 18, 11, 20, 21, 22]
BANDAI_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 10, 13, 14, 15, 10, 17, 18, 19]
LAFAN1_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 11, 14, 15, 16, 11, 18, 19, 20]
MIXAMO_A_PARENTS = [-1, 0, 1, 2, 3, 0, 5, 6, 7, 0, 9, 10, 11, 12, 13, 12, 15, 16, 17, 12, 19, 20, 21]
MIXAMO_B_PARENTS = [-1, 0, 1, 2, 3, 4, 0, 6, 7, 8, 9, 0, 11, 12, 13, 14, 15, 16, 14, 18, 19, 20, 21, 14, 23, 24, 25, 26]

SKELETONS = {
    "amass": AMASS_PARENTS,
    "cmu": CMU_PARENTS,
    "bandai": BANDAI_PARENTS,
    "lafan1": LAFAN1_PARENTS,
    "mixamo_a": MIXAMO_A_PARENTS,
    "mixamo_b": MIXAMO_B_PARENTS,
}

# Two legs and a spine leaving the root, then a head and two arms leaving the spine's end.
HUMANOID = [[], [], [[], [], []]]
HUMANOID_PRIMITIVE = [[0, 1], [0, 2], [0, 3], [3, 4], [3, 5], [3, 6]]
# A chain that branches twice, next to a single chain: nothing humanoid about it.
NESTED = [[[], [[], [], []]], []]


def tree(shape, lengths):
    """
    Parents of a rooted tree, its joints numbered depth-first. `shape` nests the chains leaving each chain's
    end (those leaving the root at the top level) and `lengths` gives every chain's edge count, depth-first.
    With every length 1 the tree is its own primitive graph.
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


def breadth_first(parents):
    """ The same tree with its joints renumbered breadth-first, siblings keeping their order. """
    children = [[] for _ in parents]
    for joint, parent in enumerate(parents[1:], start=1):
        children[parent].append(joint)

    order = [0]
    for joint in order:
        order.extend(children[joint])

    renumbered = {old: new for new, old in enumerate(order)}
    return [-1] + [renumbered[parents[old]] for old in order[1:]]


def stage_groups(parents):
    """ (edge list, pooling groups) of the two graphs a skeleton's layers run on. """
    edges = edge_list(parents)
    first = pooling_groups(edges)
    pooled = pooled_edges(edges, first)
    return (edges, first), (pooled, pooling_groups(pooled, whole_chains=True))


class TestTwoPoolHomeomorphism:
    @pytest.mark.parametrize("shape, small, large", [
        (HUMANOID, [2, 2, 1, 1, 2, 2], [9, 9, 6, 3, 8, 8]),
        (NESTED, [1, 1, 1, 1, 1, 1, 1], [7, 2, 5, 1, 4, 3, 6]),
    ], ids=["humanoid", "nested"])
    def test_homeomorphic_skeletons_reduce_to_the_same_primitive_graph_whatever_their_joint_counts(self, shape, small, large):
        primitive = edge_list(tree(shape, [1] * len(small)))
        assert len(tree(shape, small)) < len(tree(shape, large))

        assert skeleton_graph(tree(shape, small)).primitive == primitive
        assert skeleton_graph(tree(shape, large)).primitive == primitive

    @pytest.mark.parametrize("length", [1, 2, 3, 4, 5, 8, 13])
    def test_any_chain_length_is_one_edge_after_two_pools(self, length):
        assert skeleton_graph(tree([[]], [length])).primitive == [[0, 1]]

    @pytest.mark.parametrize("name", SKELETONS)
    def test_humanoid_skeletons_reduce_to_the_humanoid_primitive_graph(self, name):
        assert skeleton_graph(SKELETONS[name]).primitive == HUMANOID_PRIMITIVE

    @pytest.mark.parametrize("name", SKELETONS)
    def test_there_are_exactly_two_pooling_operations(self, name):
        graph = skeleton_graph(SKELETONS[name])
        num_rows = len(SKELETONS[name]) + 1

        # Each stage holds one pooling operation, [rows after, rows before].
        assert len(graph.stages) == 2
        first, second = (stage.groups.shape for stage in graph.stages)
        assert first[1] == num_rows and second[1] == first[0]
        assert second[0] == len(HUMANOID_PRIMITIVE) + 2

    def test_the_first_pool_alone_does_not_reach_the_primitive_graph(self):
        (edges, first), _ = stage_groups(CMU_PARENTS)
        assert len(pooled_edges(edges, first)) == 12

    def test_a_different_topology_reduces_to_a_different_primitive_graph(self):
        # A tail leaving the root is a seventh chain, however many joints the rest has.
        tailed = tree(HUMANOID + [[]], [4, 4, 3, 2, 4, 4, 2])
        assert skeleton_graph(tailed).primitive != skeleton_graph(AMASS_PARENTS).primitive

    @pytest.mark.parametrize("shape, lengths", [(HUMANOID, [4, 4, 3, 2, 5, 5]), (NESTED, [3, 2, 5, 1, 4, 3, 6])])
    def test_the_primitive_graph_does_not_depend_on_how_joints_are_numbered(self, shape, lengths):
        depth_first = tree(shape, lengths)
        renumbered = breadth_first(depth_first)
        assert renumbered != depth_first

        assert skeleton_graph(renumbered).primitive == skeleton_graph(depth_first).primitive

    def test_primitive_graph_renumbers_joints_in_order_of_appearance(self):
        assert primitive_graph([[0, 10], [0, 9], [9, 15], [9, 20]]) == [[0, 1], [0, 2], [2, 3], [2, 4]]


class TestPoolingGroups:
    def test_chains_run_between_the_root_branching_joints_and_leaves(self):
        # Legs, spine, then head and arms leaving the spine's end, joint 9.
        assert chains(edge_list(AMASS_PARENTS)) == [
            [0, 3, 6, 9], [1, 4, 7, 10], [2, 5, 8], [11, 14], [12, 15, 17, 19], [13, 16, 18, 20],
        ]

    def test_the_first_pool_pairs_each_chain_from_its_root_end(self):
        groups = pooling_groups(edge_list(AMASS_PARENTS))

        # The spine has three edges: its last one stays alone. The two global rows are never merged.
        assert groups == [
            [0, 3], [6, 9], [1, 4], [7, 10], [2, 5], [8], [11, 14], [12, 15], [17, 19], [13, 16], [18, 20], [21], [22],
        ]

    @pytest.mark.parametrize("name", SKELETONS)
    def test_the_second_pool_merges_each_chain_whole(self, name):
        _, (pooled, groups) = stage_groups(SKELETONS[name])

        assert groups[:-2] == chains(pooled) and len(groups[:-2]) == len(HUMANOID_PRIMITIVE)
        assert groups[-2:] == [[len(pooled)], [len(pooled) + 1]]
        # Mixamo B's legs and arms have five edges, so three rows are merged at once.
        assert max(len(group) for group in groups) == (3 if name == "mixamo_b" else 2)

    def test_a_pooled_edge_spans_its_group(self):
        edges = edge_list(AMASS_PARENTS)
        assert pooled_edges(edges, pooling_groups(edges))[:2] == [[0, 4], [4, 10]]


class TestNeighbors:
    @pytest.mark.parametrize("name", SKELETONS)
    @pytest.mark.parametrize("stage", [0, 1])
    def test_joint_rows_neighbor_by_shared_joints_and_the_root_position_reads_the_end_effectors(self, name, stage):
        edges, _ = stage_groups(SKELETONS[name])[stage]
        neighbors = adjacency(edges)
        num_edges = len(edges)
        root_rotation, root_position = num_edges, num_edges + 1
        leaving_root = [row for row, edge in enumerate(edges) if 0 in edge]

        assert len(neighbors) == num_edges + 2
        for row, edge in enumerate(edges):
            assert neighbors[row] == [
                other for other in range(num_edges) if other != row and set(edge) & set(edges[other])
            ] + ([root_rotation] if row in leaving_root else []) + [root_position]
        # The root rotation is the root joint's row; the root position reads the edges ending at a leaf.
        assert neighbors[root_rotation] == leaving_root + [root_position]
        assert neighbors[root_position] == [
            row for row, edge in enumerate(edges) if edge[1] not in {parent for parent, _ in edges}
        ]

    @pytest.mark.parametrize("name", SKELETONS)
    def test_every_row_of_every_stage_averages_its_neighbors_but_not_itself(self, name):
        for stage in skeleton_graph(SKELETONS[name]).stages:
            num_rows = stage.neighbors.shape[0]
            assert stage.neighbors.shape == (num_rows, num_rows)
            assert torch.allclose(stage.neighbors.sum(dim=1), torch.ones(num_rows))
            assert (stage.neighbors.diagonal() == 0).all()
            # Every joint row reads the root position; the root position reads the five end effectors.
            assert (stage.neighbors[:-1, -1] > 0).all()
            assert (stage.neighbors[-1] > 0).sum() == 5

    def test_neighbors_follow_shared_joints_rather_than_the_pooling_groups(self):
        (edges, _), (pooled, _) = stage_groups(AMASS_PARENTS)

        # Edge 3 (1 -> 4) is pooled with edge 0 (0 -> 1) but also shares joint 4 with edge 6 (4 -> 7).
        assert adjacency(edges)[3] == [0, 6, 22]
        # Edge 0 leaves the root with edges 1 and 2, and the root rotation is the root's row.
        assert adjacency(edges)[0] == [1, 2, 3, 21, 22]
        assert adjacency(edges)[21] == [0, 1, 2, 22]
        # Feet, head and hands.
        assert adjacency(edges)[22] == [9, 10, 14, 19, 20]

        # After the first pool the left leg is rows 0 (0 -> 4) and 1 (4 -> 10).
        assert adjacency(pooled)[1] == [0, 12]

    def test_weights_average_each_rows_neighbors_and_leave_a_row_without_any_at_zero(self):
        weights = neighbor_weights([[1, 2], [0], [0, 1, 3], []])

        assert weights.shape == (4, 4)
        assert weights[0].tolist() == [0.0, 0.5, 0.5, 0.0]
        assert weights[1].tolist() == [1.0, 0.0, 0.0, 0.0]
        assert torch.equal(weights[2], torch.tensor([1 / 3, 1 / 3, 0.0, 1 / 3]))
        assert weights[3].tolist() == [0.0] * 4
