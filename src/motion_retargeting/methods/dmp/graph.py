"""
DMP's graph: a skeleton's two pooling operations, and the neighbor sets they give its rows.

Nothing here is a module and no module keeps any of it. A forward pass computes a skeleton's graph from
its parents (`skeleton_graph`) and hands each layer the stage it runs on as an argument.

A graph's rows are its edges followed by two global rows, the global rotation and the global position.
Stage 0's edges are the skeleton's own, edge e ending at joint e + 1, and each pooling operation gives the
next stage's.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch

# The root joint. It is always a node of the graph, however many edges leave it.
ROOT = 0

# A row's neighbor sets, in the order `NeighborAggregation` combines them.
NEIGHBOR_SETS = ("root_side", "self", "leaf_side", "global_rotation", "global_position")


def edge_list(parents: Sequence[int]) -> List[List[int]]:
    """ One (parent, child) edge per non-root joint, in child order. """
    return [[int(parents[joint]), joint] for joint in range(1, len(parents))]


def chains(edges: Sequence[Sequence[int]]) -> List[List[int]]:
    """
    The rows of every chain of edges, a chain running from the root or a branching joint to the next
    branching joint or leaf. Chains come depth-first from the root, a joint's edges in row order, so their
    order follows the tree's shape rather than how its joints are numbered.
    """
    outgoing: Dict[int, List[int]] = {}
    for row, (parent, _) in enumerate(edges):
        outgoing.setdefault(parent, []).append(row)

    found: List[List[int]] = []

    def walk(row: int, chain: List[int]) -> None:
        chain = chain + [row]
        following = outgoing.get(edges[row][1], [])
        if len(following) == 1:
            walk(following[0], chain)
        else:
            found.append(chain)
            for first in following:
                walk(first, [])

    for first in outgoing.get(ROOT, []):
        walk(first, [])
    return found


def pooling_groups(edges: Sequence[Sequence[int]], whole_chains: bool = False) -> List[List[int]]:
    """
    The rows merged into each row of the next stage, in chain order: every chain's edges in pairs from its
    root end (an odd chain's last edge on its own), or with `whole_chains` each chain as a whole. The two
    global rows each stay on their own, last.
    """
    groups: List[List[int]] = []
    for chain in chains(edges):
        size = len(chain) if whole_chains else 2
        groups.extend(chain[start:start + size] for start in range(0, len(chain), size))
    return groups + [[len(edges)], [len(edges) + 1]]


def pooled_edges(edges: Sequence[Sequence[int]], groups: Sequence[Sequence[int]]) -> List[List[int]]:
    """ The edge each group of edges merges into, from its first edge's parent to its last edge's child. """
    return [[edges[group[0]][0], edges[group[-1]][1]] for group in groups[:-2]]


def pooling_neighbors(groups: Sequence[Sequence[int]]) -> List[List[List[int]]]:
    """
    Every row's neighbor sets, read off the pooling groups: per row, one list of rows per entry of
    `NEIGHBOR_SETS`. A row's neighbors are the rows it is pooled with, kept apart as those before it along
    the chain, itself and those after it, and for every row the global rotation and the global position.

    The layers' weights are shared by all rows, so the split is what tells the rows of one group apart:
    unpooling gives them the same features, and one set over the whole group would decode them all alike.
    """
    num_rows = sum(len(group) for group in groups)
    global_rotation, global_position = num_rows - 2, num_rows - 1

    neighbors: List[List[List[int]]] = [[] for _ in range(num_rows)]
    for group in groups:
        for position, row in enumerate(group):
            neighbors[row] = [
                list(group[:position]),
                [row],
                list(group[position + 1:]),
                [global_rotation],
                [global_position],
            ]
    return neighbors


def primitive_graph(edges: Sequence[Sequence[int]]) -> List[List[int]]:
    """
    An edge list with its joints renumbered in order of appearance. Homeomorphic skeletons, which differ
    only in the joint counts along their chains, pool onto equal primitive graphs.
    """
    ids: Dict[int, int] = {}
    return [[ids.setdefault(int(joint), len(ids)) for joint in edge] for edge in edges]


def averaging_weights(sets: Sequence[Sequence[int]], num_columns: int) -> torch.Tensor:
    """ [len(sets), num_columns]: row i averages the columns in sets[i]. An empty set is a zero row. """
    weights = [[0.0] * num_columns for _ in sets]
    for row, members in enumerate(sets):
        for column in members:
            weights[row][column] = 1.0 / len(members)
    return torch.tensor(weights)


def neighbor_weights(neighbors: Sequence[Sequence[Sequence[int]]]) -> torch.Tensor:
    """ Neighbor sets as averaging weights [S, R, R]: entry [s, r] averages set s of row r. """
    return torch.stack([
        averaging_weights([sets[index] for sets in neighbors], len(neighbors))
        for index in range(len(NEIGHBOR_SETS))
    ])


@dataclass
class Stage:
    """ One graph of a skeleton's pooling hierarchy, as the arguments its layers take in forward. """
    neighbors: torch.Tensor  # [S, R, R], every row's neighbor sets as averaging weights
    groups: torch.Tensor     # [R_pooled, R], the pooling groups of this graph as averaging weights


@dataclass
class SkeletonGraph:
    stages: List[Stage]         # The skeleton's own graph, then the one its first pooling operation leaves
    primitive: List[List[int]]  # The graph its second pooling operation leaves, joints renumbered


def skeleton_graph(parents: Sequence[int], device: Optional[torch.device] = None) -> SkeletonGraph:
    """
    Exactly two pooling operations: the first merges each chain's edges in pairs, the second merges what is
    left of every chain. Whatever the joint counts along its chains, the skeleton is then on its primitive
    graph, one edge per chain between the root, the branching joints and the leaves.
    """
    edges = edge_list(parents)

    stages = []
    for whole_chains in (False, True):
        groups = pooling_groups(edges, whole_chains)
        stages.append(Stage(
            neighbors=neighbor_weights(pooling_neighbors(groups)).to(device),
            groups=averaging_weights(groups, len(edges) + 2).to(device),
        ))
        edges = pooled_edges(edges, groups)

    return SkeletonGraph(stages=stages, primitive=primitive_graph(edges))
