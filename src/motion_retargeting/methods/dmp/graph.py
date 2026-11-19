"""
Graph structure of DMP: what each row aggregates, read off the pooling operations.

A graph's rows are its edges, in edge-list order, followed by the root-position row. Pooling groups are
`SkeletalPooling`'s: lists of the rows merged into each row of the next graph, the root-position row
always on its own and last.
"""

from typing import List, Sequence


def global_rows(edge_list: Sequence[Sequence[int]]) -> List[int]:
    """
    The rows carrying the root's global motion: every edge leaving the root, which holds a copy of the
    root joint's rotation in the [4E + 3] layout, and the root-position row.
    """
    return [row for row, (parent, _) in enumerate(edge_list) if parent == 0] + [len(edge_list)]


def pooling_neighbors(edge_list: Sequence[Sequence[int]], pooled_edges: Sequence[Sequence[int]]) -> List[List[int]]:
    """
    The rows each row aggregates in a message-passing step: its own pooling group, itself included, and
    the global rows. So an edge reads the edges it is about to be merged with, and every row reads the
    global position and the global rotation.
    """
    sources = global_rows(edge_list)
    neighbors: List[List[int]] = [[] for _ in range(len(edge_list) + 1)]
    for group in pooled_edges:
        for row in group:
            neighbors[row] = sorted({*group, *sources})
    return neighbors


def pooled_edge_list(edge_list: Sequence[Sequence[int]], pooled_edges: Sequence[Sequence[int]]) -> List[List[int]]:
    """ The edge each pooling group merges into, from its first edge's parent to its last edge's child. """
    return [[edge_list[group[0]][0], edge_list[group[-1]][1]] for group in pooled_edges[:-1]]


def primitive_graph(edge_list: Sequence[Sequence[int]]) -> List[List[int]]:
    """
    An edge list with its joints renumbered in order of appearance. Skeletons that differ only in the
    joint counts along their chains pool onto equal primitive graphs.
    """
    ids: dict = {}
    return [[ids.setdefault(int(joint), len(ids)) for joint in edge] for edge in edge_list]
