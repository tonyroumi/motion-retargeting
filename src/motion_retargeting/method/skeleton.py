from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence

import torch

STRUCT_DIM = 10
EDGE_DIM = 6

# Semantic tags shared by every source; end effectors are matched across skeletons through these, never by name.
TAGS = ("head", "left_hand", "right_hand", "left_foot", "right_foot")
CONTACT_TAGS = ("left_foot", "right_foot")


def rest_positions(parents: Sequence[int], offsets: torch.Tensor) -> torch.Tensor:
    """ [J, 3] rest-pose joint positions, root at the origin. """
    positions: List[torch.Tensor] = []
    for j, p in enumerate(parents):
        positions.append(torch.zeros(3) if p < 0 else positions[p] + offsets[j])
    return torch.stack(positions)


def skeleton_features(
    parents: Sequence[int],
    offsets: torch.Tensor,
    end_effectors: Dict[str, int],
) -> Dict[str, torch.Tensor]:
    """
    parents:       [J], root first with parent -1, parents before children
    offsets:       [J, 3], parent-relative rest-pose offsets in metres
    end_effectors: tag -> joint index, for the tags of `TAGS` this skeleton has
    """
    parents = [int(p) for p in parents]
    offsets = offsets.float()
    J = len(parents)

    rest = rest_positions(parents, offsets)
    height = rest[:, 1].max() - rest[:, 1].min()

    # Depth in the tree, and the number of joints below each joint (children come after their parents, so walking
    # backwards visits every child before its parent).
    depth = [0] * J
    children = [0] * J
    descendants = [0] * J
    for j, p in enumerate(parents):
        if p >= 0:
            depth[j] = depth[p] + 1
            children[p] += 1
    for j in reversed(range(J)):
        if parents[j] >= 0:
            descendants[parents[j]] += 1 + descendants[j]
    max_depth = max(max(depth), 1)

    structure = torch.cat(
        [
            rest / height,                                                           # where it is
            torch.stack([offsets[j] if p >= 0 else torch.zeros(3) for j, p in enumerate(parents)]) / height,  # its bone
            torch.tensor([[depth[j] / max_depth, descendants[j] / J, float(children[j] == 0), float(p < 0)]
                          for j, p in enumerate(parents)]),
        ],
        dim=-1,
    )

    # Two directed edges per bone (parent p, child c). Each carries the rest-pose vector from sender to receiver,
    # its length, and a direction flag: [1, 0] down the chain (p -> c), [0, 1] up it (c -> p).
    senders, receivers, edge_features = [], [], []
    for c, p in enumerate(parents):
        if p < 0:
            continue
        for sender, receiver, direction in ((p, c, (1.0, 0.0)), (c, p, (0.0, 1.0))):
            relative = (rest[receiver] - rest[sender]) / height
            senders.append(sender)
            receivers.append(receiver)
            edge_features.append(torch.cat([relative, relative.norm().view(1), torch.tensor(direction)]))

    return {
        "parents": torch.tensor(parents, dtype=torch.long),
        "offsets": offsets,
        "height": height,
        "rest_position": rest / height,
        "structure": structure,
        "edge_index": torch.tensor([senders, receivers], dtype=torch.long),
        "edge_features": torch.stack(edge_features),
        "end_effectors": torch.tensor([end_effectors.get(tag, -1) for tag in TAGS], dtype=torch.long),
    }


@dataclass
class Skeleton:
    """ A batch of B skeletons of one topology. """

    parents: List[int]             # [J], shared by the batch
    offsets: torch.Tensor          # [B, J, 3]
    height: torch.Tensor           # [B]
    rest_position: torch.Tensor    # [B, J, 3]
    structure: torch.Tensor        # [B, J, STRUCT_DIM]
    edge_index: torch.Tensor       # [B, 2, E]
    edge_features: torch.Tensor    # [B, E, EDGE_DIM]
    end_effectors: torch.Tensor    # [B, len(TAGS)], -1 where missing

    @classmethod
    def from_batch(cls, batch: Dict[str, torch.Tensor]) -> "Skeleton":
        """ `batch["parents"]` is best left on the host (see `RetargetingMethod.host_keys`): it is read as a list. """
        return cls(
            parents=batch["parents"][0].tolist(),
            offsets=batch["offsets"],
            height=batch["height"],
            rest_position=batch["rest_position"],
            structure=batch["structure"],
            edge_index=batch["edge_index"],
            edge_features=batch["edge_features"],
            end_effectors=batch["end_effectors"],
        )
