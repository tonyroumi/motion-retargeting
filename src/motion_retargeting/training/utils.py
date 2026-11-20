"""
Training helpers: moving batches to a device.
"""

from typing import Any

import torch


def move_to_device(item: Any, device: torch.device) -> Any:
    """
    Recursively move tensors to `device`.

    Supports common DataLoader batch structures:
        Tensor
        dict
        list
        tuple
    """

    if isinstance(item, torch.Tensor):
        return item.to(
            device,
            non_blocking=True,
        )

    if isinstance(item, dict):
        return {
            key: move_to_device(value, device)
            for key, value in item.items()
        }

    if isinstance(item, list):
        return [
            move_to_device(value, device)
            for value in item
        ]

    if isinstance(item, tuple):
        return tuple(
            move_to_device(value, device)
            for value in item
        )

    return item

