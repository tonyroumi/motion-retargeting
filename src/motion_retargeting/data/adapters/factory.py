"""Map dataset configuration names to motion source adapters."""

from __future__ import annotations

from typing import Any, Dict, Type

from .amass import AMASSAdapter
from .bandai import BANDAIAdapter
from .base import MotionSourceAdapter
from .cmu import CMUAdapter
from .lafan1 import LAFAN1Adapter
from .mixamo import MixamoAdapter

ADAPTERS: Dict[str, Type[MotionSourceAdapter]] = {
    "amass": AMASSAdapter,
    "bandai": BANDAIAdapter,
    "cmu": CMUAdapter,
    "mixamo": MixamoAdapter,
    "lafan1": LAFAN1Adapter,
}


def build_adapter(name: str, **kwargs: Any) -> MotionSourceAdapter:
    """Construct an adapter, forwarding its dataset-specific options."""
    if name not in ADAPTERS:
        raise KeyError(f"Unknown motion source '{name}'. Available: {sorted(ADAPTERS)}")
    return ADAPTERS[name](**kwargs)
