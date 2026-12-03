"""Load motion capture datasets into a shared canonical representation."""

from .amass import AMASSAdapter
from .bandai import BANDAIAdapter
from .base import MotionSourceAdapter
from .cmu import CMUAdapter
from .lafan1 import LAFAN1Adapter
from .mixamo import MixamoAdapter

__all__ = [
    "AMASSAdapter",
    "CMUAdapter",
    "BANDAIAdapter",
    "MixamoAdapter",
    "LAFAN1Adapter",
    "MotionSourceAdapter",
]
