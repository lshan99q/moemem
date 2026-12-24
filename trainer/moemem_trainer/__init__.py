"""MoEMem trainer package.

Python implementation of the memory-expert trainer described in
``docs/CONTRACT.md`` (sections 1 and 3).
"""

from .model import MemoryExpert, MemoryExpertConfig
from .weights import MEMORY_FORMAT, MemoryFormatError, parse_layers

__all__ = [
    "MEMORY_FORMAT",
    "MemoryExpert",
    "MemoryExpertConfig",
    "MemoryFormatError",
    "parse_layers",
]

__version__ = "0.1.0"
