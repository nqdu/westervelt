"""Python companion to the WaveSem3D solver.

Readers for the files the solver writes, plus the layout constants they share
with the C++ side::

    from wsem import Mesh

    with Mesh("OUTPUT_FILES/mesh.h5") as mesh:
        surf = mesh.partition(0).surface("discontinuity", "el")

Two submodules are deliberately NOT imported here and are resolved on first
attribute access instead:

``wsem.fk``
    needs the compiled ``libfk*.so``. Importing it eagerly would make the whole
    package unimportable whenever that extension is missing or built against a
    different CPython -- including ``wsem.Mesh``, which has no compiled
    dependency at all.
``wsem.attenuation``
    needs scipy, and matplotlib for its plots.

Both still work as ``import wsem.fk`` or ``from wsem import fk``.
"""

from __future__ import annotations

import importlib
from typing import Any

from .constants import (
    NDIM, NGLL, NGLLEM, NGLLSF,
    PHYSICS_NAMES, PHYSICS_SUFFIX, MATERIAL_TYPE_NAMES, physics_id,
)
from .mesh import Mesh, Partition
from .partition import RankPointers
from .surface import BoundarySurface

_LAZY = ("fk", "attenuation")

__all__ = [
    "Mesh", "Partition", "BoundarySurface", "RankPointers",
    "NGLL", "NGLLSF", "NGLLEM", "NDIM",
    "PHYSICS_SUFFIX", "PHYSICS_NAMES", "MATERIAL_TYPE_NAMES", "physics_id",
    *_LAZY,
]

__version__ = "0.1.0"


def __getattr__(name: str) -> Any:          # PEP 562
    if name in _LAZY:
        module = importlib.import_module(f".{name}", __name__)
        globals()[name] = module
        return module
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(__all__)
