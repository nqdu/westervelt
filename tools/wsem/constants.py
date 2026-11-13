"""Discretisation constants and physics names shared with the C++ solver.

These mirror the C++ side and have to be kept in step with it:

    NGLL, NGLLSF, NGLLEM, NDIM -> include/constants.hpp
    PHYSICS_SUFFIX             -> src/share/io/IO.hpp (IO::PHYSICS_SUFFIX)
    MATERIAL_TYPE_NAMES        -> src/share/io/IO.hpp (IO::MATERIAL_TYPE_NAMES)

They are gathered here so that no reader has to hard-code 25 or "el" again.
"""

from __future__ import annotations

#: GLL points per direction; NGLLSF per face, NGLLEM per element.
NGLL = 5
NGLLSF = NGLL * NGLL
NGLLEM = NGLLSF * NGLL

#: spatial dimensions
NDIM = 3

#: physics suffixes, indexed by MaterialType (FLUID, SOLID, POROUS, GRAVITY)
PHYSICS_SUFFIX = ("ac", "el", "poro", "gr")

#: the spelled-out names, same order
PHYSICS_NAMES = ("acoustic", "elastic", "poroelastic", "gravity")

#: the materials, same order: the database.h5/frechet.h5 groups and the coupling
#: surfaces (fluid_solid, ...) are named after these
MATERIAL_TYPE_NAMES = ("fluid", "solid", "porous", "gravity")


def physics_id(physics: str) -> int:
    """Index of a physics suffix, e.g. ``"el" -> 1``.

    Accepts either the suffix ("ac") or the full name ("acoustic").
    """
    if physics in PHYSICS_SUFFIX:
        return PHYSICS_SUFFIX.index(physics)
    if physics in PHYSICS_NAMES:
        return PHYSICS_NAMES.index(physics)
    raise KeyError(
        f"unknown physics {physics!r}; expected one of "
        f"{PHYSICS_SUFFIX} or {PHYSICS_NAMES}"
    )
