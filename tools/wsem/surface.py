"""A boundary surface of one physics on one rank."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BoundarySurface:
    """The faces of one named boundary surface, for one physics on one rank.

    A "face" is a quadrilateral of NGLLSF points on the boundary of the element
    that owns it. ``face_ielem[i]`` is that element (rank-local), and
    ``gll_nodes[i, q]`` is the element-local GLL index of the q-th face point,
    so the same physical point on two touching faces appears twice -- once per
    face. Anything that assembles a *volume* quantity onto these points must
    account for that; see the ``mass_wd`` construction in the solver.

    Attributes
    ----------
    name : str
        surface name in the mesh file, e.g. "discontinuity"
    physics : str
        physics suffix, e.g. "el"
    rank : int
        the partition this was read from
    face_ielem : ndarray, (nfaces,)
        rank-local element owning each face
    gll_nodes : ndarray, (nfaces, NGLLSF)
        element-local GLL index of each face point
    norm : ndarray, (nfaces, NGLLSF, NDIM)
        unit normal at each face point, oriented out of the owning element
    coords : ndarray, (nfaces, NGLLSF, NDIM)
        physical coordinates of each face point
    """

    name: str
    physics: str
    rank: int
    face_ielem: np.ndarray
    gll_nodes: np.ndarray
    norm: np.ndarray
    coords: np.ndarray

    @property
    def nfaces(self) -> int:
        return int(self.face_ielem.size)

    @property
    def x(self) -> np.ndarray:
        """x of every face point, (nfaces, NGLLSF)."""
        return self.coords[:, :, 0]

    @property
    def y(self) -> np.ndarray:
        return self.coords[:, :, 1]

    @property
    def z(self) -> np.ndarray:
        return self.coords[:, :, 2]

    def centroids(self) -> np.ndarray:
        """Mean position of each face, (nfaces, NDIM).

        The average of the GLL points, not a quadrature-weighted centroid --
        adequate for classifying a face by depth or by side, not for integration.
        """
        return self.coords.mean(axis=1)

    def __len__(self) -> int:
        return self.nfaces

    def __repr__(self) -> str:
        return (f"BoundarySurface(name={self.name!r}, physics={self.physics!r}, "
                f"rank={self.rank}, nfaces={self.nfaces})")
