"""Reader for the mesher's ``OUTPUT_FILES/mesh.h5``.

Two objects, one per level of the file's structure:

    Mesh       the file: how many ranks, what surfaces it holds
    Partition  one rank: connectivity, coordinates, boundary surfaces

Typical use::

    with Mesh("OUTPUT_FILES/mesh.h5") as mesh:
        for rank in range(mesh.nprocs):
            surf = mesh.partition(rank).surface("discontinuity", "el")
            print(surf.nfaces, surf.centroids().mean(axis=0))
"""

from __future__ import annotations

from typing import Iterator, List

import h5py
import numpy as np

from .constants import NDIM, NGLLEM, NGLLSF, PHYSICS_SUFFIX, physics_id
from .partition import RankPointers
from .surface import BoundarySurface

_SURFACE_GROUP = "boundary_surfaces"


class Mesh:
    """A partitioned mesh file.

    Opens the file for reading and keeps it open; use it as a context manager,
    or call :meth:`close`, so the HDF5 handle is released. That matters more
    than it looks: HDF5 takes a lock, and a reader left open in a notebook will
    stop the mesher from rewriting the file.
    """

    def __init__(self, filename: str):
        self.filename = str(filename)
        self._fio = h5py.File(self.filename, "r")

        try:
            nelmnts = self._fio["nelmnts"][:]
            ndof = self._fio["ndof"][:]
        except KeyError:                   # not a mesh file at all
            self.close()
            raise ValueError(
                f"{self.filename} has no 'nelmnts'/'ndof' dataset; "
                "is it really a mesher output?"
            ) from None

        self.elements = RankPointers(nelmnts)
        self.nodes = RankPointers(ndof)

        # the attribute is the authority; the counts must agree with it
        attr = self._fio.attrs.get("nprocs")
        if attr is not None and int(np.ravel(attr)[0]) != self.elements.nprocs:
            raise ValueError(
                f"{self.filename}: nprocs attribute is {int(np.ravel(attr)[0])} "
                f"but nelmnts has {self.elements.nprocs} entries")
        if self.nodes.nprocs != self.elements.nprocs:
            raise ValueError(
                f"{self.filename}: nelmnts has {self.elements.nprocs} entries "
                f"but ndof has {self.nodes.nprocs}")

    # ---------------------------------------------------------------- file

    @property
    def nprocs(self) -> int:
        """Number of partitions the mesh was built for."""
        return self.elements.nprocs

    @property
    def handle(self) -> h5py.File:
        """The open h5py handle, for datasets this class does not wrap."""
        return self._fio

    def surface_names(self) -> List[str]:
        """Names of the boundary surfaces the file carries."""
        if _SURFACE_GROUP not in self._fio:
            return []
        return sorted(self._fio[_SURFACE_GROUP].keys())

    def close(self) -> None:
        if getattr(self, "_fio", None) is not None:
            self._fio.close()
            self._fio = None

    def __enter__(self) -> "Mesh":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:                  # interpreter teardown
            pass

    # ----------------------------------------------------------- partitions

    def partition(self, rank: int = 0) -> "Partition":
        """The mesh as seen by one rank."""
        return Partition(self, self.elements.check_rank(rank))

    def partitions(self) -> Iterator["Partition"]:
        for rank in range(self.nprocs):
            yield self.partition(rank)

    def __len__(self) -> int:
        return self.nprocs

    def __repr__(self) -> str:
        return (f"Mesh({self.filename!r}, nprocs={self.nprocs}, "
                f"nelmnts={self.elements.total}, ndof={self.nodes.total})")


class Partition:
    """One rank's slice of the mesh.

    ``conn`` and ``coords`` are read on first use and then cached, so building
    a Partition is cheap and a mesh with many ranks can be walked without
    pulling every rank's arrays into memory.
    """

    def __init__(self, mesh: Mesh, rank: int):
        self.mesh = mesh
        self.rank = rank
        self._conn = None
        self._coords = None

    # ------------------------------------------------------------- arrays

    @property
    def nelmnts(self) -> int:
        return self.mesh.elements.count(self.rank)

    @property
    def ndof(self) -> int:
        return self.mesh.nodes.count(self.rank)

    @property
    def conn(self) -> np.ndarray:
        """Element-to-node connectivity, (nelmnts, NGLLEM), rank-local nodes."""
        if self._conn is None:
            span = self.mesh.elements.span(self.rank)
            self._conn = self.mesh.handle["connectivity"][span, ...]
        return self._conn

    @property
    def coords(self) -> np.ndarray:
        """Nodal coordinates, (ndof, NDIM)."""
        if self._coords is None:
            span = self.mesh.nodes.span(self.rank)
            self._coords = self.mesh.handle["globcoord"][span, ...]
        return self._coords

    def element_coords(self, ielem) -> np.ndarray:
        """Coordinates of every GLL point of one or more elements.

        Returns (NGLLEM, NDIM) for a scalar index, (n, NGLLEM, NDIM) for a
        sequence of them.
        """
        return self.coords[self.conn[ielem]]

    # ----------------------------------------------------------- surfaces

    def surface(self, name: str, physics: str) -> BoundarySurface:
        """Read one boundary surface for one physics.

        Faces are stored concatenated over ranks, and within each rank grouped
        by physics through ``face_ptr``; both offsets are applied here so only
        the requested faces are read from disk.
        """
        fio = self.mesh.handle
        if _SURFACE_GROUP not in fio or name not in fio[_SURFACE_GROUP]:
            raise KeyError(
                f"boundary surface {name!r} not in {self.mesh.filename}; "
                f"available: {self.mesh.surface_names()}")

        group = f"{_SURFACE_GROUP}/{name}/"
        faces = RankPointers(fio[group + "nfaces"][:])
        if faces.nprocs != self.mesh.nprocs:
            raise ValueError(
                f"surface {name!r} has {faces.nprocs} rank entries but the mesh "
                f"has {self.mesh.nprocs}")

        # face_ptr is (nprocs, nphysics + 1), offsets *within* each rank's block
        nphys = len(PHYSICS_SUFFIX)
        face_ptr = fio[group + "face_ptr"][:].reshape(self.mesh.nprocs, nphys + 1)
        iphys = physics_id(physics)

        base = faces.start(self.rank)
        lo = base + int(face_ptr[self.rank, iphys])
        hi = base + int(face_ptr[self.rank, iphys + 1])
        if hi > faces.stop(self.rank):
            raise ValueError(
                f"surface {name!r}: face_ptr runs past rank {self.rank}'s block")

        face_ielem = fio[group + "face_ielem"][lo:hi]
        gll_nodes = fio[group + "gll_nodes"][lo:hi, ...]
        norm = fio[group + "norm"][lo:hi, ...]

        # gather the face-point coordinates in one shot: conn[e, igll3] -> node
        if face_ielem.size:
            nodes = self.conn[face_ielem[:, None], gll_nodes]
            coords = self.coords[nodes]
        else:
            coords = np.zeros((0, NGLLSF, NDIM), dtype=self.coords.dtype)

        return BoundarySurface(
            name=name, physics=physics, rank=self.rank,
            face_ielem=face_ielem, gll_nodes=gll_nodes,
            norm=norm, coords=coords,
        )

    def __repr__(self) -> str:
        return (f"Partition(rank={self.rank}, nelmnts={self.nelmnts}, "
                f"ndof={self.ndof})")
