"""Per-rank offsets into the concatenated arrays of a partitioned mesh file.

Every rank-partitioned dataset in ``mesh.h5`` is stored as one concatenated
array preceded by a per-rank count, so reading rank *r* always means turning
those counts into a slice. ``RankPointers`` does that once instead of the
``cumsum(append(0, counts))`` incantation being repeated at each call site.
"""

from __future__ import annotations

import numpy as np


class RankPointers:
    """Cumulative offsets of a per-rank count array.

    Parameters
    ----------
    counts : array_like
        number of items owned by each rank, shape (nprocs,)
    """

    __slots__ = ("counts", "offsets")

    def __init__(self, counts):
        self.counts = np.asarray(counts, dtype=np.int64)
        if self.counts.ndim != 1:
            raise ValueError("counts must be 1-D, got shape "
                             f"{self.counts.shape}")
        self.offsets = np.concatenate(([0], np.cumsum(self.counts)))

    @property
    def nprocs(self) -> int:
        return int(self.counts.size)

    @property
    def total(self) -> int:
        """Total number of items across all ranks."""
        return int(self.offsets[-1])

    def check_rank(self, rank: int) -> int:
        if not 0 <= rank < self.nprocs:
            raise IndexError(
                f"rank {rank} out of range for {self.nprocs} partition(s)")
        return rank

    def start(self, rank: int) -> int:
        return int(self.offsets[self.check_rank(rank)])

    def stop(self, rank: int) -> int:
        return int(self.offsets[self.check_rank(rank) + 1])

    def count(self, rank: int) -> int:
        return int(self.counts[self.check_rank(rank)])

    def span(self, rank: int) -> slice:
        """Slice selecting rank's items out of the concatenated array."""
        return slice(self.start(rank), self.stop(rank))

    def __len__(self) -> int:
        return self.nprocs

    def __repr__(self) -> str:
        return (f"RankPointers(nprocs={self.nprocs}, total={self.total})")
