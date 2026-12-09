# xasi within one Trillium node: per-rank profile, weights solid 16

`perf` on every rank of the weak cases (~10k elements per rank), 1 to 192
ranks on one node, 2026-12-09 (job 3063423, debug partition), with the
partition weights now in the repository (solid 16, fluid 10). The same profile
with the old weights (solid 40), which found the load imbalance they caused, is
`../../trillium_cpu_w40/profile`.

- `slurm_profile.sh` runs the cases; `perf_wrap.sh` wraps every rank (`perf
  stat` each second, `perf record` at 199 Hz on every rank).
- `analyze.py` -> `analyze_cases.txt`: per case, the kernel time per step of
  every rank (step time x share of samples outside the MPI/UCX libraries), the
  waiting time, and the top functions of the slowest and the fastest rank.
- `ranks_fit.py` -> `ranks_fit.txt`: fits kernel time = a x solid + b x fluid
  elements per rank (counts estimated from the METIS weight of each rank).
- Only the second half of each run is used. Step times match the unprofiled
  runs (49.6 vs 49.1 ms at 192 ranks). The `perf stat` counters of the 24-l3 and
  192-rank cases did not parse (nonsense IPC); the record data are fine.

## Where the time goes

| ranks | step | kernels: min / mean / max per rank | max/mean | waiting: min / max | fitted us per element-step, solid / fluid (ratio) |
|---|---|---|---|---|---|
| 1 | 15.5 ms | 15.5 | 1.00 | 0 | |
| 8, packed | 20.9 | 15.1 / 15.5 / 15.8 | 1.02 | 5.1 / 5.8 | 1.76 / 1.04 (1.69) |
| 8, one per chiplet | 21.3 | 15.4 / 15.6 / 15.9 | 1.02 | 5.4 / 5.9 | 1.77 / 1.05 (1.68) |
| 24, packed | 20.5 | 17.3 / 18.5 / 19.2 | 1.04 | 1.3 / 3.2 | 2.10 / 1.27 (1.65) |
| 24, one per chiplet | 18.4 | 15.2 / 16.2 / 17.1 | 1.05 | 1.3 / 3.2 | 1.85 / 1.09 (1.71) |
| 64, packed | 34.9 | 20.8 / 24.3 / 27.2 | 1.12 | 7.7 / 14.1 | 2.79 / 1.60 (1.74) |
| 192, packed | 49.6 | 24.0 / 32.3 / 39.8 | 1.23 | 9.8 / 25.6 | 3.65 / 2.01 (1.82) |

(Old weights, 192 ranks: step 64.1 ms, the two profiled solid ranks waited
40-41 ms of it.)

## Findings

1. **The weights now balance the partition.** METIS reports max/mean weight
   1.015 at 192 ranks, and up to 24 ranks the kernel time per rank is within
   2-5% of the mean. Waiting fell from 40 ms to 10-26 ms at 192 ranks.
2. **The kernels slow down as the node fills up:** mean kernel time per rank
   15.5 ms on 1 rank, 18.5 at 24, 24.3 at 64 and 32.3 at 192 (2.1x) for the
   same ~10k elements, with the clock falling from 4.49 to 4.07 GHz at 64.
   Shared memory bandwidth and clock; this is most of the loss within a node,
   and the single-physics solvers show the same (31-38% weak efficiency at
   192).
3. **Under a full node a solid element costs 1.8 fluid elements, against the
   weight ratio of 1.6.** Pure-solid ranks average 32.9 ms of kernels, pure
   fluid ranks 28.8 ms (14% apart). Up to 64 ranks the ratio is 1.65-1.74, so
   1.6 fits best there; this agrees with the scan, which found 12-16 best.
4. **The remaining imbalance at 192 ranks is spread among ranks of the same
   type.** Pure-solid ranks, all ~9,060 elements, take 27-40 ms of kernels
   (10th-90th percentile 29.8-35.8). The element kernels (`force_elem_el`,
   `compute_dudx`) cost about the same on the fast and the slow ones. The
   difference is in the per-point streaming updates: `newmark_update` 1.0 ms
   on a median solid rank and 5.5 ms on the slowest, `apply_massinv` 0.5 vs
   2.6 ms. It is not tied to a chiplet (per-chiplet means differ by +-2 ms),
   and the slowest ranks are spread over the node (ranks 0, 9, 17, 134, 144,
   149, 174, 182).
At 192 ranks the step (49.6 ms) is the slowest rank's kernels (39.8) plus
about 10 ms of exchange. If every rank ran at the mean (32.3), the step would
be about 42 ms, so about 15% is left in rank-to-rank variation. Of that, a
solid weight of 18 instead of 16 would recover the solid-fluid gap (a few
percent at 192, but worse below 64 ranks); the larger part is the slow
streaming updates on some ranks. Their cause is not yet known. Candidates are
memory placement (remote NUMA pages, transparent huge pages) and the number of
grid points per rank, which differs at equal element counts. The next step is
`perf stat` with memory events and per-rank `numa_maps` on the slowest ranks.
