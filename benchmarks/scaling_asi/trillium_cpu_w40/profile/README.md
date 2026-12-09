# Why xasi loses efficiency inside one Trillium node

`perf` on the weak cases (~10k elements per rank), 1 to 192 ranks on one node,
2026-12-09 (job 3060602, debug partition). `slurm_profile.sh` runs them,
`perf_wrap.sh` wraps every rank (`perf stat` each second; `perf record` on ranks
0 and N/2), `analyze.py` summarises. Only the second half of each run is used,
so the set-up is left out. Step times match the unprofiled runs (64.10 ms at
192 ranks both ways).

## Where the time per step goes

Per profiled rank: time in `xasi` code (kernels) vs time in MPI/UCX libraries
(`uct_mm_iface_progress`, `opal_progress`, ...: polling while waiting for
neighbours; no collectives run in the time loop). "Kernel slowdown" compares
the rank's kernel time with what its elements cost on a lone rank (1.63 us per
solid and 0.91 us per fluid element-step, from the 1-rank profile).

| ranks, placement | step | kernels | waiting | kernel slowdown |
|---|---|---|---|---|
| 1 | 15.5 ms | 15.4 | 0.1 | 1.04 |
| 8, packed | 21.6 | 15.0-15.7 | 6.0-6.6 | 1.08-1.10 |
| 8, one per chiplet | 21.9 | 15.4-16.0 | 5.9-6.5 | 1.11-1.12 |
| 24, packed | 23.5 | 15.6-15.8 | 7.7-7.9 | 1.22-1.24 |
| 24, one per chiplet | 21.5 | 13.9-14.3 | 7.2-7.5 | 1.10-1.12 |
| 64, packed | 37.7 | 19.9 (solid rank), 29.3 (fluid rank) | 17.8, 8.4 | 1.53-1.56 |
| 192, packed | 64.1 | 22.8-23.7 | 40.4-41.3 | 1.75-1.82 |

## Findings

1. **Mostly waiting, caused by load imbalance from the partition weights.**
   `src/generate_mesh/metis_interface.cpp` gives METIS a weight of 40 per solid
   and 10 per fluid element, a ratio of 4. In xasi on this CPU a solid element
   costs about 1.8 fluid elements. Ranks in the water layer therefore get up
   to 4x as many elements as solid ranks (7,963 to 31,955 at 192 ranks) and
   about twice the work. Every rank then waits for them at the halo exchange.
   The two solid ranks profiled at 192 ranks spend 41 of 64 ms waiting. With
   the weights as they are, the predicted max/mean work per rank is 1.18 at 8
   ranks, 1.41 at 64 and 2.01 at 192.
2. **Kernels run slower when the node is busy: 1.1x up to 24 ranks, 1.55x at
   64, 1.8x at 192.** This is shared memory bandwidth and lower clocks (4.49
   GHz up to 24 ranks, 4.08 at 64; the 192-rank counters did not parse). It
   is hardware and partly unavoidable.
3. **Chiplet (shared L3) contention is minor.** One rank per chiplet vs packed:
   the same at 8 ranks, 9% faster at 24.

Step time is roughly the heaviest rank's kernels plus the exchange. At 192 ranks
the fluid-heavy rank holds about 2x the mean work and its kernels run 1.8x
slower, which accounts for most of the 4.2x loss against one rank.

## Suggested fix (applied later: solid 16, see `../../trillium_cpu/profile`)

Weight fluid against solid by measured cost, about 1:1.8 for xasi on CPU (for
example fluid 22, solid 40), instead of 1:4. The ratio is likely different for
GPUs and for the other solvers (GASI, TASI, PML elements), which share these
weights. Ideally each solver would supply its own ratio. Expected effect: at
192 ranks, waiting falls towards the halo-exchange cost and the step towards
about 30 ms, but this was not measured.

## Test: solid weight 20 instead of 40 (job 3060821)

The source was changed for the build only (`build_w20/`, solid `vwgt` 40 -> 20,
fluid 10, so the ratio is 2 instead of 4) and then reverted. Same cases,
`sbatch slurm_profile.sh cases_w20 $ROOT/build_w20/bin`, `analyze.py cases_w20`.

| ranks | step, weight 40 | step, weight 20 | speedup | elements per rank | waiting (2 profiled ranks) |
|---|---|---|---|---|---|
| 1 | 15.46 ms | 15.51 | 1.00 | 10140 | 0.1 -> 0.1 ms |
| 8, packed | 21.61 | 20.03 | 1.08 | 7625-13585 -> 8537-11962 | 6.0/6.6 -> 4.4/5.3 |
| 24, packed | 23.45 | 22.34 | 1.05 | 7721-13996 -> 8507-12619 | 7.7/7.9 -> 5.7/3.7 |
| 64, packed | 37.71 | 33.89 | 1.11 | 7808-18386 -> 8496-15026 | 17.8/8.4 -> 12.1/12.7 |
| 192, packed | 64.10 | 50.12 | 1.28 | 7963-31955 -> 8643-17412 | 41.3/40.4 -> 20.1/23.6 |

Max displacement unchanged to 1e-6. Weak efficiency on one full node goes from
24% to 31%. That is less than predicted: at 192 ranks waiting halves but is
still 20-24 ms of 50. Either the solid/fluid cost ratio is not 2 under a full
node's load, or other ranks are slow for another reason (for example the
fluid-solid coupling elements). Only two solid ranks were profiled. The next
measurement is the heaviest ranks.
