# xfwd_ac (acoustic) scaling on Trillium CPU nodes

Case: uniform water (rho 1.03, vp 1.5), pressure source at 30 km depth; same
box, meshes, time step rule and core counts as `../../scaling_asi/trillium_cpu`.
Harness `../lib.sh` -> `../../scaling_single_lib.sh`.

Trillium CPU nodes: 2 x 96-core AMD EPYC 9655 (Zen 5), 192 cores per node,
InfiniBand. GCC 12.3 (`-march=native`), Open MPI 4.1.5, HDF5 1.14.2 (`fwi/work`
module), single precision, linear elements, `bin/` built from `a2cc418` plus the
partition weights now in `src/generate_mesh/metis_interface.cpp` (solid 16, fluid
10), 2026-12-09. One MPI rank per core, `--bind-to core` (runs below one node are
packed onto the first cores); 500 time steps per run, time per step leaves out
the first 5.

```bash
cd benchmarks/scaling_ac/trillium_cpu
sbatch slurm_1node.sh; sbatch slurm_multinode.sh
cd .. && python3 ../scaling_asi/collect.py --dir trillium_cpu strong weak rep
cd .. && python3 plot_hpc_scaling.py
```

Figures (`figures/`, made by `../../plot_hpc_scaling.py`):

- `strong_time.png`: time per step vs cores, log-log, with ideal 1/N
- `strong_speedup.png`: speedup vs cores, with ideal
- `strong_efficiency.png`: parallel efficiency vs cores
- `weak_time.png`: time per step at 10k elements per core vs cores, with ideal (flat)
- `weak_efficiency.png`: weak efficiency vs cores, against 1 core and against 1 node
- `weak_efficiency_nodes.png`: weak efficiency vs nodes, against 1 node

Strong efficiency = T(N0) N0 / (T(N) N). Weak efficiency = cost per
element-step per core at the baseline / at N cores (the meshes hold 9,670-10,140
elements per core).

## Strong scaling, 100k elements (baseline 1 core)

| cores | nodes | time per step (ms) | speedup | efficiency |
|---|---|---|---|---|
| 1 | <1 | 104 | 1.0 | 100% |
| 2 | <1 | 54.8 | 1.9 | 95% |
| 4 | <1 | 25.4 | 4.1 | 103% |
| 8 | <1 | 13.1 | 8.0 | 100% |
| 16 | <1 | 6.73 | 15.5 | 97% |
| 32 | <1 | 3.69 | 28.3 | 88% |
| 64 | <1 | 2.37 | 44.1 | 69% |
| 96 | <1 | 1.49 | 70.1 | 73% |
| 128 | <1 | 1.16 | 90.1 | 70% |
| 192 | 1 | 0.802 | 130.2 | 68% |
| 384 | 2 | 0.456 | 229.1 | 60% |

## Strong scaling, 803k elements (baseline 16 cores)

| cores | nodes | time per step (ms) | speedup | efficiency |
|---|---|---|---|---|
| 16 | <1 | 55.9 | 16.0 | 100% |
| 32 | <1 | 31.7 | 28.2 | 88% |
| 64 | <1 | 22.9 | 39.0 | 61% |
| 96 | <1 | 16.5 | 54.1 | 56% |
| 128 | <1 | 12.8 | 69.8 | 55% |
| 192 | 1 | 9.2 | 97.2 | 51% |
| 384 | 2 | 4.26 | 209.8 | 55% |
| 768 | 4 | 2.01 | 445.1 | 58% |

## Weak scaling, ~10k elements per core

| cores | nodes | elements | time per step (ms) | us per element-step per core | efficiency vs 1 core | vs 1 node |
|---|---|---|---|---|---|---|
| 1 | <1 | 10,140 | 9.55 | 0.94 | 100% |  |
| 2 | <1 | 19,602 | 9.74 | 0.99 | 95% |  |
| 4 | <1 | 38,663 | 9.39 | 0.97 | 97% |  |
| 8 | <1 | 78,416 | 9.93 | 1.01 | 93% |  |
| 16 | <1 | 161,172 | 11 | 1.09 | 86% |  |
| 32 | <1 | 323,783 | 12.9 | 1.27 | 74% |  |
| 64 | <1 | 627,328 | 17.8 | 1.82 | 52% |  |
| 96 | <1 | 979,200 | 20 | 1.96 | 48% |  |
| 128 | <1 | 1,306,800 | 21.5 | 2.11 | 45% |  |
| 192 | 1 | 1,938,085 | 25 | 2.48 | 38% | 100% |
| 384 | 2 | 3,822,147 | 24.7 | 2.49 | 38% | 100% |
| 768 | 4 | 7,654,214 | 24.9 | 2.50 | 38% | 99% |
