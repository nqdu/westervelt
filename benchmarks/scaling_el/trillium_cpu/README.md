# xfwd_el (elastic) scaling on Trillium CPU nodes

Case: uniform solid (rho 2.6, vp 4.85, vs 2.8), vertical force at 30 km depth;
same box, meshes, time step rule and core counts as `../../scaling_asi/trillium_cpu`.
Harness `../lib.sh` -> `../../scaling_single_lib.sh`.

Trillium CPU nodes: 2 x 96-core AMD EPYC 9655 (Zen 5), 192 cores per node,
InfiniBand. GCC 12.3 (`-march=native`), Open MPI 4.1.5, HDF5 1.14.2 (`fwi/work`
module), single precision, linear elements, `bin/` built from `a2cc418` plus the
partition weights now in `src/generate_mesh/metis_interface.cpp` (solid 16, fluid
10), 2026-12-09. One MPI rank per core, `--bind-to core` (runs below one node are
packed onto the first cores); 500 time steps per run, time per step leaves out
the first 5.

```bash
cd benchmarks/scaling_el/trillium_cpu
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
| 1 | <1 | 194 | 1.0 | 100% |
| 2 | <1 | 106 | 1.8 | 91% |
| 4 | <1 | 47.7 | 4.1 | 102% |
| 8 | <1 | 23.1 | 8.4 | 105% |
| 16 | <1 | 12 | 16.2 | 101% |
| 32 | <1 | 6.68 | 29.0 | 91% |
| 64 | <1 | 4.05 | 47.9 | 75% |
| 96 | <1 | 2.77 | 70.0 | 73% |
| 128 | <1 | 2.14 | 90.4 | 71% |
| 192 | 1 | 1.6 | 121.1 | 63% |
| 384 | 2 | 0.763 | 254.1 | 66% |

## Strong scaling, 803k elements (baseline 16 cores)

| cores | nodes | time per step (ms) | speedup | efficiency |
|---|---|---|---|---|
| 16 | <1 | 109 | 16.0 | 100% |
| 32 | <1 | 63.8 | 27.4 | 86% |
| 64 | <1 | 45.2 | 38.7 | 60% |
| 96 | <1 | 31.8 | 55.0 | 57% |
| 128 | <1 | 25.8 | 67.9 | 53% |
| 192 | 1 | 20 | 87.3 | 45% |
| 384 | 2 | 8.5 | 205.8 | 54% |
| 768 | 4 | 3.67 | 476.7 | 62% |

## Weak scaling, ~10k elements per core

| cores | nodes | elements | time per step (ms) | us per element-step per core | efficiency vs 1 core | vs 1 node |
|---|---|---|---|---|---|---|
| 1 | <1 | 10,140 | 17.1 | 1.69 | 100% |  |
| 2 | <1 | 19,602 | 19.1 | 1.95 | 87% |  |
| 4 | <1 | 38,663 | 16.8 | 1.74 | 97% |  |
| 8 | <1 | 78,416 | 17.3 | 1.77 | 96% |  |
| 16 | <1 | 161,172 | 20.4 | 2.03 | 83% |  |
| 32 | <1 | 323,783 | 25.2 | 2.49 | 68% |  |
| 64 | <1 | 627,328 | 34.9 | 3.57 | 47% |  |
| 96 | <1 | 979,200 | 38.6 | 3.78 | 45% |  |
| 128 | <1 | 1,306,800 | 43.3 | 4.24 | 40% |  |
| 192 | 1 | 1,938,085 | 54.4 | 5.39 | 31% | 100% |
| 384 | 2 | 3,822,147 | 53.3 | 5.36 | 32% | 101% |
| 768 | 4 | 7,654,214 | 53.3 | 5.35 | 32% | 101% |
