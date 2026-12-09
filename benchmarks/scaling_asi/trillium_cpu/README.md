# xasi (acoustic-elastic) scaling on Trillium CPU nodes

Case: `EXAMPLES/coupling_ac_el` (water over solid), no absorbing layer, explicit
time stepping; harness `../lib.sh`.

Trillium CPU nodes: 2 x 96-core AMD EPYC 9655 (Zen 5), 192 cores per node,
InfiniBand. GCC 12.3 (`-march=native`), Open MPI 4.1.5, HDF5 1.14.2 (`fwi/work`
module), single precision, linear elements, `bin/` built from `a2cc418` plus the
partition weights now in `src/generate_mesh/metis_interface.cpp` (solid 16, fluid
10), 2026-12-09. One MPI rank per core, `--bind-to core` (runs below one node are
packed onto the first cores); 500 time steps per run, time per step leaves out
the first 5.

```bash
cd benchmarks/scaling_asi/trillium_cpu
sbatch slurm_1node.sh; sbatch slurm_multinode.sh
cd .. && python3 collect.py --dir trillium_cpu strong weak rep spread
cd .. && python3 plot_hpc_scaling.py            # figures of all three solvers
python3 plot_hpc_scaling.py --tables            # the tables below
```

Figures (`figures/`, made by `../../plot_hpc_scaling.py`):

- `strong_time.png`: time per step vs cores, log-log, with ideal 1/N
- `strong_speedup.png`: speedup vs cores, with ideal
- `strong_efficiency.png`: parallel efficiency vs cores
- `weak_time.png`: time per step at 10k elements per core vs cores, with ideal (flat)
- `weak_efficiency.png`: weak efficiency vs cores, against 1 core and against 1 node
- `weak_efficiency_nodes.png`: weak efficiency vs nodes, against 1 node

The `compare_*.png` figures show ASI, elastic and acoustic together.

Strong efficiency = T(N0) N0 / (T(N) N). Weak efficiency = cost per
element-step per core at the baseline / at N cores (the meshes hold 9,670-10,140
elements per core).

## Strong scaling, 100k elements (baseline 1 core)

| cores | nodes | time per step (ms) | speedup | efficiency |
|---|---|---|---|---|
| 1 | <1 | 173 | 1.0 | 100% |
| 2 | <1 | 95.4 | 1.8 | 90% |
| 4 | <1 | 44.1 | 3.9 | 98% |
| 8 | <1 | 20.8 | 8.3 | 104% |
| 16 | <1 | 12.1 | 14.3 | 89% |
| 32 | <1 | 7.41 | 23.3 | 73% |
| 64 | <1 | 4.56 | 37.9 | 59% |
| 96 | <1 | 2.75 | 62.8 | 65% |
| 128 | <1 | 1.95 | 88.5 | 69% |
| 192 | 1 | 1.47 | 117.2 | 61% |
| 384 | 2 | 0.664 | 259.8 | 68% |

## Strong scaling, 803k elements (baseline 16 cores)

| cores | nodes | time per step (ms) | speedup | efficiency |
|---|---|---|---|---|
| 16 | <1 | 109 | 16.0 | 100% |
| 32 | <1 | 68.2 | 25.6 | 80% |
| 64 | <1 | 42.2 | 41.4 | 65% |
| 96 | <1 | 31 | 56.4 | 59% |
| 128 | <1 | 25.4 | 68.8 | 54% |
| 192 | 1 | 18.8 | 93.2 | 49% |
| 384 | 2 | 7.9 | 221.4 | 58% |
| 768 | 4 | 3.31 | 528.6 | 69% |

## Weak scaling, ~10k elements per core

| cores | nodes | elements | time per step (ms) | us per element-step per core | efficiency vs 1 core | vs 1 node |
|---|---|---|---|---|---|---|
| 1 | <1 | 10,140 | 15.3 | 1.51 | 100% |  |
| 2 | <1 | 19,602 | 17.1 | 1.74 | 87% |  |
| 4 | <1 | 38,663 | 15.6 | 1.61 | 94% |  |
| 8 | <1 | 78,416 | 20.8 | 2.12 | 71% |  |
| 16 | <1 | 161,172 | 20.9 | 2.07 | 73% |  |
| 32 | <1 | 323,783 | 24.3 | 2.40 | 63% |  |
| 64 | <1 | 627,328 | 34.4 | 3.51 | 43% |  |
| 96 | <1 | 979,200 | 37.8 | 3.70 | 41% |  |
| 128 | <1 | 1,306,800 | 40.9 | 4.00 | 38% |  |
| 192 | 1 | 1,938,085 | 49.1 | 4.86 | 31% | 100% |
| 384 | 2 | 3,822,147 | 47.3 | 4.75 | 32% | 102% |
| 768 | 4 | 7,654,214 | 47.6 | 4.77 | 32% | 102% |
