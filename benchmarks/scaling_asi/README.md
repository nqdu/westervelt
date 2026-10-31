# ASI scaling: weak and strong, CPU and GPU

Scaling of the acoustic-elastic solver `xasi` with no gravity. Unlike the GASI
study in `../scaling_gasi`, the time loop is explicit with no global solve, so
the step time is the element kernels plus the MPI halo exchange: this measures
the parallelization itself.

The case is `EXAMPLES/coupling_ac_el` (a 120 x 120 km box, solid under a water
layer, vertical force at 30 km depth, free surface), refined isotropically: NE
elements per horizontal edge, round(13 NE/32) solid and round(5 NE/32) water
layers, about 0.56 NE^3 elements. One change from the example: no absorbing
layer (`abc_type: None`), so every element costs the same and the curves carry
no load-balance effect from a PML whose share of the mesh changes with NE.
`dt` keeps the example's ratio to the mesher's recommended step (0.75), so
every resolution runs at the same CFL. 500 steps per run; the time per step
leaves out the first 5 (`collect.py`).

Release, single precision, `bin/` (CPU) and `build_gpu/bin/` (GPU) built from
the working tree of 2026-10-18. Hardware: Trillium GPU nodes, 96 cores + 4 H100
each; CPU runs use one core per rank on one node, GPU runs one rank per GPU.

## Figures

- `figures/strong_scaling.png` -- speedup and parallel efficiency, fixed mesh
- `figures/weak_scaling.png` -- weak efficiency and cost per element-step
- `figures/cpu_vs_gpu.png` -- time per step on the 803k-element mesh

The numbers behind them are in `results.csv`.

## What was run

| study | backend | mesh (elements) | ranks / GPUs |
|---|---|---|---|
| strong | CPU | NE=56 (100k) | 1, 2, 4, 8, 16, 32, 64, 96 |
| strong | CPU | NE=112 (803k) | 16, 32, 64, 96 |
| strong | GPU | NE=112 (803k) | 1, 2, 4, 8, 16 |
| strong | GPU | NE=160 (2.3M) | 1, 2, 4, 8, 16 |
| weak | CPU | NE=26..120, ~10k elements per rank | 1, 2, 4, 8, 16, 32, 64, 96 |
| weak | GPU | NE=76..192, ~250k elements per GPU | 1, 2, 4, 8, 16 |

## Results

| | 1 | 4 | 16 | 96 |
|---|---|---|---|---|
| CPU, 100k elements | 270 ms | 69 ms | 23.7 ms | 9.5 ms |
| CPU, 803k elements | -- | -- | 198 ms | 80 ms |
| GPU, 803k elements | 8.8 ms | 2.5 ms | 0.91 ms | -- |
| GPU, 2.3M elements | 25.1 ms | 6.7 ms | 2.26 ms | -- |

- **GPU: good scaling.** Strong efficiency at 16 GPUs (4 nodes) is 61% on 803k
  elements and 69% on 2.3M (93% at 4 GPUs on one node); weak efficiency at 16 GPUs is 76%, with the cost
  per element-step rising smoothly from 11.3 to 14.8 ns. Across nodes the halo
  exchange costs little.
- **CPU: limited by the node, not by the decomposition.** Weak efficiency is
  93% up to 4 ranks, then falls to 28% at 96, and strong efficiency on 100k
  elements to 30%. All ranks share one node, and the cost per element-step
  climbs from 2.6 to 9.4 us as more cores share the memory bandwidth, while the
  communication per rank stays about constant (each rank keeps ~10k elements
  and a handful of neighbours). That is the signature of memory-bandwidth
  saturation; it was not measured directly (spreading the ranks over nodes
  would separate the two).
- On 803k elements one H100 (8.8 ms) is 22 times faster than 16 CPU ranks
  (198 ms) and 9 times faster than the whole 96-core node (80 ms).
- Run-to-run: 45% at 96 CPU ranks on 100k elements (9.5 vs 13.8 ms; ~1k
  elements per rank, where the step is short and noisy) and 0.2% on 4 GPUs.

Correctness: seismograms agree to 4.5e-7 of peak between 16 CPU ranks and 1
GPU and to 1.1e-6 between 1 and 2 GPUs (803k mesh). On the 2.3M mesh the
receivers have not yet seen the wave after 500 steps, so the check there is the
field-wide max displacement: 2646.151 at 1, 2 and 16 GPUs and 2646.150 at 4
and 8.

## The 2- and 4-GPU points on the 2.3M mesh

These first failed because of a bug in `src/share/io/hdf5io.cpp`. Without
parallel HDF5 (this build), each rank's slab of a dataset travels to or from
rank 0 in one MPI message whose byte count was cast to `int`. A slab over 2 GiB
(here `jacomat` at > 477k elements per rank) wrapped: at 4 ranks the count went
negative and `xmesh3D` died without a message; at 2 ranks it wrapped to a
smaller positive count, so part of rank 1's `jacomat` was written as zeros and
the run went unstable (max displacement 2.7e7 instead of 2646). The first
attempts are kept in `cases_invalid/`.

Fixed by `send_large()` / `recv_large()` in the same file: `MPI_Send_c` /
`MPI_Recv_c` with an MPI-4 library, otherwise the message in pieces of at most
1 GiB. Rerun with the fix (`slurm_hdf5_fix_check.sh`), both cases give the
same field as 1, 8 and 16 GPUs, and the GASI regression still passes.

## Reproduce

```bash
cd benchmarks/scaling_asi
sbatch slurm_cpu.sh            # ~50 min, one node
sbatch slurm_gpu_1node.sh      # ~30 min, 1 node, 1-4 GPUs
sbatch slurm_gpu_multinode.sh  # ~15 min, 4 nodes, 8-16 GPUs
python3 collect.py && python3 plot_scaling.py
```

`slurm_pilot.sh` is the sizing run, `slurm_rerun.sh` the repeat of the 4-GPU
2.3M case before the fix, `slurm_hdf5_fix_check.sh` the 2- and 4-GPU cases
after it. Whole-node jobs must not name `--partition`. `cases/`, `logs/`,
`cases_invalid/` and `cases_failed_*` are generated and ignored.
