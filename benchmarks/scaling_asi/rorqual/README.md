# ASI scaling on Rorqual

Weak and strong scaling of `xasi` on Rorqual GPU nodes. The case and harness are
those of `../README.md` (`EXAMPLES/coupling_ac_el`, no absorbing layer, explicit
time stepping, `../lib.sh`), but the rank counts and mesh sizes were chosen for
this machine, so the numbers do not compare directly with that study.

Hardware: 2 x 32-core Sapphire Rapids (Xeon Gold 6448Y) and 4 H100 per node, on
InfiniBand. Software: Open MPI 4.1.5, UCX 1.14.1, single precision, linear
elements. 500 steps per run; times leave out the first 5 steps.

- `strong_scaling.png` -- speedup and parallel efficiency, fixed mesh
- `weak_scaling.png` -- weak efficiency and cost per element-step
- `cpu_vs_gpu.png` -- time per step on the 1.18M-element mesh

## What was run

| study | backend | mesh (elements) | ranks / GPUs |
|---|---|---|---|
| strong | CPU | 147k | 1, 2, 4, 8, 16, 32, 64 |
| strong | CPU | 1.18M | 8, 16, 32, 64 |
| strong | GPU, staged and CUDA-aware | 1.18M, 3.98M | 1, 2, 4, 8, 16 |
| weak | CPU | 20k per rank, up to 1.31M | 1, 2, 4, 8, 16, 32, 64 |
| weak | GPU, staged and CUDA-aware | 500k per GPU, up to 7.96M | 1, 2, 4, 8, 16 |

CPU runs use one core per rank on one node. GPU runs use one rank per GPU with 4
cores each; 8 and 16 GPUs span 2 and 4 nodes.

## Results

Efficiency at the largest rank count, and milliseconds per step there:

| | staged | CUDA-aware |
|---|---|---|
| strong, 1.18M, 16 GPUs | 67% (1.23 ms) | 33% (2.50 ms) |
| strong, 3.98M, 16 GPUs | 78% (3.53 ms) | 66% (4.14 ms) |
| weak, 7.96M, 16 GPUs | 85% (6.59 ms) | 75% (7.42 ms) |

| | CPU, as built |
|---|---|
| strong, 147k, 64 ranks | 28% (124 ms) |
| strong, 1.18M, 64 ranks, relative to 8 | 42% (1148 ms) |
| weak, 1.31M, 64 ranks | 10% (1413 ms) |

- **GPU within a node:** 93-99% efficiency at 4 GPUs. CUDA-aware MPI is 2-4%
  faster than staging.
- **GPU across nodes:** the main loss is the step from 4 to 8 GPUs. There, staged
  MPI beats CUDA-aware, by up to 2x on 1.18M elements at 16 GPUs. UCX had no
  GPUDirect RDMA on the two nodes checked (no `nvidia_peermem`, and `ucx_info -d`
  lists only host memory for `mlx5_0`), which may be why; the cause was not
  measured.
- **CPU:** step time is dominated by denormal floats and grows during the run
  (0.42 s at step 5, 2.2 s on average, 147k elements on 1 rank). Forcing FTZ/DAZ
  at run time as a diagnostic made runs 5-9x faster, with weak efficiency of 38%
  at 64 ranks, and changed seismograms by about 1e-6 of peak. FTZ is not enabled
  in the code, because the solvers include CG/GMRES, and the figures show the
  as-built CPU.
- **CPU vs GPU, 1.18M elements:** one H100 (13.1 ms) is about 88x faster than the
  whole 64-core node (1148 ms).

## Reliability

- Max displacement agrees across rank counts and backends (2491.529 and 2140.874,
  to about 0.001). On 147k elements, seismograms agree to about 1e-6 of peak
  between staged and aware, and between 1 and 64 CPU ranks. On the two larger
  meshes the wave has barely or not reached the receivers after 500 steps, so
  displacement is the check there.
- Repeats agree within 0.1% on 4 GPUs and 0.6% on 64 CPU ranks. The 8- and 16-GPU
  points were run once, on different nodes for each backend, so small differences
  there may be noise.
- The CUDA-aware runs need `module load ucx-cuda/1.14.1` and used
  `OMPI_MCA_pml=ucx`.
- The largest run is 16 GPUs. This covers only the explicit ASI solver, not the
  global solves in GASI or TASI, nor PML load imbalance.
