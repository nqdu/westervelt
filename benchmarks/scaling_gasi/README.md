# GASI scaling: weak and strong, CPU and GPU

Scaling of the coupled elasto-gravity solver `xgasi` on the case of
`benchmarks/regression_gasi` (central-cube PREM globe, fluid outer core, vacuum
buffer + infinite elements, gravity on, no rotation). Only the resolution, the
rank count and the backend change.

Release, single precision, both backends built from the same working tree on
2026-10-18:

| label | binaries |
|---|---|
| CPU | `bin/` (`build/`) |
| GPU (`gpufix` in `lib.sh` and `results.csv`) | `build_gpu/bin/` |

The tree includes the GPU dot-product fix described in "Why the GPU was slow"
and the fluid-kernel fixes of 2026-10-18 (PML and GPU stiffness `jacomat`
indexing).

Hardware: Trillium GPU nodes, 96 cores + 4 H100 each. CPU runs use one core per
MPI rank on one node; GPU runs use one MPI rank per GPU, 4 per node.

## Figures

- `figures/strong_scaling.png` -- speedup and parallel efficiency, fixed mesh
- `figures/weak_scaling.png` -- weak efficiency, cost per element-step, and the
  reference CG iteration count of each mesh
- `figures/cpu_vs_gpu.png` -- time per step of every configuration on the
  136k-element mesh

The numbers behind them go to `results.csv` (written by `collect.py`, not
committed).

## What was run

| study | backend | mesh (elements) | ranks / GPUs |
|---|---|---|---|
| strong | CPU | NE=12 (41k) | 1, 2, 4, 8, 16, 32, 64, 96 |
| strong | CPU | NE=18 (136k) | 16, 32, 64, 96 |
| strong | GPU | NE=12 (41k), NE=18 (136k), NE=24 (321k) | 1, 2, 4, 8, 16 |
| weak | CPU | NE=6..27, ~5k elements per rank | 1, 2, 4, 8, 16, 32, 64, 96 |
| weak | GPU | NE=12..30, ~40k elements per GPU | 1, 2, 4, 8, 16 |

Meshes are refined isotropically from the regression mesh (NE lateral elements
per chunk edge, radial counts scaled with it). `dt` follows the mesher's
recommendation at the regression's CFL. 10 steps for strong scaling, 15 for
weak; the time per step leaves out the first 5 (`collect.py`).

## Results

Strong scaling, time per step:

| mesh | CPU 1 | CPU 16 | CPU 96 | GPU 1 | GPU 4 | GPU 16 |
|---|---|---|---|---|---|---|
| 41k | 38.0 s | 4.73 s | 1.38 s | 0.24 s | 0.15 s | 0.13 s |
| 136k | -- | 18.6 s | 9.17 s | 0.88 s | 0.38 s | 0.23 s |
| 321k | -- | -- | -- | 2.24 s | 0.87 s | 0.37 s |

- One H100 is 162 times one CPU core and 5.9 times a full 96-core node on the
  41k mesh, and 10.4 times the best CPU result (64 ranks) on the 136k mesh.
- GPU parallel efficiency at 16 GPUs is 11% (41k), 24% (136k) and 37% (321k),
  and at 4 GPUs 39%, 58% and 64%: it improves with mesh size, and these meshes
  are small for 16 H100s (2.5k to 20k elements per GPU).
- CPU parallel efficiency on one node falls to 29% at 96 ranks (41k mesh, vs 1
  rank) and to 34% (136k mesh, vs 16 ranks).

Weak scaling: measured efficiency falls to 5% at 96 CPU ranks and 31% at 16
GPUs; divided by the reference iteration count, 25% and 78%. Most of the drop
is not parallel overhead; see the limitations.

Run-to-run variation, from one repeated case per backend: 15% (CPU, 96 ranks:
1.38 vs 1.17 s per step; it was 0.5% and 6% in earlier runs) and 1.6% (GPU, 4
GPUs). The 96-rank CPU points are the least reliable numbers here.

## Why the GPU was slow

The first runs of this study had one H100 no faster than two CPU cores. With
gravity on, 99% of the device time was `wdot_kernel` in
`src/kernels/gpu/spmat_blas.cu`, the dot product of the Poisson CG solver: every
block ended by adding its partial sum into one address through a
compare-and-swap retry loop, so the cost followed the number of blocks (14.8 ms
per dot at 2.6M entries). It now writes per-block partial sums and adds them in
a second one-block launch, on at most 1024 blocks: 21 us per dot, and 21.1 ->
0.24 s per step on one GPU on the 41k mesh, with the seismograms unchanged. The
GPU numbers above are all after that fix.

## Limitations

- **Weak scaling is confounded by the Poisson solve.** Every step contains a
  global CG solve whose iteration count `xgasi` does not print, and it grows
  with resolution. The dashed curve in the weak figure divides the cost by the
  reference solve's iteration count (`xfwd_grav0` prints it) as a proxy.
- **The reference solve hit `max_iterations = 2000` unconverged** on the three
  largest weak meshes (CPU 64 and 96 ranks, GPU 16). The proxy is too low
  there, and those runs used a less converged reference field. No per-step
  solve reported non-convergence in any case.
- **The reference iteration count is not rank-independent**: on the 136k mesh
  it is 1228-1236 at 16-64 CPU ranks and 1596 at 96, which is why 96 ranks is
  no faster than 64 there.
- **CPU strong scaling on the 136k mesh starts at 16 ranks**; fewer was too
  slow to run.
- **GPU strong scaling is run on meshes that are small for the hardware.** One
  H100 takes the 321k mesh in 2.2 s per step; a mesh that fills 16 GPUs was not
  run.

Correctness guard (`regression_gasi/check_gasi.py`, bound 2e-2 of peak), 41k
mesh unless noted: seismograms agree to 7.7e-5 between 1 and 96 CPU ranks,
7.7e-5 between 1 and 16 GPUs (1.1e-4 on the 321k mesh), and 1.4e-7 between CPU
and GPU at one rank.

## Reproduce

```bash
cd benchmarks/scaling_gasi
bash make_meshes.sh               # login node, seconds
sbatch slurm_cpu.sh               # ~1-1.75 h, one node
sbatch slurm_gpu_1node_fix.sh     # ~15 min, 1 node / 1-4 GPUs
sbatch slurm_gpu_multinode_fix.sh # ~8 min, 4 nodes / 8-16 GPUs
python3 collect.py && python3 plot_scaling.py
```

Whole-node jobs must not name `--partition`; the submit filter routes them.
Generate the meshes first: the jobs run concurrently and share `meshes/`. The
GPU half is split in two jobs because a single 4-node job can wait many hours
for 4 free nodes. `UCX_VFS_ENABLE=n` (set in the scripts) avoids a segfault at
MPI start-up inside a UCX helper thread that hit one CPU case.

Files: `lib.sh` (the harness), `make_meshes.sh`, `collect.py`,
`plot_scaling.py`, the three slurm scripts and `figures/`. `cases/`, `meshes/`,
`logs/` and `results*.csv` are generated and ignored.
