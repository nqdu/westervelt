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
indexing). Earlier runs are kept, not plotted: `results_2026-10-06_build.csv`
(CPU and the pre-fix GPU), `results_2026-10-11_build.csv`,
`results_2026-10-12_build.csv`, with their cases in `cases_<date>_build/`.

Hardware: Trillium GPU nodes, 96 cores + 4 H100 each. CPU runs use one core per
MPI rank on one node; GPU runs use one MPI rank per GPU, 4 per node.

## Figures

- `figures/strong_scaling.png` -- speedup and parallel efficiency, fixed mesh
- `figures/weak_scaling.png` -- weak efficiency, cost per element-step, and the
  reference CG iteration count of each mesh
- `figures/cpu_vs_gpu.png` -- time per step of every configuration on the
  136k-element mesh

The numbers behind them are in `results.csv`.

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

Profiled with `nsys` on one H100 (`slurm_profile.sh`):

| run | result |
|---|---|
| `EXAMPLES/solid_model`, elastic, 32^3 elements, no gravity | 0.72 ms/step (1 CPU core: 128 ms, 16 cores: 12.5 ms) |
| `xgasi`, 41k globe, gravity off | milliseconds per step |
| `xgasi`, 41k globe, gravity on | 19.5 s/step |

The GPU path is healthy without gravity. With gravity on, 99.2% of the device
time is `wdot_kernel` in `src/kernels/gpu/spmat_blas.cu`, the dot product of
the Poisson CG solver: 7.7 ms (float) and 14.5 ms (double) per call, against
0.054 ms for the Poisson operator itself. Three dots per CG iteration and about
646 iterations per step account for the 19.5 s.

The kernel ends with every block adding its partial sum into one address
through a compare-and-swap retry loop. `wdot_bench/wdot_bench.cu` times a
verbatim copy of it (`slurm_wdot_bench.sh`), at 2.6M entries:

| variant | time per dot |
|---|---|
| as in the solver, 10,181 blocks | 14.8 ms |
| same kernel launched on 256 blocks | 0.07-0.09 ms |
| per-block partial sums + a second launch, no atomics | 0.026-0.033 ms |

The cost follows the number of blocks, not the amount of data. This also
explains the GPU strong scaling above 100%: more GPUs means shorter vectors per
device and fewer contending blocks.

The fix, now in `src/kernels/gpu/spmat_blas.cu`: each block writes its partial
sum to its own slot and a second one-block kernel adds the slots; no atomics.
The slots are one 512 KB device buffer per rank, allocated on first use and
kept. Tested alone (a clean checkout plus this one file, `slurm_fix_check.sh`):
21.1 -> 0.27 s per step at one GPU on the 41k mesh, seismograms equal to the old
binary to 5e-9 of peak, and the GASI GPU regression passes. After the fix the
Poisson operator is about half of the device time and the dot product a
quarter.

A second change (2026-10-12) shortens the grid of the dot product to
`min(ceil(n / 2048), 1024)` blocks instead of one block per 256 entries, and
the scratch buffer to 8 KB. `wdot_bench/wdot_host.cu` times one complete dot
(launches, copy and stream sync) on one H100:

| entries | n/256 blocks | 1024 blocks |
|---|---|---|
| 170k | 21 us | 21 us |
| 2.6M | 38 us | 21 us |
| 20.7M | 208 us | 98 us |

528 to 2112 blocks measured the same; 132 is too few. The same benchmark tried
summing the partials on the host from mapped pinned memory: faster for short
vectors (11-15 us at 170k), no better from 2.6M up, much slower on many blocks,
and noisier, so it was not adopted. 16-byte loads gained nothing. In `xgasi`
(`slurm_cap_check.sh`, old and new binary back to back on one node) the cap is
worth 10-15% per run on the 41k-321k meshes at 1 and 4 GPUs, with seismograms
equal to 1e-7 of peak, and the GASI GPU regression passes. 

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
Generate the meshes first: the jobs run concurrently and share `meshes/`.
`slurm_gpufix.sh` runs both GPU halves in one 4-node job, which can wait many
hours for 4 free nodes. `slurm_gpu_1node.sh` and `slurm_gpu_multinode.sh`
produced the pre-fix GPU cases with the 2026-10-06 binaries; run today they
would repeat `gpufix`.
`slurm_rerun.sh` re-ran one case (`weak_cpu_ne19_np32`) whose first attempt
segfaulted at MPI start-up inside a UCX helper thread; `UCX_VFS_ENABLE=n`
avoids it. `slurm_pilot.sh` is the sizing run and is not part of the figures.

Files: `lib.sh` (the harness), `collect.py`, `plot_scaling.py`, the slurm
scripts, `wdot_bench/`. `cases/`, `meshes/`, `profile/` and `logs/` are
generated and ignored, as are the `cases_<date>_build/` archives of earlier
runs.
