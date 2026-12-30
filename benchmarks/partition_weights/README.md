# Partition weights: measurements

Statistics behind the `partition` section of `mesh.yaml`. For how to use it, see
[docs/mesh.md](../../docs/mesh.md#partition-weights).

Measured 2026-12-29/30 on Trillium with Newmark time stepping in single precision: 192 and
384 ranks on AMD EPYC 9655 nodes (1.9 and 3.8 million elements), and 4 ranks on 4 H100 GPUs
(0.8 million elements). The full runs are made with the scripts of
[cpu_compare](../cpu_compare/README.md) (`slurm_scan.sh`, `slurm_gpu_scan.sh`).

## Default and tuned weights

| Weight | Default | CPU, tuned | GPU, best scanned |
|---|---|---|---|
| Fluid | 10 | 10 | 10 |
| Solid | 16 | 12 | 16 |
| PML factor, Cartesian | 3 | 1.5 | 1.5 |
| PML factor, curvilinear | 5.5 | 2.5 fluid, 2 solid | 1.5 to 2.5 (solid) |
| Fluid-solid coupling | 1.2 | 1.2 | 1.2 |

The defaults come from a scan of 2026-12-09, before the kernels learned to skip the undamped
directions of a PML element. That study is in the git history of this folder (commit
`944ab54`). The tuned values are for isotropic materials without attenuation.

## Gain of the tuned weights

CPU time per step with the same solver, default against tuned weights. PML 5 elements
thick on the sides and the bottom:

| Case | 1 node, default → tuned | Gain | 2 nodes, default → tuned | Gain |
|---|---|---:|---|---:|
| Elastic, Cartesian PML | 63.0 → 58.4 ms | 1.08x | 60.8 → 57.3 ms | 1.06x |
| Acoustic, Cartesian PML | 30.7 → 28.5 ms | 1.08x | 29.5 → 27.6 ms | 1.07x |
| Acoustic-elastic, Cartesian PML | 59.7 → 51.7 ms | 1.16x | 55.2 → 51.3 ms | 1.08x |
| Elastic, curvilinear PML | 71.2 → 64.0 ms | 1.11x | 69.5 → 61.7 ms | 1.13x |
| Acoustic, curvilinear PML | 37.9 → 33.0 ms | 1.15x | 35.3 → 31.2 ms | 1.13x |
| Acoustic-elastic, curvilinear PML | 74.0 → 59.6 ms | 1.24x | 74.8 → 59.8 ms | 1.25x |
| Acoustic-elastic, no PML | 47.9 → 46.8 ms | 1.02x | | |

A mesh of one material without a PML has equal weights everywhere, so nothing changes there.

## One weight at a time

CPU time per step in ms, one node, changing one value at a time. The best value of each row
is in bold.

**PML factor** (acoustic-elastic: both materials, solid 12):

| Factor | 1 | 1.25 | 1.5 | 1.75 | 2 | 2.5 | 3 | 3.5 | 4 | 5–5.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Elastic, Cartesian | 59.5 | 58.1 | **58.0** | 59.1 | 59.5 | 60.8 | 62.2 | 63.4 | | |
| Acoustic, Cartesian | 29.1 | **28.4** | **28.4** | 28.7 | 29.3 | 29.8 | 30.8 | 31.3 | | |
| Acoustic-elastic, Cartesian | 53.2 | **51.3** | 51.6 | | 52.9 | 54.5 | | | | |
| Elastic, curvilinear | | 71.0 | 67.0 | **64.3** | **64.3** | 64.4 | 65.8 | 67.3 | 68.9 | 72.0 |
| Acoustic, curvilinear | | | 34.8 | | **33.0** | **33.0** | 33.8 | | 35.4 | 37.3 |

**Weight of the solid** (fluid 10), acoustic-elastic:

| Solid | 7 | 8 | 9 | 10 | 12 | 14 | 16 | 18 | 20 |
|---|---|---|---|---|---|---|---|---|---|
| No PML | 49.4 | 47.2 | 47.1 | **46.0** | 46.9 | 46.9 | 48.1 | 47.8 | 48.3 |
| Cartesian PML, factor 1.5 | | | | 52.9 | **51.8** | 52.8 | 53.7 | | |
| Curvilinear PML, factors 2.5 and 2 | | | | **59.4** | **59.4** | 60.1 | 64.5 | | |

**Coupling factor**, acoustic-elastic without PML, solid 10: 47.2 (1), **46.1** (1.2), 47.1
(1.5), 46.9 (2). The default of 1.2 is fine.

**GPU**, 4 H100, ms per step:

| PML factor | 1.5 | 2.5 | 4 | 5.5 |
|---|---|---|---|---|
| Elastic, Cartesian | **2.56** | 2.58 | 2.65 | 2.69 |
| Acoustic, Cartesian | **1.34** | 1.36 | 1.38 | 1.41 |
| Elastic, curvilinear | **2.84** | 2.86 | | |

Acoustic-elastic without PML on the GPU: 2.04 (solid 10), **1.99** (16), 2.02 (22).

The optimum is flat, so there is no point in a second decimal. Repeated runs on one partition
mostly agree within 1%, but any change of a weight also gives a different partition. That
alone moves the time by about 2%, and by up to 4% for the acoustic-elastic curvilinear case.

## Element costs from `xscan_weights`

Weight of each element type (fluid = 10), 192 ranks on one node and one H100. The PML columns
are for one damped direction:

| Element type | CPU | CPU, PML Cartesian | CPU, PML curvilinear | GPU | GPU, PML Cartesian | GPU, PML curvilinear |
|---|---|---|---|---|---|---|
| Fluid | 10 | 14 | 29 | 10 | 18 | 32 |
| Viscoacoustic fluid | 18 | 22 | 37 | 26 | 34 | 48 |
| Elastic solid | 16 | 34 | 71 | 15 | 33 | 47 |
| Viscoelastic solid | 24 | as elastic | as elastic | 59 | as elastic | as elastic |
| Anisotropic elastic solid | 17 | 36 | 73 | 22 | 36 | 50 |
| Anisotropic viscoelastic solid | 28 | as elastic | as elastic | 64 | as elastic | as elastic |

## `xscan_weights` against full runs

Without attenuation and anisotropy (192 ranks; one H100):

| Value | CPU, suggested | CPU, tuned | GPU, suggested | GPU, best scanned |
|---|---|---|---|---|
| Solid weight (fluid 10) | 16 | 12 | 15 | 16 |
| PML factor, Cartesian, fluid | 1.4 | 1.5 | 1.8 | 1.5 |
| PML factor, Cartesian, solid | 2.1 | 1.5 | 2.2 | 1.5 |
| PML factor, curvilinear, fluid | 2.9 | 2.5 | 3.2 | not measured |
| PML factor, curvilinear, solid | 4.4 | 2 | 3.1 | 1.5 |

Used as they are, the suggested values make a step at most 4% slower than the tuned ones,
except for the solid values of the curvilinear CPU build, which cost about 9%. The solid
values tend to be too high on the CPU, so go lower there if you tune.

The program times kernels only. It leaves out field updates, communication and the sharing of
memory between ranks.

## Not covered

- Runge-Kutta updates every direction of a PML element, so its PML factors should be higher.
- Attenuation and anisotropy have element costs above, but no full runs.
- Porous elements were not measured. The cost of a gravity element is one product with the
  Poisson matrix, of which `xgasi` does many per step.
