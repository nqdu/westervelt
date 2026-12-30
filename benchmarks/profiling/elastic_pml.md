# Elastic PML profile on Ryzen 9 4900HS and RTX 2060 Max-Q

## Workload

Both cases use `xfwd_el` and one MPI rank. Start with two copies of
`EXAMPLES/solid_model/DATA` and turn off snapshots in both. Keep the original
32³ elements, two PML layers on all six faces, single precision, Newmark,
350 steps at dt = 0.07 and one displacement receiver. Of 32,768 solid elements,
10,816 are in the PML. The stock `cube2sph` example has a fluid layer, so
this comparison bends the solid model instead.

Build with GCC 13.3 and CUDA 12.5 on WSL2. The modules used here were
`module add miniforge3 cuda hdf5/serial`. Use separate build and executable
directories with `-DWSEM_ENABLE_GPU=ON -DWSEM_CUDA_ARCH=75` and
`-DWSEM_USE_CURVSYS=OFF` for Cartesian or `ON` for curvilinear.
For each case run `xmesh3D` and `xgen_database` from its own working directory.
For the curved case, enable the cube2sph block, keep the default radius
of 6371 km, and run `xcube2sph`. Supply longitude, latitude and positive
depth to `xtrans_src_rec` using `0 0 67.15` for the source and
`0.1915555 0 29.76` for the receiver. Run that conversion once.
Run `xfwd_el` and `xfwd_el --gpu_mode` separately, saving
`OUTPUT_FILES/seismograms_el.h5` after each.

## Solver timings

Baseline commit `a74cd1f`. Times are the solver's `time elapsed` for
`ElasticSolver::run()`, including seismograms and stability checks.
Mesh generation, initialization and finalization are outside this timer.
The uninstrumented runs used the same CUDA-enabled executable with and
without `--gpu_mode` for each geometry. The CPU times are single runs.
GPU times are medians of three runs alternating geometries after warmup.

| Geometry | CPU (1 rank) | GPU (1 device) | GPU range | CPU / GPU |
| --- | ---: | ---: | ---: | ---: |
| Cartesian | 55.836 s | 1.848 s | 1.836–1.858 s | 30.2× |
| Curved | 88.943 s | 2.847 s | 2.802–2.872 s | 31.2× |

For each geometry, concatenate the three HDF5 displacement traces at
station TA.A43 and compute `norm(gpu - cpu) / norm(cpu)` in float64.
The largest relative L2 errors over the three GPU trials were 4.76e-7
(Cartesian) and 4.80e-7 (curved). This comparison covers one receiver.

## Where the time goes

CPU percentages are exclusive Nsight Systems instruction samples from the
first through last sampled Newmark update in the original solver.
The shared displacement-gradient helper serves both regular and PML elements.
These separate profiling runs overlapped other work, so use the percentages
as approximate hotspot rankings.

| CPU function | Cartesian | Curved |
| --- | ---: | ---: |
| PML force from strain | 32.9% | 44.6% |
| PML strain | 12.7% | 19.6% |
| Shared displacement gradient | 18.4% | 12.3% |
| Regular element force | 17.6% | 11.6% |
| Regular element strain | 6.5% | 3.7% |
| Newmark updates | 5.4% | 3.3% |

Nsight Systems 2024.2 captured CUDA API calls but lacked device kernel
durations on this host. CUDA events around each launch on its own stream
gave the following mean times per step and shares of total kernel time,
excluding initialization. The two force kernels each ran 350 times.
These timings include instrumentation overhead.

| GPU kernels | Cartesian | Curved |
| --- | ---: | ---: |
| PML strain and force | 2.764 ms (51.1%) | 5.713 ms (68.5%) |
| Regular strain and force | 1.303 ms (24.1%) | 1.290 ms (15.5%) |
| Both Newmark updates | 0.862 ms (16.0%) | 0.864 ms (10.4%) |
| Inverse mass | 0.322 ms (6.0%) | 0.322 ms (3.9%) |

## Optimization opportunities

The CUDA kernel already differentiates six distinct symmetric stress
components in the curved case. The original CPU code evaluated all nine
entries. Reusing the off-diagonal derivatives cuts the number of calls to
`compute_dudxi_single` in the curved PML force stage from 27 to 18 per
element per step.

In an isolated comparison of the original and revised curved CPU force
routine, the median Newmark time fell from 9.32 to 7.35 µs per PML element
(21.1% less time). This used 1,024 PML elements with randomized geometry,
material and memory fields based on `tests/unit_tests/fused_force.cpp`,
ten batches of ten passes, alternating execution order. The force, M and
M RHS arrays matched bit for bit for both Newmark and RK on the test input.

The revised curved CPU solver completed 350 steps in **78.735 s**
(224.96 ms/step), down from 88.943 s (254.12 ms/step). This is an
11.5% time reduction in one before/after pair. All 1,050 displacement
samples matched the original CPU output bit for bit. The elastic and
fused-force CTest targets passed on host and device in both builds.

## GPU elastic PML direction mask

Both databases have PML on all six faces. Each element has three local
damping directions. Of 10,816 PML elements, 9,408 have one active direction,
1,344 have two and 64 have three. This leaves 62.1% of the direction blocks
identically zero.

The material database sets bit `l` if any entry of the direction's `Rtrans`
block is nonzero at any GLL point. Each block has one coefficient per point
in Cartesian coordinates and nine in curvilinear coordinates. The mask uses
one byte per PML element. The fused CUDA/HIP Newmark kernel skips inactive
N and M updates and keeps all derivatives, `Rsum` terms and strain writes.
Inactive N cannot contribute to strain. Inactive M starts at zero and has
zero forcing. RK and Metal continue to update every direction. The CPU kernel
skips the same updates since the port described in
[CPU elastic PML direction mask](#cpu-elastic-pml-direction-mask).

The comparison below isolates the mask. Both binaries already use shifted
Newmark histories. Solver times are medians of three uninstrumented runs
per binary on the 32³ cases, alternating the run order between rounds.
Kernel times are means of 350 CUDA event intervals from separate runs.

| Geometry | Fused PML per step, before → after | Kernel time saved | Solver, before → after | Solver time saved |
| --- | ---: | ---: | ---: | ---: |
| Cartesian | 1.907 → 1.269 ms | 33.5% | 1.554 → 1.327 s | 14.6% |
| Curvilinear | 4.437 → 2.275 ms | 48.7% | 2.418 → 1.672 s | 30.9% |

The maximum relative L2 difference from the CPU reference across the
six uninstrumented masked runs was 5.22e-7 for the three displacement
traces at the receiver. Both CUDA builds used 80 registers per thread
and zero bytes of local memory for the fused PML kernel.

The timings above predate moving mask generation into the database.
The current solver takes a read-only slice of `pml_mask`, `Rsum` and
`Rtrans` for its material. The mask optimization leaves the shifted
checkpoint layout unchanged. In both geometries,
the masked CUDA solver resumed a 12³ run at step 100 using checkpoints
written by either version. Over the remaining 80 steps, the relative L2
error against uninterrupted GPU traces stayed below 4.7e-7. The largest
checkpoint replay difference over 123 steps was 1.61e-7 of peak or less.

## CPU elastic PML direction mask

The CPU Newmark kernel now skips the N and M updates of the undamped directions, as the
CUDA/HIP kernel does. RK still updates every direction. `HostElasticPmlDirectionMask` in
`tests/unit_tests/fused_force.cpp` checks that the skipping kernel gives the same result.

The table isolates the mask: commit `4f1719d` against the next one, which adds it, on the
same mesh and partition. One Trillium node (EPYC 9655), 192 ranks, 1.94M elements, PML 5
elements thick, 300 Newmark steps, median of three runs in alternating order. The seismograms
are bit-identical. The last column adds the partition weights of
[docs/partition_weights.md](../../docs/partition_weights.md).

| Case | Before (ms/step) | Mask | Speedup | Mask and tuned weights | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Elastic, Cartesian PML | 65.0 | 62.4 | 1.04× | 58.2 | 1.12× |
| Elastic, curvilinear PML | 78.6 | 72.2 | 1.09× | 64.5 | 1.22× |
| Acoustic-elastic, Cartesian PML | 61.6 | 59.6 | 1.03× | 51.9 | 1.19× |
| Acoustic-elastic, curvilinear PML | 79.7 | 73.8 | 1.08× | 59.1 | 1.35× |

The mask saves more work than the step time shows. In the elastic curvilinear case the mean
time a rank spends computing falls by 26%, but the default weights now give the ranks with
PML elements too little work, so they wait for the others. The code before the mask was not
timed with tuned weights, so the last column is not the gain of the mask alone.
[cpu_compare](../cpu_compare/README.md) has the comparison with `a74cd1f`.

## CPU elastic PML fusion

Both versions in this comparison include the curved stress symmetry change
and the shifted Newmark histories. The baseline computes strain for a batch
of elements, then revisits the batch for force. The fused loop computes force
immediately after writing each element's strain. It preserves the strain
output and the scatter order at shared nodes.

The isolated test used the randomized isotropic case from
`tests/unit_tests/fused_force.cpp` enlarged to 2,048 PML elements. The old
and fused code ran on the same pinned logical CPU, alternating order each
round. Values are medians of 12 rounds of five passes after two warmup
rounds. After three calls from identical starting states, strain, force,
N, M and both RK derivatives matched bit for bit in each configuration.

| CPU PML strain and force | Two passes (µs/element) | Fused (µs/element) | Time saved |
| --- | ---: | ---: | ---: |
| Cartesian Newmark | 6.173 | 5.077 | 17.8% |
| Cartesian RK | 6.123 | 5.208 | 15.0% |
| Curved Newmark | 12.197 | 10.379 | 14.9% |
| Curved RK | 12.229 | 10.546 | 13.8% |

For the 350-step Newmark solver runs, Cartesian time fell from 50.398 s
to 47.868 s (5.0%) and curved time from 73.534 s to 67.023 s (8.9%).
All three displacement traces at the receiver matched bit for bit in
both geometries. Each solver timing is a single run pinned to CPU 4.
Some builds and tests ran concurrently, so these timings are indicative.
