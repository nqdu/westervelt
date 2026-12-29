# Acoustic PML profile

The comparison uses `EXAMPLES/fluid_model` with 350 Newmark steps at
dt = 0.14, a 32³ mesh, snapshots disabled, one MPI rank and one displacement
receiver. The top remains free. Two PML layers on the other five faces
give 9,248 absorbing elements. Of those, 8,288 have one active direction,
928 have two and 32 have three.

The curvilinear case uses the same water model, a 6371 km sphere centered
at zero latitude and longitude, and `xcube2sph` after `xgen_database`.
Source and receiver coordinates in the spherical case use the same
conversion as the [elastic profile](elastic_pml.md).
Both builds use single precision, NGLL = 5, GCC and CUDA 12.5 on WSL2.
The modules were loaded with `module add miniforge3 cuda hdf5/serial`.

## What changed

The CPU computes displacement and force consecutively for each PML element.
The GPU already fused those stages. Both now store shifted Newmark histories
and skip inactive memory updates. The material database writes one byte
per absorbing element to `pml_mask`. Each solver takes read-only views of
its range of `pml_mask`, `Rsum` and `Rtrans`. The timing comparison includes
all of these changes together.

## CPU results

Each value is one 350-step run pinned to logical CPU 4 on a Ryzen 9 4900HS.
The baseline was repeated after the builds finished to avoid contention.
Both binaries used the same database and the same solver timer.

| Geometry | Before | After | Solver time saved |
| --- | ---: | ---: | ---: |
| Cartesian | 33.744 s | 25.843 s | 23.4% |
| Curvilinear | 68.058 s | 33.189 s | 51.2% |

## CUDA results

The RTX 2060 Max-Q solver times are medians of three uninstrumented runs
per binary, alternating geometries. The solver timer excludes initialization.
The fused PML timings are means of 350 CUDA event intervals measured in
separate runs.

| Geometry | PML kernel per step, before → after | Kernel time saved | Solver, before → after | Solver time saved |
| --- | ---: | ---: | ---: | ---: |
| Cartesian | 1.155 → 0.637 ms | 44.8% | 0.877 → 0.702 s | 20.0% |
| Curvilinear | 2.287 → 1.187 ms | 48.1% | 1.267 → 0.885 s | 30.1% |

## Checks

All 1,050 CPU receiver samples matched the previous solver bit for bit in
each geometry. The maximum relative L2 difference from that CPU reference
over the six CUDA runs was 9.77e-6. The previous CUDA solver reached 9.85e-6.

The stored masks matched an independent scan of the transform coefficients
in both geometries and on a two-rank mixed fluid–solid mesh. In that mixed
case, one rank contained only solid elements and the other contained both
materials. CPU receiver traces for both materials matched the previous
solver exactly. The CUDA traces differed from the CPU reference by less
than 4e-7 in relative L2 norm.

On 12³ meshes, CPU runs with and without a stored mask matched exactly.
The 95-step RK traces also matched the previous CPU solver exactly.
Newmark restart at step 100 matched uninterrupted 180-step runs exactly
on CPU and within 1.22e-6 relative L2 on CUDA for the final 80 steps.
The new solver rejected the older Newmark PML restart layout in both cases.
