# westervelt

[![build-and-test](https://github.com/nqdu/westervelt/actions/workflows/build-and-test.yml/badge.svg?branch=devel)](https://github.com/nqdu/westervelt/actions/workflows/build-and-test.yml)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

`westervelt` is an MPI-parallel spectral-element code that simulates wave propagation in
3-D. It handles acoustic (fluid), elastic and viscoelastic (solid), nonlinear acoustic
(Westervelt equation), heat-conduction, thermoelastic and elasto-gravity problems, and the
coupled fluid-solid versions of these. For most of the solvers it also computes adjoint
sensitivity kernels, which are the gradients you need for full-waveform inversion.

The *spectral-element method* (SEM) is a high-order finite-element method. The model is
divided into hexahedral (brick-shaped) elements. Inside each element the wavefield is
represented on a 5 x 5 x 5 grid of quadrature points (polynomial degree 4). There are
two types of element:

- **GLL elements** use Gauss-Lobatto-Legendre (GLL) points in all three directions.
  These are the ordinary elements: every element is a GLL element unless it is flagged
  as infinite.
- **GRL elements** (infinite elements) use GLL points in the two tangential directions
  and Gauss-Radau-Legendre (GRL) points in the radial direction. The Radau rule has no
  point at its free end, which is mapped to infinity, so these elements carry the
  gravity potential out to infinity. They form the outermost radial layer of a gravity
  mesh: every element that owns a face of the `fixed_gravity` surface (see
  `EXAMPLES/global_infinite_gravity`). Only the gravity solvers, `xfwd_grav0` and
  `xgasi`, use them; without that surface the mesh has no GRL elements.

The mesh must be *conforming*, meaning neighbouring elements share whole faces, but it
can be structured or unstructured. You can generate a layered mesh with the built-in
mesher or import one from an external mesher.

The code runs on CPUs, NVIDIA GPUs (CUDA) and Apple-silicon GPUs (Metal). It also
builds for AMD GPUs (HIP), but that backend is not yet validated. See
[Limitations](#limitations).

## Contents

- [Installation](#installation)
- [Building](#building)
- [Running a simulation](#running-a-simulation)
- [Executables](#executables)
- [Input files](#input-files)
- [Output files](#output-files)
- [Adjoint kernels](#adjoint-kernels)
- [Further documentation](#further-documentation)
- [Development / tests](#development--tests)
- [Limitations](#limitations)

## Installation

### Prerequisites

| Dependency | Version | Required |
|---|---|---|
| CMake | >= 3.25 | Yes |
| C++17 compiler (GCC, Intel, Clang) | | Yes |
| MPI (e.g. Open MPI, MPICH) | | Yes |
| HDF5 (serial or parallel) | | Yes |
| Git | | Yes (CMake downloads the third-party libraries with it) |
| CUDA Toolkit (NVIDIA) | | Only for an NVIDIA GPU build |
| ROCm with HIP and rocThrust (AMD) | | Only for an AMD GPU build |
| Xcode 26 with the Metal toolchain, macOS 26+ | | Only for an Apple-silicon GPU build |
| Python 3 with `numpy`, `scipy`, `h5py` (and `matplotlib` for plots) | | For the helper scripts (misfits, examples, attenuation fits) |

HDF5 can be a serial or a parallel (MPI) build. Either works.

**Ubuntu / Debian:**

```bash
sudo apt install cmake g++ git libopenmpi-dev openmpi-bin libhdf5-dev
```

`libhdf5-openmpi-dev` (parallel HDF5) works in place of `libhdf5-dev`.

**macOS (Homebrew):**

```bash
brew install cmake open-mpi hdf5-mpi
```

**GPU toolkits:** for an NVIDIA build, install the
[CUDA Toolkit](https://developer.nvidia.com/cuda-downloads). For an AMD build, install
[ROCm](https://rocm.docs.amd.com) with HIP and rocThrust. For an Apple-silicon build,
install Xcode 26 and then its Metal toolchain with
`xcodebuild -downloadComponent MetalToolchain`.

### Third-party libraries

The first `cmake` run downloads and builds these libraries into `external/`, so you do
not install them yourself:

| Library | Purpose |
|---|---|
| [mdspan](https://github.com/kokkos/mdspan) | Multi-dimensional array views |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | Reading the YAML input files |
| [fmt](https://github.com/fmtlib/fmt) | String formatting |
| [GKlib](https://github.com/KarypisLab/GKlib) + [METIS](https://github.com/KarypisLab/METIS) | Mesh partitioning |
| [googletest](https://github.com/google/googletest) | Unit tests (if `WSEM_BUILD_TESTING=ON`) |
| [metal-cpp](https://developer.apple.com/metal/cpp/) | Metal builds only |

They are built only once and survive `make clean`. To rebuild them, delete
`external/install/` (or all of `external/`) and run `cmake` again.

## Building

<a id="quick-start-cpu"></a>

### Quick start

One GPU-enabled build serves both CPU and GPU runs. Omit `--gpu_mode` to run the
solver on the CPU or add it to run on the GPU. The commands below build for
Cartesian meshes using CUDA, the default GPU backend.

```bash
git clone https://github.com/nqdu/westervelt.git
cd westervelt
cmake -S . -B build -DWSEM_ENABLE_GPU=ON
cmake --build build --parallel
```

The executables go in the repository's `bin/`. A CPU node running these binaries still
needs the linked runtime libraries, such as the shared CUDA runtime. For a CPU-only
build without a GPU toolkit, use `-DWSEM_ENABLE_GPU=OFF` in the configure command.

If you want to keep two builds side by side, configure the second with
`-B build_alt -DEXECUTABLE_OUTPUT_PATH="$PWD/build_alt/bin"` so it does not
overwrite the executables in `bin/`.

**Compile on the CPU type you run on.** The code is always built in Release mode with
`-march=native` (GCC, Clang) or `-xHost` (Intel), so the binaries are tuned to the
machine that compiles them. On a cluster, build on a compute node of the type you
will run on. `CMAKE_BUILD_TYPE` is ignored.

### Build options

Pass these options to `cmake` as `-D<OPTION>=<value>`.

| Option | Default | Description |
|---|---|---|
| `WSEM_USE_DOUBLE` | `OFF` | Double precision (default is single precision). |
| `WSEM_USE_LINEAR_ELEMENT` | `ON` | `ON`: 8-node (linear) element geometry. `OFF`: 27-node (quadratic) geometry, needed for curved meshes. |
| `WSEM_USE_CURVSYS` | `OFF` | Curvilinear build for a chunk of a sphere (see [mesh.md](docs/mesh.md#curvilinear-chunk-on-the-sphere-wsem_use_curvsyson)). Forces `WSEM_USE_LINEAR_ELEMENT=OFF`. |
| `WSEM_USE_UNROLL` | `ON` | Hand-unrolled loops, which help on some older CPUs. |
| `WSEM_ENABLE_GPU` | `OFF` | Enable GPU execution alongside CPU execution. Choose the backend with `WSEM_GPU_BACKEND`. |
| `WSEM_GPU_BACKEND` | `CUDA` | `CUDA` (NVIDIA), `HIP` (AMD) or `METAL` (Apple silicon, experimental). |
| `WSEM_CUDA_ARCH` | `native` | CUDA compute capability, e.g. `80` (A100) or `90` (H100). `native` means the GPU of the machine you configure on. |
| `WSEM_HIP_ARCH` | empty | AMD GPU architectures, e.g. `"gfx90a;gfx942"`. Empty or `native` means the GPUs of the machine you configure on. |
| `WSEM_HIP_WAVEFRONT` | `AUTO` | HIP warp (wavefront) size. `AUTO` derives it from `WSEM_HIP_ARCH`. `32` or `64` only checks that the architectures have that size. |
| `WSEM_ENABLE_GPU_AWARE` | `OFF` | Pass GPU memory to MPI directly. Requires a CUDA- or ROCm-aware MPI library and `WSEM_ENABLE_GPU=ON`. |
| `WSEM_METALCPP_DIR` | empty | Metal only: path to an existing metal-cpp. Empty means CMake clones it into `external/metal-cpp`. |
| `WSEM_METALCPP_TAG` | `release/metal-cpp_macOS26_iOS26` | Metal only: the metal-cpp branch or tag CMake clones. |
| `WSEM_BUILD_TESTING` | `ON` | Build the unit tests. |
| `WSEM_USE_BLAS` | `OFF` | Looks for a BLAS library. It currently has no effect. |
| `EXECUTABLE_OUTPUT_PATH` | `<repo>/bin` | Where the executables are written. |

### Build examples

Run the configure command for your chosen options from the repository root, then
build with `cmake --build build --parallel`.

```bash
# double precision
cmake -S . -B build -DWSEM_USE_DOUBLE=ON

# NVIDIA GPU (A100)
cmake -S . -B build -DWSEM_ENABLE_GPU=ON -DWSEM_CUDA_ARCH=80

# AMD GPU (MI250X and MI300)
cmake -S . -B build -DWSEM_ENABLE_GPU=ON -DWSEM_GPU_BACKEND=HIP -DWSEM_HIP_ARCH="gfx90a;gfx942"

# quadratic (27-node) elements, e.g. for an imported curved mesh
cmake -S . -B build -DWSEM_USE_LINEAR_ELEMENT=OFF

# curvilinear chunk of a sphere
cmake -S . -B build -DWSEM_USE_CURVSYS=ON -DWSEM_ENABLE_GPU=ON
```

For Apple silicon, the script `benchmarks/build_metal.sh` configures, builds and runs
the tests in one step:

```bash
bash benchmarks/build_metal.sh            # build directory build_metal/, binaries in build_metal/bin/
```

### GPU builds

All GPU backends are run the same way: add `--gpu_mode` to the solver command line.
Without that flag, a GPU build runs on the CPU.

**NVIDIA (CUDA).** This is the main GPU backend. Set `WSEM_CUDA_ARCH` to your GPU's
compute capability, or leave it at `native` and configure on a machine that has the
GPU.

**AMD (HIP).** This backend compiles but has never been run on an AMD GPU, so treat its
results as unvalidated. Some GPU operations depend on the *warp size*, which is the
number of threads that run in lock-step: 64 on most AMD datacenter GPUs and 32 on
Radeon GPUs. CMake works out the warp size from `WSEM_HIP_ARCH`, and one build supports
only one warp size:

| AMD GPU family | `WSEM_HIP_ARCH` | Warp size |
|---|---|---|
| GCN / Vega, CDNA (MI50/60, MI100, MI200, MI300, MI350) | `gfx8xx`, `gfx9xx`, e.g. `gfx906`, `gfx90a`, `gfx942`, `gfx950` | 64 |
| RDNA 1-4 (Radeon) | `gfx10xx`, `gfx11xx`, `gfx12xx`, e.g. `gfx1030`, `gfx1100`, `gfx1201` | 32 |

- CMake refuses a list that mixes the two families (e.g. `gfx90a;gfx1100`). Build each
  family separately.
- Generic targets (`gfx9-generic`, ...) are not accepted.
- With `WSEM_HIP_ARCH` empty or `native`, configure on a node that has the target GPU,
  or give the list explicitly.
- At start-up, a GPU run stops with a message if the GPU is not one the build was
  compiled for.

If your HIP compiler comes from a different installation than your host compiler, MPI
and HDF5, see `benchmarks/build_hip.sh` for the extra CMake flags this needs
(`CMAKE_HIP_COMPILER`, `CMAKE_HIP_FLAGS`, `CMAKE_PREFIX_PATH`, ...). Its paths are
specific to one cluster, so adapt them to your system.

**Apple silicon (Metal).** This backend is experimental. It needs macOS 26 or later on
an M-series Mac, and Xcode 26 with the Metal toolchain. It supports single precision and
runs of `xfwd_ac`, `xfwd_el`, `xasi` and `xwestervelt`, forward and adjoint (`--adjoint`).
The build writes `wsem.metallib`
(the compiled GPU kernels) next to the executables. Keep it there, or point the
environment variable `WSEM_METALLIB` at it.

## Running a simulation

### The run directory

Every run happens in its own directory, which the programs treat as their working
directory:

```text
my_run/
  DATA/          inputs: mesh.yaml, config.yaml, source.in, receivers.in, and
                 any interface and model files they refer to
  MESH/          only for an imported mesh: the external_*.dat files
  BC_FIELD/      only for boundaries driven by prescribed time series
  OUTPUT_FILES/  written by the programs
```

The [examples](docs/example.md) are complete run directories that you can copy as a
starting point.

### The workflow

Use executables from the same build throughout the workflow. For the Cartesian
solid example, run these commands from the repository root and choose **one**
of the two solver commands.

```bash
cd EXAMPLES/solid_model
mkdir -p OUTPUT_FILES
mpirun -np 4 ../../bin/xmesh3D
mpirun -np 4 ../../bin/xgen_database

# Choose one
mpirun -np 4 ../../bin/xfwd_el               # CPU
mpirun -np 4 ../../bin/xfwd_el --gpu_mode    # GPU
```

1. `xmesh3D` reads `DATA/mesh.yaml`, builds the mesh, splits it into one part per MPI
   rank, and writes `OUTPUT_FILES/mesh.h5`.
2. `xgen_database` reads the material section of `DATA/config.yaml`, puts the material
   model on the mesh, and writes `OUTPUT_FILES/database.h5`.
3. The solver reads `DATA/config.yaml`, the sources and the receivers, runs the
   simulation, and writes seismograms and snapshots to `OUTPUT_FILES/`. Choose the
   solver that matches the physics of your mesh (see [Solvers](#solvers)).

**Use the same number of MPI ranks for every step.** The mesh is partitioned for the
rank count of `xmesh3D`, so if you change the rank count, rerun all the steps.

For a curvilinear run, use the same `WSEM_USE_CURVSYS=ON` build for every step and
run `xcube2sph` between steps 2 and 3. See the
[curvilinear workflow](docs/mesh.md#curvilinear-chunk-on-the-sphere-wsem_use_curvsyson).

### Solver command-line flags

| Flag | Meaning |
|---|---|
| `--gpu_mode` | Run on the GPU (GPU build only). |
| `--adjoint` | Compute sensitivity kernels instead of a forward run (see [Adjoint kernels](#adjoint-kernels)). |
| `-h`, `--help` | Print the usage. |

## Executables

### Mesh and model

| Program | What it does |
|---|---|
| `xmesh3D` | Builds the mesh from `DATA/mesh.yaml` (internal mesher or imported mesh) and partitions it. |
| `xgen_database` | Puts the material model on the mesh (`OUTPUT_FILES/database.h5`). |
| `xcube2sph` | Curvilinear builds only: bends the box-shaped mesh onto a chunk of the sphere. |
| `xtrans_src_rec` | Curvilinear builds only: converts geographic source and receiver positions to the mesh's frame. |
| `xscan_weights` | Times one element of each type on this machine and suggests the partition weights for `mesh.yaml` ([partition_weights.md](docs/partition_weights.md#a-quick-estimate-xscan_weights)). |

### Solvers

Pick the solver that matches the materials in `DATA/mesh.yaml`.

| Program | Physics | `--adjoint` |
|---|---|---|
| `xfwd_el` | Elastic solid: isotropic or anisotropic, optionally viscoelastic | yes |
| `xfwd_ac` | Acoustic fluid: optionally viscoacoustic, with constant Q or a power-law attenuation | yes |
| `xwestervelt` | Nonlinear acoustics: the Westervelt equation in pressure form ([theory](docs/theory/Westervelt.pdf)) | yes |
| `xasi` | Acoustic-solid interaction (ASI): coupled fluid and solid | yes |
| `xgasi` | ASI with self-gravity and rotation (GASI, [theory](docs/theory/Elasto_Gravity.pdf)) | yes |
| `xtasi` | Thermo-acoustic-solid interaction (TASI, [theory](docs/theory/heat.pdf)), implicit time stepping | yes |
| `xfwd_heat` | Heat conduction | no |
| `xfwd_grav0` | Reference gravity field only: one Poisson solve, whose result `xgasi` reads | no |

### Post-processing

| Program | What it does |
|---|---|
| `xcreate_slice` | Finds where a list of points (a slice or profile) lies in the mesh. |
| `xinterp_slice` | Interpolates a snapshot or kernel file onto those points. |

The two are used together. Run them with the same number of ranks as the mesh:

```bash
# profile.txt: one "x y z" point per line
mpirun -np 4 ./bin/xcreate_slice OUTPUT_FILES/mesh.h5 profile.txt          # -> profile.txt.out.bin
mpirun -np 4 ./bin/xinterp_slice OUTPUT_FILES/snap_it00000400.h5 profile.txt.out.bin displ_z   # -> displ_z.out
```

The `step1_*` and `step2_*` scripts of the examples show the full recipe, including
plotting.

## Input files

### `DATA/mesh.yaml`: the mesh

This file describes the geometry, the material regions and the absorbing boundaries.
Its format, the interface files and the imported-mesh files are documented in
[docs/mesh.md](docs/mesh.md).

### `DATA/config.yaml`: models and simulation parameters

This file holds both the material model (read by `xgen_database`) and the simulation
parameters (read by the solver). Every example has a complete, commented one;
`EXAMPLES/solid_model/DATA/config.yaml` is a good template. The blocks are:

| Block | Contents | Documented in |
|---|---|---|
| `materials` | Material model of each mesh region, absorbing-layer parameters (`pml`, `sponge`), attenuation | [mesh.md](docs/mesh.md#building-the-material-database) |
| `scaling` | Units used for non-dimensionalisation | [mesh.md](docs/mesh.md#units-and-scaling) |
| `simulation` | Time step, number of steps, time scheme | below |
| `source`, `receivers` | Source and receiver files | below |
| `seismograms` | Which fields are recorded at the receivers | below |
| `snapshots` | Wavefield snapshots | below |
| `adjoint` | What the forward run saves for the adjoint run | [adjoint.md](docs/adjoint.md#saving-the-forward-run) |
| `heat` | Which materials the heat equation runs over (`xfwd_heat`, `xtasi`) | [mesh.md](docs/mesh.md#heat-models) |
| `gravity` | Self-gravity (`xgasi`, `xfwd_grav0`) | below |
| `cube2sph` | Position of a curvilinear chunk on the sphere | [mesh.md](docs/mesh.md#the-transform-xcube2sph) |

The most-used keys:

| Key | Meaning |
|---|---|
| `simulation.dt` | Time step, in physical time units. |
| `simulation.nstep` | Number of time steps. |
| `simulation.time_scheme` | `Newmark` (explicit, the usual choice), `RK` (low-storage Runge-Kutta, coefficients in `simulation.RK`), `NewmarkImplicit` (required by `xtasi`), or `CrankNicolson` (`xfwd_heat`). |
| `simulation.RK` | `stages`, `alpha`, `beta`, `gamma`: Runge-Kutta coefficients, used with `time_scheme: RK`. The examples carry the standard 6-stage scheme. |
| `simulation.stability_check_interval` | Check for blow-up and print progress every this many steps. |
| `simulation.print_source_time_func` | Required (`true` or `false`), but it currently has no effect. |
| `simulation.it_begin`, `simulation.save_restart` | Optional. Split a long run into several jobs (see [example.md](docs/example.md#long-runs-in-several-jobs)). |
| `simulation.boundary_conditions.nt_dump` | Number of steps of prescribed boundary data read at a time (memory versus I/O, see [mesh.md](docs/mesh.md#boundary-field-files)). |
| `simulation.boundary_conditions.disabled_bcs` | Optional. List of boundary surfaces to ignore. |
| `simulation.rotation` | Optional. Rotation vector `[Ox, Oy, Oz]` in rad/s (`xgasi`). |
| `source.format`, `source.filename` | `ascii` or `h5`, and the file name in `DATA/`. |
| `source.use_external_stf`, `source.stf_file` | Read the source time functions from an HDF5 file in `DATA/` instead of using the built-in wavelets. |
| `source.nt_chunk` | Optional. Keep only this many steps of the source time functions in memory at a time; 0 (default) keeps the whole run. |
| `receivers.format`, `receivers.filename` | `ascii` (the only format implemented), and the file name in `DATA/`. |
| `seismograms.format` | `h5` or `bin`. |
| `seismograms.nt_chunk` | Optional. Write seismograms in chunks of this many steps; 0 (default) holds the whole record in memory. |
| `seismograms.fields` | `displacement`, `velocity`, `acceleration`, `strain`, `pressure`: `true` or `false` each. |
| `snapshots.enabled`, `snapshots.interval` | Write a snapshot every `interval` steps. |
| `snapshots.save_type` | `h5` (the field at every GLL point, which `xinterp_slice` reads) or `vtk` (a `.vtkhdf` file, which ParaView reads). |
| `snapshots.high_resolution` | `vtk` only. `true` writes 27-point (triquadratic) cells; `false` writes the 8 element corners. |
| `snapshots.fields` | Any of `displ_x/y/z`, `veloc_x/y/z`, `accel_x/y/z`, `displ_norm`, `veloc_norm`, `accel_norm`, `pressure`, `strain_xx` ... `strain_zy`. |
| `gravity.enabled` | Turn on self-gravity (default `false`). |
| `gravity.solve_tolerance`, `gravity.max_iterations` | Convergence controls of the gravity solve (defaults `1e-8` and the number of unknowns). |
| `gravity.fixed_surface` | Boundary surface where the gravity potential is set to zero (default `fixed_gravity`). |
| `gravity.reference_file` | Base name of the reference gravity field that `xfwd_grav0` writes and `xgasi` reads (default `gravity_field`). `xgasi` refuses a file written by a version before 2026-12-20, whose reference pressure was computed differently: rerun `xfwd_grav0`. |

Some example decks also contain `green_db`, `node_local_io`, `adjoint.adj_sources` or
`cube2sph.enabled`. The code does not read these keys.

### `DATA/source.in`: sources

An ASCII file. Lines starting with `#` and blank lines are skipped, and anything after
the values on a line is ignored, so you can comment each line. The first value is the
number of sources, followed by one block per source:

```text
1                  # number of sources
0.0 0.0 -67.15     # x y z, in the mesh's length unit
0.4                # f0, dominant frequency (Hz)
0.0                # time shift (s)
1.0e5              # amplitude factor
1                  # source type: 0 pressure, 1 force, 2 moment tensor, 3 heat
0.0 0.0 1.0        # type-specific values, see below
2                  # wavelet: 0 Heaviside (smoothed step), 1 Gaussian, 2 Gaussian derivative, 3 Ricker
```

| Source type | Type-specific line | How the amplitude factor applies |
|---|---|---|
| 0, pressure | `p` | multiplies `p` |
| 1, force | `fx fy fz` | the vector is normalised, then scaled by the factor |
| 2, moment tensor | `Mxx Myy Mzz Myz Mxz Mxy` | multiplies every component |
| 3, heat | `Q`, the heat injection rate (W) | multiplies `Q` |

Note the moment-tensor order. Some example files carry a comment listing a different
order, but the code reads `Mxx Myy Mzz Myz Mxz Mxy`.

With `source.format: h5`, the file holds an attribute `nevts` and one group per source
(`0/`, `1/`, ...) with the attributes `xs ys zs f0 timeshift factor type
wavelet_type`, plus `fx fy fz`, `Mxx Mxy Mxz Myy Myz Mzz`, `pressure` or `heat_rate`
depending on `type`.

**External source time functions.** With `source.use_external_stf: true`, the
wavelet is read from the HDF5 file `DATA/<stf_file>`. That file holds one dataset per
source, named `0`, `1`, ..., of shape `(nt, 3)`. Sample `i` is at time `i * dt`. The
file needs at least `nstep` samples (`it_begin + nstep` for a
[split run](docs/example.md#long-runs-in-several-jobs)).

### `DATA/receivers.in`: receivers

```text
2                          # number of receivers
TA A43  21.3 0.0 -29.76    # network station x y z
TA A44  31.3 0.0 -29.76
```

Seismograms are named `NET.STA` after the first two columns.

For a curvilinear run, the source and receiver files hold longitude, latitude and
depth instead (see [mesh.md](docs/mesh.md#sources-and-receivers)).

### Units

Give every length in one physical unit: mesh bounds, interfaces, tomography files,
sources and receivers. Give times (`dt`, `f0`, time shifts) in seconds. The code
non-dimensionalises internally with the factors in `mesh.yaml` (`grid.scaling_length`)
and `config.yaml` (`scaling`). With all of these set to 1, the solver works in your units
directly. See [mesh.md](docs/mesh.md#units-and-scaling).

## Output files

Everything is written to `OUTPUT_FILES/`.

| File | Written by | Contents |
|---|---|---|
| `mesh.h5` | `xmesh3D` | The partitioned mesh: coordinates, connectivity, boundary and coupling surfaces. |
| `database.h5` | `xgen_database` | The material model at every GLL point, plus attenuation and absorbing-layer arrays. |
| `seismograms_el.{h5,bin}` | solid solvers | Solid receivers: datasets `NET.STA.BHX.semd` (displacement), `.semv` (velocity), `.sema` (acceleration), `NET.STA.BHXY.sem.strain` (strain). |
| `seismograms_ac.{h5,bin}` | fluid solvers | Fluid receivers: `NET.STA.BXP.semp` (pressure). |
| `seismograms_heat.h5` | `xfwd_heat`, `xtasi` | Temperature records. |
| `seismograms_wv.{h5,bin}` | `xwestervelt` | Pressure records (see [example.md](docs/example.md#the-westervelt-solver-xwestervelt)). |
| `snap_it<step>.{h5,vtkhdf}` | solvers | Snapshots, named by the 8-digit time step. |
| `frechet.h5` | `--adjoint` runs | Sensitivity kernels (see [adjoint.md](docs/adjoint.md#the-kernel-file)). |
| `RESTART/` | split runs | Restart files (see [example.md](docs/example.md#long-runs-in-several-jobs)). |

The h5 seismogram files store the time step and the start time as the attributes
`header/delta` and `header/t0`.

## Adjoint kernels

A *sensitivity kernel* tells you how a misfit between synthetic and observed seismograms
changes when the model changes at each point. Computing kernels takes three steps:

```bash
mpirun -np 4 ./bin/xfwd_el                       # 1. forward run that saves its state
python3 tests/adjoint_fd/misfit.py --type cc \
    --syn OUTPUT_FILES/seismograms_el.h5 \
    --obs OBS/seismograms_el.h5                  # 2. misfit and adjoint sources
mpirun -np 4 ./bin/xfwd_el --adjoint             # 3. adjoint run -> OUTPUT_FILES/frechet.h5
```

Step 1 needs `adjoint.save_state.type: checkpointing` (or another save mode) in
`config.yaml`. [docs/adjoint.md](docs/adjoint.md) covers the whole workflow, the
misfits, the save modes and the kernel file. `EXAMPLES/adjoint/` has three complete
cases.

## Further documentation

| Document | Contents |
|---|---|
| [docs/mesh.md](docs/mesh.md) | Mesh, material-model, attenuation and boundary-condition file formats; curvilinear meshes. |
| [docs/partition_weights.md](docs/partition_weights.md) | Balancing the work between MPI ranks: recommended partition weights and how to tune them. |
| [docs/example.md](docs/example.md) | Tour of the example run directories; long runs in several jobs; the Westervelt solver. |
| [docs/adjoint.md](docs/adjoint.md) | Sensitivity kernels: workflow, misfits, save modes, per-solver notes. |
| [docs/theory/CPML.pdf](docs/theory/CPML.pdf) | Absorbing layers (PML), attenuation, time schemes. |
| [docs/theory/Westervelt.pdf](docs/theory/Westervelt.pdf) | Westervelt equation and power-law attenuation. |
| [docs/theory/heat.pdf](docs/theory/heat.pdf) | Heat conduction and thermo-acoustic-solid coupling. |
| [docs/theory/Elasto_Gravity.pdf](docs/theory/Elasto_Gravity.pdf) | Elasto-gravity (GASI). |
| [docs/theory/Boundary_kernel.pdf](docs/theory/Boundary_kernel.pdf) | Kernels and interface (boundary) kernels. |

## Development / tests

Build with `-DWSEM_BUILD_TESTING=ON` (the default), then:

```bash
cd build
make -j$(nproc)
make test-host      # every test that runs on the CPU
make test-device    # the GPU tests; needs a -DWSEM_ENABLE_GPU=ON build and a GPU
```

The adjoint kernels are checked against finite differences by `tests/adjoint_fd/run.sh`
(see [adjoint.md](docs/adjoint.md#checking-kernels-against-finite-differences)).

Continuous integration builds the CPU, CUDA, HIP and Metal versions and runs the CPU
tests for each. A build fails if the compiler or linker emits a warning in the
project's own sources.

## Limitations

- **Meshes:** conforming hexahedral meshes only. The internal mesher makes layered
  structured meshes without element doubling (`layers.enable_doubling` must be `false`).
  Other meshes must be imported.
- **Poroelastic materials** (mesh material type 2) are not implemented: `xgen_database`
  stops if the mesh contains one.
- **Westervelt solver:** `xwestervelt` runs on fluid-only meshes. It has no fluid-solid
  coupling and no wavefield-injection (`discontinuity`) surfaces.
- **Boundary conditions:** a `robin` surface is accepted by the mesher, but no solver
  applies a condition on it.
- **Adjoint restrictions:**
  - `xgasi --adjoint` needs Newmark time stepping, the `checkpointing` or `subsample`
    save mode, and a fluid without attenuation.
  - The `backward` save mode needs Newmark and no attenuation, and is not available for
    `xtasi`, `xgasi` or `xwestervelt`.
  - `xwestervelt --adjoint` does not support a constant-Q fluid.
  - `xfwd_ac`/`xasi` kernels of a power-law fluid are not implemented.
  - TASI kernels do not support anisotropic solids.
  - The interface kernels exist for `xfwd_el` and `xasi` only.
- **HIP (AMD GPUs):** the backend compiles and its CPU tests pass, but it has never been
  run on an AMD GPU, so treat its results as unvalidated. One build has one warp size:
  CMake refuses a `WSEM_HIP_ARCH` list that mixes wave64 (gfx8/gfx9, including CDNA)
  and wave32 (RDNA, gfx10-12) families. Generic targets (`gfx9-generic`, ...) are not
  accepted.
- **Metal (Apple silicon):** experimental. Needs macOS 26+ and Xcode 26 with the Metal
  toolchain. Single precision only. The acoustic, elastic and fluid-solid (ASI) solvers,
  with PML and attenuation, and the Westervelt solver are ported, forward and adjoint
  (`--adjoint`, including interface kernels). TASI, GASI, the heat solver and the gravity
  (Krylov) solvers stop with an error message at start-up. It has been tested on an
  Apple-silicon Mac, and CI builds it and runs its GPU tests on a hosted macOS virtual
  machine.
- **GPU reproducibility:** GPU results are not bit-for-bit reproducible from run to run,
  because GPU threads add into shared sums (floating-point atomics) in a varying order.
  The differences are at round-off level.
- **GPU-aware MPI:** `WSEM_ENABLE_GPU_AWARE=ON` assumes that your MPI library is CUDA- or
  ROCm-aware. The code does not check this at run time, so making sure it is aware is
  your responsibility.
- **`WSEM_USE_BLAS`** currently has no effect.
- **`WSEM_USE_CURVSYS=ON`** forces quadratic elements (`WSEM_USE_LINEAR_ELEMENT=OFF`).
- **Build type:** the code is always built in Release mode with `-march=native`, so
  binaries may not run on a CPU older than the one that compiled them.
- **Receivers** can only be read from an ASCII file (`receivers.format: ascii`).

## License

This project is licensed under the [Apache License, Version 2.0](LICENSE). The
third-party libraries in `external/` keep their own licenses.
