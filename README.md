# Westervelt
Westervelt simulates (nonlinear) acoustic, viscoelastic, heat, elastogravity and their coupled wave propagation in any type of conforming mesh of hexahedra (structured & unstructured).

Wave equation solver using the spectral element method with mdspan-based data structures.

## Prerequisites

| Dependency | Version | Required |
|---|---|---|
| CMake | >= 3.25 | Yes |
| C++17 compiler (GCC, Intel, Clang) | | Yes |
| MPI | | Yes |
| HDF5 (serial) | | Yes |
| Git | | Yes |
| CUDA Toolkit (NVIDIA) or ROCm with HIP and rocThrust (AMD) | | Only if `WSEM_ENABLE_GPU=ON` |
| BLAS | | Only if `WSEM_USE_BLAS=ON` |

### Ubuntu/Debian

```bash
sudo apt install cmake g++ libopenmpi-dev libhdf5-dev git
```

`libhdf5-dev` is the serial HDF5, which is what the code uses: rank 0 does the
file I/O and the other ranks send it their data over MPI. A parallel HDF5 build
is not needed.

For GPU support, also install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads)
(NVIDIA GPUs) or [ROCm](https://rocm.docs.amd.com) with HIP and rocThrust (AMD
GPUs); see [GPU backends](#gpu-backends-cuda-and-hip).

## Quick Start

```bash
git clone <this-repo-url>
cd westervelt-mdspan
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

Executables are placed in the `bin/` directory at the project root. A second
build tree with different options (e.g. a GPU build beside the CPU one) should
write elsewhere, with `-DEXECUTABLE_OUTPUT_PATH=$PWD/bin`; otherwise the two
overwrite each other's binaries.

## Build Options

| Option | Default | Description |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `RELEASE` | Release or Debug build type |
| `WSEM_GPU_BACKEND` | `CUDA` | GPU backend: `CUDA` (NVIDIA), `HIP` (AMD) or `METAL` (Apple silicon, experimental) |
| `WSEM_CUDA_ARCH` | `native` | CUDA compute architecture, e.g. `90` for H100 |
| `WSEM_HIP_ARCH` | empty | AMD GPU architectures, e.g. `gfx90a;gfx942`; empty or `native` = the GPUs of the configuring machine |
| `WSEM_HIP_WAVEFRONT` | `AUTO` | HIP warp (wavefront) size: `AUTO` takes it from `WSEM_HIP_ARCH`; `32`/`64` only require that size |
| `WSEM_METALCPP_DIR` | empty | METAL: an existing metal-cpp; empty = cloned into `external/metal-cpp` |
| `WSEM_METALCPP_TAG` | `release/metal-cpp_macOS26_iOS26` | METAL: metal-cpp branch/tag cloned when `WSEM_METALCPP_DIR` is empty |
| `WSEM_USE_DOUBLE` | `OFF` | Enable double precision |
| `WSEM_USE_BLAS` | `OFF` | Locate a BLAS library (currently no code calls BLAS, so this has no effect) |
| `WSEM_USE_UNROLL` | `ON` | Enable loop unrolling for older CPUs |
| `WSEM_USE_CURVSYS` | `OFF` | Enable curvilinear coordinate system; forces `WSEM_USE_LINEAR_ELEMENT=OFF` |
| `WSEM_ENABLE_GPU` | `OFF` | Enable GPU acceleration (backend chosen by `WSEM_GPU_BACKEND`) |
| `WSEM_ENABLE_GPU_AWARE` | `OFF` | Enable GPU-aware MPI (CUDA- or ROCm-aware; requires `WSEM_ENABLE_GPU=ON`) |
| `WSEM_BUILD_TESTING` | `ON` | Build unit tests |
| `WSEM_USE_LINEAR_ELEMENT` | `ON` | Use linear (8-node) elements; `OFF` = quadratic (27-node) |

Every option carries the `WSEM_` prefix.

### Examples

**Double-precision build:**
```bash
cmake .. -DWSEM_USE_DOUBLE=ON
```

**GPU-accelerated build (NVIDIA, CUDA):**
```bash
cmake .. -DWSEM_ENABLE_GPU=ON -DWSEM_CUDA_ARCH=80
```

**GPU-accelerated build (AMD, HIP):**
```bash
cmake .. -DWSEM_ENABLE_GPU=ON -DWSEM_GPU_BACKEND=HIP -DWSEM_HIP_ARCH="gfx90a;gfx942"
```

**GPU-accelerated build (Apple silicon, Metal; experimental, see below):**
```bash
bash benchmarks/build_metal.sh            # configure + build + host and device tests
```

**Curvilinear mesh with quadratic elements:**
```bash
cmake .. -DWSEM_USE_CURVSYS=ON
```

### GPU backends (CUDA and HIP)

The same GPU code builds for NVIDIA GPUs (CUDA) and AMD GPUs (HIP); only
`WSEM_GPU_BACKEND` changes. Run either with `--gpu_mode`.

**HIP status: compiled, never run.** The HIP backend compiles and links for
AMD GPUs, and its CPU tests pass, but it has not yet been run on an AMD GPU.
Treat results from an AMD run as unvalidated until the device tests
(`make test-device`) and the examples have been checked there.

**Architectures and warp size.** The GPU reductions depend on the warp
(wavefront) size, which CMake derives from `WSEM_HIP_ARCH` and compiles in:

| AMD GPU family | `WSEM_HIP_ARCH` | Warp size |
|---|---|---|
| GCN / Vega, CDNA (MI50/60, MI100, MI200, MI300, MI350) | `gfx8xx`, `gfx9xx`, e.g. `gfx906`, `gfx90a`, `gfx942`, `gfx950` | 64 |
| RDNA 1-4 (Radeon) | `gfx10xx`, `gfx11xx`, `gfx12xx`, e.g. `gfx1030`, `gfx1100`, `gfx1201` | 32 |

One build has one warp size, so a list mixing the two families (e.g.
`gfx90a;gfx1100`) is refused: build each family separately. HIP's headers (6.4) do
not allow RDNA to be built with a warp size of 64. Generic targets
(`gfx9-generic`, ...) are not accepted.

With `WSEM_HIP_ARCH` empty or `native`, CMake asks `amdgpu-arch` for the GPUs of
the machine it runs on, so configure on a node that has the target GPU, or give
the list explicitly. At start-up, a GPU run stops with a message if the GPU's
architecture is not one the build was compiled for. NVIDIA GPUs always have a
warp size of 32.

`benchmarks/build_hip.sh` is the HIP build recipe of the development cluster
(Alliance CVMFS software stack). It shows the CMake flags needed when the HIP
compiler and the host compiler, MPI and HDF5 come from different installs.

**Metal status: written and checked on Linux, not yet validated on a Mac** (the
macOS CI job builds it; see [Running Tests](#running-tests)). The Metal
backend (macOS 26+, Apple silicon, single precision, forward simulations only)
has its kernels in `src/kernels/metal/*.metal` (MSL, compiled into
`wsem.metallib` next to the executables) and its host side on
[metal-cpp](https://developer.apple.com/metal/cpp/), which CMake clones on the
first configure. It needs Xcode 26 with the Metal toolchain
(`xcodebuild -downloadComponent MetalToolchain`); `benchmarks/build_metal.sh`
builds and runs the tests. Ported: the acoustic, elastic and fluid-solid forward
solvers with PML and attenuation. Adjoint runs, TASI, GASI, the heat solver,
the Krylov (gravity) solvers and the Westervelt solver stop at start-up or at
their first unported kernel with a message.

## External Dependencies

Third-party libraries are automatically cloned and built on first configure into `external/`:

| Library | Purpose |
|---|---|
| [mdspan](https://github.com/kokkos/mdspan) | Multi-dimensional array views |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | YAML configuration parsing |
| [fmt](https://github.com/fmtlib/fmt) | String formatting |
| [GKlib](https://github.com/KarypisLab/GKlib) + [METIS](https://github.com/KarypisLab/METIS) | Mesh partitioning |
| [googletest](https://github.com/google/googletest) | Unit testing (if `WSEM_BUILD_TESTING=ON`) |

These are built once and survive `make clean`. To rebuild from scratch, remove `external/install/` (or the entire `external/` directory and reconfigure).

## Running Tests

```bash
cd build
cmake .. -DWSEM_BUILD_TESTING=ON
make -j$(nproc)
make test-host      # every test that runs on the CPU
make test-device    # the GPU tests, only in a -DWSEM_ENABLE_GPU=ON build, needs a GPU
```

A gtest suite whose name ends in `Device` is a GPU test: `test-host` leaves it out
and `test-device` runs only those suites. CI (`.github/workflows/build-and-test.yml`)
builds the CPU, CUDA and HIP backends on Linux and the Metal backend on a macOS 26
runner, and runs `test-host` for each, since the runners have no usable GPU. The
Metal job also runs the Metal device suites, informational only (they do not fail
the job): the macOS runner is a virtual machine whose Metal device may be missing
or limited. Every CI job also fails on a compiler or linker warning from the
project's own sources (`src/`, `include/`, `tests/`, `benchmarks/`; third-party
code under `external/` is not checked), so keep the build warning-free with GCC,
Clang/AppleClang, nvcc and hipcc.

## Executables

Mesh and model:

| Binary | Description |
|---|---|
| `xmesh3D` | Generate mesh from input parameters |
| `xgen_database` | Generate material database from input model |
| `xcube2sph` | Transform cube data to spherical coordinates |
| `xtrans_src_rec` | Transform source/receiver coordinates |

Solvers (pick the one that matches the physics of `DATA/mesh.yaml`):

| Binary | Physics | `--adjoint` |
|---|---|---|
| `xfwd_el` | elastic (viscoelastic, anisotropic) | yes |
| `xfwd_ac` | acoustic (viscoacoustic, constant-Q or power-law fluid) | yes |
| `xwestervelt` | nonlinear acoustic, Westervelt equation in pressure form (`docs/theory/Westervelt.pdf`) | yes |
| `xasi` | acoustic-solid interaction (ASI), fluid and solid coupled | yes |
| `xgasi` | ASI with self-gravity and rotation (GASI, `docs/theory/Elasto_Gravity.pdf`) | yes, CPU only |
| `xtasi` | thermo-acoustic-solid interaction (TASI, `docs/theory/heat.pdf`), implicit | yes |
| `xfwd_heat` | heat conduction | no |
| `xfwd_grav0` | reference gravity field only, a single Poisson solve (input of `xgasi`) | no |

Post-processing:

| Binary | Description |
|---|---|
| `xcreate_slice` | Locate the points of a slice (or profile) in the mesh |
| `xinterp_slice` | Interpolate a snapshot or kernel onto that slice |

## Running Simulations

Simulations are launched with MPI; `--gpu_mode` runs a GPU build (CUDA or HIP) on the GPUs.
Example:

```bash
mpirun -np 4 ./bin/xmesh3D
mpirun -np 4 ./bin/xgen_database
mpirun -np 4 ./bin/xfwd_el --gpu_mode
```

`--adjoint` runs the adjoint simulation of a solver and writes the sensitivity
kernels to `OUTPUT_FILES/frechet.h5`. It needs the forward run's saved state
(`adjoint.save_state` in `config.yaml`) and the adjoint sources in
`OUTPUT_FILES/seismograms_adj_*.h5`, e.g. written by `tests/adjoint_fd/misfit.py`;
see `docs/adjoint.md` and `EXAMPLES/adjoint/`.

See the `EXAMPLES/` directory for sample input files and `docs/example.md` for a
tour of them.
