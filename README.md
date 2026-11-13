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
| CUDA | | Only if `WSEM_ENABLE_GPU=ON` |
| BLAS | | Only if `WSEM_USE_BLAS=ON` |

### Ubuntu/Debian

```bash
sudo apt install cmake g++ libopenmpi-dev libhdf5-dev git
```

`libhdf5-dev` is the serial HDF5, which is what the code uses: rank 0 does the
file I/O and the other ranks send it their data over MPI. A parallel HDF5 build
is not needed.

For GPU support, also install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads).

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
| `WSEM_CUDA_ARCH` | `native` | CUDA compute architecture, e.g. `90` for H100 |
| `WSEM_USE_DOUBLE` | `OFF` | Enable double precision |
| `WSEM_USE_BLAS` | `OFF` | Locate a BLAS library (currently no code calls BLAS, so this has no effect) |
| `WSEM_USE_UNROLL` | `ON` | Enable loop unrolling for older CPUs |
| `WSEM_USE_CURVSYS` | `OFF` | Enable curvilinear coordinate system; forces `WSEM_USE_LINEAR_ELEMENT=OFF` |
| `WSEM_ENABLE_GPU` | `OFF` | Enable GPU (CUDA) acceleration |
| `WSEM_ENABLE_GPU_AWARE` | `OFF` | Enable CUDA-Aware MPI (requires `WSEM_ENABLE_GPU=ON`) |
| `WSEM_BUILD_TESTING` | `ON` | Build unit tests |
| `WSEM_USE_LINEAR_ELEMENT` | `ON` | Use linear (8-node) elements; `OFF` = quadratic (27-node) |

Every option carries the `WSEM_` prefix. The unprefixed names used before
(`USE_DOUBLE`, `ENABLE_GPU`, `CUDA_ARCH`, `WAVESEM_DIM`, ...) are refused with an
error naming the new one; in an existing build directory, reconfigure with
`cmake -U <OLD_NAME> -D<NEW_NAME>=<value> .`

### Examples

**Double-precision build:**
```bash
cmake .. -DWSEM_USE_DOUBLE=ON
```

**GPU-accelerated build:**
```bash
cmake .. -DWSEM_ENABLE_GPU=ON -DWSEM_CUDA_ARCH=80
```

**Curvilinear mesh with quadratic elements:**
```bash
cmake .. -DWSEM_USE_CURVSYS=ON
```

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
and `test-device` runs only those suites. CI runs `test-host` alone, since its
runners have no GPU.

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

Simulations are launched with MPI; `--gpu_mode` runs a CUDA build on the GPUs.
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
