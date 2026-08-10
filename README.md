# Westervelt
Westervelt simulates (nonlinear) acoustic, viscoelastic, heat, elastogravity and their coupled wave propagation in any type of conforming mesh of hexahedra (structured & unstructured).

Wave equation solver using the spectral element method with mdspan-based data structures.

## Prerequisites

| Dependency | Version | Required |
|---|---|---|
| CMake | >= 3.25 | Yes |
| C++17 compiler (GCC, Intel, Clang) | | Yes |
| MPI | | Yes |
| HDF5 | | Yes |
| Git | | Yes |
| CUDA | | Only if `ENABLE_GPU=ON` |
| BLAS | | Only if `USE_BLAS=ON` |

### Ubuntu/Debian

```bash
sudo apt install cmake g++ libopenmpi-dev libhdf5-openmpi-dev git
```

For GPU support, also install the [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads).

## Quick Start

```bash
git clone <this-repo-url>
cd westervelt-mdspan
mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
make -j$(nproc)
```

Executables are placed in the `bin/` directory at the project root.

## Build Options

| Option | Default | Description |
|---|---|---|
| `CMAKE_BUILD_TYPE` | `RELEASE` | Release or Debug build type |
| `WAVESEM_DIM` | `3` | Problem dimension (2 or 3) |
| `CUDA_ARCHITECTURES` | `native` | CUDA compute architecture |
| `USE_DOUBLE` | `OFF` | Enable double precision |
| `USE_BLAS` | `OFF` | Enable BLAS acceleration |
| `USE_UNROLL` | `ON` | Enable loop unrolling for older CPUs |
| `USE_CURVSYS` | `OFF` | Enable curvilinear coordinate system |
| `ENABLE_GPU` | `OFF` | Enable GPU (CUDA) acceleration |
| `ENABLE_GPU_AWARE` | `OFF` | Enable CUDA-Aware MPI (requires `ENABLE_GPU=ON`) |
| `BUILD_TESTING` | `ON` | Build unit tests |
| `USE_LINEAR_ELEMENT` | `ON` | Use linear elements (OFF = quadratic) |

### Examples

**2D double-precision build with BLAS:**
```bash
cmake .. -DWAVESEM_DIM=2 -DUSE_DOUBLE=ON -DUSE_BLAS=ON
```

**GPU-accelerated build:**
```bash
cmake .. -DENABLE_GPU=ON -DCUDA_ARCHITECTURES=80
```

**Curvilinear mesh with quadratic elements:**
```bash
cmake .. -DUSE_CURVSYS=ON
```

## External Dependencies

Third-party libraries are automatically cloned and built on first configure into `external/`:

| Library | Purpose |
|---|---|
| [mdspan](https://github.com/kokkos/mdspan) | Multi-dimensional array views |
| [yaml-cpp](https://github.com/jbeder/yaml-cpp) | YAML configuration parsing |
| [fmt](https://github.com/fmtlib/fmt) | String formatting |
| [GKlib](https://github.com/KarypisLab/GKlib) + [METIS](https://github.com/KarypisLab/METIS) | Mesh partitioning |
| [googletest](https://github.com/google/googletest) | Unit testing (if `BUILD_TESTING=ON`) |

These are built once and survive `make clean`. To rebuild from scratch, remove `external/install/` (or the entire `external/` directory and reconfigure).

## Running Tests

```bash
cd build
cmake .. -DBUILD_TESTING=ON
make -j$(nproc)
ctest --output-on-failure
```

## Executables

| Binary | Description |
|---|---|
| `xmesh3D` | Generate mesh from input parameters |
| `xgen_database` | Generate material database from input model |
| `xfwd_el` | Forward elastic wave propagation |
| `xfwd_ac` | Forward acoustic wave propagation |
| `xasi` | ASI modeling |
| `xcube2sph` | Transform cube data to spherical coordinates |
| `xtrans_src_rec` | Transform source/receiver coordinates |
| `xcreate_slice` | Create slice from mesh |
| `xinterp_slice` | Interpolate on mesh slice |

## Running Simulations

Simulations are launched via MPI and GPU. Example:

```bash
mpirun -np 4 ./bin/xfwd_el --gpu_mode
```

See the `EXAMPLES/` directory for sample input files.
