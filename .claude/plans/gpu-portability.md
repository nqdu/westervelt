# Plan: GPU portability (HIP backend, Metal backend)

Status (2026-11-20): rev. 6. HIP S0-S3, S3b and S5 done (uncommitted); S4/S6 wait for AMD hardware. Metal support planned (section 4, MT0-MT6), not started.
- Planner: this session. Implementer: an Opus subagent, per `.claude/AGENT.md`
  "Which model does what". The implementer does not change the decisions
  below. It reports, stage by stage, what it found and what it could not check.
- Scope: make the existing CUDA GPU path portable to **HIP (AMD)**, run a
  **feasibility study for Metal (Apple silicon)**, and draft the **Metal
  backend** (fp32 forward) that follows if the study says go. No new physics. The
  elasto-gravity kernels keep their current GPU status.

## 0. Scan of the current GPU path

Size and structure:
- 24 `.cu`/`.cuh` files, ~8.5k lines, all in `src/kernels/gpu/`, plus
  `share/quadrature/quadrature.cu` and `share/gpu/utils.cuh`.
- 92 `__global__` kernels and about 100 `<<<>>>` launches.

The CUDA surface is small: runtime calls, Thrust's `fill`, and `__constant__`
memory.
- There are no cuBLAS, cuSPARSE, cuFFT or cooperative-groups calls.
- The runtime calls are streams, events, malloc (device / host / pitch) and
  free, `memcpy` (1D, 2D, async), memcpy-to-symbol / get-symbol-address,
  pointer attributes, and device query/selection. All have 1:1 `hip*`
  equivalents.

Host-side structure:
- **Host dispatch.** Every physics routine branches on `gpu_mode` into a host
  launcher `xxx_gpu(View...)` (e.g. `kernels/coupling_impl.cpp:128`), which
  contains the `<<<>>>` launch. This launcher layer is the seam for every
  backend.
- **Allocation.** All device memory goes through the `detail::Allocator`
  interface (`include/MemoryPool.hpp`). The only users of
  `gpu::allocate`/`allocateHost`/`deallocate` are MemoryPool's
  `DeviceAllocator`/`PinnedAllocator` (`MemoryPool.cpp:55-70`).
- **`View`.** It is mdspan, `layout_right` over `dextents<size_t,R>`. There is
  no `layout_stride`, `layout_left` or `submdspan` anywhere, so a pointer plus
  extents fully describes any `View`. 66 of the 92 kernels take `View` by
  value.
- **Streams** are opaque `int64_t` ids (`gpu::stream_compute`, `stream_copy`).
  Sync points are explicit.

CUDA names in host files:
- `share/gpu/resource.cpp`.
- `share/MemoryPool.cpp`, compiled as CUDA only because of Thrust.
- `share/io/WavefieldIO.{hpp,cpp}` (events).
- `solver/utils/PhysicsHalo.cpp` (stream casts).
- `kernels/constituitive.hpp` (a `__CUDACC__` guard).

Relocatable device code:
- Nothing needs it: there is no `extern __device__`/`__constant__`, and no
  `__device__` function is used across files.
- Both libraries still set `CUDA_SEPARABLE_COMPILATION ON`.

Hazards on AMD (wave64, hip-clang):

| # | Where | Problem |
|---|-------|---------|
| A1 | `kernels/gpu/utils.cu:31-45` (`reduceAbsMax`), `spmat_blas.cu:80-118` (`wdot_kernel`, `wdot_sum_kernel`), `gravity.cu:466-485` | Warp reductions hard-code 32 lanes and the 32-bit mask `0xffffffff`. HIP's `*_sync` shuffles need a 64-bit mask. The `lane = tid & 31` / `[32]` logic stays valid only if the shuffle width is pinned to 32. |
| A2 | `utils.cu:14-19` | `atomicMax(long long*)` / `atomicMax(int*)` on reinterpreted float bits. Use the unsigned overloads, which exist on every backend and order non-negative IEEE values the same way. |
| A3 | `acoustic_pml.cu:79`, `elastic_pml.cu:170` | `__launch_bounds__(128,4)`: on HIP the second argument means minimum waves per EU. |
| A4 | `MemoryPool.cpp:15-17,229-235` | `thrust::cuda::par(_nosync)`; rocThrust spells it `thrust::hip::`. |
| A5 | `MemoryPool.cpp:99-109`, `utils.cuh` `deallocate` | Pointer-attribute semantics for unregistered host memory have varied across ROCm releases. |
| A6 | `quadrature.cu:27-82` | `MemcpyToSymbol` / `GetSymbolAddress` need `HIP_SYMBOL(sym)` on HIP. |
| A7 | `constituitive.hpp:9` | Guarded by `__CUDACC__` only; hip-clang defines `__HIPCC__`. |
| A8 | `resource.cpp` banner | `prop.clockRate`/`memoryClockRate` are deprecated (CUDA 12) or gone (CUDA 13). Rewrite while the file is open. |
| A9 | `gravity.cu:23` `atomicAddDouble` (CAS loop) | Correct on HIP. A native double atomic is S6 work. |

Latent bugs in `utils.cuh` that the rewrite removes:
- `allocate2D` has no caller. It multiplies `height` by `sizeof(T)`, and it
  assumes `cudaMallocPitch` returns `alignUp(width,128)` (the runtime picks
  its own pitch, often 512 B).
- `copy2D(Async)` recomputes the device pitch internally, a contract shared
  implicitly with `MemoryPool.cpp:185`.
- `deallocate` guesses the memory kind from pointer attributes and falls back
  to `delete[]`.

The scan found no `volatile` shared-memory reductions and no `__syncwarp`, so
A1 should be the only implicit warp-size assumption. The implementer confirms
this by reading all 24 files, not by grep.

## 1. Architecture: one host API, one implementation per backend

**Simplified (user, 2026-11-20): keep it in the existing three files, with
no new source files.** CUDA and HIP are unified by `#ifdef WSEM_GPU_HIP` in
the few files that call the runtime (no shared name-mapping macros). The
table below is the plan.

| File | Change | Role |
|---|---|---|
| `src/share/gpu/gpu.hpp` | extended | Host API, **vendor-free**. Keeps `GPU_MODE`, stream ids and `initialize`. Adds the byte-level functions (`malloc_device`/`malloc_pinned`/`free_device`/`free_pinned`, `memcpy`, `memcpy2d` with explicit pitch, `stream_synchronize`, `pointer_kind`, `Event`, `Error`) and the typed `inline` wrappers moved from `utils.cuh` (`allocate<T>`, `allocateHost<T>`, `copy<T>`, `copyAsync<T>`, `copy2D<T>`, `copy2DAsync<T>`). Host `.cpp` files include only this. |
| `src/share/gpu/resource.cpp` | extended | **The single backend file.** It implements all of `gpu.hpp` for CUDA and HIP through one local macro, `GPU(name)` → `cuda##name` / `hip##name`, with an `#ifdef` at the few sites where the names differ by more than the prefix (pinned host memory, device properties, pointer attributes, clock-rate attributes), and keeps its `#ifndef WSEM_USE_GPU` stubs for the CPU build. The Metal backend is one more file implementing `gpu.hpp` (`resource_metal.cpp`, section 4.3). |
| `src/share/gpu/utils.cuh` | rewritten | **Device-side only**: included by the `.cu` files and by `resource.cpp`, never by other host files. It holds only the vendor include, `gpu::gpuStream_t` (a `using` alias), `WSEM_LAUNCH_BOUNDS` and the warp-size constants (D3/D7). Streams are cast at the call site: `auto stream = (gpu::gpuStream_t)gpu::stream_compute;` (user, 2026-11-20: no `native_stream` helper, no shared name-mapping macros). Kernel files call the runtime only through `gpu.hpp` (`gpu::allocate`, `gpu::memcpy_async`, `gpu::stream_synchronize`, `gpu::free_device`); `quadrature.cu` has a file-local `to_symbol` helper with its own `#ifdef`. The warp reductions and the unsigned atomic max live inside their kernels (D3). |
| `src/share/MemoryPool.cpp` | small | Keeps `thrust::fill`; an `#ifdef` selects `thrust::hip::par(_nosync)` or `thrust::cuda::par(_nosync)`. rocThrust 3.3.0 is in the cluster's ROCm tree. If `par_nosync` is missing on HIP, use `par` and report it. The file stays `LANGUAGE CUDA`/`HIP`. |

New files: only `benchmarks/build_hip.sh` (S3), `benchmarks/slurm_hip_smoke.sh`
(S4, deferred); Metal's new files are listed in section 4.3. The `memory.hpp`,
`vendor.hpp`, `backend_cudahip.cpp`, `backend_none.cpp`, `device.cuh` and
`fill.cu` of rev. 2 are dropped.

## 2. Decisions

- **D1: the three-file layout of section 1.** The vendor-free API is in
  `gpu.hpp`, there is one backend file (`resource.cpp`), and CUDA/HIP are
  unified by `#ifdef`s local to the few files that touch the runtime
  (`resource.cpp` with its `GPU(name)` macro, `quadrature.cu`, `MemoryPool.cpp`).
  - Host files outside `resource.cpp`/`MemoryPool.cpp` see no vendor header.
  - It was chosen over hipify in place, which forks the source.
- **D2: CMake backend switch.**
  - Add `WSEM_GPU_BACKEND` = `CUDA` | `HIP` (default `CUDA`), read only when
    `WSEM_ENABLE_GPU=ON`. `WSEM_USE_GPU` stays the backend-neutral define;
    add `WSEM_GPU_CUDA` / `WSEM_GPU_HIP`.
  - HIP: `enable_language(HIP)` and `find_package(hip)`. The `.cu` files get
    `LANGUAGE HIP`. Set `CMAKE_HIP_ARCHITECTURES` from a new `WSEM_HIP_ARCH`
    (e.g. `gfx90a;gfx942`). `MemoryPool.cpp` is `LANGUAGE HIP` too, and
    `resource.cpp` links `hip::host`.
  - CUDA: replace the deprecated `Find_Package(CUDA)` with
    `find_package(CUDAToolkit)` + `CUDA::cudart`.
  - Remove `CUDA_SEPARABLE_COMPILATION`, and no `-fgpu-rdc`. If a link then
    fails, a cross-file device symbol was missed: report it rather than
    restoring the flag.
  - (The renamed-option guard for the old unprefixed names was removed
    at the user's request, 2026-11-20; only `WSEM_*` names exist.)
- **D3 (revised 2026-11-20, user): native-width warp reductions.**
  - `utils.cuh` holds only the constants `gpu::warp_size`,
    `gpu::max_block_threads = 1024` and `gpu::max_block_warps`. There are no
    reduction helpers in the header: each of the 4 A1 kernels has its own
    local lambda (`warp_sum` / `warp_max`) whose shuffle is chosen by
    `#ifndef WSEM_GPU_HIP` (`__shfl_down_sync(0xffffffffu, …)` /
    `__shfl_down(v, off, gpu::warp_size)`). The `reduceAbsMax` unsigned
    atomic max is inline too (`if constexpr` on `sizeof(T)`).
  - The kernels use `lane = tid % warp_size`, `warp = tid / warp_size` and
    `[max_block_warps]` shared slots; the launchers assert
    `blockDim.x <= max_block_threads`.
  - Done: CUDA SASS identical to the 32-wide version (job 27280723), HIP
    builds for `gfx90a;gfx942`. Today `warp_size` is 64 on HIP, 32 on CUDA,
    and CMake refuses non-gfx9 HIP archs. D7 replaces the hard-coded 64.
- **D4 (simplified): keep Thrust.** An `#ifdef` in `MemoryPool.cpp` selects
  `thrust::hip::` or `thrust::cuda::`; rocThrust 3.3.0 is available.
  `MemoryPool.cpp` stays compiled as device code.
- **D5: unchanged across backends.**
  - The stream model: legacy default stream for compute, a non-blocking copy
    stream, explicit events.
  - `NGLL3PAD = 128` (two wavefronts on AMD, four SIMD-groups on Apple).
  - Device selection `rank % dev_count`.
  - GPU-aware MPI (`WSEM_ENABLE_GPU_AWARE`). ROCm-aware MPI is the user's
    task, as for CUDA.
- **D6: correctness before performance.** No AMD tuning before S4 passes.
- **D7: the warp size comes from the target architectures, decided in CMake.**
  - Facts: gfx8/gfx9 (GCN, Vega, CDNA: MI50-MI350) run wave64 only. gfx10,
    gfx11, gfx12 (RDNA1-4) run wave32 by default. **Corrected by W0
    (2026-11-20):** the compiler (rocm-llvm 19) does build wave64 code for
    gfx1030/gfx1100/gfx1201 with `-mwavefrontsize64`, but HIP 6.4.1's
    `hip_runtime.h` stops with `#error HIP is not supported on the specified
    GPU ARCH with wavefront size 64` for every arch other than gfx7/8/9, so
    under HIP the RDNA archs are wave32 only.
    NVIDIA (CUDA backend) is always 32. Device code is compiled once per
    arch, but a `-D` define is the same for every arch of one build, so one
    build has one warp size.
  - **Arch list.** `WSEM_HIP_ARCH` is an explicit list (`gfx90a;gfx942`),
    or `native`, which is also the default when it is empty. `native` runs
    `amdgpu-arch` (next to `CMAKE_HIP_COMPILER`, i.e. rocm-llvm `bin`; fall
    back to `rocm_agent_enumerator`) on the configuring machine and takes
    the deduplicated gfx ids. If no AMD GPU is visible (this cluster, CI),
    stop with a FATAL_ERROR asking for an explicit list. Target-id features
    are kept for `CMAKE_HIP_ARCHITECTURES` but stripped for the map
    (`gfx90a:xnack+` → `gfx90a`).
  - **Map** (W0 fallback applied): `^gfx[89][0-9][0-9a-f]$` → wave64 only;
    `^gfx1[0-2][0-9][0-9a-f]$` → wave32 only; anything else → FATAL_ERROR
    (unknown arch; this includes `gfx123` and the `gfxN-generic` targets,
    whose name `gcnArchName` never reports, so the runtime guard could not
    match them).
  - **Resolution**, new cache option `WSEM_HIP_WAVEFRONT` = `AUTO` (default)
    | `32` | `64`:
    - `AUTO`: all wave64-only → 64. All RDNA → 32. **Mixed → FATAL_ERROR**
      (one build per family). U11's "mixed lists build as wave64 with
      `-mwavefrontsize64`" is not possible with HIP 6.4.1 (W0); this is the
      fallback S3b W0 prescribed.
    - `32` / `64`: pins the expected size; FATAL_ERROR if the archs' size
      differs (`32` with gfx8/gfx9, `64` with RDNA).
    - `-mwavefrontsize64` is therefore never added. W0 confirmed it would
      have reached the device jobs only (`-###`: `+wavefrontsize64` on the
      amdgcn cc1 jobs, none on the host job; host-only objects identical
      with a fixed `-cuid`), so a future HIP that lifts the header guard
      can bring U11 back with `$<$<COMPILE_LANGUAGE:HIP>:-mwavefrontsize64>`.
  - **Define.** CMake sets `WSEM_WARP_SIZE` (32 for CUDA, the result above
    for HIP) on every target that compiles device code, and prints
    `HIP archs <list> → warp size <n>` in the configure summary. `utils.cuh`
    becomes `constexpr int warp_size = WSEM_WARP_SIZE;` with
    `#error` if it is undefined; the `#ifndef WSEM_GPU_HIP` choice of 32/64
    there goes away. Kernel code is unchanged (it already reads
    `gpu::warp_size`). The gfx9-only guard of D3 is replaced by the map.
  - **Runtime guard** (HIP, in `resource.cpp` device setup, the existing
    file). CMake also bakes the stripped arch list into a string define
    (`WSEM_HIP_ARCH_LIST`). At start-up, `hipDeviceProp_t::gcnArchName`
    (features stripped) must be in that list, else a fatal error naming the
    device arch, the built list and the reconfigure line. Without this, a
    device the build was not compiled for fails later with a vague "invalid
    device function". The warp size itself is not compared with
    `hipDeviceProp_t::warpSize`, which reports the hardware default and is
    not reliable for an RDNA device under `-mwavefrontsize64`; the arch
    check covers it, because the map fixes the warp size per arch.
  - **No `__AMDGCN_WAVEFRONT_SIZE`** and no `warpSize` in code: the macro is
    deprecated (the rocPRIM warnings of S3), and `warpSize` is not a
    compile-time constant in recent ROCm.

## 3. Stages (each ends with build + tests green, reported per stage)

- **S0: baseline (GPU node, current HEAD).**
  - Run the CUDA build's `make test-device` and full `ctest`.
  - Run the GPU examples: `EXAMPLES/thermoelastic`, the westervelt runs with
    `--gpu_mode`, and the acoustic/elastic decks `benchmarks/` already runs on
    GPU. Keep their seismograms as the reference.
  - Record the commit hash and job IDs here.
  - **Done (2026-11-20)**: commit `2105c59` (built from a `git archive` copy),
    CUDA 12.6.2, sm_90, Slurm job 27273112. test-device 7/7, ctest 36/36.
    Examples (each solver run twice): thermoelastic, thermo_acoustic_solid
    (xtasi), coupling_ac_el (xasi, PML), viscoelastic and half_space (xfwd_el,
    the latter PML), viscoacoustic (xfwd_ac), westervelt lossless /
    lossless_np4 / lossless_scaled / lossy (xwestervelt), adjoint/asi l2
    (xasi + `--adjoint`, frechet.h5), and a GASI deck (regression_gasi's
    model, gravity + rotation, xfwd_grav0 + xgasi, NP=2). Reference outputs
    and SASS in `/lustre10/scratch/nqdu/wsem_gpu_port/s0/` and `sass_s0_*.txt`.
  - **Finding: no example is run-to-run reproducible on the GPU.** Two runs
    of the same S0 binary differ in every case (float atomics in the force
    scatter), by 1e-7 to 3e-4 of peak. A bit-identical seismogram gate is
    therefore not satisfiable even by S0 itself; S1/S2 bit-identity is
    checked on the device SASS (function by function) instead, with the
    seismograms compared against the S0 run-to-run spread.
- **S1: the three-file layout of section 1's table, CUDA only.**
  - Extend `gpu.hpp` and `resource.cpp`, rewrite `utils.cuh`.
  - Move WavefieldIO events and PhysicsHalo streams onto `gpu.hpp`. Switch
    the `.cu` files to `gpu.hpp` calls and `(gpu::gpuStream_t)` stream casts.
  - A6, A7, A8 and the three `utils.cuh` fixes (section 0).
  - Gate:
    - CPU build unchanged; CUDA `test-device` green.
    - S0 seismograms **bit-identical** (same calls, order and streams).
    - `grep -rn 'cuda[A-Z]' src include tests` hits only `utils.cuh`,
      `resource.cpp` and `quadrature.cu` (revised 2026-11-20 with the
      macro cleanup).
    - No host `.cpp` other than `resource.cpp` and `MemoryPool.cpp` includes
      a vendor header.
- **S2: device-code portability, CUDA only.**
  - D3, A2, A3 (`WSEM_LAUNCH_BOUNDS`), D4 (the Thrust `#ifdef`).
  - Gate: as S1, bit-identical.
- **S3: HIP build, compile-validated here and in CI.**
  - D2.
  - Toolchain (checked 2026-11-20):
    `module load StdEnv/2023 rocm-compilers/19.0.0 hip/6.4.1` gives HIP 6.4.1,
    `hipconfig --platform` = `amd`, amdclang (rocm-llvm 19) and the amdgcn
    bitcode, so `gfx90a;gfx942` compile on a login node.
  - That module swaps gcccore 12.3 for 14.3 and deactivates `fwi/work`'s
    OpenMPI 4.1.5 / HDF5 1.14.2. The rocm19 tree has no MPI/HDF5.
    - Preferred route: keep `fwi/work` and point CMake at the cvmfs HIP
      install (`CMAKE_HIP_COMPILER` = rocm-llvm `clang++`,
      `HIP_PATH`/`ROCM_PATH`/`HIP_DEVICE_LIB_PATH`, `--gcc-toolchain` = the
      gcc 12 prefix). After S1, only the `.cu` files and
      `resource.cpp` and `MemoryPool.cpp` see HIP headers.
    - Fallback: the module, with MPI/HDF5 (C libraries) linked by absolute
      path.
    - Record the recipe in `benchmarks/build_hip.sh`.
  - CI: a third matrix entry, `backend: hip`, in a pinned
    `rocm/dev-ubuntu-24.04` container, compile + `make test-host`.
  - Gate: all targets compile and link for `gfx90a;gfx942`; `test-host`
    green; CUDA and CPU jobs unchanged.
- **S3b: warp size from the target archs (D7). Implemented by an Opus
  subagent (AGENT.md); GPU node for every build. DONE (see the end of
  this entry).**
  - **W0, probe** (scratch dir, no repo change). With the cvmfs rocm-llvm
    19 / HIP 6.4.1 of `benchmarks/build_hip.sh`, compile a one-kernel probe
    (a 6-step `__shfl_down` sum) for `gfx90a`, `gfx942`, `gfx1030`,
    `gfx1100`, `gfx1201`, each with and without `-mwavefrontsize64`.
    Record:
    - which archs accept the flag;
    - each code object's `.wavefront_size` (unbundle with
      `clang-offload-bundler` or `roc-obj`, read the `amdhsa.kernels` note
      with `llvm-readelf --notes`);
    - that a mixed `--offload-arch=gfx90a --offload-arch=gfx1100
      -mwavefrontsize64` build gives 64 for both objects and leaves the host
      object unchanged;
    - what `amdgpu-arch` prints and returns on a node without an AMD GPU.
    If an RDNA family rejects wave64, the map marks it wave32-only, and
    mixed lists containing it become a FATAL_ERROR.
  - **W1, code** (existing files only): `CMakeLists.txt` (D7 arch list, map,
    resolution, defines, summary line, `WSEM_HIP_WAVEFRONT` in the
    renamed-option guard's list of known options), `src/share/gpu/utils.cuh`
    (`warp_size = WSEM_WARP_SIZE`), `src/share/gpu/resource.cpp` (runtime
    arch guard), `benchmarks/build_hip.sh` (no change expected; it passes
    `gfx90a;gfx942`).
  - **W2, gates:**
    - Configure-only matrix, each with the expected result:
      `gfx90a;gfx942` → 64; `gfx1100` → 32; `gfx90a;gfx1100` (AUTO) → 64
      with the flag; `gfx90a` + `WSEM_HIP_WAVEFRONT=32` → error;
      `gfx1100` + `WSEM_HIP_WAVEFRONT=64` → 64 with the flag;
      `gfx90a:xnack+` → 64; empty / `native` here → the no-GPU error;
      `gfx123` → unknown-arch error.
    - Full HIP builds + `test-host` for three configs: `gfx90a;gfx942` (64),
      `gfx1100` (32), `gfx90a;gfx1100` (64, flag). For each, every kernel's
      `.wavefront_size` in every arch's code object equals `WSEM_WARP_SIZE`
      (the W0 script, run over `libkernels.a` and `libshared.a`).
    - CUDA: SASS identical to job 27280723's build (`WSEM_WARP_SIZE=32` is
      the same constant); ctest 36/36. CPU build unchanged.
  - The W0 probe script and the metadata check stay in
    `/lustre10/scratch/nqdu/wsem_gpu_port/scripts/`, not in the repo (U8).
  - Still compile-only: no AMD device runs the code (S4).
  - **Done (2026-11-20).** Jobs: W0 27282023 + 27282148/27282161 (follow-up
    probes), W2 27282156 (configure matrix, CUDA, CPU) + 27282326 (HIP builds).
    - W0, rocm-llvm 19 / HIP 6.4.1 (`w0/run_w0.sh`, `w0/run_w0b.sh`):

      | arch | default | `-mwavefrontsize64` with `hip_runtime.h` | same, `-nogpuinc` |
      |---|---|---|---|
      | gfx90a, gfx942 | 64 | 64 | - |
      | gfx1030, gfx1100, gfx1201 | 32 | **rejected** (`#error`, hip_runtime.h:41) | 64 |
      | mixed gfx90a+gfx1100 | 64 / 32 | rejected (gfx1100 job) | 64 / 64 |

      So the compiler supports wave64 on RDNA 2-4 and the HIP header refuses
      it: the W0 fallback applies (RDNA wave32 only, mixed lists FATAL), and
      D7, U11 and the risks are corrected above. `-mno-wavefrontsize64` on
      gfx90a is silently ignored (still 64). `gfx90a:xnack+` → 64. The flag
      reaches only the amdgcn cc1 jobs (`-###`); the host-only object is
      byte-identical with and without it given a fixed `-cuid` (the default
      CUID hashes the command line, so objects differ without it).
    - `amdgpu-arch` on an NVIDIA node: exit 1, empty stdout, stderr `Failed to
      load libamdhip64.so` (with libamdhip64 on `LD_LIBRARY_PATH`: `Failed to
      get device count`, exit 1). `rocm_agent_enumerator` (rocminfo module,
      not on the build PATH): exit 0, empty stdout (rocminfo cannot load
      libhsa-runtime64). Both empty → the no-GPU FATAL_ERROR.
    - Configure matrix (9 + 2 cases): `gfx90a;gfx942` → 64; `gfx1100` → 32;
      `gfx90a;gfx1100` → mixed-family error; `gfx90a`+`32` → error;
      `gfx1100`+`64` → error; `gfx90a;gfx942`+`64` → 64;
      `gfx1030;gfx1201`+`32` → 32; `gfx90a:xnack+` → 64 (list define
      `"gfx90a"`); empty and `native` → no-GPU error; `gfx123` →
      unknown-arch error. `WSEM_WARP_SIZE` and `WSEM_HIP_ARCH_LIST` reach
      both the CXX (resource.cpp) and HIP (MemoryPool.cpp, .cu) defines.
    - HIP builds + test-host 29/29, metadata check
      (`scripts/wavefront_check.py` on libkernels.a + libshared.a):
      `gfx90a;gfx942` 2 x 113 kernels wave64; `gfx1100` 113 wave32;
      `gfx1030;gfx1100;gfx1201` (replaces the now-refused mixed config)
      3 x 113 wave32. No new warnings (rocPRIM's deprecated-macro ones only).
    - CUDA: SASS identical to `sass_w64_*` (99/99, 8/8), test-device 7/7,
      ctest 36/36. CPU: builds (same 3 warnings), ctest 29/29.
- **S4: HIP on AMD hardware. DEFERRED: there is no AMD GPU; every GPU here
  is NVIDIA.**
  - The HIP module is `platform=amd`, so it cannot run on the NVIDIA nodes.
    HIP-on-NVIDIA would only re-test the name mapping `resource.cpp`
    already provides.
  - Until hardware exists, the HIP backend is **compiled for AMD, never run**,
    and the docs say so in those words. Wave64 safety rests on construction
    (D3, plus the full-read audit), not on a test.
  - When hardware appears:
    - Run `make test-device`. Run every S0 example on CPU and on AMD,
      compared field by field (`check_gasi.py` `pattern`, AGENT.md
      section 12).
    - Tolerance of the CUDA-vs-CPU order (TASI: 2.8e-6 of peak), with an
      identical Krylov iteration count per step.
    - NP=1 and NP=4, with and without GPU-aware MPI.
    - Debug with an ASan build (`-fsanitize=address -shared-libasan`,
      `HSA_XNACK=1`, gfx90a+) and `AMD_LOG_LEVEL=3`.
    - Add `benchmarks/slurm_hip_smoke.sh`.
- **S5: documentation.**
  - README build lines (`-DWSEM_GPU_BACKEND=HIP -DWSEM_HIP_ARCH=...`), the
    `native` default, `WSEM_HIP_WAVEFRONT`, and the arch → warp-size table
    of D7.
  - A new AGENT.md section: the architecture, the HIP status ("compiled,
    unrun") and the gaps.
  - "CUDA" wording becomes "GPU" where it means the device (test messages,
    `device_count()` docs).
  - **Done (2026-11-20)**: README (prerequisites, the three HIP options,
    an AMD build line, a "GPU backends (CUDA and HIP)" section with the
    status, the arch → warp-size table and `native`), `docs/example.md` and
    `docs/adjoint.md` (`--gpu_mode` for CUDA or HIP), AGENT.md section 16
    (layout, rules for GPU code, CMake, build recipe, validation), and
    device-meaning "CUDA" → "GPU" in user messages, test messages and
    comments (vendor-specific comments kept). Verified by job 27286339.
- **S6 (optional, after S4): AMD performance.**
  - `rocprofv3` on the forward kernels.
  - Candidates: LDS layout, launch bounds, a native double `atomicAdd`,
    `-munsafe-fp-atomics`.
  - Gate: S4 results unchanged beyond rounding.

Order: S0 → S1 → S2 → S3 → S3b → S5 (done) → Metal MT0 → MT1 (cluster) → MT2-MT6 (Mac, section 4.5).
S4 and S6 wait for AMD hardware.

Size: S1-S2 are mechanical (~30 files, ~25 of them in `src/kernels/gpu`). S3
is CMake and CI.

## 4. Metal support (rev. 2026-11-20, after the HIP work)

Replaces the earlier "study M0 + draft MB0-MB4": the one-kernel study is now
the first kernel inside the real build (MT2), and its measurements are the
go/no-go (V1). Written against the code as it is after S0-S3b and S5.

### 4.1 Target and scope

- `WSEM_GPU_BACKEND=METAL`, Apple silicon, macOS 26+, MSL `-std=metal4.0`
  (C++17-based), host side plain C++17 on **metal-cpp** (no Objective-C++).
- **fp32 only, forward only.** `WSEM_USE_DOUBLE` with METAL is a CMake
  FATAL_ERROR. No GPU-aware MPI (staged halo only).
- In scope, by kernel file: `utils`, `timescheme`, `sources`, `seismograms`,
  `halo`, `acoustic`, `elastic`, `coupling_impl`, `bc_impl`, `acoustic_pml`,
  `elastic_pml`, `westervelt`, and the attenuation kernels inside them. That
  covers `xfwd_ac`, `xfwd_el`, `xasi`, `xwestervelt` forward runs (MT1
  confirms per solver).
- Out of scope (abort at init on Metal, see 4.4): `frechet_ac`, `frechet_el`,
  `frechet_heat`, `adjoint_ops`, `heat_eq`, `thermoelastic`, `gravity`,
  `spmat_blas`, i.e. `--adjoint`, TASI, GASI, heat and every implicit Krylov
  path. They need an fp64 strategy first (float-float or float Krylov with
  host refinement), which is a later plan.

### 4.2 Design: one launcher for every backend

The physics `.cpp` files and the `xxx_gpu(View...)` launchers in
`src/kernels/gpu/*.cu` stay **one copy for CUDA, HIP and Metal** (user,
2026-11-20). Metal adds only MSL kernels and one backend file. A launcher
passes the shape and the pointers/extents/scalars; only the kernel is
backend-specific.

- **Launch line.** All 90 launches have the form `k<<<grid, block, shmem,
  stream>>>(args...)` with a `stream` from
  `auto stream = (gpu::gpuStream_t)gpu::stream_compute;` (checked
  2026-11-20). Each becomes, one to one,
  `WSEM_LAUNCH(k, grid, block, shmem, stream)(args...)`, defined in
  `utils.cuh`:
  - CUDA/HIP: `k<<<grid, block, shmem, stream>>>`.
  - METAL: `gpu::metal::launch(#k, grid, block, shmem, args...)`.
  - The `stream` lines stay as the user wrote them; on METAL
    `gpu::gpuStream_t` is an opaque pointer type, so the cast still compiles
    (both stream ids map to the one queue, 4.3).
- **Templated kernels** (5 launches: `compute_internal_force_el_kernel<Model>`,
  `compute_pml_force_el_kernel<Model>`, and `axpy_kernel`/`copy_scaled_kernel`/
  `wdot_kernel<Tx,Ty>` in the out-of-scope `spmat_blas.cu`):
  `WSEM_LAUNCH_T(k, grid, block, shmem, stream, T...)`. The template
  arguments come last, as `__VA_ARGS__`, so `<Tx,Ty>` needs no extra
  parentheses. CUDA/HIP: `k<__VA_ARGS__><<<...>>>`. METAL: the name is
  `#k` plus one tag per type (`float` → `f`, a constitutive model → its new
  `static constexpr const char* name`), matching `[[host_name("...")]]` on
  the MSL side. `reduceAbsMax` (deduced `T`) is written with `_T` and `Real`
  for the same reason.
- **1-D shapes only.** All launches are 1-D except the two `dim3` lines in
  `acoustic_pml.cu:312-313`, which are already 1-D and become `int`. No
  `gpu::dim3`. `gpu::metal::launch` takes `int` grid/block.
- **Kernel sections guarded.** In each `.cu` file the `__global__` kernels and
  `__device__` helpers go inside `#ifndef WSEM_GPU_METAL`; launchers stay
  outside. Under METAL, CMake compiles the same `.cu` files as C++
  (`LANGUAGE CXX` plus `-x c++`, since clang treats `.cu` as CUDA).
- **Host runtime calls in launchers** already go through `gpu.hpp`
  (`gpu::allocate`, `memcpy_async`, `stream_synchronize`, `free_device`), so
  they run unchanged on Metal.
- **`utils.cuh` under METAL**: no vendor include, `using gpuStream_t =
  struct metal_stream_*;`, no `WSEM_LAUNCH_BOUNDS` users (inside guarded
  sections), `warp_size = WSEM_WARP_SIZE` = 32 (CMake, Apple SIMD-group
  width), and the variadic `gpu::metal::launch` (4.3).
- **`quadrature.cu`**: the `__constant__` arrays and `to_symbol` stay under
  `#ifndef WSEM_GPU_METAL`. The METAL branch copies the tables into ordinary
  buffers (`gpu::allocate` + `gpu::memcpy`) and points `libgll::d_*` /
  `libgrl::d_*` there; MSL kernels read them as `constant float*`.
- **`MemoryPool.cpp`**: Thrust stays under CUDA/HIP; the METAL fill is
  `gpu::stream_synchronize` + `std::fill` on the shared pointer.
- **`gpu::backend()`** is added to `gpu.hpp` (`Cuda`, `Hip`, `Metal`, `None`)
  so solvers and tests can refuse or skip what Metal lacks.

### 4.3 The Metal backend (new files)

- **`src/share/gpu/resource_metal.cpp`**, the one Metal backend file. It
  implements all of `gpu.hpp`, and `resource.cpp`'s CUDA/HIP part is not
  compiled under METAL (its CPU stubs and globals are shared).
  - Device and queue: `MTL::CreateSystemDefaultDevice()`, one
    `MTL::CommandQueue`. metal-cpp objects are held in small RAII holders;
    an `NS::AutoreleasePool` around init and each commit.
  - Memory: every `malloc_device` / `malloc_pinned` is a
    `StorageModeShared` `MTL::Buffer`; the pointer handed out is
    `contents()`. A registry (sorted base → buffer, size) maps any pointer
    inside an allocation to `(buffer, offset)`; `pointer_kind` uses it.
  - Copies: unified memory, so `memcpy`/`memcpy2d` (sync and async) =
    commit + wait on pending work, then `std::memcpy` on the host.
  - Kernels: `wsem.metallib` loaded at init (next to the executable, or
    `$WSEM_METALLIB`); a pipeline cache name → `MTL::ComputePipelineState`.
    A name missing from the metallib aborts with
    `"<name>: not implemented on the Metal backend"`.
  - Batching: one open command buffer + compute encoder; launches are
    encoded into it and committed only at sync points
    (`stream_synchronize`, any copy, `event_synchronize`). Events become
    sync points; WavefieldIO's copy/compute overlap is lost on Metal
    (accepted).
  - Primitives for `gpu::metal::launch`: `bind_buffer(const void*, int slot)`,
    `bind_params(const void*, size_t, int slot)`,
    `dispatch(const char* name, int grid, int block, size_t shmem)`.
- **`gpu::metal::launch`** (variadic template in `utils.cuh`, METAL branch):
  - each `View<T,R>` or `T*` argument → the next buffer slot (registry
    lookup); a `View` also appends its `R` extents to the params;
  - each scalar → appended to the params; **every param is a 4-byte word**
    (`int`, `uint`, `float`; `bool` widened to `int`; extents checked to fit
    `uint`), enforced by `static_assert`;
  - the params block goes into the slot after the last buffer;
  - argument kinds other than View/pointer/4-byte scalar (e.g. a struct by
    value) are a compile error; MT1 lists any such kernel argument.
- **`src/kernels/metal/<family>.metal`**: one per in-scope `.cu`, kernels
  only. **`src/kernels/metal/common.h`**: MSL `DView<T,R>` (pointer +
  extents + `operator()`, ~20 lines, no stdlib, no inheritance), the
  `mxm.cuh` helpers overloaded for `threadgroup`/`device`, `NGLL`/`NGLL3PAD`,
  and `simd_sum`/`simd_max` reductions.
- **MSL kernel convention**: buffers first, in launcher argument order, as
  `[[buffer(i)]]`; then `constant P& p [[buffer(n)]]` with one 4-byte field
  per param in the same order; views rebuilt as
  `DView<device const float,3> displ{displ_p, p.displ_e0, p.displ_e1, p.displ_e2};`
  so the body reads like the CUDA one. Shared memory:
  `threadgroup float* sh [[threadgroup(0)]]`, sized by the launcher's
  `shmem`. `threadIdx.x` / `blockIdx.x` → `[[thread_position_in_threadgroup]]`
  / `[[threadgroup_position_in_grid]]`; `__syncthreads` →
  `threadgroup_barrier(mem_flags::mem_threadgroup)`; `atomicAdd(float*)` →
  `atomic_fetch_add_explicit` on `device atomic_float*`; the
  `reduceAbsMax` max → `atomic_fetch_max_explicit` on `device atomic_uint*`.
  `(grid, block)` → `dispatchThreadgroups`; the CUDA bounds guards stay.
- **CMake (`APPLE` only)**: `WSEM_GPU_BACKEND=METAL`;
  `-DWSEM_METALCPP_DIR=<path>` (Apple ships metal-cpp as a download);
  `-framework Foundation -framework Metal -framework QuartzCore`; `.metal` →
  `xcrun -sdk macosx metal -std=metal4.0 -O2 -c` → `.air` →
  `xcrun -sdk macosx metallib` → `wsem.metallib` in `EXECUTABLE_OUTPUT_PATH`;
  defines `WSEM_USE_GPU WSEM_GPU_METAL WSEM_WARP_SIZE=32`.

### 4.4 Coverage and tests

- Solvers refuse unsupported features at init when
  `gpu::backend() == Metal` (adjoint, TASI, GASI, heat, Krylov), as GASI
  refuses `gpu_mode` today, so nothing aborts mid-run.
- `*Device` test suites of out-of-scope physics `GTEST_SKIP()` on Metal.
- A coverage test lists every `WSEM_LAUNCH` name and checks it against the
  metallib, printing the table (ported / not ported).
- New `tests/unit_tests/gpu_api.cpp` (`GpuApiDevice`): alloc/free, copies,
  2-D copies, events, `pointer_kind`, registry offsets (sub-views). It runs on
  CUDA and HIP too.

### 4.5 Stages

Where they run: MT0 and MT1 on the cluster (CUDA, plus the HIP compile);
MT2-MT6 on the user's Mac, in a Claude Code session with the same
planner/implementer split (no Metal compiler on Linux).

- **MT0, desk analysis (cluster, no code change).** Per kernel: fp32-clean
  or fp64, buffer-argument count, param words, threadgroup bytes, atomics,
  struct-by-value arguments, anything with no MSL equivalent; per solver: the
  kernel files its forward run calls. Confirm from Apple's docs: 31 buffer
  slots per kernel, 32 KB threadgroup memory, `float*` → `atomic_float*`
  cast, `atomic_fetch_max` on `atomic_uint`, and the Xcode 26 Metal
  toolchain install step. Output: a table appended to this section, and any
  correction to 4.1-4.3 reported, not applied.
- **MT1, shared launchers (cluster, CUDA + HIP).** `WSEM_LAUNCH` / `_T` at
  all 90 launch sites, `#ifndef WSEM_GPU_METAL` around kernel sections, the
  two `dim3` lines, `Model::name`, `gpu::backend()`, the `quadrature.cu` and
  `MemoryPool.cpp` METAL branches, the `utils.cuh` METAL branch with
  `gpu::metal::launch`, and the init refusals.
  - Gate: CUDA SASS identical function by function, test-device 7/7, ctest
    36/36; HIP builds and test-host passes; CPU build unchanged.
  - **Linux syntax gate for the METAL host path**: compile every
    `kernels/gpu/*.cu`, `quadrature.cu` and `MemoryPool.cpp` as C++ with
    `-DWSEM_GPU_METAL -DWSEM_USE_GPU -fsyntax-only` against a stub
    declaration of the backend primitives. This catches launcher and macro
    errors before the Mac.
- **MT2, infrastructure + first kernel (Mac).** Precondition: the CPU build
  and `test-host` pass on the Mac. Then CMake METAL, `resource_metal.cpp`,
  `common.h`, the metallib build, `gpu_api.cpp`, and the first kernel
  `compute_internal_force_ac_kernel` (`acoustic.cu`).
  - Gate: `test-host` and `GpuApiDevice` green; the first kernel matches the
    CPU fp32 result to rounding level.
  - **Go/no-go measurement** (the old M0.3): max relative error vs CPU fp32,
    elements/s vs CPU and vs the cluster's H100, measured commit overhead
    per step. Reported to the user; MT3 starts only on go.
- **MT3, utility kernels (Mac).** `utils`, `timescheme`, `sources`,
  `seismograms`, `halo`. Gate: per-kernel `*Device` tests, Metal vs host, at
  fp32 rounding level.
- **MT4, forward acoustic + elastic (Mac).** `acoustic`, `elastic`,
  `coupling_impl`, `bc_impl`. Gate: the S0 acoustic/elastic/fluid-solid decks
  with PML off, CPU-fp32 vs Metal, field by field; tolerance set from the
  first run and recorded (expected ~1e-5 of peak, i.e. within the GPU
  run-to-run spread of S0); NP=1 and NP=2.
- **MT5, PML + attenuation + Westervelt (Mac).** `acoustic_pml`,
  `elastic_pml`, the attenuation kernels, `westervelt`. Gate as MT4, with
  the S0 PML and Westervelt decks.
- **MT6, performance and docs (Mac).** Xcode GPU capture: commit overhead,
  occupancy of the 128-thread element kernels; tune batching only. README
  build line and status; AGENT.md section 16 gets the Metal layout and the
  coverage table.

Order: MT0 → MT1 → (Mac) MT2 → go/no-go → MT3 → MT4 → MT5 → MT6.

Size: MT1 is mechanical (90 launch lines, ~20 guards). The new code is
`resource_metal.cpp`, `common.h` and 12 `.metal` files porting the in-scope
kernel bodies.

### 4.6 MSL language facts (spec v4.1, 2026-06-04)

- **C++17-based from `-std=metal4.0`** (macOS 26+, Apple silicon); metal3.x
  and earlier are C++14. **Target metal4.0.**
- Allowed:
  - templates, and overloading (which includes address spaces);
  - lambdas (3.2+), recursion (2.4+), function pointers (2.3+);
  - argument buffers with `device T*` (2+);
  - `atomic_float` add on device memory (3+).
- Not allowed:
  - **the C++ standard library** (so no mdspan in kernels);
  - **derived classes**;
  - virtual functions, `new`/`delete` (placement new from 4.1),
    `dynamic_cast`/typeid, exceptions, `goto`, `thread_local`;
  - `double` and `long long` (use `long`);
  - 64-bit atomics beyond `atomic_ulong` min/max (relaxed).
- Pointer kernel arguments need an address-space attribute.


## 5. User decisions (2026-11-20)

- U1: plan HIP, and possibly Metal; scanning and planning follow AGENT.md
  (planner/implementer split).
- U2: there is no AMD GPU; every GPU here is NVIDIA. HIP env:
  `module load StdEnv/2023 rocm-compilers/19.0.0 hip/6.4.1`. So S3 is
  compile-validated and S4 is deferred.
- U3: Metal is a feasibility study only (M0). Superseded by U14.
- U4: rewrite `share/gpu/utils.cuh` into a backend-neutral API reusable by
  all GPU backends (section 1).
- U5: Metal host code uses metal-cpp (C++17), not Objective-C++.
- U6: mdspan is passed into the metal-cpp launchers and stops there; only
  pointers and extents reach the Apple kernels.
- U7: fp64 is ignored for the first Metal stage.
- U8: keep it simple: no new source files for CUDA/HIP (section 1 table).
- U9: the plan also drafts the Metal backend, gated by a study. Superseded by U14.
- U10: Metal reuses the existing `xxx_gpu` launchers; they pass the shape and
  the pointers/extents/scalars to the kernels (`WSEM_LAUNCH`), and only the
  kernels are written in MSL.

- U11 (user, 2026-11-20: yes, force wave64): a list that mixes wave64-only
  archs (gfx8/9) and RDNA builds everything as wave64 with
  `-mwavefrontsize64`, rather than being refused. Cost: RDNA runs in its
  non-default mode, usually somewhat slower. Alternative: refuse mixed
  lists and require one build per family. **Not implementable (S3b W0):**
  HIP 6.4.1's `hip_runtime.h` refuses wave64 on RDNA, so the plan's
  fallback applies: mixed lists are a FATAL_ERROR (one build per family).
- U12 (user, 2026-11-20: yes): an empty `WSEM_HIP_ARCH` means `native`
  (detect the GPUs of the configuring machine), and fails with a clear
  message where none is visible, as on this cluster.
- U13 (2026-11-20): the warp size is decided in CMake from the target
  archs and passed as a compile definition (D7), instead of being hard-coded
  per backend.
- U14 (user, 2026-11-20): plan Metal support (section 4, MT0-MT6).
- V1 (open; recommended: yes): no standalone prototype; the first kernel is
  built inside the real code (MT2), and its measurements are the go/no-go.
- V2 (open; recommended: yes): the launch macro mirrors `<<<>>>` exactly,
  `WSEM_LAUNCH(k, grid, block, shmem, stream)(args...)`, keeping the
  `auto stream = (gpu::gpuStream_t)gpu::stream_compute;` lines;
  `WSEM_LAUNCH_T(..., T...)` for templated kernels.
- V3 (open; recommended: yes): Metal kernels are separate MSL files; the
  CUDA/HIP kernel bodies are not shared with Metal (no address-space macros
  in the `.cu` files).
- V4 (open; recommended: yes): scope as in 4.1 (fp32 forward: acoustic,
  elastic, ASI, Westervelt, PML, attenuation); everything else refused at
  init on Metal.

## 6. Risks

- **Wave64-only defects** cannot be caught without AMD hardware: 32-lane
  assumptions that the audit missed, or a missing `__syncthreads` that
  happened to work within one 32-lane warp. Mitigation: D3, the full-read
  audit, and S4 as soon as hardware exists. Until then the docs state that
  HIP is "compiled, unrun".
- **Configure on one machine, run on another** with `native`: the
  runtime arch guard of D7 turns this into a clear start-up error.
- **wave64 on RDNA** (mixed lists, U11) is supported by the compiler but
  refused by the HIP 6.4.1 headers (S3b W0), so mixed lists are refused.
  A future ROCm that lifts the header guard could re-enable U11.
- **ROCm drift** in pointer attributes and `*_sync` shuffles. D3 and
  `pointer_kind` isolate each in one place.
- **Mixed libstdc++ in the HIP build** if the gcc toolchain is not pinned
  (S3, preferred route).
- **CI disk**: the ROCm container is ~15 GB; the CUDA job already needs the
  free-disk step.
- **Metal**:
  - Command-buffer overhead with many small launches, mitigated by batching
    and measured in MT2.
  - Development happens only on the user's Mac.
  - The fp64 paths remain unsolved after stage 1.
- **Old unprefixed option names** (`USE_GPU`, `CUDA_ARCH`, ...) are no
  longer refused (guard removed, 2026-11-20); they are simply ignored.
