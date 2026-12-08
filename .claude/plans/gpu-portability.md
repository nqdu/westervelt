# Plan: GPU portability (HIP backend, Metal backend)

Status (2026-11-21): rev. 7. HIP S0-S3, S3b, S5 done and pushed (9e4ed10; CI fixes d265d00, a9de714); S4/S6 wait for AMD hardware. Metal: MT0, MT1, MT2 sources, R1 (Metal launchers in metal/<family>.metal, .cu back to plain <<<>>>, metal-cpp fetched by CMake; U16-U19) and K1 (31 launches / 32 MSL kernels ported, U15) done on the cluster and committed, checked on Linux only (4.11); a macOS 26 CI job (build + host tests, Metal device suites informational) added. macOS CI: the full Metal build (metallib + launchers under AppleClang) passed from d339517; R2 (U20) replaced DView/Fixed by raw pointers. Next: the macOS CI run of R2, then the Mac session (4.5 checklist). 2026-12-08: K2, the Metal adjoint (and W1, the Westervelt solver) ported, checked on Linux (4.12).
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

*Superseded by 4.10 (U16): Metal has its own launchers and the .cu files carry no Metal code.*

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
  only. **`src/kernels/metal/common.h`**: the `mxm.cuh` helpers for any
  address space, `NGLL`/`NGLL3PAD`, atomics, `simd_sum`/`simd_max`
  reductions, the constitutive models. No View wrapper type (U20: raw
  pointers only).
- **MSL kernel convention**: buffers first, in launcher argument order, as
  `[[buffer(i)]]`; then `constant P& p [[buffer(n)]]` with one 4-byte field
  per param in the same order; a View stays a raw pointer,
  `device const float *displ = displ_p;` with its extents
  `const uint displ_e1 = p.displ_e1, displ_e2 = p.displ_e2;`, and
  `displ(ispec,c,q)` of the CUDA body is written
  `displ[(ispec * displ_e1 + c) * displ_e2 + q]` (U20). Shared memory:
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

**MT2 on the Mac: checklist** (rev. 2026-11-21 after R1/K1, 4.11). The sources
were written and checked on the cluster (4.9, 4.10, 4.11). The Mac session builds,
runs and fixes; it ports no further kernels.
1. Prerequisites:
   - Xcode 26 and `xcodebuild -downloadComponent MetalToolchain` (check
     `xcrun -sdk macosx metal --version`);
   - `brew install cmake open-mpi hdf5-mpi`;
   - metal-cpp: nothing to do, CMake clones `release/metal-cpp_macOS26_iOS26`
     into `external/metal-cpp` (`WSEM_METALCPP_DIR` / `METALCPP=` to use a copy).
2. Precondition: `CPU_ONLY=1 bash benchmarks/build_metal.sh` builds and
   `test-host` passes. If AppleClang rejects the `-march=native` that
   CMakeLists adds for `Clang`, use `-mcpu=native` for AppleClang.
3. `bash benchmarks/build_metal.sh`. It configures METAL, builds everything
   plus `wsem.metallib`, runs `test-host`, then `GpuApiDevice`,
   `AcousticForceDevice` and `ElasticForceDevice`.
4. Check first, since none of these could be checked on Linux:
   - (a) **AppleClang compiles a `.metal` source as C++** (`LANGUAGE CXX`,
     `-x c++`; CMake 3.25+ adds `-x c++` itself under CMP0119): the launcher
     halves of `src/kernels/metal/*.metal` and `src/share/quadrature/quadrature.metal`
     must land in `libkernels`/`libshared`. If not, the fallback is a one-line
     `.cpp` per family that `#include`s its `.metal` (report, do not apply
     without the planner).
   - (b) `xcrun metal` accepts the kernel halves (`common.h` and the 11 ported
     families). On Linux only two shims checked them (C++17; C++ for OpenCL with
     real address spaces, which caught `half` used as a name). Watch:
     - `DView<device const float,N>` (address space in a template argument),
       and the `const` model structs calling `const` members;
     - `constant constexpr` globals, `static constexpr` functions (`voigt`);
     - the `(device atomic_float*)` / `(device atomic_uint*)` casts;
     - lambdas (`warp_max` in `reduceAbsMax_f`), `threadgroup` arrays declared
       in a kernel (`warpMax`);
     - attribute order `[[max_total_threads_per_threadgroup(128)]] [[host_name(..)]] [[kernel]]`;
     - `-fmetal-math-mode=safe -fmetal-math-fp32-functions=precise` accepted.
   - (c) `threadExecutionWidth == 32`: the backend aborts at the first pipeline
     otherwise.
   - (d) The registry: interior pointers (sub-views), null pointers (empty
     Views) -> dummy buffer. `GpuApiDevice` covers it.
   - (e) The link: every `xxx_gpu` of `kernels/*.cpp` is defined once in
     `metal/*.metal` (Linux link check, 97/97); a signature typo would be a link
     error here.
5. Gate: `test-host` green, `GpuApiDevice` 5/5, `AcousticForceDevice.MatchesHostFp32`
   and `ElasticForceDevice.LinearElasticMatchesHostFp32` (max rel. error vs host
   fp32 < 1e-5 each).
6. Go/no-go numbers (`AcousticForceDevice.ThroughputAndSyncCost` prints them):
   - max rel. error vs host fp32;
   - elements/s of the device vs the host, and vs the H100 reference printed
     by the same test in the cluster's CUDA gate (4.9);
   - launch + sync (one commit + wait per launch) vs batched launch, i.e. the
     commit overhead per step.

   Report them to the user; the deck runs (7) follow on go.
7. Decks, CPU-fp32 vs Metal, field by field (`wsem_gpu_port/scripts/run_examples.sh`
   to run, `compare.py` to compare; tolerance set from the first run, expected
   ~1e-5 of peak):
   - the S0 acoustic deck, the elastic deck, the fluid-solid (ASI) deck;
   - each with PML off and on, and with attenuation where the deck has it;
   - NP=1 and NP=2 (staged halo).
   Any abort names its launcher ("<name>: not available on the Metal
   backend"): that run is out of scope (4.11 table), not a failure.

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

### 4.7 MT0 results (2026-11-20)

Counts: 88 `__global__` definitions (99 device functions with the template
instances), 90 launches, all 1-D.

**Apple limits** (Metal Feature Set Tables of 2026-10-23, MSL 4.1). M1 is
Apple7, M2 Apple8, M3/M4 Apple9, M5 Apple10.

| Limit | Value | In scope here |
|---|---|---|
| Buffer argument table per kernel | 31 (Apple2-11) | max 20 (coupling) |
| Threadgroup memory | 32 KB (Apple4+) | max 9316 B (`compute_pml_force_el` curvsys) |
| Threadgroup memory length | multiple of 16 B | 612 and 1636 B are not: MT2's `dispatch` rounds up |
| `setBytes` inline data | 4 KB | max 49 words = 196 B |
| Threads per threadgroup | 1024 | 128 / 256 |
| Float atomics | Apple7+; MSL: `atomic_float` add/sub on device memory (Metal 3+) | `atomicAdd(float*)` |
| `atomic_fetch_max_explicit` on `atomic_uint` | Metal 1+ (Table 6.27) | `reduceAbsMax` |

- The `device float*` → `device atomic_float*` cast: the spec does not state
  it. It is the usual idiom; MT2 checks it in its first kernel, which has an
  atomic scatter.
- The SIMD-group width is not in the tables. MT2 checks at startup that
  `threadExecutionWidth` equals `WSEM_WARP_SIZE` = 32.
- Xcode 26 ships the Metal toolchain as a separate component:
  `xcodebuild -downloadComponent MetalToolchain` (or Xcode > Settings >
  Components). Without it `xcrun metal` fails with "missing Metal Toolchain".
- MSL lists only suffixed float literals (`0.5f`). The ports write `f`
  wherever the CUDA source has `0.0`, `2./3.` etc.

**Per solver (forward run, GPU path, from the `kernels::` calls in `solver/`):**

| Solver | Kernel files |
|---|---|
| `xfwd_ac` | acoustic, acoustic_pml, sources (`visco_ac`), seismograms, utils, timescheme (Newmark/RK), halo, bc_impl |
| `xfwd_el` | elastic, elastic_pml, sources (forward), seismograms, utils, timescheme, halo, bc_impl |
| `xasi` | the two above + coupling_impl |
| `xwestervelt` | as `xfwd_ac` + westervelt (`westervelt_solve_accel`) |

This matches 4.1. Kernels in in-scope files that no forward run calls:
- adjoint only: `add_adjoint_source_kernel`, `compute_nl_kl_ac_kernel`;
- TASI/heat only: the 5 implicit timescheme kernels.

`fill_abs_buffer` runs in forward runs that save the boundary state.

**Per kernel, in scope.** All are fp32-clean: the only `double` is the
`reduceAbsMax<double>` instance, unused when `Real` is float. "bufs" counts
Views and pointers. "words" counts the 4-byte params, including the View
extents. "tg" is threadgroup bytes in fp32. Nothing in scope needs anything
outside MSL. The CUDA constructs map as follows:
- dynamic `__shared__` → `[[threadgroup(0)]]`;
- `__shfl_down_sync` → `simd_shuffle_down`/`simd_max` (Apple7+);
- `__float_as_uint` → `as_type<uint>`;
- `__launch_bounds__(128,4)` → `[[max_total_threads_per_threadgroup(128)]]`
  (the occupancy hint is dropped);
- `WSEM_USE_CURVSYS` → the same `#if` in the `.metal` files;
- the `ViewFixed` slabs in the kernel bodies → fixed strides in `common.h`.

| File | Kernel | bufs | words | tg | atomics | Notes |
|---|---|---|---|---|---|---|
| utils | `reduceAbsMax<Real>` | 2 | 1 | 128 | max (uint) | warp shuffle |
| utils | `apply_massinv_kernel` | 2 | 1 | 0 | | |
| utils | `fill_abs_buffer_kernel` | 6 | 16 | 0 | | bool |
| timescheme | `newmark_update_kernel_0/1` | 3/2 | 3/2 | 0 | | |
| timescheme | `RK_update_kernel_1/2` | 2/2 | 3/3 | 0 | | |
| timescheme | 5 implicit kernels | 3-5 | 2-7 | 0 | | TASI/heat only |
| sources | `add_forward_source_kernel` | 5 | 18 | 0 | add f | |
| sources | `add_forward_source_visco_ac_kernel` | 8 | 22 | 0 | add f | uint8 View |
| sources | `add_adjoint_source_kernel` | 5 | 17 | 0 | add f | adjoint only |
| seismograms | `compute_seismogram_dof_kernel` | 5 | 12 | 512 | | tree reduction |
| seismograms | `compute_seismogram_elemwise_kernel` | 4 | 11 | 512 | | tree reduction |
| halo | `halo_pack_buffer_kernel` | 3 | 5 | 0 | | |
| halo | `halo_unpack_buffer_kernel` | 3 | 5 | 0 | add f | |
| acoustic | `compute_displ_ac_kernel` | 9 | 19 | 612 | | |
| acoustic | `compute_pml_displ_ac_kernel` | 15 | 40 | 612 | | bool |
| acoustic | `compute_internal_force_ac_kernel` | 7 | 14 | 1636 | add f | MT2 first kernel |
| acoustic | `compute_att_force_ac_kernel` | 12 | 27 | 0 | add f | |
| acoustic | `update_att_ddchi_ac_kernel` | 9 | 20 | 0 | | |
| acoustic | `compute_att_ddchi_rhs_ac_kernel` | 8 | 19 | 0 | | |
| acoustic_pml | `compute_pml_force_ac_gpu_kernel` | 12 | 32 | 1636 | add f | bool, launch bounds |
| elastic | `compute_strain_el_kernel` | 8 | 19 | 1636 | | |
| elastic | `compute_pml_strain_el_kernel` | 11 | 37 | 1636 | | bool |
| elastic | `compute_internal_force_el_kernel<LinearElastic>` | 7+3 | 15+8 | 1636 | add f | **model by value** (C1) |
| elastic | `compute_internal_force_el_kernel<ViscoElastic>` | 7+10 | 15+29 | 1636 | add f | **model by value** (C1) |
| elastic_pml | `compute_pml_force_el_kernel<LinearElastic>` | 12+3 | 35+8 | 4708 (curvsys 9316) | add f | **model by value** (C1), bool, launch bounds |
| bc_impl | `apply_dirichlet_zero/identity_kernel` | 2/3 | 2/6 | 0 | | |
| bc_impl | `apply_dirichlet_bc_kernel` | 5 | 15 | 0 | | |
| bc_impl | `apply_roller/traction/discontinuity_bc_kernel` | 5/6/8 | 15/17/22 | 0 | add f | |
| coupling_impl | `add_coupling_forces_el2ac_kernel` | 20 | 49 | 0 | add f | `char`, 2 bool |
| coupling_impl | `add_coupling_forces_ac2el_kernel` | 20 | 46 | 0 | add f | `char`, 2 bool |
| westervelt | `westervelt_solve_accel_kernel` | 6 | 3 | 0 | add (int) | bool |
| westervelt | `compute_nl_kl_ac_kernel` | 4 | 7 | 0 | | adjoint only |

**Out of scope** (49 kernels) are in frechet_ac, frechet_el, frechet_heat,
adjoint_ops, heat_eq, thermoelastic, gravity and spmat_blas.
- They need at most 27 buffers and 67 words.
- fp64 appears in spmat_blas (double accumulation, `double` and `int64_t`
  scalars) and in gravity's `hydrostatic_residual_kernel` (a double CAS atomic
  into a `double*`).
- gravity's `grad_source_kernel` takes an `enum class GradSource`, a 4-byte
  enum, accepted as a word.

**Corrections** (proposed by MT0; accepted by the planner 2026-11-20 as D8/D9,
section 5, and applied)

- **C1 (blocks the METAL compile of elastic.cu and elastic_pml.cu, in scope).**
  `compute_internal_force_el_kernel<Model>` and
  `compute_pml_force_el_kernel<Model>` take the constitutive model **by
  value**:
  - `LinearElastic` holds 3 Views + a bool (3 buffers, 8 words);
  - `ViscoElastic` holds 10 Views + 2 bools (10 buffers, 29 words).

  Under 4.3 that is a compile error, and the syntax gate shows exactly this.
  With the model's members counted, the kernels still fit the limits (17
  buffers / 44 words at most). Options:
  - (a) A model lists its members, e.g. `auto args() const { return
    std::tie(mu, kappa, c21, anisotropy); }`, and `gpu::metal::launch` expands
    any argument that has `args()` in place. The MSL side rebuilds the struct
    from those slots. Launch sites stay one to one: about 10 lines in
    `utils.cuh` and one member per model.
  - (b) The two launchers pass the members explicitly under `#ifdef
    WSEM_GPU_METAL`.
  - (c) The model goes in an argument buffer. That needs Tier-2 argument
    buffers and `useResource`, i.e. more backend code.

  Recommended: (a). **Accepted (D8), applied:** `LinearElastic::args()` and
  `ViscoElastic::args()` return `std::tie` of the members in declaration order,
  and `gpu::metal::launch` expands any argument that has `args()` (trait
  `has_args`). The MSL order is written next to each `args()`.
- **C2 (blocks the METAL compile of spmat_blas.cu, out of scope).**
  - `axpy_kernel` and `copy_scaled_kernel` take `double a`, and all 7 kernels
    take `int64_t n`, so the gate fails there.
  - The file is never run on Metal (`SpMatOpBase` refuses), but it must still
    compile for `libkernels` to link.

  Options:
  - (a) The 7 spmat launchers abort under METAL (`#ifdef WSEM_GPU_METAL`,
    `"... not on the Metal backend"`).
  - (b) CMake leaves spmat_blas.cu out under METAL, and `spmat_blas.cpp`'s GPU
    branch aborts.
  - (c) `launch` accepts 8-byte scalars as two words. MSL has `long` but no
    `double`, so this only makes sense once there is an fp64 strategy.

  Recommended: (a). It keeps the static_assert strict for every in-scope
  kernel. **Accepted (D9), applied:** under `WSEM_GPU_METAL` the spmat launches
  are replaced by `mpi::abort("<launcher>: not available on the Metal backend
  (fp64)")`.

Small things, handled in MT1:
- `char SIMU_TYPE` (coupling) is widened to int, like bool.
- 4-byte enums are accepted as a word.
- `reduceAbsMax` launches via `_T` with `Real`.
- View extents are checked at run time to fit `uint`; otherwise it aborts with
  the kernel name.
- `gpu::grid_size` returns unsigned and is converted to int.

Notes for MT2:
- An empty View can reach a launcher with a null `data_handle()` (e.g. no weak
  discontinuity), so `bind_buffer` must accept `nullptr`.
- `dispatch` rounds `shmem` up to a multiple of 16 B.

### 4.8 MT1 results (2026-11-20)

- All 90 launches are written `WSEM_LAUNCH`/`WSEM_LAUNCH_T`: 84 plain, 6 `_T`
  (`reduceAbsMax<Real>`, the 2 model kernels, the 3 spmat templates).
- 32 `#ifndef WSEM_GPU_METAL` sections cover the 20 kernel files; `mxm.cuh`
  has its own guard.
- `sources.cu`'s `SRC_BLOCK` moved out of the guarded anonymous namespace.
- `acoustic_pml.cu`'s two `dim3` lines are now `int`.
- Refusals at init on `gpu::backend() == Metal` (with `--gpu_mode`):
  - `AdjointOpt::initialize` (every `--adjoint`);
  - `TASISolver::initialize`, `GASISolver::initialize`, `HeatSolver::initialize`;
  - `SpMatOpBase::SpMatOpBase` (every Krylov operator, e.g. `xfwd_grav0`).
- The MT2 sources are written on the cluster (section 4.9); the Mac session
  builds, runs and fixes them.
- Gates (logs in `wsem_gpu_port/logs/*mt1*`):

  | Gate | Result |
  |---|---|
  | CUDA sm_90 SASS vs HEAD 9e4ed10 | 99/99 + 8/8 functions identical, 0 different |
  | CUDA tests | test-device 7/7, ctest 36/36 |
  | HIP gfx90a;gfx942 | builds, test-host 29/29, 113 kernels per arch wave64, the same 12 warnings as before |
  | CPU | builds (the same 3 warnings), ctest 29/29 |
  | METAL syntax (`scripts/metal_syntax.sh`, gcc 12.3 and clang 19) | 19/22 files ok |

  The 3 files the syntax gate failed had only the intended static_asserts:
  - `elastic.cu`: model by value, 2 instances (C1);
  - `elastic_pml.cu`: model by value, 1 instance (C1);
  - `spmat_blas.cu`: `double`, `int64_t` (C2).

  With D8/D9 applied, all 22 files pass (section 4.9).

### 4.9 MT2 sources, written on the cluster (2026-11-20)

The sources below are syntax-checked only, never built on macOS. The Mac
session follows the checklist in 4.5.

| File | What |
|---|---|
| `src/share/gpu/resource.cpp` | CUDA/HIP part under `!WSEM_GPU_METAL`; the globals, `initialize()` and `backend()` are shared |
| `src/share/gpu/resource_metal.cpp` | the Metal backend (4.3), the one TU with `NS_/MTL_PRIVATE_IMPLEMENTATION` |
| `CMakeLists.txt`, `src/share/`, `src/kernels/CMakeLists.txt` | METAL branch (see below) |
| `src/kernels/metal/common.h` | `DView`, `dchidxi_single`/`dudxi_single`/`dudxi` for any address space, `atomic_add`, `atomic_max_nonneg` |
| `src/kernels/metal/acoustic.metal` | `compute_internal_force_ac_kernel` only |
| `tests/unit_tests/gpu_api.cpp` | `GpuApiDevice` (5 tests), on every backend |
| `tests/unit_tests/acoustic_force_device.cpp` | `AcousticForceDevice`: device vs host fp32, plus the go/no-go timings |
| `benchmarks/build_metal.sh` | the Mac runbook script |

`resource_metal.cpp` (4.3):
- device and one queue;
- `StorageModeShared` buffers with a sorted registry mapping a pointer to
  (buffer, offset);
- copies are flush + wait + `std::memcpy`; events are sync points;
- the metallib comes from `$WSEM_METALLIB` or the executable's directory;
- a pipeline cache, which aborts with `"<name>: not implemented on the Metal
  backend"` for a missing kernel;
- `threadExecutionWidth == WSEM_WARP_SIZE` is checked at the first pipeline;
- `bind_buffer(nullptr)` binds a 16-byte dummy buffer;
- `dispatch` rounds `shmem` up to 16 B.

CMake METAL branch:
- refuses non-Darwin hosts and `WSEM_USE_DOUBLE`;
- needs `WSEM_METALCPP_DIR`;
- links the Foundation, Metal and QuartzCore frameworks;
- compiles the `.cu` files with `LANGUAGE CXX` + `-x c++`;
- builds `.metal` → `.air` → `wsem.metallib` in `EXECUTABLE_OUTPUT_PATH`, with
  `-DWSEM_NPOL` read from `include/constants.hpp`;
- `resource_metal.cpp` is filtered out of every other build;
- the device tests get `WSEM_METALLIB` in their environment.

`NGLL` is not a compile definition: it is `NPOL + 1` in `constants.hpp`
(`NPOL = 4`), and only `WSEM_DIM` is a `-D`. MSL rejects that header's plain
`constexpr` program-scope globals, since they must be `constant`. So CMake
reads `NPOL` from it, and `common.h` sets `NGLL = WSEM_NPOL + 1`. That keeps a
single source of truth.

The out-of-scope `*Device` suites skip on Metal: HeatKernel, ThermoelasticKernel
(2 tests), TASIOperator, TASIBlocks.

Gates (logs `wsem_gpu_port/logs/*mt2*`):

| Gate | Result |
|---|---|
| CUDA sm_90 SASS vs HEAD 9e4ed10 | 99/99 + 8/8 identical, 0 different |
| CUDA tests | test-device 9/9 (+ `unit_gpu_api`, `unit_acoustic_force`), ctest 40/40 |
| HIP gfx90a;gfx942 | builds, test-host 31/31, the same 12 warnings |
| CPU | builds (the same 3 warnings), ctest 31/31 |
| METAL syntax gate, gcc 12.3 and clang 19 | 22/22 |
| `resource_metal.cpp` | clang 19 `-fsyntax-only -fblocks` passes against metal-cpp (tag `release/metal-cpp_macOS26_iOS26`) with 8 stub macOS headers (`wsem_gpu_port/metal/stubs`) |
| `acoustic.metal` | clang `-fsyntax-only` as C++17 passes against a `<metal_stdlib>` shim (`wsem_gpu_port/metal/mslshim`) |

Go/no-go reference numbers on one H100 (`AcousticForceDevice`, 32768 elements,
fp32):

| Quantity | Value |
|---|---|
| max rel. error vs host | 6.3e-8 |
| device | 2.62e8 elements/s |
| host (1 thread) | 1.33e6 elements/s |
| launch + sync | 8.7 us |
| batched launch | 2.7 us |

### 4.10 Metal launchers in the .metal files (U16-U19), acoustic/elastic ports (U15), rev. 2026-11-21

Supersedes the shared-launcher part of 4.2 (WSEM_LAUNCH, `#ifndef
WSEM_GPU_METAL` in the .cu files, `.cu` compiled as C++) and the MT3-MT5
order of 4.5 for the files below. Everything else of 4.3/4.4/4.9 stays.

**The idea (U19).** `kernels/<family>.cpp` keeps its pattern unchanged:
each `xxx_gpu(View...)` is declared with `{}` without `WSEM_USE_GPU`, and `;`
with it. The `;` case is defined in `gpu/<family>.cu` for CUDA/HIP and in
`metal/<family>.metal` for Metal. A `.metal` file holds both halves, like a
`.cu`:

```cpp
// src/kernels/metal/acoustic.metal
#if defined(__METAL_VERSION__)        // xcrun metal: the MSL kernels
#include "common.h"
[[kernel]] void compute_internal_force_ac_kernel(device const float* displ_p [[buffer(0)]], ...) { ... }
#else                                 // C++ compiler: the launchers
#include "kernels/metal/common.h"
namespace WaveSem3D::kernels {
void compute_internal_force_ac_gpu(View<const Real,3> displ, ..., View<Real,1> force,
                                   int ispec_start, int offset)
{
    const int nspec_used = ...;                 // host logic as in gpu/acoustic.cu
    gpu::metal::launch("compute_internal_force_ac_kernel", nspec_used, NGLL3PAD, shmem_bytes)(
        displ, jacodet, jacomat, conn, libgll::d_hprimeT, libgll::d_wgll_elem,
        force, ispec_start, offset);           // the CUDA argument list, verbatim
}
}
#endif
```

`__METAL_VERSION__` is predefined by the Metal compiler (MSL spec, 1.x
"Preprocessor"). CMake compiles each `.metal` twice: `xcrun metal` -> `.air`
-> `wsem.metallib` (kernel half), and the C++ compiler with `LANGUAGE CXX`
and `-x c++` into the `kernels` library (launcher half).

**Binding (pointers and extents out of the Views).** MSL kernels take raw
pointers (no std library, no mdspan), so the launcher extracts them. One
call, `gpu::metal::launch(name, grid, block, shmem)(args...)`, takes the CUDA
argument list as is: each View binds `data_handle()` to the next buffer slot
and appends its extents (uint) to the params, a pointer binds a buffer, a
4-byte scalar is one param word, a model expands via `args()`. This is the
MT1/MT2 template; it moves to the host half of `metal/common.h`.
`common.h` thus has two halves too: MSL helpers (DView, mxm, atomics, simd)
under `__METAL_VERSION__`, the launch template otherwise. The backend
primitives `bind_buffer/bind_params/dispatch` are declared in a METAL-only
part of `share/gpu/gpu.hpp` and implemented in `resource_metal.cpp`. No new
`.hpp`/`.cpp` in `src/kernels`.

**Layout after R1.**

| Path | CUDA/HIP build | METAL build |
|---|---|---|
| `kernels/*.cpp` (host dispatch, `{}` / `;` declarations) | yes, unchanged | yes, unchanged |
| `kernels/gpu/*.cu`, `mxm.cuh`, `common.cuh` | yes, **byte for byte 9e4ed10**, plain `<<<>>>` (U17) | no |
| `kernels/metal/<family>.metal`, one per `.cu` (20) | no | kernel half -> metallib; launcher half -> C++ |
| `kernels/metal/common.h` | no | both halves |
| `share/quadrature/quadrature.cu` | yes, 9e4ed10 | no |
| `share/quadrature/quadrature.metal` (launcher half only: the tables into ordinary buffers, today's METAL branch) | no | C++ only |
| `share/gpu/utils.cuh` | yes, 9e4ed10 | not included |
| kept from MT1/MT2: `resource.cpp` split, `resource_metal.cpp`, `gpu::backend()`, `MemoryPool.cpp` METAL branch, `constituitive.hpp` `name`/`args()`, init refusals, `GpuApiDevice`/`AcousticForceDevice` | yes | yes |

**Unported launchers.** Every declared `xxx_gpu` needs a Metal definition to
link. A family not (yet) ported gets its `metal/<family>.metal` with only a
launcher half of one-line aborts (`"<name>: not available on the Metal
backend"`); inside a ported family, the skipped launchers (adjoint-only,
implicit schemes) abort in the same file. So `gpu/` and `metal/` match one to
one, 20 files each, and a family is ported by filling its file in.

**metal-cpp (U18).** `WSEM_METALCPP_DIR` stays as an override; if it is
empty or lacks `Metal/Metal.hpp`, configure clones
`https://github.com/apple/metal-cpp.git` at `WSEM_METALCPP_TAG` (cache
variable, default `release/metal-cpp_macOS26_iOS26`) into
`external/metal-cpp` with the existing `fetch_dep_source` (shallow, skipped
once present; `external/` is gitignored). The lookup moves below the
definition of `fetch_dep_source` (METAL only); a failed clone is a
FATAL_ERROR naming the override. `build_metal.sh` and the README drop the
manual download.

**Rule for later changes:** a launcher change in `gpu/<family>.cu` is
mirrored in `metal/<family>.metal`, enforced by the drift check.

**Checks (Linux; scripts in wsem_gpu_port/scripts).**
- *Drift check* (`msl_signature_check.py`): per kernel, the CUDA launch in
  `gpu/*.cu` and the Metal launch in the launcher half of `metal/*.metal`
  have the same argument expressions in the same order (grid/block/shmem
  where textual); the binding derived from the CUDA kernel's parameter list
  equals the MSL kernel's `[[buffer(i)]]` list (count, order, element type,
  const) and params struct (count, order, int/uint/float). Fails on any
  mismatch or a ported launcher without its MSL kernel.
- *Link check*: compile `kernels/*.cpp` with the METAL defines and the
  launcher halves of `metal/*.metal` + `quadrature.metal` (`-x c++ -c`,
  stub Apple headers); with `nm`, every `*_gpu` undefined in `kernels/*.cpp`
  is defined exactly once.
- *Syntax*: `metal_syntax.sh` (launcher halves, `resource_metal.cpp`,
  `MemoryPool.cpp`), `msl_syntax.sh` (kernel halves through the MSL shim,
  with `__METAL_VERSION__` defined).
- *CUDA/HIP/CPU*: SASS vs `sass_w64_*` identical, test-device + ctest, HIP
  build + test-host, CPU build + tests.

**Stages.**
- **R1, restructure (cluster).** Save the MT1 `.cu` to
  `wsem_gpu_port/mt1_cu_backup/` (reference argument lists); restore
  `kernels/gpu/*.cu`, `mxm.cuh`, `share/gpu/utils.cuh`, `quadrature.cu` to
  9e4ed10 (tracked `*.bak` untouched). Move the launch template into
  `common.h`'s host half and the primitives into `gpu.hpp`; add
  `quadrature.metal`; the 20 `metal/<family>.metal` with launcher halves
  (acoustic: `compute_internal_force_ac_gpu` real, the rest aborts; other
  families aborts only); CMake METAL: `kernels/*.cpp` + `metal/*.metal` as
  CXX (`-x c++`), `metal/*.metal` also -> metallib, share `.cpp` +
  `quadrature.metal`, no `.cu`; non-METAL builds ignore `.metal`. The
  metal-cpp fetch (U18), its clone step tested on Linux by a small CMake
  script calling the same function. Gate: all checks above.
- **K1, ports (cluster), per family (fill the kernel half, turn the aborts
  into launchers):**
  1. utilities: `utils` (incl. `reduceAbsMax_f`), `timescheme` (explicit
     schemes), `sources`, `seismograms`, `halo`;
  2. `acoustic`, `acoustic_pml`;
  3. `elastic`, `elastic_pml` (LinearElastic and ViscoElastic instances);
  4. `coupling_impl`, `bc_impl`.
  Stay aborts: launchers reached only by `--adjoint`, implicit schemes
  (TASI/heat) or Krylov (checked by reachability, each listed with its
  reason), the out-of-scope families (frechet_*, adjoint_ops, heat_eq,
  thermoelastic, gravity, spmat_blas) and `westervelt` (W1). Porting rules as
  4.3: line for line, same accumulation order, f literals, `simd_*` with warp
  size 32, atomics via `common.h`. The drafts of the stopped run
  (`metal/acoustic.metal`, `metal/acoustic_pml.metal`, the larger
  `common.h`) become the kernel halves of K1.2 and are reviewed by the drift
  check like new code. Gate per family: drift, link, syntax checks clean;
  after K1.3 one more device test, `ElasticForceDevice` (LinearElastic,
  device vs host fp32), green on CUDA.
- **Mac (MT2 checklist, extended).** Build; `GpuApiDevice`,
  `AcousticForceDevice`, `ElasticForceDevice`; the go/no-go numbers; then
  CPU-fp32 vs Metal on the S0 acoustic, elastic and fluid-solid decks, PML on
  and off, NP=1 and 2, field by field (`scripts/run_examples.sh`,
  `compare.py`).

Size: R1 is a revert plus moving existing code; K1 is ~38 launches / ~40
kernels across 11 families; ~50 one-line aborts.

Risks: the launcher copies drift (drift check); an abort's signature differs
from its declaration (link check on Linux, link error on the Mac, never
silent); AppleClang must accept a `.metal` source as C++ with `-x c++` and
`LANGUAGE CXX` (as the `.cu` trick did on Linux; first thing the Mac checks);
MSL ports are only syntax-checked until the Mac run.

### 4.11 R1/K1 results (2026-11-21)

**R1 (restructure).**
- The MT1 `.cu`, `mxm.cuh`, `utils.cuh`, `quadrature.cu` and the stopped run's
  drafts are saved in `wsem_gpu_port/mt1_cu_backup/`. `src/kernels/gpu/*.cu` (20,
  not the tracked `*.bak`), `mxm.cuh`, `share/gpu/utils.cuh`,
  `share/quadrature/quadrature.cu` are back to 9e4ed10 (`git diff 9e4ed10` on them
  empty).
- `gpu::metal::launch` (+ `kernel_name`/`type_tag`, `view_rank`, `has_args`, the
  4-byte static_asserts, the extent check) moved to the host half of
  `metal/common.h`, call form `launch(name, grid, block, shmem)(args...)`. The
  primitives are declared in a `WSEM_GPU_METAL` block at the end of `gpu.hpp`;
  `resource_metal.cpp` no longer includes `utils.cuh` (uses `WSEM_WARP_SIZE`).
- 20 `metal/<family>.metal`, `share/quadrature/quadrature.metal`; CMake METAL
  compiles no `.cu` (`kernels/*.cpp` + `metal/*.metal` as CXX, `-x c++`;
  share: `.cpp` + `quadrature.metal`); non-METAL builds glob only `*.cu`, so they
  never see a `.metal`.
- metal-cpp (U18): `WSEM_METALCPP_DIR` override, else `fetch_dep_source` clones
  `WSEM_METALCPP_TAG` into `external/metal-cpp`. `fetch_dep_source` got an
  optional trailing hint, appended to its failure message (it names the
  override). Tested on Linux with `wsem_gpu_port/scripts/r1_fetch_test.cmake`,
  which copies `fetch_dep_source` and the METAL lookup out of CMakeLists.txt at
  run time and runs them under `cmake -P`: clone (f567ed8 "metal-cpp for macOS26,
  iOS26"), second run skipped, override used without a clone, a bad tag and a
  clone dir without `Metal/Metal.hpp` both FATAL_ERROR naming the override.

**K1 (ports).** 31 of the 90 launches are ported, 32 MSL kernels (the
`compute_internal_force_el_kernel` launch has two instances). In the 12 in-scope
files, 9 launchers abort, each checked by reachability from the solvers:

| File | Launch (kernel) | Metal | Reason |
|---|---|---|---|
| utils | `reduceAbsMax` (`reduceAbsMax_f`), `apply_massinv_kernel`, `fill_abs_buffer_kernel` | ported | |
| timescheme | `newmark_update_kernel_0/1`, `RK_update_kernel_1/2` | ported | |
| timescheme | `newmark_implicit_{predict,correct,history,advance}_kernel`, `crank_nicolson_advance_kernel` | abort | called only from `solver/timescheme/newmark_implicit.cpp` / `crank_nicolson.cpp`, i.e. TASI and heat, refused on Metal |
| sources | `add_forward_source_kernel`, `add_forward_source_visco_ac_kernel` | ported | |
| sources | `add_adjoint_source_kernel` | abort | called only under `SIMU_TYPE == 'A'` (acoustic/elastic `compute_forces.cpp`) and by the heat solver: adjoint |
| seismograms | `compute_seismogram_dof_kernel`, `compute_seismogram_elemwise_kernel` | ported | |
| halo | `halo_pack_buffer_kernel`, `halo_unpack_buffer_kernel` | ported | |
| acoustic | `compute_displ_ac`, `compute_pml_displ_ac`, `compute_internal_force_ac`, `compute_att_force_ac`, `update_att_ddchi_ac`, `compute_att_ddchi_rhs_ac` (`_kernel`) | ported | |
| acoustic_pml | `compute_pml_force_ac_gpu_kernel` | ported | |
| elastic | `compute_strain_el_kernel`, `compute_pml_strain_el_kernel`, `compute_internal_force_el_kernel` (`_LinearElastic`, `_ViscoElastic`) | ported | |
| elastic_pml | `compute_pml_force_el_kernel` (`_LinearElastic`) | ported | |
| coupling_impl | `add_coupling_forces_el2ac_kernel`, `add_coupling_forces_ac2el_kernel` | ported | |
| bc_impl | `apply_dirichlet_zero`, `apply_dirichlet_bc`, `apply_roller_bc`, `apply_traction_bc`, `apply_discontinuity_bc` (`_kernel`) | ported | `apply_roller_bc` has no caller today; ported anyway (forward, 30 lines) |
| bc_impl | `apply_dirichlet_identity_kernel` | abort | `BCManager::apply_identity` (heat, TASI `spmat.cpp`) and `solver/gravity/solve.cpp`: implicit/Krylov only |
| westervelt | `westervelt_solve_accel_kernel`, `compute_nl_kl_ac_kernel` | abort | W1 not taken; `compute_nl_kl_ac` is adjoint only (`adjoint/WesterveltKernel.cpp`) |

Out-of-scope families, all launchers abort (50 launches): `frechet_ac` 4,
`frechet_el` 8, `adjoint_ops` 3 (adjoint only); `frechet_heat` 3, `heat_eq` 1,
`thermoelastic` 6 (TASI/heat); `gravity` 18 (GASI, `solver/GASI/time_evolution.cpp`,
and the Krylov gravity solves); `spmat_blas` 7 (Krylov, fp64). The full
90-row table: `python3 wsem_gpu_port/scripts/msl_signature_check.py <src> --table`.

How the ports read:
- MSL kernel = the CUDA body with `threadIdx_x`/`blockIdx_x`/`blockDim_x`/`gridDim_x`
  bound to the thread-position attributes, Views rebuilt as `DView` from the
  buffer pointer and the params extents, `ViewFixed` slabs as `Fixed2/3/4`, the
  `mxm.cuh` helpers with the same signatures (`compute_dudxi`, `compute_dudxi_single`,
  `compute_dchidxi_single`, output by reference), `atomicAdd` -> `atomic_add`,
  `atomicMax` on the bits -> `atomic_max_nonneg`, `__shfl_down_sync` ->
  `simd_shuffle_down`.
- Renames forced by MSL: a loop variable `p` clashing with the params struct `p`
  became `q`/`s`; `const float half` became `onehalf` (`half` is an MSL type).
- Templated kernels: the body is a `static inline` template, and each instance
  is a thin `[[host_name("k_<Model>")]] [[kernel]]` with its own buffer list
  (the model's Views first, as `args()` expands them) that rebuilds the model
  struct and calls the body.
- The metallib is compiled with `-fmetal-math-mode=safe
  -fmetal-math-fp32-functions=precise` (not in 4.3): the default `fast` mode
  allows reassociation, which would break the CUDA accumulation order, and
  assumes no INF/NaN; `safe` keeps contraction within a statement, as nvcc does.

**Checks** (Linux; `wsem_gpu_port/scripts/metal_checks.sh`, logs
`wsem_gpu_port/logs/*r1*`, `*k1*`):
- New/updated scripts: `metal_syntax.sh` (launcher halves, `quadrature.metal`,
  `MemoryPool.cpp`, `resource_metal.cpp` vs metal-cpp + stubs), `msl_syntax.sh`
  (kernel halves; besides the C++17 shim, a C++ for OpenCL 2021 mode with real
  address spaces, `metal/mslshim_cl`, which catches address-space mismatches and
  caught `half`), `metal_link_check.sh`, `msl_signature_check.py`,
  `metal_checks.sh` (all of them, plus `WSEM_USE_CURVSYS` variants).
  The drift check was tested negatively (swapped launch arguments, a wrong
  buffer element type, a missing params field, a renamed MSL kernel, a renamed
  launch: each reported).

| Gate | R1 | K1 (final) |
|---|---|---|
| `git diff 9e4ed10` on the reverted files | empty | empty |
| CUDA sm_90 SASS vs `sass_w64_*` | 99/99 + 8/8 identical | 99/99 + 8/8 identical |
| CUDA test-device / ctest | 9/9, 40/40 | 10/10, 42/42 |
| `ElasticForceDevice` on the H100 | - | max rel. error 7.2e-8 (`AcousticForceDevice` 6.3e-8, 2.66e8 elements/s, launch + sync 9.1 us, batched 2.8 us) |
| HIP gfx90a;gfx942 | builds, test-host 31/31, 12 warnings | builds, test-host 32/32, 12 warnings |
| CPU | builds (3 warnings), ctest 31/31 | builds (3 warnings), ctest 32/32 |
| METAL host syntax, gcc / clang / CURVSYS | 23/23 each | 23/23 each |
| MSL syntax, both shims, plain / CURVSYS | 20/20 (6 draft kernels in acoustic) | 20/20, 32 kernels |
| link check | 97/97 `*_gpu` defined once, 0 undefined `WaveSem3D::` symbols | same |
| drift check | 1 launch ported, ok | 31 ported, ok |
| METAL CMake branch on Linux (`k1_metal_cmake.sh`: tree copy without the Darwin check, fake `xcrun`) | - | configures; `libkernels` = 21 `.cpp` + 20 `.metal` objects (gcc, `-x c++`; CMake adds a second `-x c++` itself, CMP0119), no `.cu`; `quadrature.metal.o` builds; 20 `.air` rules + `wsem.metallib` run |

**Risks for the Mac** (beyond 4.5's checklist):
- AppleClang must take `.metal` as C++ (`LANGUAGE CXX` + `-x c++`); first thing
  to check. Fallback: a one-line `.cpp` including the `.metal` (needs the planner).
- The kernel halves were only seen by shims: MSL-specific rejections (attribute
  order, address space in template arguments, lambdas, in-kernel `threadgroup`
  arrays, the two math-mode options) can only show up in `xcrun metal`.
- `DView` indexes in 32-bit `uint` (mdspan: `size_t`): a View with more than
  2^32 elements would wrap. Extents are checked to fit `uint`, products are not.
- Float atomics in the scatters make Metal runs, like CUDA, not bitwise
  reproducible; deck tolerances come from the first run.
- `ElasticForceDevice` covers `LinearElastic` only; the `ViscoElastic` instance
  (17 buffers, 44 words) is first exercised by the attenuating elastic deck.

### 4.12 K2: adjoint on Metal (2026-12-08)

Ported, line for line with the CUDA kernels (20 MSL kernels): `frechet_ac` (4),
`frechet_el` (8: rho, hess, noatt iso/aniso, att iso/aniso, boundary el and
fluid-solid coupling), `adjoint_ops` (3), `add_adjoint_source_kernel`, and
`westervelt` (2: `westervelt_solve_accel_kernel`, `compute_nl_kl_ac_kernel`; W1
taken, so `xwestervelt` runs too). `AdjointOpt::initialize` no longer refuses
Metal. `AcousticKernel::observe_step` integrates psi with `spmat_axpy<float,float>`
(interface kernels): `spmat_blas.metal` runs it through the Metal-only
`axpy_f32_kernel` (MSL has no double: `a = a_hi + a_lo`, `y = fma(a_hi, x,
fma(a_lo, x, y))`; at most 1.5 float ulps of max(|y|,|a x|) against the exact
value, CUDA's double form 1.0; the explicit fmas leave nothing to contract), the
other `spmat_*` launchers still abort (Krylov, fp64). The drift check got a
`METAL_ONLY` exception table for it. The `WSEM_INTERNAL_FORCE_EL_*` macros of
`elastic.metal` were expanded inline, which the drift check cannot see through.

Checks (Linux): drift, MSL syntax (both shims), host syntax (gcc, clang,
CURVSYS), link check; CPU build + host ctest 33/33; a CUDA-vs-MSL execution
test (`fuse_bench/metal_adj/adjexec.py`): each MSL kernel and its CUDA body run as
C++ under the same deterministic block scheduler on identical random inputs, 6
seeds per kernel (40 for the sources), all buffers bit for bit identical; two
planted index bugs were caught. Remaining Metal aborts are reachable only from
TASI, GASI, heat and the Krylov solves, all refused at init. Not yet run on a Mac.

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
- U15 (user, 2026-11-21): port all acoustic/elastic-related kernels of
  kernels/gpu to kernels/metal now, on the cluster, before the MT2 go/no-go
  run on the Mac (supersedes "MT3 starts only on go" for these files). The
  ports are syntax- and signature-checked on Linux; the Mac run validates them.
- U16 (user, 2026-11-21): a METAL build compiles only src/kernels/metal/
  (Metal launchers xxx_gpu in metal/*.cpp, MSL kernels in metal/*.metal,
  abort stubs for the rest) and skips every kernels/gpu/*.cu, which go back to
  plain CUDA/HIP (no WSEM_LAUNCH, no METAL guards). Supersedes U10/V2's shared
  launchers; the two launcher copies are kept in step by a check script.
- U17 (user, 2026-11-21): CUDA/HIP launchers use plain `<<<>>>`; every .cu
  file is reverted (no WSEM_LAUNCH).
- U18 (user, 2026-11-21): CMake downloads metal-cpp when it is not found.
- U19 (user, 2026-11-21): no new host files: `kernels/*.cpp` keep their `{}` /
  `;` declarations, and the `;` case for Metal is written in
  `metal/<family>.metal` (launcher half under `#ifndef __METAL_VERSION__`,
  MSL kernels under it). The launcher extracts pointers/extents from the
  Views. Refines U16.
- U20 (user, 2026-11-21): no View wrapper in the MSL halves ("always stick
  to raw pointers"): `DView`/`Fixed2/3/4` are gone; kernels and device
  helpers take `device/threadgroup T*` plus `uint` extents, models hold
  pointers plus extents, indices are written out row-major. Done as R2 by
  `wsem_gpu_port/scripts/r2_rawptr.py`; checked by `r2_exec_diff.py` (all 32
  kernels run as C++ on Linux, old vs new, random data, plain and CURVSYS,
  3 seeds: 1476 buffers bit-identical; three planted index bugs all caught)
  and a no-DView guard in `metal_checks.sh`. Background: the first macOS CI
  run (7d6b26f) showed that xcrun metal rejects `T*`/`T&` of a template
  parameter in the template definition.
- W1 (open; recommended: not now): port `westervelt.cu` in K1 too (it is in
  the V4 scope, but was not in the user's request of 2026-11-21).
- V1 (user, 2026-11-20: yes): no standalone prototype; the first kernel is
  built inside the real code (MT2), and its measurements are the go/no-go.
- V2 (user, 2026-11-20: yes): the launch macro mirrors `<<<>>>` exactly,
  `WSEM_LAUNCH(k, grid, block, shmem, stream)(args...)`, keeping the
  `auto stream = (gpu::gpuStream_t)gpu::stream_compute;` lines;
  `WSEM_LAUNCH_T(..., T...)` for templated kernels.
- V3 (user, 2026-11-20: yes): Metal kernels are separate MSL files; the
  CUDA/HIP kernel bodies are not shared with Metal (no address-space macros
  in the `.cu` files).
- V4 (user, 2026-11-20: yes): scope as in 4.1 (fp32 forward: acoustic,
  elastic, ASI, Westervelt, PML, attenuation); everything else refused at
  init on Metal.

Planner decisions (not the user's):
- D8 (planner, 2026-11-20; MT0 correction C1): a constitutive model used as
  a kernel template argument lists its members through `args()` (a `std::tie`
  in declaration order); `gpu::metal::launch` expands such an argument in
  place (Views -> buffer + extents, bools -> int words). Launch sites stay
  unchanged; the MSL kernel rebuilds the model from those slots.
- D9 (planner, 2026-11-20; MT0 correction C2): under `WSEM_GPU_METAL` the
  spmat_blas launchers abort ("<name>: not available on the Metal backend
  (fp64)"); the 4-byte static_assert stays strict.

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
