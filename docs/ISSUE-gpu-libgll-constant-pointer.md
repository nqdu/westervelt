# GPU: elastic wavefield is all-zero + `misaligned address` — kernel takes constitutive model by reference

## Summary

Any GPU run (`xfwd_el --gpu_mode`) produces an **all-zero wavefield** and dies with
`GPU Failed: misaligned address` / `unspecified launch failure` (surfacing at
`DataManager.cpp:129`). The CPU path on the **same mesh/database is correct**.

Root cause (confirmed with `compute-sanitizer`): `compute_internal_force_el_kernel` (and
`compute_pml_force_el_kernel`) take the constitutive model **by reference** —
`const ConstitutiveModel& model` — as a `__global__` parameter. A reference parameter to a
CUDA kernel passes the **host address of the referent**; the kernel dereferences that host
stack pointer on the device → invalid global read.

## compute-sanitizer evidence (single rank, np=1 mesh)

```
========= Invalid __global__ read of size 8 bytes
=========     at ...compute_internal_force_el_kernel<IsoLinearElastic>(const T1 &, ...)+0x70
=========     by thread (0,0,0) in block (0,0,0)
=========     Address 0x7fff13ef6988 is out of bounds        <-- host STACK address
=========     Host Frame:...compute_internal_force_el_gpu<IsoLinearElastic>(IsoLinearElastic const&, ...)
=========     Host Frame:WaveSem3D::ElasticSolver::compute_forces(...) compute_forces.cpp:99
```

- The faulting address `0x7fff13ef6988` is in the host user-stack region.
- The read is at kernel `+0x70` — the prologue reading the `model` object's members
  (its `View` handles) through the reference.
- **Only** `compute_internal_force_el_kernel` faults (53,372 invalid reads, all at the same
  host-stack address). `compute_strain_el_kernel`, which reads
  `libgll::d_hprime.data_handle()`, does **not** fault — so the libgll `__constant__` device
  pointers are valid (an earlier hypothesis about `__constant__`/`cudaGetSymbolAddress` was
  wrong; see "Ruled out").

## Root cause

`src/kernels/gpu/elastic.cu`:

```cpp
template<typename ConstitutiveModel>
__global__ void compute_internal_force_el_kernel(
    const ConstitutiveModel& model,      // <-- reference parameter to a __global__ function
    View<const Real,3> strain, ... )
{
    ...
    model.compute_stress(...);           // dereferences the host-stack address on device
}

template<typename ConstitutiveModel>
void compute_internal_force_el_gpu(
    const ConstitutiveModel& model, ... )
{
    compute_internal_force_el_kernel<ConstitutiveModel><<<...>>>(model, ...);  // passes &model (host stack)
}
```

`src/kernels/gpu/elastic_pml.cu:237,477` — `compute_pml_force_el_kernel` /
`compute_pml_force_el_gpu` have the identical `const ConstitutiveModel& model` signature and
the same defect.

The `model` object is created on the host stack in `compute_forces.cpp` (the `run_me` macro,
`auto model = kernels::IsoLinearElastic(...)` etc.). Because the kernel parameter is a
reference, nvcc passes the address of that stack object into the kernel; on the device that
address is not accessible → invalid read.

### Why the symptoms follow

- **All-zero field:** the model's `View` handles read back as garbage/zero, so stress ≈ 0 →
  internal/PML force ≈ 0; after the source pulse the wave cannot propagate and the field
  collapses to (bit-exact) 0 ("max norm displacement = 0"). The first invalid access also
  leaves the CUDA context in an error state, so subsequent kernels in the step (source add,
  mass-inverse, newmark) stop taking effect — `displ` never advances from its initial 0.
- **`misaligned address` / `unspecified launch failure`:** dereferencing the invalid host
  address; reported asynchronously at the next blocking copy (`DataManager.cpp:129`), and it
  disappears under `CUDA_LAUNCH_BLOCKING=1`.

## Reproduction / isolation

```bash
cd EXAMPLES/solid_model
mpirun -np 2 ../../bin/xfwd_el --gpu_mode     # norm = 0 every check; crash
mpirun -np 2 ../../bin/xfwd_el                # CPU: norm peaks ~1265 then decays, exit 0
```

- Reproduces single-rank (regenerate mesh+db with `mpirun -np 1`) → not MPI/halo.
- Same mesh on CPU is correct → not the example/mesh/database.
- `compute-sanitizer --tool memcheck --report-api-errors no` pinpoints
  `compute_internal_force_el_kernel` reading a host-stack address.

## Suggested fix (not applied)

Pass the constitutive model **by value** to both the kernels and their `_gpu` launchers
(the models are small, trivially-copyable structs of `View`s, so a by-value kernel parameter
is copied into kernel parameter space — the correct pattern):

```cpp
// elastic.cu
__global__ void compute_internal_force_el_kernel(ConstitutiveModel model, ...);   // by value
void compute_internal_force_el_gpu(const ConstitutiveModel& model, ...) {         // host arg can stay ref
    compute_internal_force_el_kernel<ConstitutiveModel><<<...>>>(model, ...);
}
// elastic_pml.cu: same change for compute_pml_force_el_kernel
```

(The host-side `_gpu` wrapper may keep `const ConstitutiveModel&`; only the `__global__`
kernel parameter must be by value.)

## Verification plan once fixed

`mpirun -np 2 ./bin/xfwd_el --gpu_mode` in `EXAMPLES/solid_model` should track the CPU run
(`max norm displacement` peaking ~1265 then decaying) and exit 0 with no `misaligned
address`; `compute-sanitizer` should report 0 errors.

## Ruled out

- **libgll `__constant__` / `cudaGetSymbolAddress`:** `to_device()` builds `d_hprime` etc.
  from `&hprime_const_`, which looked susp, but `compute_strain_el_kernel` uses
  `d_hprime.data_handle()` and does **not** fault under compute-sanitizer, so those device
  pointers are valid. Not the bug.
- **Missing `libgll::to_device()` in `app/xfwd_el.cpp`:** not a bug — `initialize()` calls
  `to_device()` internally (`libgll.cpp:200`).

## Notes

- Unrelated latent bug found while investigating: 13 kernel launches in
  `acoustic.cu` / `coupling_impl.cu` / `frechet_el.cu` were on the default stream instead of
  `gpu::stream_compute` (fixed separately).
