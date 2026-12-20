# Plan: GASI adjoint on GPU (stage 6 of gasi-adjoint.md)

Status: implemented 2026-12-17 (CUDA, HIP compile-only), see section 5 for the
validation. Branch from devel c019183. Theory and decisions: gasi-adjoint.md (D1-D7);
nothing here changes them.

## 1. Survey: what blocks `xgasi --adjoint --gpu_mode`

Already on the device (used by the forward GASI run and by the ASI adjoint):
- the forward step, including 'C' replay: every forward gravity kernel of
  `kernels/gravity.cpp` has a `_gpu` launcher in `gpu/gravity.cu`; the per-step
  Poisson solve `GravitySolver::solve` is `SpMatOpGravity::cg` on device vectors
  (Jacobi PCG, `parallel_dot` in double), halo through `PhysicsHalo` on device;
- the mechanical adjoint pieces (ASI's adjoint `add_coupling_forces_*`, ElasticKernel
  with `omit_rho`, `compute_noatt_kl_ac`, `compute_hess_kl_ac`, `compute_rho_kl_*`,
  `AcousticSolver::compute_grad_elem`);
- the state of the reconstruction: `w`, `w_dot`, `w_ddot`, `phi` are device arrays,
  saved/restored by `GASISolver::{write,read}_{state,checkpoint_}` through
  `WavefieldIO` (host buffer, `deep_copy` across spaces); `w_ckpt_` is device.
  Subsample and checkpointing therefore need no change.

CPU-only, i.e. what this stage adds:

| piece | where | why it blocks |
|---|---|---|
| `GASISolver::initialize` | `mpi::abort` for 'A' + gravity + GPU_MODE | explicit gate |
| 5 adjoint step kernels | `add_prestress_force_el_adjoint`, `add_interface_gravity_force_ac2el_adjoint`, `gasi_aux_adjoint_acceleration`, `add_fluid_scalar_gravity_force_adjoint`, `gasi_adjoint_pressure_load` | `adjoint_cpu_only_()` aborts |
| 4 kernel accumulators | `gasi_kappa_kernel_ac`, `gasi_rho_kernel_el`, `gasi_rho_kernel_ac`, `gasi_rho_kernel_interface` | `adjoint_cpu_only_()` aborts |
| 4 stage-4 accumulators | `gasi_reference_sensitivity_{el,ac,interface,receivers}` | host loops with no `gpu_mode`, on host `lam_g_/lam_H_/lam_P_` while every input is a device array |
| pressure residual `r` | `GASISolver::adj_r_step_` (host vector, one column per step) | read by the two kernels above as a host view |
| `GASIKernel::finalize` | adds `kr` into `rho_kl_` with a host loop | `rho_kl_` is device memory |
| `GravitySolver::reference_adjoint` | `mpi::abort` under GPU_MODE; host loops over the `d_*` mesh views, `g_node`, `rho_elem_`, `d_globcoord`; CG on host vectors | device arrays dereferenced on the host; the operators `kptr_`/`kp_ptr_` are device operators |

Not touched by the adjoint and not needed: `gasi_reference_gradients_transpose`,
`project_reference_gravity_adjoint` (finalize only, see 2.3).

## 2. Design

### 2.1 Thirteen device kernels in `gpu/gravity.cu`

One per CPU routine above, line for line with the host one, launched through a
`_gpu` launcher that the host routine dispatches to (`if(gpu_mode) { ..._gpu(); return; }`
replacing `adjoint_cpu_only_`). Pattern of the existing GASI kernels:

- element kernels: one block per element, `NGLL3PAD` threads, the element's scalar or
  vector staged in shared memory (`shmem_elem()` / `shmem_vec()`), physical gradients
  with `dchidxi_radial(..., hprime, hprime, ...)` (fluid/solid elements are never
  infinite), `D^T` contractions with the existing `flux_contract` (it zeroes the padding
  lanes and barriers before reuse); nodal scatter through `accum(.., on_edge(i,j,k))`,
  element-local outputs (`mu_ddot`, `rho_kl`, `kappa_kl`, `lam_H`, `lam_P`) written
  without atomics;
- face kernels (`*_interface`, `ac2el_adjoint`): one thread per face GLL point,
  `atomicAdd` always (faces share nodes; two faces of one element share edge points, so
  even the element-local `rho_kl` of `gasi_rho_kernel_interface` is atomic);
- receiver kernels (`gasi_adjoint_pressure_load`, `..._receivers`): one block per
  receiver, `atomicAdd` always (two receivers may sit in one element). The optional
  outputs (`force`, `mu_ddot`) are selected by launch-uniform flags so the barriers in
  `flux_contract` stay uniform;
- rotation passed as three `Real` scalars (Metal 4-byte-argument rule), the Coriolis
  inverse as a local `__device__` helper.

The four `gasi_reference_sensitivity_*` gain a trailing `bool gpu_mode = false`
(signature change; the existing host tests compile unchanged).

### 2.2 The pressure residual

`read_adjoint_pressure_` keeps `h_adj_r_` (host, (nrecvs, nt)) and also stores it
time-major as `adj_r_` (`pool_.addDevice`, (nt, nrecvs)), so step `it`'s residuals
are one contiguous row: `r_now` is a view of that row on either backend and the
per-step host loop (`adj_r_step_`) goes. Same values, so the CPU path is unchanged.
`adjoint_pressure_residual()` returns the row of the last adjoint step.

### 2.3 The reference adjoint (stage 4 finalize): host loops, device CG

`reference_adjoint` runs once per adjoint run. Its work is two Krylov solves
(`kp_ptr_` then `kptr_`, each as costly as one reference solve: ~270-400 Jacobi-PCG
iterations on the PREM cube) and three O(nspec NGLL^3) element loops (the
`grad(a_p)` pairing, the lumped projection numerator/volume, `D^T` of the projection).

Decision: keep the element loops on the host and run the two CG solves on the device.
- The operators exist only on the device under GPU_MODE (`SpMatOpBase` sets
  `gpu_mode_` in its constructor; `fixed_nodes_`, `inv_diag_` live in its pool), so the
  solves have to run there: stage the right-hand side to a device vector, zero the
  fixed rows with `apply_dirichlet_zero(.., true)`, `cg`, copy the solution back. Two
  `ndof`-sized copies each way, once per run.
- The element loops are three passes over the mesh, executed once. On the host they
  cost what they cost in the CPU run (well under a second at 10^5 elements), next to a
  time loop of `nt` steps each with a Poisson solve. Porting them would add three more
  device kernels (plus agreement tests) for no measurable gain. Copy-to-host-per-step
  is not an option for the per-step accumulators (2.1), which is why those are kernels.
- The host loops read the HOST mesh arrays (`conn`, `jacomat`, `jacodet`,
  `is_inf_elem`, `globcoord`) and the host mirrors `h_g_node`, `h_rho_elem_`. On a CPU
  run these are the same memory as the `d_*`/device views the code used before, so the
  CPU path is the same arithmetic.

`GASIKernel` accumulates `lam_g_` (mesh nodes), `lam_H_`, `lam_P_` (solid elements,
padded) on the device; `finalize` copies them to host arrays (`deep_copy2D` for the
padded ones), runs `gasi_reference_gradients_transpose` and `reference_adjoint` there,
and adds `kr` to the host copies of `rho_kl_`/`rho_el_kl_` BEFORE scaling (the CPU used
to add into `rho_kl_` and then copy and scale; same order of operations).

### 2.4 Per-step Poisson solve of the adjoint (Eq. 144)

Unchanged: `solve_dynamic_potential` is the forward assembly + `GravitySolver::solve`
on device vectors, already used by the forward GPU run. Measured cost of that solve on
the 87k-element globe (AGENT.md section 14): 0.031 s at rtol 1e-3, 0.36 s at 1e-6, i.e.
it dominates the step on either backend; a host round trip per step would add
2 x ndof transfers plus host CG, strictly worse. The 'C' run's `refresh_potential`
(every kernel step) is the same call.

## 3. Tests

- `tests/unit_tests/gasi_adjoint_device.cpp` (`unit_gasi_adjoint`, labelled `device`
  via `wsem_add_test(.. DEVICE)`, own main with MPI). The setting is a two-element patch
  (shared face, so nodal scatters of both elements meet; local elements at mesh
  offset 1 behind a dummy; solver numbering a permutation of the mesh numbering;
  per-point jacobians; three interface faces, two on one element; three receivers,
  two in one element; non-zero rotation and dt):
  - `GasiAdjointPatchDevice.KernelsMatchHost`: all 13 kernels (16 outputs), device vs
    host on the same random inputs, outputs pre-filled with random values (checks
    `+=`), max |d - h| <= 1e-5 max |h|;
  - `GasiAdjointPatchDevice.DotProducts` and the host twin `GasiAdjointPatch.DotProducts`:
    `<y, F x> = <F^T y, x>` with both sides on one backend for `Gamma_p,S`,
    `rho_F s_n g`, `K_chichi + K_chiu`, `K_uchi + K_uu`, `C_uchi`, `D_uchi` and the
    receiver `q.g` (forward `gasi_fluid_observables` against `gasi_adjoint_pressure_load`).
  Device suites skip on Metal.
- host suites `GasiAdjoint`/`GasiReference` unchanged (CPU dot products).

## 4. Validation (Slurm only, rorqual, rrg-liuqy, MIG 1g.10gb)

1. ctest, CPU build and GPU build.
2. FD: `gasi`, `gasi_rho`, `gasi_rho_total` on CPU (new build) and GPU.
3. CPU vs GPU `frechet.h5` per kernel (max |a-b| / max |a|), NP=1 and NP=2/4, both
   `subsample` and `checkpointing`.
4. CPU bit-identity: frechet.h5 and the forward seismograms of the new CPU build vs
   the c019183 CPU build.
5. Forward `xgasi --gpu_mode` seismograms new vs c019183 GPU build.
6. compute-sanitizer memcheck of `xgasi --adjoint --gpu_mode` on a short case, and of
   the device tests.
7. HIP compile-only build (`benchmarks/build_hip.sh`) + `test-host`.
8. Metal: stubs for the 13 new launchers (one-line aborts, GASI is refused on Metal).

## 5. Results

Work dir `/lustre10/scratch/nqdu/gasi_gpu_adjoint_work` (scripts/, logs/<name>-<job>.out,
runs/). Baseline = `git archive c019183` built the same way (job 29606293).

| check | job(s) | result |
|---|---|---|
| ctest CPU + GPU builds (CPU rebuilt warning-free after a test fix: 29612750) | 29607047 | 35/35 and 48/48 pass (incl. `unit_gasi_adjoint`, `unit_gasi_adjoint_device`) |
| device vs host, 13 kernels / 16 outputs | 29607047 | max abs diff / peak <= 1.0e-7 (Real = float) |
| dot products host / device (7 each) | 29607047 | rel. <= 1.2e-8 |
| FD gasi, checkpointing, CPU / GPU | 29607520 / 29607525 | ALL OK, rel. errors 1.2e-4..4.0e-3 / 1.9e-5..4.0e-3 |
| FD gasi, subsample, GPU | 29607531 | ALL OK, 7.4e-5..4.0e-3 |
| FD gasi_rho, CPU / GPU | 29607527 / 29607528 | ALL OK, 1.6e-4..7.7e-4 / 9.6e-5..7.6e-4 |
| FD gasi_rho_total, CPU / GPU | 29607529 / 29607530 | ALL OK, 1.6e-4..7.5e-4 / 1.3e-4..7.6e-4 |
| GPU vs CPU kernels, same adjoint sources, NP=4 checkpointing | 29607535 | max norm, worst kernel 1.6e-6 (fluid/rho); L1 <= 9.1e-7 |
| same, NP=4 subsample | 29607536 | worst 1.0e-6 (solid/kappa); L1 <= 8.8e-7 |
| same, NP=1 checkpointing | 29608712, 29607532 | worst 1.2e-6 (solid/mu); L1 <= 8.3e-7 |
| same, NP=1 subsample | 29607533 | worst 1.1e-6 (solid/mu); L1 <= 1.1e-6 |
| GPU vs CPU kernels from the FD runs (own OBS each), NP=4 | FD jobs | L1 1e-6..1.1e-5, all three cases, l2 and cc |
| CPU bit-identity vs c019183 (frechet.h5 + seismograms, total reference fields) | 29607535, 29607536, 29607532, 29607533 | all datasets bitwise equal (NP=4 and NP=1, both modes) |
| forward GPU seismograms vs c019183 GPU | 29607532/3/5/6 | max rel 7e-7..7e-6 |
| run-to-run spread of the c019183 GPU forward itself | 29610280 | 1.2e-6 (el), 3.3e-6 (ac): same order, i.e. atomics, not a change |
| compute-sanitizer memcheck, `unit_gasi_adjoint` | 29608716 | memcheck/racecheck/synccheck/initcheck: 0 errors, 0 hazards |
| compute-sanitizer memcheck, `xgasi` fwd + `--adjoint --gpu_mode`, NP=2, 40 steps, total, checkpointing | 29608988 | 0 errors on both ranks, both runs; kernels finite |
| HIP compile-only (`benchmarks/build_hip.sh`, gfx90a;gfx942) + test-host | 29607551 | builds, 35/35 host tests pass, no warnings from project code |
| Metal checks (`wsem_gpu_port/scripts/metal_checks.sh`) | 29607557 | all 8 checks ok (13 new abort stubs) |

The hess kernels are compared too (max norm 4e-7..9e-7); fd_tools' L1 diff skips them
as slurm_gpu.sh does.
