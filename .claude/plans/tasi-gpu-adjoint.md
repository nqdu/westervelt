# TASI adjoint on the GPU (`xtasi --adjoint --gpu_mode`)

Goal: thermo-acoustic-solid kernels (heat.pdf section 7, (104)-(114)) computed on an
NVIDIA GPU, matching the CPU. Status of the code at the start (devel 04b6384): the
forward `xtasi --gpu_mode` works (AGENT.md section 12); nothing refuses `--adjoint
--gpu_mode`, every call on the adjoint path already passes `gpu::GPU_MODE` and the
device views, and `kernels/gpu/frechet_heat.cu` exists. None of it had ever run on a
device: no test, no example, no job.

## Survey: what the adjoint adds to the forward path

| Piece | Where | Ran on GPU before? |
|---|---|---|
| `AdjointOpt<TASISolver>` driver, two solvers ('C', 'A') | adjoint/AdjointOpt.cpp | no (el/ac/asi drivers yes) |
| 'A' step: transposed `SpMatOpTASI`, `assemble_adjoint_rhs_`, `moment_y_`, CN advance of E | solver/TASI/time_evolution.cpp, spmat.cpp | no |
| 'C' step: subsample read, checkpoint replay (`theta_ckpt_`, `zdot_`) | solver/TASI/time_evolution.cpp, io.cpp | no |
| sub-solver state save/restore under NewmarkImplicit | elastic/acoustic checkpoint.cpp | the code yes (el/ac adjoint), under TASI no |
| heat adjoint sources (`stf_adj`, `add_adjoint_source`) | solver/heat/io.cpp, iterate_time.cpp | no |
| ThermalKernel + `frechet_heat.cu` | adjoint/ThermalKernel.cpp | no; no host or device unit test either |
| ElasticKernel / AcousticKernel | adjoint/*Kernel.cpp | yes (el/ac/asi GPU adjoint) |

By inspection none of these hands a host pointer to a device kernel (the five bug
families of AGENT.md section 12 were looked for: host loops into device arrays, host
`std::vector`s passed to halo/BLAS, unpadded element arrays, host Krylov vectors,
late `gpu_mode_`). So the work is: run it, find what inspection missed, fix, prove.

## Validation (all required)

a. CPU vs GPU `xtasi --adjoint` on `tests/adjoint_fd/tasi` (water over solid, heat in
   both, all six coupling operators and all three adjoint-source kinds: semd, semp,
   semt), forward state from each build's own forward run, the same adjoint sources.
   Every kernel of `frechet.h5` (solid rho/kappa/mu, fluid rho/kappa, heat
   Cvxrho/xkappa_T/xalpha_T): max|a-b|/max|a| and L1. NP=1 and NP=4;
   `checkpointing` (nt_dump 10) and `subsample` (NT_SAMP 2).
   Scripts: /lustre10/scratch/nqdu/tasi_gpu_adjoint_work/jobs/{case.sh,cmpkl.py,run_cases.sh}.
b. compute-sanitizer memcheck, NP=2, `xtasi --adjoint --gpu_mode`, 0 errors.
c. Device unit tests: `frechet_heat` device vs host (none existed, host or device),
   and the transposed (`SIMU_TYPE 'A'`) monolithic operator + preconditioned GMRES on
   the device (`TASIOperatorDevice`).
d. Regression: host ctest (CPU build), full ctest (GPU build), forward
   `EXAMPLES/thermoelastic` CPU vs GPU at NP=4 as in AGENT.md section 12.
e. HIP compile (`benchmarks/build_hip.sh`, compile only).

## Gaps found and fixes

No solver defect. The first GPU adjoint run at NP=1 already matched the CPU to 1.6e-4,
NP=4 to 1.5e-4, and memcheck at NP=2 was clean in both save modes, so no file under
`src/` changed. The gaps were all in coverage:

| Gap | Fix |
|---|---|
| `gpu/frechet_heat.cu` (K_h, K_k, K_alpha, thermal K_kappa) had no test at all, host or device | `tests/unit_tests/frechet_heat.cpp` (`unit_frechet_heat`, DEVICE): host against closed forms (linear fields: K_k exact), mesh/material indexing, device against host |
| the transposed `SpMatOpTASI` + `BlockJacobiPrec` + `gmres_preconditioned` ('A' step) never ran on a device | `TASIOperatorDevice.TransposedPreconditionedGmresMatchesHost` |
| `crank_nicolson_advance_gpu` (E, E. of the 'A' step) never ran; the host `advance` had no test either | `CrankNicolson.AdvanceUpdatesRateAndState`, `CrankNicolsonDevice.AdvanceMatchesHost` (`integration_crank_nicolson` is now DEVICE) |
| docs said nothing about TASI adjoint on GPU | `docs/adjoint.md` TASI section, AGENT.md section 12 |

Strength of the new device test: four injected defects in `frechet_heat.cu` (jacomat
transposed, hprime transposed, alpha read at ispec, sign of the fluid kappa term) are
each caught (`jobs/mutation.sh`).

## Results (jobs in /lustre10/scratch/nqdu/tasi_gpu_adjoint_work/logs)

See the report; per-kernel max|a-b|/max|a| CPU vs GPU, tests/adjoint_fd/tasi:

| NP | save mode | worst kernel (hess excluded) |
|---|---|---|
| 1 | checkpointing | 1.59e-4 (fluid kappa) |
| 4 | checkpointing | 1.47e-4 (fluid rho) |
| 1 | subsample | 1.77e-4 (fluid kappa) |
| 4 | subsample | 1.35e-4 (fluid rho) |
| 2 | checkpointing, solid only (EXAMPLES/thermoelastic) | 6.39e-6 (solid mu) |

Other checks (job ids in the logs directory above):

- memcheck, `xtasi --adjoint --gpu_mode`, NP=2, both save modes: 0 errors (29601581).
- initcheck, same run: only `compute_forces_heat_kernel`, every report by a padding
  thread (x >= NGLLEM), values discarded; pre-existing, left alone (29604362). With that
  kernel excluded: 0 errors on both ranks (29605096).
- new device tests under memcheck, racecheck, synccheck, initcheck: all 0 (29604836).
- mutation of `gpu/frechet_heat.cu`: 4 of 4 injected defects caught (29604272).
- ctest: CPU build 35/35 host, GPU build 49/49 (35 host + 14 device), no warnings
  (build 29604524, ctest 29604525). HIP compile + host ctest 35/35 (29604668).
- forward `EXAMPLES/thermoelastic` NP=4 CPU vs GPU: displacement 2.6e-6,
  temperature 2.3e-7 of peak (29604525), unchanged from section 12.
- racecheck of the whole adjoint run did NOT finish: under racecheck not one adjoint step
  of even a 10-step NP=1 run completed in 25 min (29605718 at NP=2/40 steps, 29606683 at
  NP=1/10 steps, both left to hit their 60-min limit). The kernels on the path that use
  shared memory and are new to the device (frechet_heat, the transposed couplings, CN
  advance) are racecheck-clean in the unit tests; a full-run racecheck is still open.
