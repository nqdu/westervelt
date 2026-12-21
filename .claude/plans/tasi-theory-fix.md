# TASI: fix the four issues found against the 2026-12 theory

Status: APPROVED by the user (2026-12-20); implemented and checked, committed to devel 2026-12-21 (4 commits). Results in section 8.
Theory: `docs/theory/theory/pdf/thermoelastic.pdf` (`latex/thermo/thermoelastic.tex`); equation numbers are its.
Findings: `theory-review-tasi.md` (1.1 solve, 1.2 scaling, 1.3 pressure source, section 5 citations).
Start from devel 16e01df, in a new worktree. Independent of the GASI fix (shared files: docs only).

## 1. What changes

| | Today | New |
|---|---|---|
| F1 solve | GMRES for U, X, Theta; A = a0 (X_new - X) - ... amplifies the solver error by 1/dt^2 | GMRES for the Newmark corrections; A = a0 * correction, no subtraction |
| F2 pressure adjoint source | -d2r/dt2 (file component BXP), kernels 1-22 % low | the residual r itself (BXR), the document's Z form (85)-(91) |
| F3 scaling | inconsistent factors give wrong results silently | refused at start-up, with the rule in the message |
| F4 citations | numbers of two older PDFs | thermoelastic.pdf numbers |

Unchanged: matrix and preconditioner code, coupling kernels, kernel formulas, meshes, databases, config keys, checkpoints.

## 2. Design

### F1. Solve for the corrections
With q = beta dt^2 = 1/a0, b0 = 2/dt, predictors U*, X* (40):

- Unknowns  dU = q A_u,  dX = q A_chi,  Theta. This is (43) with scaled columns, and its matrix is EXACTLY the
  one SpMatOpTASI applies now (thermal row times b0, as today). So spmat.cpp and the preconditioner stay.
- Right-hand side:
      u:     F_u - Ks U*
      chi:   F_chi + Q^T U* - Kf X*
      theta: F_th + b0 C^ Theta^n + zdot^n + b0 D A_chi^n - b0 Hs (dt V_u + dt^2 (1/2 - beta) A_u)
- After the solve:  A = a0 d,  U = U* + d,  V by (44). Theta and zdot as today.
- Adjoint: unknowns q Lambda.., M, (dt/2) E. ; the same transposed matrix as today:
      u:     g_U - Ks Lambda*
      chi:   a0 (Z* - r)                        (r: F2; signs of the code's p~ = -p^dagger)
      theta: g_Th + Cs^T Lambda* - Kth E*,      E* = E + (dt/2) E.
  Z.. = -Q^T Lambda.. - Kf M (85) with the new fields, then Newmark for Z. Z replaces y_; moment_y_() goes.
- Warm start: q A^n, Theta^n (adjoint: q Lambda..^n, M^n, E.^n / b0).
- Constrained dofs: the identity rows need d_c = g - U*_c, not g.
- Code: `apply_stiffness(x, y)` split out of the two mechanical blocks (K x alone; subtracting a0 M x from the
  block would cancel digits). The existing kernels `newmark_implicit_predict` / `_correct` do the updates.
  `newmark_implicit_history` / `_advance` (CPU + CUDA) have no other caller: remove them.
- Cost: one extra stiffness product per step, against about 6.5 GMRES iterations now. Iterations may go up,
  since the same tolerance is now stricter; the review saw 7.8 at rtol 1e-7. To be measured in S1.

Checked on a random-matrix model with the code's own two matrices
(`/lustre10/scratch/nqdu/theory_review_work/plan/tasi_form.py`):
  exact solve: old and new forms agree to 5e-13;
  1e-6 residual in each block: pressure error 4.2e-4 old, 3.7e-6 new;
  adjoint with raw r: equals the derivative of the misfit to round-off for all three loads, also when the
  residual does not vanish at the end of the record.

### F2. Pressure residual
- `misfit.py` already writes r as BXR next to BXP for every pressure trace (for GASI). No change there.
- AcousticSolver: new member `adj_component` (default "BXP") used by adj_window_() for h5 and bin files.
  TASISolver sets it to "BXR" and `adj_scale_t_power = 1`, as WesterveltSolver does for its own source.
- An adjoint file without BXR stops with a message: rerun misfit.py.
- xfwd_ac, xasi, xgasi keep BXP: their explicit schemes need -d2r/dt2.
- Solid velocity or acceleration misfits (semv, sema) have the same mismatch, by reading. Option `--implicit` in
  misfit.py writes the source that matches the Newmark step; xtasi users need it only for these two.

### F3. Scaling
- xtasi checks, to 1e-5 relative:  time unit L sqrt(density/modulus) = 1;  force L = modulus;
  density cv temperature^2 = modulus;  temperature = 1 (theta is written without its unit).
  Otherwise it stops and prints the four values. All shipped thermal decks pass (all factors 1).
- xheat: only the time unit matters. First confirm the error with one run (so far only read in the code), then
  the same refusal.
- The check sits in TASISolver::build and in the xheat driver, NOT in HeatSolver: xpde_smooth uses HeatSolver
  with its own units.
- `docs/mesh.md` states the rule.
- Not chosen: full support. It needs T0' = T0 modulus/(density cv temperature^2), theta in units of
  temperature * force L/modulus, nondimensional time in HeatSolver, and conversions for heat sources, thermal
  boundary data, adjoint sources, kernels and output. No present deck needs it.

### F4. Citations and docs
- 169 lines cite heat.pdf in src, tests, docs, EXAMPLES; new numbers from section 5 of the review. Lines whose
  equation is gone are reworded; many disappear with F1.
- Replace the content of `docs/theory/heat.pdf` by the new PDF and keep the file name, as for Westervelt.pdf.
- `docs/adjoint.md`: for runs from rest the kernels are the exact derivative of the discrete misfit; drop the
  "error of order dt^2" text. Keep a time-step advice for the forward accuracy.

## 3. Stages (each leaves all tests passing; one commit or more each)

| | Work | Must pass |
|---|---|---|
| S0 | Worktree, reference runs of today's code | - |
| S1 | F1 forward, CPU and GPU | T1, T2, T3 |
| S2 | F1 adjoint and F2 together (both rewrite the fluid row) | T4, T5 |
| S3 | F2 option for semv/sema | T6 |
| S4 | F3 | T7 |
| S5 | F4, removal of unused kernels | build without warnings, ctest |
| S6 | Full validation, then ask before commit and push | section 4 |

## 4. Tests

- T1 One step, random state: new step = old step (double, rtol 1e-12), solid-only and with fluid, with and
  without fixed/Dirichlet dofs. New ctest, so the old formulas survive only as the test's reference.
- T2 Time-step table of the review (dt 0.04 ... 0.005, float, rtol 1e-6, against double 1e-11):
  pass if every field is below 5e-4 and the error does not grow as dt falls. Today: up to 1.2e-1.
- T3 NP = 1 against 4, CPU against GPU, checkpoint replay: same level as today or better.
- T4 Transpose test: <adjoint source, forward> = <adjoint field, load> for random loads in the real solver.
- T5 FD cases tasi, tasi_fine, tasi_mech at tolerance 1e-2 instead of 5e-2 (float; expected about 1e-3 or less), plus one
  double-precision run with central differences: expected about 1e-5 for all three misfits (pressure today 1.3-22 %).
  New case `tasi_layered`: density and alpha jumps inside the water and the solid (never tested), NP 4,
  both save modes.
- T6 FD with semv and sema misfits.
- T7 The scaling cases of the review: consistent ones run and agree, wrong ones stop. Every shipped heat deck starts.
- S6: ctest CPU and GPU; all FD cases of the other solvers bit-identical (AcousticSolver is touched);
  compute-sanitizer on one forward and one adjoint run; HIP compile; Metal signature check; the benchmarks of
  EXAMPLES/thermoelastic and thermo_acoustic_solid.

## 5. Expected changes in results
- Forward: only the solver error goes away. Largest at small dt: temperature 12 %, pressure 2.5 % at dt 0.005.
- Kernels from pressure misfits: up by 1-6 % at dt 0.02, 5-22 % at dt 0.04. Do not mix with old ones.
- Kernels from displacement and temperature misfits: solver-error level only.

## 6. Risks
- The thermal row is the largest of the three; the floor kFloor = 1e-3 in solve_() could still leave the fluid row
  under-converged. T2 shows it; the remedy is a per-row floor in solve_(), not a tighter global tolerance.
- The random-matrix check has no mesh, no ranks and no boundary conditions: T1-T4 cover those.

## 7. Decisions (user, 2026-12-20)
1. F3: refuse inconsistent units; no full support.
2. F2: semv/sema are fixed too (stage S3).
3. The new PDF replaces the content of docs/theory/heat.pdf, same file name.

Implementation: one Opus subagent in its own worktree, stage by stage.

## 8. Results (2026-12-20)
Builds, jobs, logs: `/lustre10/scratch/nqdu/tasi_fix_work` (`logs/`). GPU = H100 MIG 1g.10gb.

T2, largest error / peak of each field against double at rtol 1e-11 (float, rtol 1e-6), GMRES iterations per step and
run time (old -> new):

| dt | el | pressure | temperature | iterations | s |
|---|---|---|---|---|---|
| 0.04  | 3.7e-4 -> 3.2e-6 | 1.1e-3 -> 2.6e-5 | 1.5e-4 -> 6.5e-6 | 7.8 -> 8.2 | 7.5 -> 9.2 |
| 0.02  | 7.3e-4 -> 3.9e-6 | 8.5e-3 -> 1.8e-5 | 2.0e-3 -> 1.6e-5 | 6.5 -> 6.9 | 11.7 -> 14.5 |
| 0.01  | 8.5e-4 -> 5.7e-6 | 1.4e-2 -> 1.0e-4 | 8.7e-3 -> 4.4e-5 | 5.9 -> 5.6 | 19.8 -> 21.4 |
| 0.005 | 2.1e-2 -> 9.9e-6 | 2.4e-2 -> 5.1e-5 | 1.2e-1 -> 9.5e-5 | 5.2 -> 5.5 | 33.8 -> 39.6 |

The level (5e-4) is met, the clause "does not grow as dt falls" is NOT for the temperature (about 2x per halving; 1.9e-4 at
dt 0.0025) and el. It is the GMRES tolerance adding up over the steps, not the precision: rtol 1e-7 gives
5.8e-6 at dt 0.005 and 1.4e-5 at 0.0025, for 14 % more time at dt 0.005. Theta itself is still an unknown; solving for its increment
would be the structural cure.

| Test | Result | Log (`logs/`) |
|---|---|---|
| T1 new step = old step, double, 3 steps, CPU and GPU | pass, <= 2.3e-11 (float <= 1.6e-4) | stepfinal_{dp,sp}.log |
| T2 time-step table | level pass, trend clause FAILS (above) | tfx-dtp-29852060, -29853541, tfx-dttol-29855739 |
| T3 replay, new (old) | CPU exact (exact); GPU <= 1.9e-7 (7.3e-6) | tfx-t3-29854050 (-29854049) |
| T3 seismograms NP 1/4, CPU/GPU | <= 2.0e-5 (7.4e-4) | same |
| T3 kernels CPU/GPU, max / peak without hess | <= 1.7e-5 (1.1e-3) | same |
| T4 transpose, double | pass, <= 8.1e-13 (float <= 1.0e-5) | stepfinal_{dp,sp}.log |
| T5 float, worst of l2 and cc: tasi | 2.7e-3 (2.9e-2) | tfx-fd-29855735 (-29852119) |
| T5 tasi_mech | 5.1e-3 (6.9e-2) | tfx-fd-29855736 (-29852120) |
| T5 tasi_fine | 2.9e-3 (2.0e-2) | tfx-fd-29855737 (-29852121) |
| T5 tasi_layered, GPU NP 1 and CPU NP 4, both save modes | <= 2.5e-3 | tfx-fd-29853548, -29853549 |
| T5 double, central differences | el <= 8.4e-5, heat <= 9.4e-6, pressure <= 4.1e-6 (old pressure 1.3-5.5 % at dt 0.02, 5-22 % at 0.04) | tfx-fddp-29853811, -29853812 |
| T6 semv / sema, float | 1.7e-3 / 8.7e-3, one cc entry at 1.5e-2 (passes by the 1 %-of-largest rule) | tfx-fd-29855733, -29855734 |
| T6 double, EPS 0.004 | <= 1.2e-4 / 3.6e-4 | tfx-fd-29858314, -29858313 |
| T7 scaling | 3 consistent cases agree to 2.1e-9, 10 wrong ones stop; shipped heat decks start | tfx-scale-29853545, tfx-bench-* |
| xheat with time unit 2 | old: 133 % error; now stops | tfx-xheat-29853296, -29853550 |
| Other solvers, 21 FD runs, 2824 items | bit-identical, CPU | tfx-same-29858385, -29857975 |
| xfwd_heat | bit-identical, CPU NP 1 and 4 | tfx-heatbit-29870580 |
| ctest float / double | 68/68; 66/68, the same 2 fail in the old code | ctest_v3_n_sp.log, ctest_v3_n_dp.log, ctest_b_dp.log |
| compute-sanitizer memcheck, initcheck, forward and adjoint | 0 errors (compute_forces_heat_kernel excluded) | tfx-san-29854283 |
| HIP compile, Metal checks, CPU-only build | pass | tfx-hip-29853875, tfx-cpumetal-29853874 |
| Benchmark thermoelastic, heat_point_source | pass | tfx-bench-29854286, -29854291 |
| Benchmark thermo_acoustic_solid | check D FAILS, as in the old code | tfx-bench-29854289 (-29854296) |
| Strong coupling (alpha 0.05), against double 1e-11 | 1.7e-5 (8.3e-4); seafloor uplift was 2.5 % off | tfx-strong-29856437 |

Departures from the plan:
- `crank_nicolson_advance` and its two tests removed too: no caller left.
- `TASISolver` refuses a run whose adjoint source has no BXR (old misfit.py).
- `tasi_semv` / `tasi_sema` use a larger `--min_energy` (which traces cc measures): one nearly silent trace sat on the default
  threshold and was switched on and off by the perturbation.
- `scaling.k` is not part of the units check (documented: leave at 1).

Failing before and after, not touched: `acoustic_scaled`, `westervelt_scaled` (FD); `unit_attenuation` and
`integration_block_jacobi` in double builds; check D of the thermo_acoustic_solid benchmark (it still flips the sign of BXP,
which b1965a7 made the physical pressure).

### Follow-up (2026-12-21): the temperature increment
The forward thermal unknown is now `Theta^{n+1} - Theta^n` (user's decision of 2026-12-21). The right-hand side
carries the operator's temperature column at Theta^n (+Cs, -Bf, -Kth) instead of b0 C^ Theta^n; the warm start
of the increment is 0; the adjoint is unchanged. T2 again (`/lustre10/scratch/nqdu/devel_check`, jobs 29929123-4),
largest error / peak against double 1e-11, float, rtol 1e-6 (before -> now):

| dt | el | pressure | temperature | iterations | s |
|---|---|---|---|---|---|
| 0.02   | 3.8e-6 -> 1.7e-6 | 3.6e-5 -> 4.3e-5 | 1.6e-5 -> 2.8e-6 | 6.9 -> 7.4 | 14.3 -> 15.4 |
| 0.01   | 5.3e-6 -> 2.0e-6 | 9.6e-5 -> 2.6e-5 | 4.4e-5 -> 2.7e-6 | 5.6 -> 6.5 | 21.0 -> 25.6 |
| 0.005  | 8.6e-6 -> 5.7e-6 | 5.3e-5 -> 6.8e-5 | 9.5e-5 -> 5.3e-6 | 5.5 -> 5.7 | 41.0 -> 43.0 |
| 0.0025 | 2.1e-5 -> 7.6e-6 | 1.6e-4 -> 1.8e-4 | 1.9e-4 -> 1.2e-5 | 5.4 -> 5.7 | 74.3 -> 83.3 |

rtol 1e-7 no longer changes the temperature (2.8e-6 ... 1.2e-5): what is left is float round-off. FD cases tasi,
tasi_mech, tasi_fine, tasi_semv, tasi_sema (GPU) all OK; both TASI benchmarks pass, thermo_acoustic_solid check D
too, now that its script reads BXP as the pressure.
