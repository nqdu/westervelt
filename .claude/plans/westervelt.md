# Plan: WesterveltSolver (power-law attenuation + nonlinearity, pressure form)

Note (2026-12-20): decision O1 below (a_l = eps0 a_l^0, only the real part of 1/kappa
matched at w_c) is REPLACED by the calibration of the 2026-12-18 document, a_l = gamma
eps0 a_l^0 with real and imaginary parts matched, see `westervelt-powerlaw-update.md`.
Equation numbers in this file are those of the 2026-11-13 PDF; that plan has the map.

Status (2026-11-13): implemented and committed (power-law attenuation; xwestervelt
forward; adjoint with kernels ln rho, ln kappa0, ln alpha0, beta). FD-tested on CPU,
4-rank MPI and GPU at TOL 0.05; with the FD bump on the source the l2 kappa check of an
attenuating fluid reads 7.4e-2 / 7.9e-2 (fixed forcing, see O3), off the source 4.4e-3.
PDF revision 2026-11-13 03:19 checked against the code: consistent. G_beta in the PDF is per relative change (74); the code keeps the absolute beta kernel I_beta/kappa0^2 by the user's decision (2026-11-13), since beta = 0 is a valid linear fluid.
- O3 DECIDED by the user (2026-11-13): skip the source, i.e. the kernels keep the
  forcing fixed (PDF sec. 7.1) and the attenuating FD cases keep their bump off the
  source (`BUMP_fluid="8 0 -40 10"` in westervelt_att/case.sh; the diagnostic case
  westervelt_att_farbump is merged into it and removed).
Not done: power-law kernels in AcousticKernel (it refuses such fluids), constant-Q
kernels in WesterveltKernel, y0 as a field with its kernel, merge into AcousticSolver.
Decisions:
- O1 (restore normalisation): Eq. (15) + (21) as written amplify the fit error by
  kappa0/kappa_R (alpha error 5-66 % at eps0 ~ 0.005-0.02). Proposed:
  a_l = eps0 a_l^0 kappa_R/kappa0, i.e. D_l = eps0 a_l^0 w_l / kappa0. Changes (15),
  (22), (75)-(84). Code currently follows the PDF.
  DECIDED by the user (2026-11-12): the config series is the normalised a_l^0 and the
  code multiplies by eps0 only, a_l = eps0 a_l^0, i.e. Eq. (15) as written. No
  kappa_R/kappa0 factor. Stage 3b differentiates exactly this form.
  REPLACED (2026-12-20, user): see the note at the top.
- O2 (default nonlinear step): the product-rule step (41 of the 2026-11-12 PDF) drops
  d h^2 A^2/2 relative to the second difference of P^2 and drifts in the mean (6 % of P0
  at 0.9 shock distance).
  `westervelt.nonlinear_step: product_rule | conservative` (a = -d h^2).
  DECIDED by the user (2026-11-12): ONLY the second-difference (conservative) step is
  implemented; the product rule, the `westervelt.nonlinear_step` key, `a_fac` and the
  `westervelt_cons` FD case are removed (a = -d h^2 always). PDF rewritten by the user: DONE
  (rev. 2026-11-13, (42)-(50)). Validation jobs 26557623 (CPU) / 26557624 (GPU).
Other findings: the existing attenuation path needs time unit L sqrt(rho*/M*) = 1 s
(guarded for power law only); `interp_acoustic_model` writes unallocated `xQkinv` when
attenuation is globally off; a force source exactly on a mesh node depends on its host
element (np-dependent).
Original header: draft 2026-11-12 (rev. 3). Equation numbers refer to
docs/theory/Westervelt.pdf (11 pages, 2026-11-12). CPML.pdf (7.x) is the existing
viscoacoustic formulation in `solver/acoustic`.

User decisions (2026-11-12):
- U1: a separate `WesterveltSolver` first, merge into `AcousticSolver` later.
- U2: the unknown is p as in the PDF, stored in the wrapped solver's chi arrays.
- U3: alpha0 and beta are arrays in `MaterialFluid`.
- U4: the nonlinear coefficient is beta/kappa0^2 (not kappa_R^2 as in the PDF).
- U5: y0 is one global constant for now (not a field).
- U6: constant-Q and power law both stay selectable for fluids.
- U7: the SLS coefficients are computed outside the code and given in config.yaml
  (`w_sls`, `tau_sls`); y0 is a config.yaml key; no fit and no padding keys in C++.
- U8: the Westervelt kernels for rho, kappa0 and alpha0 are per RELATIVE change
  (d ln rho, d ln kappa0, d ln alpha0). rho and kappa0 already are (stage 3a); the
  alpha0 kernel of stage 3b is written as alpha0 * dchi/dalpha0 (it vanishes where
  alpha0 = 0). beta is per ABSOLUTE change by the user's decision (2026-11-13), since
  beta = 0 is a valid linear fluid; PDF (74) uses the relative change (a factor beta).

## 1. Review of Westervelt.pdf

Re-derived by hand and correct:
- closure and PDE (4)-(6), sign of the nonlinear term against the standard Westervelt
  equation (beta/(rho^2 c^4) = beta/kappa^2);
- power law and Szabo dispersion (7)-(9), the y0 = 1 limit, first-order form (10);
- Prony compliance (11), pole layout (13), normalized fit (14)-(18) and its y = 1 line;
- kappa_R (21), kappa_U and weights (22), kernel g_kappa (23), states (24), PDE (25);
- weak form (27), matrices (28)-(30), initial acceleration (31);
- exponential memory integration (32)-(36); these are exactly `opt_coef4th` in
  `solver/utils/memory_variables.cpp`;
- second-difference stencil and nodal quadratic (42)-(50);
- adjoint (53)-(62): no pdot^2 term survives, tangent mass kappa_U^-1 - 2 beta p/kappa^2;
- kernels (63)-(76) and the kappa_R derivatives (77)-(84).

Checked numerically (scratch script, single-mode model, DOP853):
- adjoint kernels K_{kappa_R^-1}, K_{a_l}, K_rho, K_beta against central differences of
  a nonlinear forward run: relative error 7e-6 to 6e-4 (2 beta p / kappa = 0.15);
- (77)-(83) against finite differences at y0 = 1.4, 1.0, 0.6: 1e-7 or better;
- (10) against (9): error scales as eps0^2.

Findings (none is a mathematical error):
- W1 (wording, p.3-4): (19)-(20) are complex identities that a real kappa_R cannot
  satisfy; only the real-part match (21) is used. "Equivalently" should go.
- W2 (numerics): (8), (18) and (82) are 0 x infinity as y0 -> 1. The code needs
  expm1/series forms near y0 = 1, not a switch at exactly y0 == 1.
- W3 (gaps): PML/sponge, wavefield injection, point sources and the scaling of beta
  are not covered. Section 3 below fixes each.
- W4: Section 8 cites `examples/README.md` and runnable checks; they are not in the repo.

PDF edits that U4 implies (the code follows these, the PDF should be updated to match):
- kappa_R^2 -> kappa0^2 in (4), (5), (25), (26), (27), (29), (56), (58), (60 via D_beta);
- (68) loses its last term: K_{kappa_R^-1} = -(1 - sum a_l) I_0 - sum a_l I_l;
- (70) gains the direct term - 2 beta I_beta / kappa0^3;
- new G_beta = I_beta / kappa0^2 (the PDF holds beta fixed and has no beta kernel);
- the closing remark "If beta/kappa_R^2 is held fixed, omit that term" goes.
With U4 the rho, alpha0 and y0 kernels carry no I_beta contribution.

## 2. Architecture

`WesterveltSolver` (src/solver/westervelt/, app `xwestervelt`) owns an
`AcousticSolver` and drives the step itself, like `ASISolver`/`GASISolver`. The linear
operator of (25) is the one `AcousticSolver` already integrates (M = kappa_U^-1,
K = rho^-1 grad grad), so its arrays are reused with a new meaning:

| PDF | array (in the wrapped AcousticSolver) |
|---|---|
| P, Pdot, Pddot | `chi`, `dchi`, `ddchi` |
| M_l, (24) | `att_ddchi` (driven by `ddchi`, element-wise) |
| D_l weight kappa_R^-1 a_l w_l | `Dfactor_k / xkappa` |
| kappa_U^-1 | `scale_kappa / xkappa` |
| c^0, c^1, c^2 (33) | `mem_coef` from `compute_visco_conv_coefs` |
| M_eff (46) | `rmassinv` from `compute_mass_matrix` |
| -K P - H_n | `compute_forces` (`compute_internal_force_ac`, `compute_att_force_ac`) |
| memory update (34) | `kernels::update_att_ddchi_ac` |
| explicit Newmark (45), (51) | `newmark_update` (after phase 0: `chi` = P_{n+1}, `dchi` = Pdot^pr) |
| I_0, I_l (63)-(64) | `kernels::compute_att_kl_ac(b.chi, a.ddchi, a.att_ddchi)` |
| I_rho (66) | `kernels::compute_rho_kl_ac(b.displ, a_grad)` |

Reused unchanged: mesh/halo, PML, Dirichlet/fixed/Neumann BCs, source windows,
checkpointing, restart, snapshots. `AcousticSolver` itself is not modified, except
possibly splitting `invert_mass_matrix()` in two (no behaviour change).

What the meaning change breaks, and who handles it:
- receivers: pressure is `chi`, not `-ddchi`; `displ` is grad(p)/rho = minus the
  acceleration. The wrapper records its own seismograms (`kernels/seismograms`).
- sources: the right side is f of (5). The wrapper needs the plain scalar source
  `evts_terms * S(t)`; the compliance filter of `add_forward_source_visco_ac` belongs
  to the potential form and must be bypassed (to be traced in stage 2).
- Neumann data is rho^-1 d_n p (minus normal acceleration).
- no fluid-solid coupling and no wavefield injection: fluid-only solver, abort otherwise.
- outputs get their own physics suffix (IO.hpp already anticipates this).

## 3. Design decisions

- D1 (nodal solve, explicit Newmark beta_N = 0, gamma_N = 1/2). Per assembled node,
  with m = M_eff, d = D_beta = assembled <phi, beta/kappa0^2 phi> (U4), P = `chi`,
  v = `dchi` after phase 0, r = accumulated force, h = dt, (47)-(50) read

      a A^2 + b A + c = 0,  a = -d h^2,  b = m - 2 d (P + h v),  c = -(r + 2 d v^2),
      A = -2 c / (b + sqrt(b^2 - 4 a c)).

  d = 0 gives r/m. sqrt(b^2 - 4ac) = sqrt(Delta_i) of (50) is the Jacobian b + 2 a A at
  the root; abort when the radicand is not positive (margin 26). No Newton iteration.
  RK: A = (r + 2 d v^2)/(m - 2 d P).
- D2 (materials, U3/U5/U6). `MaterialFluid` gains the array `xalpha0` (alpha at
  f_ref, 1/length) and uses the existing `xbeta`; host + device, io, rescale. y0 and
  the model choice live in `DATA/config.yaml`, in the fluid's own sub-block of
  `materials.attenuation`, where `nsls`, `w_sls`, `tau_sls` and `freq_range` already are:

      materials:
        attenuation:
          freq_ref: 1.0e6          # w0, existing key
          user_att: true           # required for power_law
          freq_range: [2.0e5, 5.0e6]   # its centre is w_c of (21)
          fluid:
            model: power_law       # constant_q (default, existing behaviour) | power_law
            y0: 1.1                # power_law only, required then
            w_sls:   [...]         # poles w_l of (13), from fit_powerlaw.py
            tau_sls: [...]         # normalized strengths a_l^0(y0) of (18)

  Read in `database/create_databases.cpp` next to `read_att_nsls`/`read_att_band`, kept
  as `MaterialFluid::att_model` and `y0_att` (beside `f_ref_att`) and written as
  attributes of the fluid group of the database, so the solvers and the adjoint read
  them back from there. nsls follows the list length, as today. Both models fill
  `scale_kappa`, `Dfactor_k`, `w_sls`, so the solvers do not branch on the model.
- D3 (fit is external, U7). The poles and a_l^0(y0) are computed outside the code by
  `tools/wsem/attenuation/fit_powerlaw.py` (NNLS of (18) at the single y0; padding and
  pole padding are options of that script, not config keys) and pasted into
  `w_sls`/`tau_sls`, exactly like `fit_sls.py` today. No fit in C++: `xgen_database`
  only restores a_l = eps0 a_l^0 and kappa_R per GLL point. `power_law` without
  `user_att: true` and both lists is an error. The script must be run with the same
  `freq_ref`, `freq_range` and y0 as the config; it prints the block to paste.
  Guard (confirmed by the user): the printed block also carries
  `fit_inputs: {freq_ref: ..., freq_range: [...], y0: ...}` under `fluid`;
  `xgen_database` requires it for `power_law` and aborts when any value differs from
  the config's own (relative 1e-6).
- D4 (scaling). beta is dimensionless but the term is beta p^2/kappa0^2, so the stored
  coefficient is beta * scale_pressure / SCALE_MODULUS. Source amplitude is physical now.
- D5 (PML/sponge). beta = 0 inside absorbing elements (D_beta not assembled there).
- D6 (adjoint). The PDF's lambda directly: source r, mass M_eff - 2 D_beta * b.chi
  refreshed every step from the reconstructed pressure (60)-(61); linear solve.
- D7 (kernels). Field kernels for kappa0, rho, alpha0 (relative, U8), beta
  (absolute). No y0 kernel for now
  (U5): its gradient would be one scalar needing d a_l^0/dy, deferred until y0 becomes
  a field or an inversion parameter.
- D8 (reconstruction). subsample/checkpointing only (BACKWARD is already disallowed
  with attenuation).

## 4. Stages

Each stage ends with its test passing; `xfwd_ac`, ASI, TASI, GASI results unchanged.

### Stage 1: materials and power-law Prony model (solver-independent)
- `MaterialFluid`: `xalpha0`, `xbeta`, `y0_att`, `att_model`, `NONLINEAR`;
  `initialize`, `io.cpp`, `gpu_init.cpp`, `rescale`, model reader (extra columns
  alpha0, beta), the `materials.attenuation.fluid` keys of D2 (`model`, `y0`) in
  `create_databases.cpp`, with an error when `power_law` has no `y0`, y0 is outside
  (0, 2], or the lists are missing; docs.
- `tools/wsem/attenuation/fit_powerlaw.py`: poles (13), NNLS of (18), options
  `--fmin --fmax --fref --y0 --N --pad-decades --pole-pad-decades`; prints the yaml
  block; plots alpha(w) and c_p(w) via (6) against (7)-(8) and reports the spectral
  errors of Section 3.1.
- `attenuation_model.cpp`: `set_powerlaw_model(a0_ref, w_sls, nsls, f_ref, fmin, fmax,
  y0, alpha0, rho, kappa0, scale, Dfactor)` per GLL point -> eps0, a_l (15),
  kappa_R (21), `scale = kappa0 kappa_U^-1`, `Dfactor_l = kappa0 kappa_R^-1 a_l w_l`
  (22); W2-safe near y0 = 1; checks sum a_l < 1 and the weak-loss assumption.
  `compute_att_model()` dispatches on `att_model`. `attenuation_table.cpp` untouched.
- Tests: unit test in `tests/unit_tests/attenuation.cpp` (C++ factors vs Python);
  plane-wave decay and phase speed against (7)-(8) through `xfwd_ac` (linear, so the
  potential form is equivalent); constant-Q cases unchanged.

### Stage 2: WesterveltSolver forward
- `src/solver/westervelt/{WesterveltSolver.hpp,init.cpp,time_evolution.cpp,io.cpp}`,
  `app/xwestervelt.cpp`, CMake.
- init: build the `AcousticSolver`, assemble and halo-sum `rmass_nl` (D_beta, zero in
  PML), checks (fluid only, no injection, no coupling).
- step: `newmark_update(0)`, `compute_forces` + exchange, source (plain scalar path),
  `kernels::westervelt_solve_accel` (new, D1; CPU + .cu; returns a margin flag),
  Dirichlet/fixed BCs, `update_att_ddchi_ac`, `newmark_update(1)`, sponge taper.
- seismograms of `chi`; restart/checkpoint through `checkpoint_blocks()`.
- Tests: kernel unit test (d = 0 limit, both signs); beta = 0 run equals `xfwd_ac`
  with the matching source; 1-D plane wave against the Fubini solution, lossless and
  with y0 = 2 (Mendousse); MPI agrees with serial.

### Stage 3: adjoint
- `adjoint/WesterveltKernel.{hpp,cpp}` + `AdjointTraits`; 'A' run with source r and
  the per-step tangent mass (D6); `misfit.py` output for it.
- Kernels (D7, with the U4 edits of section 1):
  - `set_powerlaw_model_dm`: d scale_kappa/dm and d Dfactor/dm for
    m in {kappa0, rho, alpha0} from (70)-(72), (75)-(84); each pair goes through
    `compute_att_kl_ac`;
  - rho also through `compute_rho_kl_ac`;
  - new `compute_nl_kl_ac` for I_beta = int a.ddchi * b.chi^2, feeding
    G_beta = I_beta/kappa0^2 and the - 2 beta I_beta/kappa0^3 term of G_kappa0.
- Tests: `tests/adjoint_fd/westervelt_linear` (beta = 0: rho, kappa, alpha0) and
  `westervelt` (rho, kappa, alpha0, beta at 2 beta p/kappa ~ 0.1); dot-product test of
  the forward tangent step against the adjoint step.

### Stage 4: GPU parity and docs
- .cu twins of the new kernels; `make test-device`; `slurm_gpu.sh` FD cases.
- `docs/adjoint.md`, `docs/example.md`, `EXAMPLES/westervelt`, AGENT.md map.

### Later
- Merge: move `rmass_nl` and the nodal solve into `AcousticSolver` behind `NONLINEAR`.
  This needs the potential form (nonlinear term (beta/kappa0^2) chi_tt^2) to keep the
  solid coupling, so it is a port of the nonlinear step and adjoint, not a code move.
- y0 as a field: table a_l^0(y) with a spline derivative, `xy0` array, G_y0 (73).
