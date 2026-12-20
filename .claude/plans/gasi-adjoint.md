# Plan: GASI forward revision + adjoint (Elasto_Gravity.pdf, 2026-11-11 version)

Status: stage 1 committed (42a9c6b); stages 2-4 implemented and FD-validated 2026-11-11
(CPU, committed 2026-11-13); stage 6 (GPU) open; stage 5 (gravity observations) skipped per D4. Equation numbers refer to
docs/theory/Elasto_Gravity.pdf of 2026-11-11 (27 pages): Eulerian-pressure potential,
element-local u, fluid-fluid interface mass. The 2026-11-10 review (R1-R7, D1-D5) is
superseded by this file.

## 1. Review of the 2026-11-11 PDF

Re-derived and correct:
- potential and interfaces (59)-(66): chi_ddot = -p_E, solid traction
  chi_ddot n - rho_F s_n g, [chi_ddot] = l_Sigma d with l_Sigma = [rho_F] g_n;
- fluid system (81)-(85): the cancellation (82) and div q = b chi_ddot + A.q;
- weak form (89)-(93), including the sign of the interface mass;
- full variation (95)-(110), interface laws (111)-(112), terminal data (118)-(119),
  reversed system (122);
- semi-discrete adjoint (124)-(128), checked as the block transpose of (134)-(136);
- the 2x2 block and its inverse (137)-(138);
- forward ordering (139)-(142): the Coriolis term uses the corrected chi_dot_{n+1},
  i.e. the old D2 is now in the doc;
- adjoint ordering (144)-(146);
- parameter differential (129)-(131).

Old findings now closed:
- R1: the typo is gone.
- R3: there is no u trace and no d_Sigma anywhere.
- D5: the doc adopts V2, element-local u, and FF interface mass. This is better than
  my constraint version, because the block is symmetric.

Remaining findings:
- E1 (typo, p.21 and p.23): "off-diagonal transposes in (127)" and "Newmark is
  applied to (127)" should read (124)-(127).
- E2 (8.1, too pessimistic): as l_Sigma -> 0+, c_Sigma -> inf, and (138) tends
  smoothly to [[1,1],[1,1]]/(m- + m+), the assembled continuous-trace inverse. A small
  positive l_Sigma is therefore NOT ill-conditioned with the lumped explicit inverse.
  Only l_Sigma <= 0 is a problem. The interface mass also adds no stiffness, so it
  does not change the CFL limit.
- E3 (gap, was R6): fluid exterior free surface (ocean). p = 0 there, so
  chi_ddot = q.g, not chi = 0. This is the FF interface with vacuum on the + side:
  l_s = -rho_F g_n > 0 and the one-sided surface mass <l_s^-1 chi_ddot, psi_chi>.
  It is diagonal (no 2x2 block) and is the classic surface-gravity-wave term. One
  paragraph would cover it.
- E4 (gap, was R2): the total density derivative still says only "differentiate the
  initialization problems". It now needs delta g in b-terms, A, c q.g, l_Sigma
  (n.delta g), the solid H/Gamma terms, and delta p0_S. No equations are given yet;
  see stage 4.
- E5 (kernel practicality, 7.7): delta A contains grad(delta rho_F/rho_F). Its kernel
  is -div[(g.mu) q]/rho_F inside, plus (g.mu) q.N/rho_F on fluid material
  boundaries. With GLL-nodal parameters, apply the element derivative transpose
  (D^T) instead of differentiating forward x adjoint products. Worth one sentence.
- E6 (code != doc, was R4): sections 5.2/8.5 use fluid hydrostatics and a constrained
  solid least squares. GravitySolver does one least-squares solve over the whole
  domain. Only the solid p0 is used now (fluid p0 never appears), so the difference
  is the trace data on Sigma_FS.
- E7 (was R7): a_g = -grad(phi) is the Eulerian perturbation. A ground gravimeter
  needs -s.grad grad phi0 and free air (and senses -s_ddot).

## 2. Decisions (answered 2026-11-11)

- D1: transpose the code's single least-squares p0. Only stage 4 depends on it.
- D3: stage 3 (reference fields frozen) first; the total derivative (stage 4) after.
- D4: no gravity observations for now.
- D6: the fluid seismograms record the Lagrangian p = q.g - chi_ddot.
  - Keep the original acoustic seismogram kernel; it gives p_E = -chi_ddot.
  - A separate GASI kernel then adds q.g at the receivers.
  - Adjoint: the loads j_chi and j_u = (r_p g, grad dchi + du), plus j_a.
- D7: no duplicated acoustic dofs for now (future plan). GASI must check at
  initialization that there is no fluid_fluid density interface, i.e. no fluid
  density jump between fluid elements, and abort with a clear message if there is.
  The ocean free surface (E3) is also future work, so GASI must reject a fluid
  exterior free surface too.

## 3. Forward: what changes in the code (stage 1) -- DONE 2026-11-11

Implemented and validated, not committed (job 26386906, "ALL GASI RUNS OK"):
- regression_gasi A: G = Omega = 0 reproduces ASI exactly.
- regression_gasi B/C/D: NP agreement within the documented float-precision limit.
- GPU at NP = 1: GASI == ASI to 3e-7, and CPU == GPU to 3e-7.
- replay: checkpointing and subsample are exact, w included.
- 600 steps with gravity and rotation: bounded and finite.
- 7 new GasiFluid unit tests.

The D7 check exposed artificial fluid density jumps in the database:
interp_radial_from_file clamped every point into its element's corner-radius
range, and straight-edged faces sag below the corner sphere. It now clamps only
where that picks the side of a profile discontinuity
(RadialProfile::element_radius).

Original plan:

The current GASI implements the OLD formulation (nodal w, Gamma^F, H in the fluid,
_ac2ac interface gravity, u half of _ac2el). New, per (90)-(93) and (139)-(142):

- state: w element-local, shape (nspec_ac, NDIM, NGLL3).
  - drop w_halo_ and w_massinv (fluid vector mass = jacobian x weight, unweighted);
  - checkpoints and replay carry the element-local array.
- scalar equation (91):
  - add -(kappa^-1 q.g, psi_chi) to the fluid force;
  - the existing add_fluid_chi_u_force (rho^-1 u.grad psi) reads the element-local u.
- chi_ddot (140): from positions only; correct chi_dot before the u update.
- Poisson (93): the fluid source reads q element-wise, as now.
- u (92)/(141), node-local:
    r_u = -2 Omega x grad(chi_dot_{n+1}) - b g chi_ddot_{n+1} - g(A.q_{n+1})
          - rho grad(phi_{n+1}) + f - Coriolis(v*)
  then the 3x3 Coriolis inverse (143) with the element-local mass, then the corrector.
  - b = rho/kappa and A = grad ln rho - b g are precomputed per GLL node.
  - grad ln rho is taken within each element (a 1-D profile derivative where
    available).
  - kernels to delete: add_aux_fluid_gravity_force, add_interface_gravity_force_ac2ac,
    and the u part of _ac2el.
- solid (90): the Sigma_FS load becomes chi_ddot n - rho_F (n.s_S) g. This is a
  solid-only surface term that replaces the q-dependent one.
- pressure seismograms per D6: after acsol computes its pressure, add q.g at the receivers.
- checks:
  - G = Omega = 0 reproduces ASI to round-off;
  - regression_gasi vs the old solver should differ only at discretisation level, so
    the regression reference must be regenerated;
  - the section 9 checks (cancellation, sign of b g chi_ddot, traction on a
    non-equipotential boundary);
  - a long run monitoring q and p (gauge drift).
- stage 1b (future, D7): fluid_fluid surfaces with duplicated chi traces, the 2x2 blocks
  (137)/(138), and the free-surface diagonal mass (E3).

## 4. Adjoint stages

Approach as for ASI/TASI: the reversed continuous adjoint (124)-(127), marched with
the forward's Newmark in the order (144)-(146), through AdjointOpt<GASISolver>
('C' replay + 'A'). The FD tolerance is 5%; the fallback is the discrete step
transpose (132)-(133).

Adjoint step:
1. predict lambda, eta, mu;
2. Poisson (144): K psi = C_s_phi^T lambda + C_u_phi^T mu - j_phi;
   - sources rho lambda (solid) and rho_F mu (fluid). Scaling psi~ = 4 pi G psi
     reuses the forward CG.
3. lambda_ddot (145):
   - K_ss^T: elastic, b_S (104), and the transpose of the rho_F s_n g surface term,
     a solid face load -rho_F (g.lambda) n;
   - C_chi_s^T eta: an eta n face load;
   - -rho grad(psi);
   - Coriolis with -Omega.
4. mu_ddot (145), node-local. b_F terms of (106) without the psi and Coriolis parts:
   - -rho^-1 grad(eta) + kappa^-1 eta g, from K_chi_u^T;
   - -(g.mu) A, from K_uu^T;
   - -grad(psi) (C_phi_u^T, mu-slot);
   - -r_p g (D6);
   - Coriolis -Omega.
   Then correct mu_dot.
5. eta_ddot (146): scalar mass (interface blocks if 1b):
   - C_s_chi^T lambda_ddot: the ASI el2ac transpose;
   - -D_u_chi^T mu_ddot: -(b g.mu_ddot, psi);
   - -C_u_chi^T mu_dot: 2(Omega x mu_dot, grad psi);
   - K_chi_chi^T eta: rho^-1 grad eta.grad psi and the transpose of
     -(kappa^-1 g.grad chi, psi);
   - K_u_chi^T mu: (g.mu) A.grad psi;
   - C_phi_chi^T psi: grad psi.grad psi_chi;
   - -j_chi - j_a_ddot.
6. correct lambda_dot and eta_dot.

Every block gets a dot-product test against its forward kernel, CPU and GPU, before
any FD run.

- Stage 2: kappa_S, mu_S, kappa_F kernels. DONE 2026-11-11 (CPU). FD (tests/adjoint_fd/gasi,
  job 26393751): rel. errors 6e-5..4e-3, subsample vs checkpointing 5e-4..1.2e-3.
  - GASISolver::advance_adjoint_step_ (time_evolution.cpp) in the order above;
    the code's adjoint fields are the NEGATIVES of the PDF's multipliers (the
    sign misfit.py's sources give AcousticKernel/ElasticKernel).
  - new kernels in kernels/gravity.{hpp,cpp}: add_prestress_force_el_adjoint,
    add_interface_gravity_force_ac2el_adjoint, gasi_aux_adjoint_acceleration,
    add_fluid_scalar_gravity_force_adjoint, gasi_adjoint_pressure_load,
    gasi_kappa_kernel_ac; CPU only (abort under gpu_mode).
  - Poisson: the forward routine with lam and rho_F mu gives psi~ = 4 pi G psi,
    whose loads are the forward ones with phi -> psi~ (the constant cancels).
  - Lagrangian p: misfit.py writes BXR = r next to BXP = -r''; GASI 'A' reads it
    (read_adjoint_pressure_) for j_u and j_chi.
  - K_kappa_F = int kappa^-1 (chi_ddot - q.g)(eta + rho g.mu) dt (code sign).
  - adjoint/GASIKernel (fluid kappa, hess) + ElasticKernel with omit_rho();
    AdjointTraits<GASISolver>; xgasi --adjoint.
  - checks: GasiAdjoint unit tests (dot products of every block on a sheared
    element), tests/adjoint_fd/gasi (rotation exaggerated in the dynamics only, the
    reference field patched to carry it without a centrifugal term).
  - found on the way: add_prestress_force_el read the mesh-numbered g through the
    elastic-local conn (fixed, mesh_conn argument), i.e. the stage-1 forward had a
    wrong rho s_j g_i term in the solid.
  - kappa_F now has delta c [chi_ddot - q.g] eta, plus the b terms (delta b g chi_ddot
    and -delta b g(g.q) in A) through mu.
- Stage 3: DONE 2026-11-11 (gasi_rho, job 26394043: rel. errors 9e-5..8e-4).
  Density with reference fields frozen. This is (131) without the delta g,
  delta H, delta p0 terms, and with E5 for grad(delta rho/rho). FD reuses the
  reference file.
- Stage 4: DONE 2026-11-11 (gasi_rho_total, job 26396726: rel. errors 1.6e-4..7.7e-4).
  The reference share (total - frozen) of the misfit change is resolved for l2 solid
  (FD -9.17e-18 vs kernel -8.91e-18), l2 fluid (-3.20e-18 vs -3.15e-18) and cc solid
  (-4.84e-4 vs -4.83e-4); cc fluid's (~1e-5 relative) is below the noise.
  adjoint.reference_fields: total (default) | frozen.
- Stage 4 (D3): static reference adjoint (E4).
  - During the time loop, accumulate the time integrals of the coefficients of
    delta g, delta H and grad delta p0_S.
  - Then transpose: Kp solve (per D1), H = grad g, the g projection, and the K Phi
    solve.
  - FD with xfwd_grav0 re-run.
- Stage 5 (D4): gravity observations and the load j_phi.
- Stage 6: GPU kernels with CPU/GPU agreement tests, docs/adjoint.md, and E1-E7 sent
  back for the PDF.
  - GPU part DONE 2026-12-17 (not committed): plan and results in gasi-gpu-adjoint.md.
    13 device kernels, device pressure residual, reference_adjoint with host element
    loops and device CG; unit_gasi_adjoint (DEVICE). FD gasi / gasi_rho /
    gasi_rho_total pass on GPU (jobs 29607525, 29607531, 29607528, 29607530); GPU vs
    CPU kernels <= 1.6e-6 (max norm); CPU bit-identical to c019183. E1-E7 are still
    only in section 1 here: sending them to the PDF's author is the user's step.

## 5. Verification

- tests/integration_tests/gasi_adjoint_blocks.cpp: <y, A x> = <A^T y, x> for every
  block of (136) and the interface/Poisson couplings.
- Reductions:
  - G = Omega = 0 gives ASI, for the forward and the kernels;
  - with mu passive, psi = 0.
- tests/adjoint_fd/gasi, gasi_rho_frozen, gasi_rho (from benchmarks/regression_gasi),
  with checkpointing and subsample.
- replay_coupled.sh gasi.

## 6. Risks

- Stage 1 is a forward rewrite. All GASI regression references change.
- Negative stratification (N^2 < 0) or l_Sigma < 0 gives physical growth, which can
  look like instability. Check A and l_Sigma of the reference model at setup and
  report them.
- The semi-discrete adjoint is not the exact discrete gradient. See the fallback in
  section 4.
