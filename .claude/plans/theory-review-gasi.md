# Review of the new elasto-gravity document, and of the GASI code against it (2026-12-20)

Document: `docs/theory/theory/latex/new.tex` = `docs/theory/theory/pdf/elasto_gravity.pdf` (33 pp).
Equation numbers are the new PDF's; "l." is a line of new.tex. "Old" is
`docs/theory/Elasto_Gravity.pdf` of 2026-11-11.
Code: worktree `.claude/worktrees/agent-a67364a40909327ac` (kernels identical to the main checkout).
Scripts and output: `/lustre10/scratch/nqdu/theory_review_work/gasi/`
(`check_algebra.py`, `check_numeric.py`, `check_reference.py`, `map.py`, `*.out`).
No solver was built or run; code findings come from reading the code plus the algebra.

## 1. Result

- The document's equations are right. No wrong equation was found. What remains is wording (E1, E2) and
  missing cases (E3, E5, E7).
- The code does not match it in one term that matters: the solid gravity-prestress flux (55). The document
  changed this equation; the code still has the old one, and the old one is wrong.
- The reference pressure (86)-(90) and the gravity recovery (78)-(79) are also different in the code.

## 2. Code against document, ranked by effect

### C1. Solid gravity-prestress flux (55), l.792-797: the code has the old, wrong form
- Document: Gamma_ji = (s.grad p) delta_ji - s_j d_i p. Code: (s.grad p) delta_ji - rho_S s_j g_i (old Eq. 51).
- Difference: Gamma_code = Gamma_doc - s_j r_i, with r = rho_S g - grad p (91).
- The document is right (check_algebra.py, polynomial fields, exact):
  - div(P^L1 - T^L1) = div Gamma_doc for T0 = -p I (54).
  - Rigid translation/rotation s = a + W x with phi = s.g: Gamma_doc leaves the force W r, zero for a
    translation. Gamma_code leaves in addition -d_j(s_j r_i): a translated body feels a force.
  - K_ss is symmetric with Gamma_doc (given grad_Sigma p = rho_F g_tau on Sigma_FS), not with Gamma_code.
  - On Sigma_FS Gamma_code adds a shear traction s_n (rho_S - rho_F) g_tau on a slipping interface that is
    not an equipotential; with Gamma_doc the traction is normal, (70).
  - The author's `prestress/check_prestress.py` reaches the same conclusion (run, passes).
- Where:
  - forward CPU `src/kernels/gravity.cpp:821` (used by `add_prestress_force_el`, :925)
  - forward GPU `src/kernels/gpu/gravity.cu:747-800`
  - adjoint `gravity.cpp:1379`, `gravity.cu:1251` (old b_S, old 104; new is 118)
  - density kernel `gravity.cpp:1627`, `gravity.cu:1473`: the term `- g(gn,i)*sgd`
  - reference sensitivities `gravity.cpp:1759-1760`, `gravity.cu:1602-1603`
  - Metal: not affected, GASI aborts there.
- Effect:
  - Forward, spherical non-rotating reference: none beyond discretisation error (r = 0).
  - Forward, laterally heterogeneous or rotating reference: first order in r. ESTIMATE: relative to inertia,
    (r/rho g) * g/(c omega), i.e. about 1e-4 to 1e-3 at long period for mantle-type heterogeneity.
  - Total density gradient (`reference_fields: total`): wrong at FIRST order even on a spherical reference,
    because delta(s_j r_i) = s_j delta r_i. In the degree-2 model below |delta r| is 0.2-0.5 of |delta rho g|,
    and the term compares with the inertial one as g/(c omega) (ESTIMATE: ~0.15 at 500 s, c = 5 km/s).
  - Frozen density kernel: contains -g_i s_j d_j lam_i, absent in the document (155).
- Tests: none would notice. The Gamma unit tests use grad p = rho g, where both forms agree;
  `PrestressTranspose`, `SolidSensitivities` and the FD cases compare the code with itself.
- Correction (P_i = d_i p0, element-wise; signs as in the code):
  - forward: `Gam[i][j] = (i==j ? s.P : 0) - s_j * P_i`, no rho and no g;
  - adjoint: `force(l) -= Jw * (P_l * div - sum_i P_i d_l lam_i)`;
  - density kernel: drop `- g_i * sgd`;
  - sensitivities: drop the `lam_g += w Jw rho sd` line; `lam_P(i) += w Jw (sd_i - s_i div)`, sd_i = s_j d_j lam_i;
  - new tests: grad p0 != rho g against the closed form; rigid translation; symmetry of K_ss.

### C2. Reference pressure (82)-(90), l.1096-1191: the code solves another problem (decision D1)
- Document: p_F exact from rho_F g, one free offset per fluid system, least squares in the SOLID only.
- Code: one least squares over solid + fluid (`src/solver/gravity/solve.cpp:311-345`, operator in `initialize.cpp:315`).
  The comment at solve.cpp:326-328 ("makes the fluid part exact") is false for a laterally heterogeneous
  model: the fluid is only fitted, jointly with the solid.
- Test: degree-2 mantle density anomaly around a uniform fluid core, check_reference.py (A). The code's
  core-mantle pressure perturbation is 26-87 % larger than rho_F(-dPhi) for an anomaly ~r^2 through the mantle,
  9 % for one confined to the top 6 %. In a uniform core this should be exact.
- Consequence: m = grad_Sigma p - rho_F g_tau != 0 gives a shear traction s_n m on the fluid-solid boundary and an
  asymmetric K_ss (defect: psi_n s.m - s_n psi.m; check_algebra.py). Zero in spherical models, first order in
  the total density gradient. The code's adjoint is the correct transpose of the code's own solve, so FD passes.
- Best done together with C1: the document's traction (70) and symmetry need both.

### C3. Gravity gradient: lumped projection of -grad Phi_h instead of the recovery (78)-(79), l.1037-1055
- Code: `solve.cpp:245-309`, nodal lumped average over ALL elements, vacuum included, then H = element gradient,
  not symmetrised.
- Radial test, degree 4, GLL (check_reference.py B), max error of H_rr in units of 4 pi G rho:

  | core/mantle el. | vacuum el. in [R,2R] | code | recovery (78) |
  |---|---|---|---|
  | 4/6 + 2 | 4 | 1.0e-2 (just below the surface) | 4e-5 |
  | 4/6 + 2 | 8 | 2.3e-3 (surface layer 7e-4) | 4e-5 |
  | 4/6 + 2 | 16 | 2.3e-3 (surface layer 5e-5; the rest is near r = 0) | 4e-5 |

  The surface error comes from averaging with the coarse vacuum element. 4 vacuum elements is the setting in
  regression_gasi and in the mesher's example. Cheap remedy: more vacuum elements; full remedy: (78).
- Index order: the kernel uses s_j d_i g_j (`gravity.cpp:900-902`), the document s_j d_j g_i. The comment at :899 and
  the storage H(e,c,j) = d_j g_c disagree. Harmless for a symmetric H; here the difference is the curl of the
  projected g, so the adjoint's "rho s.H is symmetric" (`time_evolution.cpp`, adjoint step) holds only to
  discretisation error. Symmetrising H as in (79), and in its transpose, removes the question.

### C4. Fluid hydrostatic compatibility (83), l.1105: not checked in the code
- `check_fluid_model_` (`src/solver/GASI/init.cpp:130-205`) tests only fluid-fluid density jumps and fluid against vacuum.
- grad rho_F x g != 0 occurs with the centrifugal field on a spherical mesh, O(Omega^2), or with any 3-D mantle
  around a stratified core. The fluid then has no static equilibrium. A printed norm would be enough.
- The total density derivative holds rho_F(x) fixed. The document's alternative, rho_F = profile(Phi+Psi)
  (84), (147)-(148), is not in the code. This is a choice for the author, not a bug.

### C5. Exterior element: different radial basis from (186), l.2643; keep the code's
- Same map. The code interpolates on the 5 Radau knots and pins the last one (r = 17.5 R_in); the document puts a
  node at infinity. Effective exterior stiffness (check_numeric.py): code l=1 5e-4, l=2 3e-6, l=8 1.4e-2 relative
  error; document's basis at degree 4: exact to l=3, 3.9e-2 at l=8. With R_in = 2R the code's error in phi at the
  surface is 4e-5 (l=1) and below 4e-7 (l>=2). For l=0 the potential is shifted by a constant (4 %), no force.

### C6. Already known and consistent with the plan
- No fluid-fluid density jump, no ocean surface: the code aborts (D7).

### Matches (read against the derivation, not run)
Elastic law with C^J used directly; scalar equation (95), (105); auxiliary equation (98)-(99), (106); Poisson (107); interface
traction (68)-(70), (104); initial data/gauge; Coriolis inverse (171); Newmark order (167)-(170); adjoint order
(172)-(174) and all fluid, interface and Poisson transposes; fluid kappa and rho kernels; receiver pressures
p_E = -chi_ddot and p = q.g - chi_ddot; J^-T in (191) against `jacomat(a,c) = d xi_a/d x_c`.
R_h: the code uses the nodal radius. No collapsed polar elements: the global mesh is a cubed sphere.

## 3. E1-E7

| | status | where | remark |
|---|---|---|---|
| E1 | open | l.2226, l.2339 | the reference prints as (141); the four rows are (138)-(141) |
| E2 | open, only wording | l.2257-2258 | the condition number does grow, but the inverse (166) tends to 1/(m_- + m_+) times ones, the continuous-trace result. Nothing is lost for small positive l. Real Earth models are always near this limit (c/m ~ kappa/(l h w), ESTIMATE 1e5) |
| E3 | open | Sec. 4.2 and (103), (105) | no dynamic surface of a fluid (ocean). Needed: p = 0, chi_ddot = q.g, and (103) with the vacuum as + side, l = -rho_F g_n > 0. (63) is for the solid only |
| E4 | fixed | (143)-(159), l.1896-2126 | reference-field terms are written out; transposes checked |
| E5 | open, minor | after (143), l.1906 | no sentence that delta A contains grad(delta rho_F/rho_F), so the kernel needs the transposed element derivative. Code does this right |
| E6 | fixed in the document, open in the code | (82)-(90), l.1096-1191 | see C2 |
| E7 | open | (108), l.1484 | a_g = -grad phi is the gravity change at a fixed point; a gravimeter moving with the ground also sees -s_ddot and s.H. No caveat |

Minor: l.491-494 says the asymmetry of Lambda is "exactly compensated" by -div(s.grad T0). For constant T0 that term
is zero and the integrand is still asymmetric (check_algebra.py); the rest is a boundary term.

`prestress/prestress.tex` is out of date: it calls the old flux "the manuscript" and proposes an extra weak term. new.tex
already contains it. Adding it again would count it twice.

## 4. Confirmed correct, and how

- By sympy: (26), (28), (33), (37), (42), (51)<->(50), (54), (57), (68)-(70), (79) centrifugal part, (96), (118), (171),
  rigid motions, symmetry of K_ss.
- By complex-step differentiation of the pointwise residual: (155) with (143), (151) (3e-15). Excluded: the delta l term
  beyond its 1/l factor, and source terms.
- By random blocks: (138)-(142) with the order (172)-(174) equals the full transposed solve (4e-16). Inverse (166).
- By number: the Radau weights (193) for n = 2, 3; exterior element (185)-(192) reproduces (l+1)/R for l <= degree - 1.
- By the author's four scripts, run unchanged, all pass: includes the pressure/offset gradient (157)-(158) and the
  recovery transpose (150).
- By hand only: rates (31)-(34); interface conditions (61)-(73); Poisson (74)-(77); (80)-(92); gauge (100)-(101); weak forms
  (102)-(107); variation (108)-(137); (144)-(154), (156), (159)-(161); Newmark (162)-(170); stability (175)-(177); (178)-(179).

## 5. Not checked

- No build, test or solver run; the effect of C1-C3 on seismograms is estimated, not measured.
- The stability constants, the cited literature, and figure.tex.
- The l.2753 advice on collapsed polar elements avoids endpoint quadrature but does not say what happens to the trace
  there. Not relevant to this code's meshes.
- `boundary_kernel`, CPML, thermoelastic and Westervelt documents.

## 6. Equation map

### 6.1 Old PDF (2026-11-11) -> new PDF
10->10, 18->19, 20->21, 25->26, 29->31, 30->31, 37->41, 38->42, 39->43, 40->34 (replaced), 41-44->44-47,
45-49->48-52, 50->53/54 (superseded), **51->55 (content changed)**, 52->56, 53->58, 54->59 (hydrostatic case only),
55->60, 56-63->61-68, 64-70->71-77, 71->80, 72->81, 73-75->86-88, 76->82, 77->91, **78->92 (changed)**,
79-98->93-112, **99->113 (changed)**, 100-103->114-117, **104->118 (changed)**, 105-127->119-141, 128->142, 129->143,
**130->151 (changed)**, 131->155, 132-147->160-175, 148-153->180-185, 154-156->187-189,
157->192 (gradient now J^-T, 191), 158->193.
New only: 18, 33, 57, 70, 78-79, 83-85, 89-90, 144-150, 152-154, 156-159, 176-179, 186, 190-191.

Most cited: 59->64, 65->72, 66->73, 80->94, 81->95, 84->98, 85->99, 89->103, 90->104, 91->105, 92->106, 93->107, 118->132, 123->137,
124-127->138-141, 131->155, 135->163, 136->164, 137->165, 138->166, 139->167, 140->168, 141->169, 142->170, 143->171, 144-146->172-174.

### 6.2 Comments that use the map directly
`GASI.hpp`; `init.cpp`; `io.cpp:43`; `time_evolution.cpp` except :54; `GASIKernel.hpp`; `AdjointOpt.cpp:124`;
`gravity.hpp` from :231 except :477; `gravity.cpp:775, 860-910, 1223-1449`; `gpu/gravity.cu` from :747;
tests `gravity_poisson.cpp`, `gasi_adjoint_device.cpp`, `adjoint_fd/gasi*/case.sh`; `docs/adjoint.md:238-247`;
`AGENT.md:58-93, 814`; all of `.claude/plans/gasi-adjoint.md`.

### 6.3 Comments that are already off by one from the old PDF
`src/solver/gravity/*`, `gravity.hpp:109, 149, 186, 206`, `gravity.cpp:475`, `gravity.cu:302, 408`,
`tools/wsem/check_gravity.py:34, 126-127`, `AGENT.md:443-458`. Use:
66->74, 68-69->76-77, 69 (H)->77, 72->86, 72-73->86-87, 74->88, 75->82, 76->91.

### 6.4 Comments that cite still older versions (mapped by meaning)
| place | cites | new |
|---|---|---|
| `gravity.hpp:14`, `tests/CMakeLists.txt:179` | 118 | 107 |
| `gravity.hpp:66`, `time_evolution.cpp:54` | 97 | 107 |
| `GravitySolver.hpp:85` | 87-90 | 74-77 |
| `gravity.hpp:477`, `gravity.cpp:966`, `AGENT.md:109, 154, 204, 406` | 136 | 171 |
| `AGENT.md:7` | 119 | 104-107 |
| `AGENT.md:127, 203` | 89 (trace H) | 77 |
| `AGENT.md:183-190, 394-428` | 107, 115-117, 132-137 | gauge 100-101, solid 104, fluid 105-106, rotation 164/169-171 |
| `AGENT.md:202, 472-473` | 85, 86, 94, 96 | 82 (85), 65 (86), 68 (94), 106 (96) |
Docs name the old file `docs/theory/Elasto_Gravity.pdf` (also README.md:298, 487).
