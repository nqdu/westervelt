# GASI: bring the code to the 2026-12-20 theory (second draft)

Status: APPROVED 2026-12-20 (all five decisions of section 7 as recommended). S0 committed locally (e10b73a..bb3d1aa on devel
16e01df); S1-S6 DONE 2026-12-20, committed to devel 2026-12-21 (6 commits), the tests of section 4 pass, T4 with curved elements only: results in section 8.
Theory: `docs/theory/theory/latex/new.tex` of 2026-12-20 08:40 = `pdf/elasto_gravity.pdf` (33 pp); equation numbers are its.
Findings: `theory-review-gasi.md` (C1-C5), written for the version before. Supersedes decision D1 of `gasi-adjoint.md`.
Starting point: worktree `agent-a67364a40909327ac` (GPU adjoint, validated, uncommitted, base c019183).

## 0. What changed in the document, and in this plan

PDF text compared word by word. Only the gravity recovery changed; every equation number is the same.

| Equation | Version reviewed first | Now |
|---|---|---|
| (78) g | three Poisson solves for the components | nodal average of -grad(Phi_h) with weights w J, vacuum elements included |
| (79) H | symmetrised element gradient | same |
| (149), (150) | three transposed Poisson solves | transposed average, then the one potential solve (158) |
| Sec. 8 init, Sec. 9 checks | - | no extra solve; check H from both sides of the surface, under refinement |
| (55), (82)-(90), (143), (151)-(157) | - | unchanged |

Consequences:
- **The code's gravity average already IS (78)**, and its transpose already IS (150)
  (`project_reference_gravity`, `project_reference_gravity_adjoint`, `reference_adjoint` steps 2-3). Finding C3 is closed
  except for the symmetric part in (79). The old step F3 (six solves, removing the average) is dropped.
- F1 (flux) and F2 (pressure) stay as they were: the document did not change there.
- New, small: the average needs graded vacuum elements to be accurate (F3b).

## 1. What changes in the code

| | Today | New | Size |
|---|---|---|---|
| F1 solid flux (55) | (s.P) d_ji - rho_S s_j g_i | (s.P) d_ji - s_j P_i, P = grad p0 | main fix |
| F2 pressure (82)-(90) | one fit over solid + fluid | fluid first, then solid only, one offset per fluid system | largest work |
| F3a H (79) | element gradient of g | its symmetric part, also in the transpose | few lines |
| F3b vacuum mesh | equal elements | graded, first one as thick as the top layer | mesh tools only |
| F4 fluid balance (83) | not checked | measured and reported | small |

Unchanged: g, the Poisson operator, fluid equations, interface terms, Coriolis, Newmark order, infinite-element basis (C5),
rejection of fluid-fluid density jumps and fluid free surfaces (D7), Metal (GASI refused).

## 2. Design

### F1. Solid flux
- forward: Gam[i][j] = (i==j ? s.P : 0) - s_j P_i
- adjoint (118): force(l) -= Jw (P_l div(lam) - sum_i P_i d_l lam_i)
- density kernel, total and frozen: drop the `- g_i s_j d_j lam_i` term
- sensitivities: drop the solid `lam_g += w Jw rho s_j d_j lam_i`; lam_P(i) -= w Jw (s_i div(lam) - s_j d_j lam_i)
- `rho` and `g` leave the signatures of `add_prestress_force_el` and its adjoint, so the old form cannot come
  back by accident. `gasi_rho_kernel_el` loses `g`.
- Files: kernels/gravity.{hpp,cpp}, gpu/gravity.cu, metal stubs, GASI/time_evolution.cpp, GASIKernel.cpp.

### F2. Reference pressure, two solves
1. Fluid: K_F ph = (rho_F g, grad v)_F, natural boundary condition. Where (83) holds this IS the hydrostatic
   pressure, up to a constant per fluid system; where it does not, it is the best fit, and the misfit is F4.
   Instead of the document's path integrals: no paths across ranks, same operator and CG as today, exact
   transpose for any density change. A fluid touching the vacuum has p = 0 there instead.
2. Solid: K_S p = (rho_S g, grad v)_S with p = 0 on the vacuum side and p = ph + C_k on the contacts of fluid
   system k. C_k is free: all contact nodes of system k share one unknown. Implemented by averaging, so every
   array keeps its size: operator Q K_S Q, Q = mean over the tied nodes of each system (multiplicity-weighted,
   one small allreduce per CG iteration). Right-hand side Q(b_S - K_S ph|contact). This gives (89)-(90) exactly.
- `material_only_` (bool) becomes a set of material types, so one operator class serves both.
- Fluid systems: union-find on fluid elements by shared nodes, then merged across ranks.
- Transpose (156)-(157): z = (Q K_S Q)^-1 Q L_p -> rho_S g.grad z, L_g += rho_S grad z (solid);
  a = K_F^-1 (L_p - K_S z)|contact -> rho_F g.grad a, L_g += rho_F grad a (fluid). Then (150) and (158) as today.
- Checked on a 2-D prototype (`theory_review_work/plan/pressure_chain.py`): contact pressure exact to 1.3e-14
  (today's single fit: 81 % off in that strong test), transpose to 5e-14, tied operator positive definite.
- Cost: reference stage 2 -> 3 solves, adjoint pull-back 2 -> 3. Once per run; time steps unchanged.

### F3a. Symmetric H
- `compute_gravity_gradient` writes (H + H^T)/2 (CPU, CUDA). In `reference_adjoint`, lam_H is symmetrised before it
  goes to the nodes. The comment on the index order then becomes irrelevant: H is symmetric.

### F3b. Graded vacuum
- Error of H_rr in the top crustal elements, units 4 pi G rho, radial PREM-like test, degree 4
  (`theory_review_work/gasi/v3/vac.py`):

  | vacuum elements over [R, 2R] | top layer 0.05 R | top layer 0.025 R |
  |---|---|---|
  | 4 equal (today's setting) | 1.0e-2 | 2.2e-2 |
  | 8 equal | 6.8e-4 | 1.6e-3 |
  | 4 graded, first 0.05 R | 2.3e-5 | 3.8e-5 |

  Refining only the crust makes it WORSE: the coarse vacuum element dominates the w J average.
- `global_mesh_cube.py`, `global_mesh.py`, `specfem_globe_mesh.py`: grade the vacuum geometrically so that its first element is as
  thick as the top material element; option `--vacuum-grading equal` keeps the old spacing. Same number of elements.
- `xfwd_grav0` prints the error of tr(H) against its exact value -4 pi G rho + 2 Omega^2 (Sec. 9), rms and maximum per region. It costs
  nothing and shows a bad vacuum mesh on any mesh, old or new. Warn above 5e-3 of 4 pi G rho.
- Old meshes stay valid, only less accurate.

### F4. Fluid balance check
- Report ||grad ph - rho_F g|| / ||rho_F g|| over the fluid, and the solid residual (91) separately.
- Warn above a threshold, do not abort: density inversions pass through such models.

### Reference file
- `gravity_field*.h5` gets an attribute `reference_scheme = 2`. `read_reference` refuses a file without it and says to rerun
  `xfwd_grav0`: an old file would mix old p0 and H with the new flux. Databases and config.yaml: unchanged.

## 3. Stages (each leaves all tests passing)

| | Work | Must pass |
|---|---|---|
| S0 | Commit the GPU adjoint as validated (5 commits), rebase on devel (16e01df or later) | ctest CPU + GPU |
| S1 | F1 on CPU, CUDA, stubs | T1-T3, GPU = CPU |
| S2 | F3a, tr(H) report, F3b | T4, T5, check_gravity.py |
| S3 | F2, F4, reference file mark | T5, T6 |
| S4 | New 3-D case | T7, T8 |
| S5 | Full validation through Slurm | section 4 |
| S6 | Docs, equation numbers, new PDF in docs/theory/Elasto_Gravity.pdf (same name), then ask to commit and push | review |

S0 touches `AGENT.md`, `docs/adjoint.md`, `tests/CMakeLists.txt`, which devel (and the running TASI fix) change too: text conflicts only.

## 4. Tests
The old tests missed F1 because they used grad p0 = rho g, or compared the code with itself. T1-T3, T6 and T7 compare
with something independent of the code's own transpose.

- T1 closed form: prestress force with grad p0 != rho g, against a direct evaluation of (54).
- T2 rigid translation: constant s, arbitrary quadratic p0 -> zero prestress load on interior nodes of a patch.
- T3 symmetry: lam.K s = s.K lam for fields vanishing on the patch boundary.
- T4 uniform and layered spheres: g and H against the analytic values, both sides of the surface; order about 2 for H when
  all elements are refined (the author's 1-D script: 2.97 for g, 1.97 for H); graded vacuum at least 10 times better than
  equal; H symmetric to round-off.
- T5 dot products: each transpose (average, symmetrised H, new pressure), host and device.
- T6 degree-2 mantle anomaly over a uniform core (179): contact pressure = -rho_F dPhi + constant; result
  independent of the number of ranks; a solid inner core shares the core's one offset.
- T7 reciprocity in the 3-D, non-rotating model: swap source and receiver (solid-solid). Run old and new code.
  This also gives the first measured size of the F1-F3 effect on seismograms.
- T8 finite differences in the same 3-D model, rho with total and frozen reference fields: new case
  `tests/adjoint_fd/gasi_rho_3d`. The spherical cases gasi, gasi_rho, gasi_rho_total stay.

S5: ctest CPU and GPU; all FD cases on CPU and GPU; kernels GPU vs CPU at NP = 1 and 4 in both save modes;
compute-sanitizer on the new kernels and one adjoint run; HIP compile; Metal signature check;
global_infinite_gravity example; spherical seismograms old vs new.

## 5. Expected changes in results
- Spherical, non-rotating forward runs: discretisation level only; a little more from a graded vacuum.
- 3-D or rotating reference: small change, unmeasured (review estimate 1e-4 to 1e-3 of inertia). T7 measures it.
- Solid density kernels: change even in spherical models, total and frozen. Do not reuse old GASI density kernels.
  kappa and mu kernels change only through the reference field.

## 6. Edits of new.tex
Made 2026-12-20: E1, E2, E5, E7, N1, N2; PDF rebuilt, 33 pages, equation numbers unchanged. E3 waits for the feature.
From the first review:
- E1: two places cite (141) for the whole reversed system, which is (138)-(141): the sentence after it ("off-diagonal transposes", Sec. 8) and Sec. 8.4.
- E2 (end of Sec. 8.1): "poor conditioning" for small l_Sigma: the inverse (166) itself tends to the continuous-trace result as l_Sigma -> 0+.
- E5 after (143): nodal parameters need the transposed element derivative for grad(drho_F/rho_F).
- E7 at (108): a_g = -grad phi is the change at a fixed point; a gravimeter on the ground also records -s_ddot and s.H.
- E3 (dynamic ocean surface): a new subsection, only when the code gets that feature.
New:
- N1 at (78): say that the first vacuum element should be about as thick as the top material element, with the table of F3b.
- N2 at (78): "adjoining finite vacuum elements" leaves open what an infinite element contributes. The code includes it with its
  Radau weights; this matters only if an infinite element touches the body directly.

## 7. Decisions
1. Fluid pressure by a fluid-only fit instead of path integrals. Recommended: yes (same result when (83) holds).
2. Fluid density stays a given rho_F(x), with the F4 warning. Recommended: yes.
3. Graded vacuum as the new default of the mesh tools. Recommended: yes.
4. Warning thresholds: F4 1e-3, tr(H) 5e-3, to be tuned on the PREM example.
5. Edits of section 6 to new.tex. Recommended: yes for E1, E2, E5, E7, N1, N2.

Implementation: one Opus subagent, in the GASI worktree, stage by stage.

## 8. Status and results (2026-12-20)

| | Status | Result |
|---|---|---|
| S0 | committed, not pushed | e10b73a kernels, 24db32a unit test, e3fb3f3 GASIKernel, 5b5748c `--gpu_mode`, bb3d1aa docs; ctest 36/36 CPU, 51/51 GPU |
| S1 | done | T1 1.6e-6, T2 1.0e-6, T3 1.10152794 / 1.10152786; ctest 36/36, 51/51 |
| S2, S3 | done, coded together (same files), one patch | T4, T5, T6 below |
| S4 | done | `tests/adjoint_fd/gasi_rho_3d` (uniform fluid core, 20 % mantle density anomaly, no rotation) |
| S5 | done | below |
| S6 | done | docs, equation numbers in the code, `docs/theory/Elasto_Gravity.pdf` = the 33-page PDF of 2026-12-20 09:05 |

Final sources: ctest 38/38 CPU, 55/55 GPU.

**T4**, uniform sphere, rms error in the top body layer, ne = 6 / 9 / 12, 27-node elements, double precision:

| | equal vacuum | graded vacuum | order, graded |
|---|---|---|---|
| g | 7.0e-5 / 1.6e-5 / 5.4e-6 | 9.6e-6 / 1.8e-6 / 5.8e-7 | 4 |
| H | 5.2e-3 / 1.8e-3 / 8.1e-4 | 1.4e-4 / 4.1e-5 / 1.7e-5 | 3 |

Graded is 36-47 times better for H; the layered sphere gives the same. H is symmetric exactly.
With the default linear (8-node) elements the faceted sphere limits both: g order 2, H order 1 (8.4e-2 -> 4.2e-2 graded,
1.32e-1 -> 6.7e-2 equal, only 1.6 times better). The "10 times" of T4 needs curved elements (`-DWSEM_USE_LINEAR_ELEMENT=OFF`).
In single precision it holds at ne = 6 (11.8 times); finer meshes reach round-off.

**T5** (`unit_gravity_pressure`, one and three ranks, CPU and GPU): p0 = rho U to 1.8e-6; one offset per system, spread 1.5e-7;
weak residual 1e-8; transpose equal to 7 digits for closed fluids, an ocean, no solid, no fluid and no vacuum.

**T6**: contact pressure / (-rho_F dPhi) at degree 2: old 1.360, new 1.00001. Spread of p0 + rho_F phi0 over the CMB, in units of
rho_F dPhi2: old 0.87, new 1.8e-3. ICB and CMB share one offset to 9e-5. NP 1/4/8 and GPU 1/4 agree to 3e-5 in p0.

**T7** reciprocity (solid-solid, 4000 steps, rms of the difference relative to the trace):

| model | old code | new code | new - old seismogram, rms |
|---|---|---|---|
| 3-D, no rotation | 5.5e-2 (last third 0.135) | 1.4e-4 | 1.4e-2 (max 1.8e-2) |
| spherical | 2.9e-3 | 2.1e-4 | 1.3e-3 |

The change in the 3-D model is larger than the 1e-4 to 1e-3 guessed in section 5. The anomaly is strong (20 %). The vacuum
grading alone changes the spherical seismograms by 3.8e-5.

**T8** finite differences, NP = 4, CPU and GPU agree: largest relative error per case

| case | CPU | GPU |
|---|---|---|
| gasi (kappa, mu) | 4.0e-3 | 4.0e-3 |
| gasi_rho (frozen) | 7.6e-4 | 7.7e-4 |
| gasi_rho_total | 7.6e-4 | 7.8e-4 |
| gasi_rho_3d total | 2.9e-3 | 2.9e-3 |
| gasi_rho_3d frozen | 2.9e-3 | 2.9e-3 |

**S5, rest.** Kernels GPU vs CPU, NP 1 and 4, both save modes: worst 1.3e-6 (max norm), seismograms 6.8e-6.
compute-sanitizer: unit_gasi_adjoint and unit_gravity_pressure clean under memcheck, racecheck, synccheck, initcheck;
xfwd_grav0, xgasi forward and adjoint (NP 2) clean under memcheck. initcheck needs the padding lanes of `d_jacomat` filled: the
device copy leaves them undefined and `add_poisson_stiffness_kernel` (older code) reads them in threads 125-127 and drops the
result. It is harmless and was left alone; the check ran on a copy of the source with the padding zeroed.
HIP compiles, 38/38 host tests; Metal signature, link and drift checks pass. global_infinite_gravity: gravity_reference_check OK.
`xgasi` refuses a reference file without `reference_scheme = 2`.

**Beyond the plan**
- The cube mesh tools write coordinates with 10 digits (was 6): 6 digits put interface nodes up to 6e-3 km off the sphere, more than
  the tolerance with which a 1-D profile picks the side of a density jump.
- `EXAMPLES/global_infinite_gravity/MESH/external_mesh.dat` regenerated (graded, 10 digits), as its README promises what run.sh
  makes. `global_point_force` keeps its equal-spaced mesh; its README gives `--vacuum-grading equal`.

**Open**
- Decision 4: thresholds kept. Good graded meshes give 7e-5 (fluid) and 3e-3 (tr H). The PREM profiles shipped with the example
  and tests trigger both warnings (fluid 3.9e-3; tr H 1.1e-2 and 3.4e-2), because `prem.dat` ramps the ICB and CMB jumps over
  about 16 km. Two rows at one radius would fix the profile.
- The tr(H) line of the vacuum stays at 4-6e-2, from its last finite layer, next to the infinite elements. No warning is given:
  the wave equations do not use it.
