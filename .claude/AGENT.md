# AGENT.md — westervelt-global (elasto-gravity)

## 1. Purpose

`westervelt-global` is a fork of `westervelt` implementing the linearised
elasto-gravity equations of `docs/theory/Elasto_Gravity.pdf` (N. Du, 2026),
**based directly on the final coupled weak form, Eqs. (104)-(107)**, and the Newmark
scheme of Section 7. It adds self-gravitation, rotation (Coriolis + centrifugal)
and a fluid–solid coupled global domain to the existing SEM infrastructure.

Rule of thumb: reuse the original infrastructure; extend the original
elastic/acoustic kernels with additive gravity/rotation terms; every new term is
guarded so that `Omega = 0, G = 0` reproduces the original results exactly.

## 2. Environment

    module add fwi/work          # gcc 12.3, OpenMPI 4.1.5, HDF5 1.14.2,
                                 # CMake 3.27.7, Python 3.13 + scipy-stack

Build (no `WSEM_USE_CURVSYS`; the globe mesh is an external hex mesh in physical
Cartesian coordinates, default linear 8-node elements):

    mkdir -p build && cd build
    cmake .. -DCMAKE_BUILD_TYPE=Release -DWSEM_BUILD_TESTING=ON
    make -j$(nproc)
    make test-host        # make test-device in a GPU build, on a GPU node

Run pipeline:

    ./bin/xmesh3D && ./bin/xgen_database && ./bin/xgasi [--gpu_mode]

Full test sweep on a compute node (unit/integration ctest + the three
regressions), from the repo root:

    sbatch benchmarks/slurm_smoke.sh

The script uses `--partition=debug`, `--nodes=1 --ntasks-per-node=192`,
`--time=00:08:00`, `--mem=0`, `--account=rrg-liuqy`. Last run: 18/18 ctest and
all regressions OK.

GPU is out of scope for the new elasto-gravity physics: those kernels abort
under `gpu_mode`, and CPU-only validation is the contract for them. This is no
longer true of thermoelastic/TASI -- see section 12.

### Which model does what

Planning and execution are done by different models.

- **Claude Code:** Fable is used for planning only (reviewing the theory, writing and
  updating the plan in `.claude/plans/`, briefing, checking results). The
  implementation is done by Opus 4.8 / 5.5, as a subagent given the plan and reporting
  back stage by stage.
- **Codex:** Astra for planning, GPT-Sol 5.6 / 6.2 for the implementation.

The planner does not write the implementation itself, and the implementer does not
change the plan's decisions: it reports what it found and what it could not check.

### Guidance for GPT models

Keep C++ changes simple. Prefer ordinary functions, concrete parameter types,
and methods on existing classes. Introduce a new class or function template
only when the implementation genuinely requires it.

When a kernel's data layout is known, use the existing `ViewFixed` type.
If the function already has access to the data, construct the view locally
and keep it out of the parameter list.

## 3. Theory → code map (Elasto_Gravity.pdf of 2026-12-20, Eqs. 104-107)

Unknowns: `s` (solid), `chi,u` (fluid, `q := grad(chi)+u = rho*s`), `phi`
(all domains). The fluid potential is the Eulerian-pressure one,
`chi.. = -p_E = -p + q.g` (Eq. 64); `u` is ELEMENT-LOCAL (`GASISolver::w`,
shape (nspec_ac,NDIM,N)), because its equation (99) has no spatial derivative of
`u`. Reference fields: `g := -grad(Phi+Psi)` (nodal), `H` = the symmetric part of
`grad(g)` (79), `p0` (the fluid first, then the solid, 82-90), and in the fluid `kg = kappa^-1 g`, `A = grad(ln rho) - rho kg`.

| Eq. term | where |
|---|---|
| `rho[s.. + 2 Omega x s.]` | mass (exists) + `add_coriolis_force_el` + `apply_coriolis_block_inverse` |
| `(T^L1_ji + Gamma^p,S_ji) d_j psi`, `- rho s_j H_ji psi`, `+ rho d_i phi psi` | `compute_internal_force_el` + `add_prestress_force_el` (`Gamma^p,S_ji = (s.P) d_ji - s_j P_i`, `P = grad p0`, Eq. 55; no `rho g` in it) + `add_gravity_force_el` |
| `Sigma_FS <chi.. n - rho_F s_n g, psi_s>` (104) | `add_coupling_forces_ac2el` (chi.. n) + `add_interface_gravity_force_ac2el` (rho_F s_n g) |
| `kappa^-1 chi.. psi + rho^-1 q.grad psi - kappa^-1 (q.g) psi - <s_n,psi>` (105) | `AcousticSolver` (chi, s_n) + `add_fluid_scalar_gravity_force` (u half, q.g) |
| `u.. + 2 Omega x u. + 2 Omega x grad chi. + b g chi.. + g(A.q) + rho grad phi` (106) | `gasi_aux_acceleration` (node-local, Coriolis inverse inside) |
| `grad phi . grad psi + 4 pi G rho s.grad psi + 4 pi G q.grad psi` (107) | `GravitySolver` + `assemble_poisson_{solid,grad}_source` |
| receivers: `p = q.g - chi..`, `s_F = rho^-1 q` | `GASISolver::compute_seismograms` + `gasi_fluid_observables` |

No fluid density jump between fluid elements and no fluid surface on the vacuum:
both need duplicated chi traces (Eqs. 72, 165), not implemented;
`GASISolver::check_fluid_model_` aborts on them.

Adjoint (`xgasi --adjoint`, Eqs. 138-158, 172-174; plan `.claude/plans/gasi-adjoint.md`, whose own equation
numbers are the 2026-11-11 PDF's,
user doc `docs/adjoint.md`): `GASISolver::advance_adjoint_step_` (SIMU_TYPE 'A'),
the transposed kernels `*_adjoint`, `gasi_adjoint_pressure_load` (needs BXR = r from
misfit.py), the kernels in `adjoint/GASIKernel` (+ ElasticKernel with `omit_rho`), and
for `adjoint.reference_fields: total` the `gasi_reference_sensitivity_*` accumulators
pulled back by `GravitySolver::reference_adjoint` (pressure 156-157, average 150,
potential 158). The adjoint fields are MINUS the
PDF's multipliers. CPU and GPU (CUDA/HIP; section 12, plan
`.claude/plans/gasi-gpu-adjoint.md`). Every block has a dot-product test (`GasiAdjoint`,
`GasiReference` in tests/unit_tests/gravity_poisson.cpp; on a two-element patch and on
the device in tests/unit_tests/gasi_adjoint_device.cpp; the pressure stage on a box, one
and three ranks, in tests/unit_tests/gravity_pressure.cpp).

Reference pressure (`GravitySolver::solve_pressure`, its transpose `pressure_adjoint`):
two operators built on first use, so a time loop never pays for them. `SpMatOpGravity`
takes the materials it assembles, pinned nodes, tied groups (one unknown offset per
closed fluid system on all its contact nodes) and floating groups (constant null
vectors); the groups are `NodeGroups`, the systems come from `label_components`
(union-find merged across ranks). `gravity_field*.h5` carries `reference_scheme = 2`;
`read_reference` refuses a file without it.

Exterior domain (Section 6.4 option 3): a finite vacuum buffer capped by a single
layer of mapped infinite elements (`is_inf_elem`, Gauss-Radau-Legendre radial
basis from `libgrl`), with a Dirichlet far-field (`phi = 0`) on the outer
`"fixed_gravity"` surface. The buffer spans `[R_earth, R_in]` with
`R_in > R_earth`, and the infinite element's two radial skeleton planes sit at
`R_in` (`zeta = -1`) and `R_out = 2 R_in` (`zeta = 0`), so its radial map
`r(zeta) = 2 R_in/(1 - zeta)` has its decay pole at the origin and reaches
`r = infinity` at `zeta = 1`. The Radau rule is free at `zeta = 1`, so nothing
is ever evaluated on the pole. `R_in` is measured by the mesher and stored as
`Mesh::inf_inner_radius`; `compute_jacobian_one_element` takes an `is_inf` flag
that swaps in the infinite radial shape functions. The radial direction of an
infinite element always has exactly two control nodes (the inner and outer
skeleton planes), including under `WSEM_USE_QUADRATIC_ELEMENT`, where the
intermediate radial plane is given zero weight; the lateral directions keep the
full `NCTRL` basis.

Time integration: Section 7.3, steps 1–6. Only the Poisson solve is global per
step; Coriolis correctors are exact local 3×3 blocks, Eq. (171).

## 4. Design decisions

1. **Gravity material.** New `MaterialType::GRAVITY` (`= 3`, after POROUS),
   `MaterialGravity` stores NOTHING (no database group, rho = 0 by
   construction; `MaterialDatabase::assemble_global_property` zeros the gravity
   element range so the vacuum source is explicitly zero). Config: `materials.domain[].type: "gravity"` (no model file).
   It is the vacuum/exterior batch of the mesh.
2. **Gravity physics spans all domains.** `phi` lives on mesh-level node
   numbering (like the heat solver's `PHYSICS_ID_GLOBAL`), i.e. solid + fluid +
   gravity elements. `K_phiphi = int grad phi.grad psi dV`, with identity rows on
   the outer `"fixed_gravity"` Dirichlet far-field surface (`phi = 0`), solved by
   `SpMatOpBase::cg` with warm start. The outermost radial layer is discretised
   with GRL infinite elements (`mesh.is_inf_elem`).
3. **Reference gravity by Poisson solve, as a separate stage** (chosen):
   `K_phiphi phi0 = -4 pi G int rho0 psi`, then `g = -grad(phi0 + Psi)` and
   `H = sym(grad g)` per GLL point, with `Psi = -1/2[Omega^2|x|^2 - (Omega.x)^2]`
   (Eq. 77 check `trace(H) = -4 pi G rho0 + 2 Omega^2`, printed per region by
   `solve_reference`). This is NOT run by
   `GravitySolver::initialize()`: `xfwd_grav0` solves it and `write_reference()`
   saves `phi0/g/H` to `OUTPUT_FILES/<reference_file>.h5` (one file, ranks
   concatenated along axis 0 by HDF5File); the coupled
   run calls `read_reference()` to load it. `rhs` (the dynamic RHS) is reused for
   the reference solve, so there is no separate `rhs_ref` buffer.
4. **Full-sphere mesh** (chosen): 6-chunk gnomonic cubed sphere generated in
   physical Cartesian coordinates by a Python tool, written as a standard
   external hex mesh (node-shared chunk seams, radial layers: inner core,
   outer core, mantle, vacuum), default linear 8-node elements, **no
   `WSEM_USE_CURVSYS`** and no `xcube2sph`. No PML; the outer vacuum cap ends in a
   GRL infinite element with a `fixed_gravity` Dirichlet far-field. A radial
   (`1d`) model source is added to the database interpolation.
5. **Solver: GASI** (Gravitational–Acoustic–Solid Interaction, chosen).
   `GASISolver` mirrors `ASISolver`; it owns `ElasticSolver`, `AcousticSolver`
   and `GravitySolver`, and runs the Section 7.3 loop. New executable `xgasi`.
6. **Rotation.** Config `simulation.rotation: [Ox,Oy,Oz]` (rad/s). Nondim:
   `Omega' = Omega L/v*`; Coriolis blocks `Css = 2 M [Omega]x`, `Cuu`, and the
   `chi-u` coupling. Centrifugal is carried inside `g,H` (no extra kernel).
7. **Scaling.** Add to `MaterialScaling`: `G' = G rho*^2 L^2 / M*`,
   `Omega' = Omega L / v*`, `v* = sqrt(M*/rho*)`, `t* = L/v*`.
8. Everything is additive and guarded: `gravity.enabled: false` and
   `rotation = [0,0,0]` ⇒ original kernels/results.

## 5. Layout

    src/kernels/gravity.{hpp,cpp}        Gamma/H/phi/Poisson-RHS/Robin kernels
    src/kernels/rotation.{hpp,cpp}       Coriolis blocks + Eq.171 inverse
    src/solver/gravity/                  GravitySolver, K_phiphi, reference g/H
    src/solver/GASI/                     GASISolver (init, time_evolution, io, interface)
    app/xgasi.cpp                        executable (mirror app/xasi.cpp)
    tools/wsem/global_mesh.py            6-chunk cubed-sphere external mesh writer
    EXAMPLES/global_earth/               mesh/config/1d-PREM/source/receivers/run.sh
    tests/unit_tests/{gravity_poisson,reference_gravity,coriolis_block,eg_kernels}.cpp
    src/solver/heat/smooth.{hpp,cpp}     PDE kernel smoothing on HeatSolver, one domain per run
                                         (plan .claude/plans/pde-smooth.md, docs/adjoint.md)
    app/xpde_smooth.cpp                  its executable (argument parsing only)

Modified in place: `MaterialType.hpp`, `IO.hpp`, `database/*`, `generate_mesh/*`
(size invariants, METIS weight), `kernels/{elastic,acoustic,timescheme}`,
`solver/{elastic,acoustic}`, `utils/config`, `misc/scaling`, CMake, and
`tools/wsem/constants.py`.

## 6. Steps (each ends with build + tests green)

- **P0 Scaffold.** `cp -a westervelt westervelt-global` (keeps .git and the
  untracked theory PDF), write AGENT.md, baseline build/ctest/example.
- **P1 Gravity material & database.** MaterialType, MaterialGravity(rho=0),
  config `type:"gravity"`, `gravity/` HDF5 group, METIS weight, VTK check.
- **P2 Full sphere & radial model.** `global_mesh.py` (6 chunks, shared seam
  nodes, GMSH hex order calibrated against a 1-element internal mesh, vacuum
  cap, `external_robin_surface.dat`), radial `1d` model source. Everything in
  physical Cartesian coordinates; linear 8-node elements; no `WSEM_USE_CURVSYS`.
  Acceptance: watertight mesh, uniform outer radius, positive Jacobians.
- **P3 Gravity Poisson & reference gravity.** GravitySolver + K_phiphi + CG +
  Robin; solve phi0, build g,H; tests vs uniform sphere.
- **P4 Solid kernels (Eq. 104).** GammaS, `rho s.H`, `rho grad(phi)` terms;
  EgContext plumbing into ElasticSolver; kernel tests.
- **P5 Fluid kernels (Eq. 105/106).** `u` field (ndof×3, lumped mass, gauge
  fixing Eqs. 100-101), `grad(chi)+u` in `compute_displ_ac`, GammaF/H/phi terms.
- **P6 Rotation (Eq. 164, 169–171).** Css, Cuu, Cchiu; exact local 3×3 corrector;
  unit test vs dense inverse; stability check.
- **P7 Fluid–solid interface (Eq. 104-106).** Coupling-surface kernels on
  the existing `coupling_surfaces` map; transpose consistency test.
- **P8 GASI + xgasi.** Six-step loop, boundary conditions, sources/receivers,
  snapshots (new fields: `phi`, `g_r`, `H_trace`), finalize; CMake.
- **P9 Validation.** Uniform self-gravitating sphere analytics; Poisson Robin
  convergence; energy conservation; exact `Omega=0/G=0` regression against the
  original binaries; example + docs. Stretch: PREM 0S2.

## 7. Validation matrix

| test | reference |
|---|---|
| `K_phiphi phi = source`, uniform sphere | analytic interior/exterior phi |
| `g0(r)`, 1D profile | `g = GM(<r)/r^2`, Eq. 82 residual |
| `H` trace | `-4 pi G rho + 2 Omega^2` (Eq. 77) |
| Coriolis corrector | dense `(I + dt[Omega]x)^-1`, Eq. 171 |
| solid/fluid gravity kernels | manufactured constant-field patch tests |
| `Omega=0, G=0` regression | original EXAMPLES seismograms, bitwise |
| long run | discrete energy drift < tolerance |

## 8. Risks

- Cubed-sphere chunk seams: node identity and orientation must be exact; the
  1-element calibration test in P2 is the guard.
- Fluid gauge drift of `u` (Section 5.4): monitor `|u - grad...|`; optional
  projection folding removed gradients into `chi`.
- Robin truncation radius is a convergence parameter (`R_out ~ several R_earth`).
- Latitudinal resolution near chunk corners; no PML globally.
- Linear hex geometry approximates the sphere: element-level geometric error
  scales as `(dx/R)^2`; refine or add curvature-aware Jacobians if needed.
- `xcube2sph` / `WSEM_USE_CURVSYS` are not used by the globe path; they remain for
  regional cap runs of the original code.

## 9. Progress log

- **P0 done**: repo copied to `/scratch/nqdu/westervelt-global`; AGENT.md
  written; baseline configured/built (Release, no `WSEM_USE_CURVSYS`) and all 17
  ctest cases pass. Baseline regression case `benchmarks/regression_fluid`
  (12×12×12 acoustic, 200 steps, 2 ranks), numerical digest
  `854643645c4aaafd2d98c1a4b28e7f4132d1533ad057c985a7f2b7accf6972e3`,
  recorded from the **unmodified** `westervelt` built separately in
  `/scratch/nqdu/westervelt/build_orig`. HDF5 file sha256 is NOT a regression:
  file layout varies run to run, so the digest is over raw dataset arrays
  (`check_seismograms.py`).
  Cluster fix folded into the fork: `-DOMPI_SKIP_MPICXX -DMPICH_SKIP_MPICXX`
  in the root CMakeLists (OpenMPI 4.x dropped the C++ bindings).
- **P1 done**: `MaterialType::GRAVITY` (=3) and `MaterialGravity`, which stores
  NOTHING (no arrays, no HDF5 group); when assembled its density is 0 and every
  other property NaN. `IO::PHYSICS_{SUFFIX,NAMES}` gained `gr`/`gravity`, config
  `materials.domain[].type: "gravity"` (no model), METIS weight 5, and
  `tools/wsem/constants.py` was updated. Verified by
  `benchmarks/regression_gravity_material`.
- **Central-cube globe done** (SPECFEM3D_GLOBE-style topology, no doubling):
  `tools/wsem/global_mesh_cube.py` builds 6 cubed-sphere chunks on the faces of a
  central cube of half-size c plus a uniform ne^3 cube inside it, conforming by
  construction (chunk nodes land on cube-face nodes and are merged). Full PREM
  r=0..6371 (`prem_profile.py <out> 0.0`), `benchmarks/regression_prem_cube`,
  cube c=600, ne=6, layers IC shell/outer core/mantle/vacuum = 5832 elements.
  Slurm job 2317615: CG 2209, radial error p50 0.068%, p90 0.26%, p99 0.46%,
  **max 0.87%** with no localized outlier (the pure-shell mesh had a ~100% outlier
  at a chunk-face node; the central-cube/linear-face parameterization removes it).
  `gravity_reference_check: OK`.
- **PREM reference-gravity benchmark**: `tools/wsem/prem_profile.py` writes
  a 1-D PREM density profile (standard PREM polynomials, same coefficients as
  `cube2sph/prem.cpp`; approximate vp/vs). `benchmarks/regression_prem` builds a
  globe (fluid outer core 1221.5-3480, solid mantle 3480-6371, vacuum cap to 3R)
  and runs `xfwd_grav0`; the analytic check integrates the same PREM profile.
  ne=8 (9216 elements): p50 0.073%, p90 0.29%. ne=10 (14400 elements): p50
  0.114%, p90 0.21%, CG 1979, both `gravity_reference_check: OK`.
- **Localized outlier diagnosis**: the max radial error (~1.0 g(b)) is a single
  GLL node where the computed gravity vector is 99% tangential and the radial
  component has the wrong sign, while phi0 at the node is smooth and agrees with
  its neighbours. It is resolution-independent (ne 8->10 does not remove it) and
  element-local (both element copies agree), so it is an element-level
  gradient/Jacobian accuracy failure at one GLL point of the straight-sided
  cubed-sphere hex, not a discretization or Poisson-solve error. Tangential
  refinement does not fix it; quadratic curved elements or element-shape control
  would.
- **Mesher crack bug fixed**: `get_unique` (src/mesh/mesh_utils.hpp) merged
  coincident GLL points with a tolerance-based sort comparator that is not a
  strict weak ordering, so a handful of bit-identical nodes were left unmerged
  and the external cubed-sphere meshes had cracks. This blocked generation at
  NP>=4 and at larger sizes. Replacing it with a spatial-hash merge (cell =
  tolerance, 27-neighbour search, tolerance `1e-9 * extent`) removes the cracks
  and lets the globe mesh generate at NP=32 with zero within-rank duplicates and
  positive Jacobians. Cartesian regressions are unaffected (their shared nodes
  are bit-identical). A benchmark-harness bug was also fixed: `check_gravity.py`
  globbed `grav0.rank*.txt`, so stale ranks from a previous NP polluted the
  check; the runners now delete them first.
- **Jacobi-preconditioned CG added**: `SpMatOpBase::cg` is now PCG with a
  virtual `precondition()` (default identity, so heat/TASI are unchanged), and
  `SpMatOpGravity` overrides it with the **exact SEM stiffness diagonal**
  (`D_q = sum_p w_p J_p |grad psi_q(p)|^2` over the three coordinate lines of
  the tensor-product basis, plus the Robin diagonal), assembled on the host,
  summed across ranks and inverted. At NP=2 the reference solve drops from ~1979
  to **282 iterations** and all checks pass. It does **not** fix the NP>=4 stall
  (residual plateaus at ~1.4e5 after 33k iterations), so a deeper parallel issue
  remains; the exact-diagonal assembly is also noticeably costly.
- **GASI: three defects fixed, and it now has a real regression.** Until now the
  only harness was `benchmarks/slurm_gasi_smoke.sh`: 6 steps at `-np 1` with no
  output comparison, i.e. an exit-code check. `benchmarks/regression_gasi/`
  replaces it with the equivalences the coupled loop has to satisfy, and each one
  caught something:
  1. **Gravity forces were applied after the MPI assembly.**
     `add_interface_gravity_force_ac2el`, `add_gravity_force_el` and
     `add_prestress_force_el` all ran after `elsol->exchange_recv()`, so their
     contribution on MPI-shared solid nodes was never summed across ranks;
     `w_rhs` was divided by the lumped mass with no halo sync at all. Both are
     silent at NP=1, the only rank count anything ran at. The gravity block now
     precedes `exchange_send()` (the pattern `solver/ASI` already used) and
     `w_rhs` is assembled through a new NDIM halo on the acoustic numbering.
  2. **The fluid->solid pressure traction cancelled when gravity was on.**
     `add_coupling_forces_ac2el` writes `-chi_ddot n jacow`;
     `add_interface_gravity_force_ac2el` wrote `+chi_ddot n jacow` on the same
     faces with the same weight, so enabling gravity deleted the acoustic
     traction entirely. Eq. (68)'s `chi_ddot n` half belongs to the ASI kernel;
     the gravity kernel now adds only `-(n_j GammaF_ji)`, and its `ddchi` /
     `ig2local_ac` arguments are gone so it cannot be reintroduced. Measured
     weight of the deleted term: 8.0e-3 of peak amplitude.
  3. **The fluid scalar equation had no `u` coupling.** Eq. (105)'s
     `int rho^-1 u_j d_j psi` term was never implemented -- `add_fluid_chi_u_force`
     existed only as a name in the table above -- so `w` fed `phi` and the
     interface but never `chi`, and the coupling was one-way. Implemented in
     `kernels/gravity.cpp` and called before `acsol->exchange_send()`.
  Also: a backward/adjoint GASI run with gravity on now aborts instead of
  silently restarting `w` from garbage (`w` is still not checkpointed alongside
  `acsol`/`elsol`; that remains to be done).
  Regression results on the PREM-cube model, 60 steps at dt = 0.5:
  `Omega=0,G=0` reproduces ASI to **0.0e+00**; the mechanical NP=1 vs NP=2
  baseline is 1.8e-07.
- **Reference-field reproducibility is precision-limited, not an assembly bug.**
  With gravity on, NP=1 and NP=2 seismograms differ by ~6e-3 of peak. The cause
  is not assembly: `phi0` agrees across ranks to the CG tolerance, but
  `g = -grad(phi0)` amplifies node-scale differences by ~R/h (~300 on this mesh).
  Measured: float/tol 1e-6 -> phi0 2.2e-06, g 1.1e-03; double/tol 1e-6 ->
  4.8e-07, 5.8e-05; double/tol 1e-11 -> **1.0e-14, 2.4e-12**. So the assembly is
  exact and a float build simply cannot make `g` reproducible better than ~1e-3,
  which is the same size as gravity's own share of the signal. Use
  `WSEM_USE_DOUBLE=ON` with a tight tolerance for reproducible elasto-gravity runs.
  (Note: a `WSEM_USE_DOUBLE=ON` build writes into the same `bin/`, so switching back
  needs `rm -rf bin/*` before rebuilding, or the two get mixed and produce NaN.)
- **NP>=4 gravity Poisson divergence: FIXED** (supersedes the earlier entry that
  blamed conditioning and proposed deflation). The earlier elimination work was
  right as far as it went -- it is not the mesh, not the MPI-boundary ordering,
  not the halo, not the operator -- but the conclusion was wrong. CG does not
  *stall*, it **diverges**: the residual falls normally to ~1.4 eps relative and
  then runs away (at NP=4: 1.7e-3 at iter 500, 0.35 at 800, 450 at 1500). The
  cause is that `solve_tolerance: 1.0e-8` is below what `Real = float` can
  deliver, so CG iterates past the point where the recursive residual is noise,
  loses orthogonality and blows up. Whether it slips under the threshold first is
  pure rounding, i.e. a function of the rank count -- which is why NP=2 "worked"
  and NP=4 did not. Deflation would not have helped. Fixes:
  1. `SpMatOpBase::cg` clamps `rtol` to `rtol_floor()` = `8 eps(Real)` (9.5e-7 in
     float) and says so once, and has a divergence backstop that stops at the
     turn instead of burning `maxiter`.
  2. `SpMatOpBase::converged()` reports whether the tolerance was actually met --
     the iteration count cannot, since "hit maxiter" and "converged on the last
     iteration" are the same number. `GravitySolver` warns when it is false.
  3. `parallel_dot` now reduces in `double` (it accumulated locally in double,
     then **cast to float** before `MPI_Allreduce`), and the CG scalars are
     `double`. The monopole mass integral in `solve_reference` likewise
     accumulated ~1e6 terms in a `float`, which made the initial guess itself
     rank-count dependent (~1e-4 relative between NP=2 and NP=4).
  Result with the unchanged shipped config: NP=1/2/4/8 all converge in 400
  potential / 267-268 pressure iterations, ~5 s, with `g` and `p0` errors
  identical to 4 digits. `Mesh::check_halo_consistency()` (run by `xmesh3D`)
  confirms the halo lists are bit-exact across ranks.
  Note the surviving limit: in a `WSEM_USE_DOUBLE=OFF` build no Krylov solve can beat
  ~1e-6 relative. Build with `WSEM_USE_DOUBLE=ON` if a tighter reference is needed.
- **Homogeneous-sphere initial guess** (done): `solve_reference` initialises
  `phi0` with the analytic potential of a homogeneous sphere carrying the
  model's total mass (mass and body radius integrated from `rho_elem_`), instead
  of zero. This resolves the dominant monopole up front. Its mass integral is now
  accumulated and reduced in `double`; in `float` it made the guess -- and hence
  the whole CG trajectory -- depend on the partition. The reference solve is no
  longer restricted to NP=2 (see the NP>=4 entry above).
- **P2 mesh done** (radial `1d` model source deferred to P9): 
  `tools/wsem/global_mesh.py` builds the 6-chunk gnomonic cubed sphere in
  physical Cartesian coordinates (external hex, shared seam nodes, GMSH hex8
  order calibrated against the internal mesher's `4k+2j+i` skeleton, right-handed
  chunk frames so all Jacobians are positive), radial layers and a vacuum
  gravity cap, and the `robin` outer truncation surface. Validated by
  `benchmarks/regression_global_shell`: 288 elements (solid shell + vacuum cap),
  jacodet > 0 everywhere, `robin` faces found, full external-mesh pipeline runs
  stably with a live source. The inner-core central-cube topology and the radial
  tomography source remain to be added for PREM-like runs.
- **P3 done (solver + unit tests; end-to-end validation lands with GASI)**:
  `src/kernels/gravity.{hpp,cpp}` implements `add_poisson_stiffness`,
  `assemble_poisson_mass_source`, `assemble_poisson_grad_source`,
  `compute_scalar_gradient`, `compute_elem_gradient`; host-only, abort under
  `gpu_mode`. `src/solver/gravity/GravitySolver.hpp` with
  `initialize.cpp`/`solve.cpp`/`io.cpp` builds the
  `SpMatOpGravity` operator `K_phi = int grad(phi).grad(psi) dV + int phi psi/r dS`
  (Robin on `gravity.boundary_surface`, default `robin`), assembles the
  reference load `K phi0 = -4 pi G int rho0 psi dV`, solves it by CG, and
  derives `g = -grad(phi0 + Psi)` and `H = grad(g)` with the analytic
  centrifugal `Psi`. Nondimensionalization `G' = G rho*^2 L^2 / M*`,
  `Omega' = Omega L / v*`. Config: `gravity.{enabled,solve_tolerance,
  max_iterations,boundary_surface}`, `simulation.rotation`,
  `scaling.G` (now read). `tests/unit_tests/gravity_poisson.cpp` checks the
  constant field, quadratic Laplacian recovery, and the mass load; ctest 18/18
  and the fluid regression digest still match the unmodified original.
  The solver is not yet called by an executable, so the analytic `g`/`H`
  comparison is deferred to P8.
- **P4 done (kernels + ElasticSolver plumbing; Coriolis/interfaces still P6/P7)**:
  `kernels::add_gravity_force_el` implements the Eq. (104) volume terms —
  the `GammaS = rho[(s.g)I - s(x)g]` divergence (assembled through the elastic
  stress-divergence contraction with `sigma = Gamma^T`), the diagonal
  `rho s_j H_ji` load and the `-rho d_i phi` load. `solver/utils/EgContext.hpp`
  carries the mesh-order `rho,g,H,grad_phi` and `omega`; `ElasticSolver` adds
  the pass only when a context is attached, so standalone `xfwd_el` is
  unchanged. `tests/unit_tests/gravity_poisson.cpp` covers the potential-
  gradient diagonal load and total-force conservation of the Gamma divergence.
  ctest 18/18; all three regressions (fluid digest, gravity material, global
  shell) pass.
- **P5/P6 done (kernels + tests)**: `add_gravity_force_fluid_u` implements the
  Eq. (106) terms with `q = grad(chi)+u` (GammaF divergence, `-q.H`, `+rho
  grad(phi)`); `apply_coriolis_block_inverse` is the exact Eq. (171) mass-lumped
  3x3 inverse (no-op at Omega=0) and `add_coriolis_force_el` is the explicit
  `-2 weight Omega x v` load. Unit tests cover the fluid diagonal load, fluid
  Gamma conservation, and the Coriolis inverse.
- **P3 validated end-to-end**: `app/xcheck_gravity` + `check_gravity.py` solve
  the reference potential on the 6-chunk globe and compare `g` to the analytic
  uniform shell. Two bugs fixed on the way: the Robin term now maps
  `boundary_surfaces.gll_nodes` through `mesh.conn` (they are local GLL indices,
  not node ids), and the truncation surface is only the outermost radial face.
  Result at `ne=6`, `nz_solid=4`, `R_out=4R`: radial error p50 = 1.25%,
  p90 = 1.7%, max = 2.0%; tangential leakage max 0.36%.
- **1-D radial model + `xfwd_grav0` done**: `materials.domain[].type: "1d"`
  reads a radial profile (rows `r rho vp vs`, comments allowed) and
  `MaterialDatabase::interp_radial_from_file` interpolates it onto the mesh in
  radius (SOLID: `mu=rho vs^2`, `kappa=rho vp^2-4/3 mu`; FLUID: `kappa=rho vp^2`).
  `app/xfwd_grav0` is the gravity analogue of `xfwd_el`: it solves the reference
  Poisson problem once and writes `OUTPUT_FILES/grav0.rank<N>.txt`
  (`ielem igll x y z gx gy gz phi Htrace`). `benchmarks/regression_global_shell`
  now uses `DATA/1d_profile.dat` (rho 3300 -> 1650) and `check_gravity.py`
  integrates the same profile to `M(<r)` and asserts `g_r = -G M(<r)/r^2`.
  Slurm result: radial error p50 1.8%, p90 2.4%, max 2.9%; all 18 ctest and
  all three regressions OK.
- **P7 note**: the Sigma_FS terms of Eq. (104)/(105) are the fluid pressure
  traction and the solid normal-velocity flux, which the existing ASI kernels
  `add_coupling_forces_ac2el` / `add_coupling_forces_el2ac` already assemble.
  The extra `Gamma` interface tractions vanish for the equipotential reference
  models of section 6.1 (g parallel to n), so no new kernel is required for the
  intended references.
- **P8/P9 remaining**: `GASISolver`/`xgasi` must own Elastic+Acoustic+Gravity,
  set the `EgContext`, add the `u` field to `AcousticSolver`, and run the
  section 7.3 six-step loop with the ASI coupling above; then the rotary and
  fluid-`u` end-to-end validation and the inner-core topology.

## 10. Revised GASI design (2026-09-16, after theory rewrite)

(History; equation numbers are those of the PDF of that date, superseded by section 3.)

The theory PDF was rewritten (now 20 pp): the reference stress is general with a
hydrostatic part `T0 ≈ -p0 I`, the solid reference pressure `p0S` is a
least-squares projection (Eq. 74) with `p0S = p0F` on fluid-solid boundaries and
`p0S = 0` on the pressure-free surface, and `p0F` is exact hydrostatic (Eq. 75).
The coupled weak form is now Eqs. (93)-(97) and the Newmark time loop is §7.3
(1-6). Three corrective decisions:

1. **No `EgContext` in `ElasticSolver`.** DONE: removed the `eg_ctx_` member and
   its `compute_forces` block; added `ElasticSolver::add_gravity_force(rho,g,H,
   grad_phi)` (public) which applies `kernels::add_gravity_force_el` over the
   whole solid batch into `accel`. The GASI solver calls it explicitly. Build
   green; ctest/regressions unaffected (xfwd_el never calls it).
2. **`GravitySolver` solves `phi0` AND `p0`; `g` is nodal.** `g := -grad(phi0+
   Psi)` is first formed element-wise at the GLL points, then L2-projected to the
   mesh nodes with volume (lumped-mass) weighting and MPI-summed, so `g` is a
   continuous nodal field `(ndof,NDIM)`; `H := grad(g)` stays element-wise
   `(nspec,NDIM,NDIM,NGLLEM)` (piecewise, may jump). `p0` solves the Neumann
   least-squares `int grad(p0).grad(v) = int rho0 g . grad(v)` (Eq. 74, natural
   BC) with one pressure datum; for a spherically symmetric reference this is
   exact (recovers `p0(r) = -int rho0 g dr`), which is the validation case.
   `write_reference` therefore stores nodal `g` + `p0`; `xfwd_grav0` gathers `g`
   through `conn` for its per-GLL text dump.
3. **Auxiliary fluid vector field lives in GASISolver, renamed `w`** (not `u`,
   to avoid clashing with velocity). The GASI solver owns `chi` (via
   `AcousticSolver`), `s` (via `ElasticSolver`), `w`, and `phi` (via
   `GravitySolver`); `rho s = grad(chi) + w`. The six-step §7.3 loop is:
   predict `s,chi,w` -> `chi..` (102) and `chi.` (103) -> solve `K_phi phi =
   C_phi_s s + C_phi_chi chi + C_phi_w w` (104) -> half-step velocity predictors
   (105) -> local 3x3 Coriolis-corrected accelerations (107/108) -> velocity
   corrections (109). It saves `w` alongside the other fields. Builds on the ASI
   solid-fluid interface kernels; new kernels are needed for `Gamma_p,S` (Eq.
   77), `Gamma_F` (Eq. 86), the interface `chi.. n + n.Gamma_F` term (Eq. 94)
   and the `Kuu`/`Ku-chi` blocks (Eq. 96).

## 11. Driven free surface + shared-infrastructure fixes (2026-09-30)

`EXAMPLES/typhoon_cart` and `EXAMPLES/typhoon_sphere` are the first cases in the
tree to use `physical_groups.prescribed_free_surface`, which splits the free
surface into `neumann_traction` (solid) and `dirichlet_pressure` (acoustic) and
drives both from a Holland tropical-cyclone pressure field. The spherical one
adds `xcube2sph` on a `-DWSEM_USE_CURVSYS=ON` build. See their READMEs; the geometry,
the PREM+Q model, the Q taper and the storm live once in
`EXAMPLES/typhoon_cart/typhoon_setup.py` and the sphere symlinks to it.

Three defects in **shared** infrastructure surfaced there and are fixed. The
first in particular can bite GASI, which also carries a fluid and a solid domain:

1. `PhysicsHalo::build` filtered the shared-node list with each rank's own
   `ig2local`, so a node carrying a physics on only ONE side of an MPI boundary
   — the lateral edge of a fluid region, or a fluid-solid interface the partition
   cuts — left the two ranks packing different subsets into the same CSR slots.
   Its own count assertion caught this and aborted. The masks are now intersected
   across each neighbour pair (a node only one rank owns needs no exchange, and
   now both sides agree on that); the assertion remains as the post-condition.
2. `BCManager::apply_dirichlet` passed the HOST `bdry.face_ielem`/`gll_nodes`
   where `apply_neumann` and `apply_discontinuity_force` pass the `d_*` device
   mirrors, so under `--gpu_mode` the kernel dereferenced host pointers
   (`cudaErrorIllegalAddress`). No example had run a Dirichlet surface on GPU.
3. `Mesh::read` probed the optional `is_inf_elem` dataset with
   `HDF5File::inquire_var`, which RETURNS AN OPEN DATASET, and dropped the
   handle. That kept `mesh.h5` open for the whole run (the
   `[HDF5] Before closing file: open object count = 2` line every run printed)
   and made `xcube2sph` fail to rewrite it — `H5Fcreate` will not truncate an
   open file. Added `HDF5File::has_var`, which closes it.

**Float-build divergence, measured.** This case amplifies round-off strongly:
two runs differing only in reduction order (CPU vs GPU, or NP=4 vs NP=2) start
bit-identical and drift to ~1e-2 of peak on displacement and ~3e-1 on `chi..`
over 5000 steps, growing smoothly from 1e-19. `chi..` drifts ~100x further than
displacement because it is a second time derivative. Compare such runs EARLY
(`check_typhoon.py` uses 1.5x the storm growth time) and treat the end-of-run
number as information, not a tolerance — or build `WSEM_USE_DOUBLE=ON`.

## 12. TASI on GPU (2026-10-04)

`xtasi --gpu_mode` works. On `EXAMPLES/thermoelastic` at NP=4, CPU and GPU agree
to 2.8e-06 of peak on displacement and bit-for-bit on temperature, with the same
GMRES iteration count per step. `src/kernels/gpu/thermoelastic.cu` implements the six
coupling operators of heat.pdf (32)-(33) that previously had no device kernel,
and the three gates that existed because of that are gone: the `gpu::GPU_MODE`
throw in `solver/TASI/init.cpp`, the `gpu_not_implemented()` dispatch in
`kernels/thermoelastic.cpp`, and the missing `--gpu_mode` flag on `app/xtasi.cpp`.

Almost nothing else had to move: every other kernel the TASI path uses already
had a `_gpu` variant, and the call sites in
`solver/TASI/{spmat,blocks,time_evolution}.cpp` already passed the device views
(`mesh->d_jacodet`, the coupling surface's `d_face_ielem1` etc.,
`mat_heat_->d_xalpha_T`) and already forwarded `gpu::GPU_MODE`. The remaining
TASI restrictions -- `NewmarkImplicit`, and no absorbing layer -- are unrelated
to the device and still apply.

The exceptions, and the reason the kernel tests alone were nowhere near enough.
Unlocking a GPU gate exposes everything behind it that had only ever run with
`GPU_MODE` off, and none of it is kernel-level:

1. `lumped_mass` (`TASI/init.cpp`) is a HOST quadrature loop -- it reads
   `mesh.jacodet` and the material arrays, both host -- that wrote straight into
   a `pool_.addDevice` array and read the solver's DEVICE `conn`. Segfaulted in
   `build_masses_`. Now accumulates into a host vector, `deep_copy`s to the
   device, then runs the halo, which is what
   `HeatSolver::initialize_mass_matrix_` already did.
2. `build_inv_count` (`TASI/blocks.cpp`) handed a host `std::vector`'s pointer
   to `PhysicsHalo::sync_data`, which packs with a CUDA kernel under `gpu_mode`.
   Invalid device read. Only fires with a halo, so NP>=2 only -- NP=1 sailed
   past it. Now exchanges on the device array it is about to fill.
3. `SpMatOpElasticBlock::strain_` and `SpMatOpAcousticBlock::displ_` were
   allocated `(nspec, *, constants::NGLLEM)`. An ELEMENT-shaped device array
   must be padded to `gpu::NGLL3PAD`, because the kernels index it with the
   padded stride; `ElasticSolver::prepare_arrays` gets this right with its `N`.
   compute-sanitizer caught `compute_strain_el_kernel` writing one byte past a
   1000*6*125 buffer.

4. `gmres_preconditioned` (`spmat/preconditioner.cpp`) kept its three large
   vectors -- `r0`, `u`, `dx` -- in host `std::vector`s and handed them to
   `A.Adotx`, `AM.gmres` and `M.apply`, all of which run CUDA kernels under
   `gpu_mode`. `gmres()` itself was already right (Krylov basis in a pool, only
   the small Hessenberg on the host), so the PRECONDITIONED path had simply
   never been run on a device by any caller. Now allocated from a local
   `MemoryPool`, with `spmat_scal`/`spmat_axpy` replacing the host element loops.
5. `SpMatOpBase::gpu_mode_` was only set in `init_workspace_()`, which runs at
   the start of a SOLVE -- but `parallel_dot()` dispatches on it and is called
   *before* any solve, because `gmres_preconditioned` needs the norm of its
   residual through the operator first. So `RightPreconditionedOp` ran the HOST
   `spmat_wdot` over device pointers. It is now set in the `SpMatOpBase`
   constructor, which adds no new ordering constraint: the class already had to
   be constructed after `gpu::initialize()` for its `MemoryPool` member.

Three of those five present as something far from the cause: (2) as a
`std::bad_alloc` out of the *next* `cudaMalloc` (the CUDA error is sticky),
(3) as an "illegal memory access" at an unrelated `deep_copy`, and (5) as a host
segfault inside a BLAS kernel rather than anywhere near the operator. For these,
`compute-sanitizer` under `benchmarks/slurm_tasi_gpu_debug.sh` names the kernel
and the allocation directly -- reach for it early rather than reasoning about
the backtrace. Capture its output to a file and filter afterwards: UCX probes
CUDA before any context exists, and inline filtering drowns the real finding in
that noise (`OMPI_MCA_pml=ob1` suppresses it).

`tests/unit_tests/thermoelastic.cpp` also needed its own `main` calling
`mpi::initialize` (so `GTest::gtest`, not `gtest_main`, plus the MPI libs):
`gpu::initialize()` picks this rank's device via `mpi::rank()`, so without MPI up
the device cases abort with "MPI_Comm_rank() was called before MPI_INIT". Same
shape as `unit_tests/heat_solver.cpp`.

Three things in the device code are worth knowing before editing it:

- **two element indices.** `alpha_T` is mesh-indexed (`ielem`); `kappa` and `rho`
  are material-local (`ispec`), with `ielem = ispec + offset`. `gamma_at()`
  keeps them apart on both sides.
- **`libgll::d_hprime`/`d_hprimeT`/`d_wgll_elem` are HOST objects** holding
  device pointers, so they cannot be named from device code -- each launcher
  passes the raw pointers in, as `gpu/heat_eq.cu` does. Also `d_wgll_elem` is
  `NGLLEM` wide and *not* padded, so every read of it sits inside a
  `q < NGLLEM` guard (`gpu/heat_eq.cu` reads it unguarded to `NGLL3PAD`, which
  is a 3-element overrun of a `__constant__`-backed array whose value is then
  discarded -- latent, not fixed here).
- **an empty `kappa` means a unit coefficient** for the two interface
  operators (`Q_uchi` passes one, `Q_theta_u` does not), so the device branches
  on `kappa.extent(0) == 0` without ever indexing it.

Validation: `benchmarks/slurm_tasi_gpu.sh`. It runs the CPU-vs-GPU comparison of
all six operators (the `ThermoelasticKernelGpu.*` cases in
`tests/unit_tests/thermoelastic.cpp`, which `GTEST_SKIP` on a GPU-less machine
and so only execute there), full `ctest` on the GPU build, and
`EXAMPLES/thermoelastic` on CPU and GPU with the seismograms compared field by
field. Field by field matters: `check_gasi.py` normalises by one peak over
everything it loads, and this deck's temperature is O(1e2) against a
displacement of O(1e-6), so comparing them together would normalise the
displacement by the temperature and pass for free -- hence its new optional
`pattern` argument.

Coverage gap: the deck is solid+heat, so end to end only the two SOLID operators
run on the device. The two fluid-volume and two interface operators are covered
at kernel level only, and the coupled assembly on GPU (correct block rows, and
the halo exchange carrying the batch-0 interface contribution at NP>1) is not
covered end to end. A solid+fluid+heat example would close that.

### How it was finished, and the tests that keep it working

The last defect was `RightPreconditionedOp::tmp_`, the workspace for `M^-1 x`: a
host `mutable std::vector<Real>` handed to `M_->apply()` and `A_->Adotx()`, both
of which run CUDA kernels on it. Now taken from the base class's `pool_`. It is
the seventh of seven in the same family, and like three of the others it
surfaced nowhere near its cause -- as an invalid read inside
`spmat_copy_scaled<float,double>`, where `cg()` promotes the caller's `Real`
vector into its `double` workspace.

Fixes 4-7 were all in `solver/spmat`, not in TASI: the PRECONDITIONED Krylov path
had never been executed on a device by any caller. Anything else that wants to
use `gmres_preconditioned` on GPU is now able to.

Two tests exist specifically so this cannot rot, and they are the only places
the CUDA path in these classes runs (`integration_tasi_blocks` and
`integration_tasi_operator` otherwise run entirely with `GPU_MODE` false):

- `TASIBlocksGpu.ElasticBlockAdotxAndCgMatchHost` -- the diagonal block's
  `Adotx` and `cg`, device vs host on one element.
- `TASIOperatorGpu.PreconditionedGmresMatchesHost` -- `SpMatOpTASI` with the
  real coupling kernels, `BlockJacobiPrec` and `gmres_preconditioned`, device vs
  host. This is nearly a whole TASI step.

Both `GTEST_SKIP` without a device, so the CUDA CI job stays green, and
`benchmarks/slurm_tasi_blocks_gpu.sh` runs them under compute-sanitizer (0
errors). Building those reproducers was what actually found the bug; reasoning
from the solver's backtrace sent me to the wrong class twice.

Two things about compute-sanitizer here, both of which cost a cycle to learn:
UCX probes CUDA before any context exists from BOTH the `pml` and the `osc`
components, and those probe errors consume `--print-limit`, so a 378-error run
printed nothing useful until `OMPI_MCA_osc=^ucx` and a larger limit were set.
And `addr2line` over a `sort -u` list of addresses is NOT a stack -- reading one
as if it were pointed the investigation at a class that turned out to be clean.

### The adjoint on the GPU (2026-12-17)

`xtasi --adjoint --gpu_mode` works, and needed NO solver change. Plan and record:
`.claude/plans/tasi-gpu-adjoint.md`. Unlike the forward gate, nothing refused the
adjoint on a device, and every call on its path (`AdjointOpt<TASISolver>`, the 'A'
step with the transposed `SpMatOpTASI`, `moment_y_`, the CN advance of E, the 'C'
subsample read and checkpoint replay, the heat adjoint sources, `ThermalKernel` and
`gpu/frechet_heat.cu`) already took the device views and `gpu::GPU_MODE`; the five
families above were looked for and are not there. What it lacked was ever having run:

- `tests/adjoint_fd/tasi` (water over solid, heat in both, all six coupling operators,
  adjoint sources of all three kinds), CPU vs GPU, each build's own forward state, the
  CPU run's adjoint sources: every kernel within 1.8e-4 of its peak (fluid rho/kappa;
  the solid and heat kernels 2e-6 to 1e-4), NP=1 and NP=4, `checkpointing` (nt_dump 10)
  and `subsample` (NT_SAMP 2). Solid-only (`EXAMPLES/thermoelastic`, no `acsol`): 6.4e-6.
- compute-sanitizer memcheck, NP=2, both save modes: 0 errors. initcheck flags millions of
  reads of uninitialised GLL padding in `compute_forces_heat_kernel` (all by threads
  `x >= NGLLEM`, whose values are discarded: it reads jacomat/k_cond/jacodet at the
  padded q, the same pattern as the `d_wgll_elem` note above; pre-existing, forward
  path too, not fixed). It also eats any `--print-limit`, so exclude it
  (`--kernel-name-exclude kns=compute_forces_heat_kernel`): then 0 errors over the
  whole adjoint run. The new device tests are clean under memcheck, racecheck,
  synccheck and initcheck; racecheck of a whole adjoint run is too slow to finish (not
  one step of a 10-step run in 25 min on a MIG slice), so that one is still open.
- New tests, the first to run these device paths: `unit_frechet_heat` (host: K_h/K_k
  exact for linear fields, mesh vs material indexing; device vs host, which kills four
  injected defects: jacomat transposed, hprime transposed, alpha read at ispec, a sign),
  `TASIOperatorDevice.TransposedPreconditionedGmresMatchesHost` (the 'A' operator), and
  `CrankNicolsonDevice.AdvanceMatchesHost` (removed with its kernel on 2026-12-20).

Speed, for the record: on one H100 MIG 1g.10gb slice the GPU adjoint is 15x the CPU at
NP=1 (0.18 vs 2.85 s per step), but at NP=4 the four ranks time-share the slice and it
is 2.8 s per step, slower than 4 CPU ranks (1.05); the forward shows the same. One rank
per GPU (or slice) is the configuration to use.

### GASI adjoint on GPU (2026-12-17)

`xgasi --adjoint --gpu_mode` runs (CUDA; HIP compiles; Metal refuses GASI as before).
Plan and numbers: `.claude/plans/gasi-gpu-adjoint.md`.

- Thirteen device kernels in `gpu/gravity.cu`, one per host routine of the adjoint
  section of `kernels/gravity.cpp` (5 step kernels, 4 kernel accumulators, 4 stage-4
  `gasi_reference_sensitivity_*`), dispatched by `if(gpu_mode){ .._gpu(); return; }`;
  `adjoint_cpu_only_` is gone. Face and receiver kernels use `atomicAdd` even for
  element-local outputs: two faces of one element share edge points, and two
  receivers can sit in one element. Metal has the 13 one-line abort stubs.
- The pressure residual is stored time-major on the device (`GASISolver::adj_r_`,
  (nt, nrecvs)), so a step's `r` is a row view on either backend, no per-step copy.
- `GravitySolver::reference_adjoint` (once per run, `reference_fields: total`): the
  element loops stay on the HOST (host mesh arrays, `h_g_node`, `h_rho_elem_`; on a
  CPU run those alias the device names, so the CPU path is the same arithmetic),
  the two CG solves run on the device through `solve_staged_` because
  `SpMatOpGravity` is a device operator under GPU_MODE (its `fixed_nodes_` and
  preconditioner live in device memory). Mind the stream: `cg` queues on the
  compute stream, the copy back is a default-stream memcpy, so
  `sync_compute_stream()` goes BEFORE the copy.
- `GASIKernel`: `lam_g_/lam_H_/lam_P_` are device arrays (element ones padded),
  staged to host NGLLEM arrays in `finalize`; `kr` is added to the host copies of the
  density kernels before scaling, i.e. the CPU order of operations.
- Test: `unit_gasi_adjoint` (`tests/unit_tests/gasi_adjoint_device.cpp`, DEVICE label),
  a two-element patch built to catch numbering mix-ups (mesh offset 1, local numbering
  a permutation of the mesh one, shared face, two faces / two receivers per element).
  All 13 kernels device vs host, and seven dot products on each backend.
- Validated: CPU frechet.h5 and seismograms bit-identical to c019183; FD `gasi`
  (checkpointing and subsample), `gasi_rho`, `gasi_rho_total` pass on GPU; GPU vs CPU
  kernels ~1e-6 relative (max norm); compute-sanitizer clean. The forward GPU
  seismograms differ from c019183 GPU by ~1e-6, the same as two c019183 GPU runs
  differ from each other (atomics), so that is not a regression signal.
- Speed, FD case (nt = 200), MIG 1g.10gb slice: at NP=1 the GPU forward takes 29 s
  against 688 s on one CPU core, and the subsample adjoint 38 s against 1149 s. With
  4 ranks sharing the slice the GPU forward is 243 s, no faster than 4 CPU cores. Use
  one GPU (or slice) per rank when timing.

## 13. TASI with a fluid: EXAMPLES/thermo_acoustic_solid (2026-10-06)

`EXAMPLES/thermoelastic` is a solid cube, so of the six coupling kernels of
heat.pdf (32)-(33) it reaches two end to end. The other four -- the fluid-volume
pair and the two interface operators -- were covered only by kernel-level tests.
`EXAMPLES/thermo_acoustic_solid` closes that: 4 units of water over an 8-unit solid, a heat
pulse 2 under the seafloor, all six live.

Writing it found two pre-existing bugs, both of which required a fluid to hit:

1. **`AcousticSolver::prepare_arrays` sent `NEWMARK_IMPLICIT` down the RK path.**
   It tested `TIME_SCHEME == NEWMARK` where the elastic solver tests
   `!= RK`, so the first `xtasi` run with water in it aborted in
   `RKTimeScheme::get_coefs`. Not a subtle failure -- but nothing had ever asked
   the acoustic solver for an implicit scheme, because `TASISolver` is its only
   implicit caller and no deck had given it a fluid.

2. **TASI never filled the fluid's `displ`.** `displ` is `grad(chi)/rho`, which
   the explicit solver forms on the way to its internal force; the monolithic
   step computes that gradient on `SpMatOpAcousticBlock`'s own scratch inside
   `Adotx` and never touches `acsol->displ`. Both the fluid displacement
   seismograms and the fluid half of every `displ_*` snapshot read it, so the
   water came out identically zero while the solid was right -- a silent wrong
   answer, not a crash. `TASISolver::sync_snapshot` and `::compute_seismograms`
   now call `acsol->compute_displ()` first.

`benchmark.py` runs six checks; the load-bearing one is **A**, which runs the
deck at `alpha = 0` with an explosion source through BOTH `xtasi` and `xasi`.
At `alpha = 0` the thermal row decouples and the two must solve the same
problem, so it tests the fluid block and `Q_uchi` against an implementation
that shares none of their code. In the resolved band they agree to 0.18% (solid
displacement), 0.39% (fluid displacement) and 2.06% (pressure).

Two numbers from it that generalise beyond this deck:

- **A pressure channel cannot be compared raw.** `BXP` is `chi''`, so the second
  time derivative weights the unresolved grid-scale content of a point source by
  `omega^2`. Raw, the two solvers' pressure traces differ by 118% of peak and
  correlate at 0.06; below 0.5 Hz, 2.1% and 0.996. The displacement channels
  carry the same content at a few percent. Filter, and print the raw number
  beside it.
- **A weakly coupled TASI run has a noise floor set by the thermal row.**
  `gmres_rtol` is relative to the whole residual; the thermal row is `O(theta)`
  whatever `alpha` is while the mechanical rows are `O(alpha)`, so the mechanical
  response is resolved only to `gmres_rtol` relative to the THERMAL scale. The
  linearity ratio `max|u(2a)|/max|u(a)|` is spoiled from both sides and bottoms
  out at `alpha = 1e-4`: 1.869 at 1e-6, 1.9973 at 1e-4, 1.830 at 1e-3. Below the
  bottom it is the Krylov floor; above it, real two-way feedback.

A third instance of the same family turned up when the validation was extended:
**TASI never filled the solid's `strain` either**, for exactly the reason it
never filled the fluid's `displ` -- `SpMatOpElasticBlock` forms it on its own
scratch inside `Adotx`. So `strain_*` snapshots and strain seismograms were
identically zero under `xtasi` while `displ_z` and `pressure` beside them were
right. Confirmed by running the pre-fix binary against the post-fix one on the
same deck: `strain_xx` 0 vs 2.79e-06, the other fields bit-identical.
`TASISolver::sync_snapshot`/`::compute_seismograms` now call
`elsol->compute_strain()`, guarded so the cost is only paid when a strain field
was actually asked for. **The pattern to remember: any field the explicit solver
produces as a by-product of its force evaluation is NOT produced by a monolithic
implicit step, and the symptom is a silent zero rather than a crash.** `displ`
(fluid), `strain` (solid) -- check anything else of that shape before trusting
it out of `xtasi`.

On validation strength, which is worth stating because it was not obvious: checks
A-F of that deck are all RATIOS, SIGNS, or comparisons against another run, and
between them they accept any consistent rescaling of the coupling. Changing
`gamma = 3*kappa*alpha` to `1*kappa*alpha` left **seven of the nine** solid
kernel unit tests passing and every example check passing. Two things were added
to close that:

- `ThermoelasticKernel.SolidCouplingMagnitudeMatchesVolumeIntegral` contracts the
  nodal thermal force with the nodal COORDINATES. The element map is affine, so
  `sum_a phi_a x_a = x` exactly and `sum_{a,i} f_a^i x_a^i = scale*3*int(gamma
  theta)dV` -- an identity needing no reference implementation, in which the
  constant appears explicitly. It catches the `3 -> 1` mutation; the fluid's
  constant was already pinned by `ThermoAcousticCouplingIsDiagonal`.
- Example check G integrates the thermal equation over the insulated domain:
  `int rho*cv*theta dV + T0*int(gamma div u)dV = Q_injected`. At `alpha = 0` it
  closes to 0.33%; at `alpha_solid = 5e-2` the mechanical term reaches 165% of
  the injected heat (the thermal content goes negative) and it still closes to
  0.10%. That pins the `T0 C^T` pairing in the assembled solve. It does NOT pin
  gamma's constant -- the identity holds for any gamma used consistently, which
  is why the unit test is the one that does.

Two things the diagnostic itself taught, both of which cost a cycle: the fluid's
`div u` has no output field, and reconstructing it from the pressure snapshot as
`chi''/kappa` is only a first-order relation -- the budget evaluated that way
misses by 4.4% at `alpha_fluid = 1e-2`, which is the reconstruction failing and
not the solver (putting the same alpha in the solid only, where `div u` is read
from the strain, closes to 0.23%). And `mesh.h5` concatenates PER-RANK blocks:
`connectivity` entries and the coupling surface's `face_ielem*` are rank-local,
so they need their rank's offset before indexing `globcoord`. Indexing them flat
works at one rank and silently reads the wrong nodes at any other -- it reported
the interface displacement as 24.7% discontinuous at NP=4 and 0.47% at NP=1.

Also: this deck's `alpha` cannot be pushed to the `5e-2` the solid-only deck
uses. `kappa` is larger here, and a large `alpha` in the FLUID diverges outright
(`max |p|` reached 2.6e+14). `1e-2` is strongly coupled and stable.

One documentation trap fixed along the way: the moment-tensor line of a
`source.in` is read as **`Mxx Myy Mzz Myz Mxz Mxy`**
(`SeisOBS.cpp read_file_param`), which is neither the order the solver PRINTS
them in nor the order the commented example in
`EXAMPLES/coupling_ac_el/DATA/source.in` claimed. An isotropic source written in
the claimed order comes out as a double couple, and the only sign of it is that
the radiation pattern is wrong.

## 14. SPECFEM3D_GLOBE point_force benchmark, and a doubled gravity term (2026-10-11)

`EXAMPLES/global_point_force` runs SPECFEM3D_GLOBE's `EXAMPLES/point_force` on
SPECFEM's OWN mesh (`tools/wsem/specfem_globe_mesh.py` exports the mesher's
databases as 27-node elements) with its model, attenuation band, source and time
step, and compares with the shipped `REF_SEIS`. With gravity and rotation on,
all traces out to 13 degrees agree to 0.5% or better over the 208 s record
(one weak component 3.7%); see its README for the table and for the one station
where the full potential and Cowling genuinely differ.

What it changed in the code:

1. **The solid step applied the gravity-prestress divergence twice.**
   `add_gravity_force_el` added div(rho[(s.g)I - s(x)g]) and
   `add_prestress_force_el` added div(Gamma_p,S), Eq. (55); with
   grad(p0) = rho g these are the same tensor. Eq. (107) has one. The gravity
   correction was twice SPECFEM's. `add_gravity_force_el` now adds only the
   rho s.H and -rho grad(phi) loads (and lost its `g`/`jacomat` arguments);
   `GravityForceKernel.GravityLoadsCarryNoGammaDivergence` pins it. Nothing in
   regression_gasi could see this: all of its checks compare the code with
   itself.
2. **27-node external meshes were read with scrambled nodes.** The quadratic
   `HEX_GMSH_TABLE` was laid out internal-slot -> file-node while the reader
   indexes it by file position, and its numbering was not GMSH's either (VTK
   edge order, a third face order). It is now the GMSH map, in
   `generate_mesh/hex_gmsh_table.hpp`, tested against GMSH's node-pair and face
   definitions in both builds. The 8-node table is its own inverse, which is why
   nothing had shown it.
3. **1-D radial models carry Q** (optional `Qkappa Qmu` columns), and a point's
   radius is clamped just inside the radial range of its own element before the
   lookup (`database/radial_profile.hpp`). The second part is not cosmetic: on a
   curved element GLL points near an interface sit up to 0.6 km on the wrong
   side of it, and a node ON a discontinuity used to take the upper side for
   both elements. This changes the model of every existing `1d` case slightly.

`benchmarks/regression_gasi` on GPU (`build_gpu/bin`) passes with these changes:
A 1.8e-7, B 1.2e-7, C 5.4e-3, D 5.4e-3 of peak. On CPU (`bin/`, job 1077270):
A 0.0, B 1.8e-7, C 5.4e-3, D 5.4e-3. `regression_prem_cube` on CPU passes with
the new 1-D reader rule: CG 400 / 268, radial error p50 0.27%, p90 0.75%,
max 1.27%, hydrostatic residual 1.9e-2.

Cost, for planning: at this size (87k elements, 4 GPUs) the mechanical step is
0.5 ms and the per-step potential solve is 0.031 s at rtol 1e-3, 0.36 s at 1e-6
(1.5 s and 14-18 s before the atomic-free dot product in `spmat_blas.cu`).
The Poisson solve is the whole cost of a GASI run. The two tolerances give the
same seismograms to 3e-5 of peak, except the pre-arrival trace at IU.HRV (2.8%).


## 15. Westervelt solver: power-law attenuation, nonlinearity, adjoint (2026-11-13)

Theory `docs/theory/Westervelt.pdf` (revision 2026-12-18; equation numbers below are
its, and those in the code), plan and decisions `.claude/plans/westervelt.md`, the
calibration and the old -> new equation map `.claude/plans/westervelt-powerlaw-update.md`,
user docs `docs/example.md` ("The Westervelt solver"), `docs/mesh.md` ("Power-law
fluid"), `docs/adjoint.md` ("Westervelt").

Theory -> code:

| PDF | code |
|---|---|
| (7)-(8) power law, Szabo dispersion | `powerlaw_dispersion` (database/attenuation_model.cpp), smooth through y0 = 1 |
| (12)-(18) normalized Prony fit | outside the code: `tools/wsem/attenuation/fit_powerlaw.py` (one y0, prints the config block), `powerlaw_table.py` (HDF5 table a_l^0(y)) |
| (19)-(25) calibration at w_c (complex 1/kappa matched): kappa_R^-1 a_l, kappa_U | `set_powerlaw_model` -> `scale_kappa`, `Dfactor_k` (same arrays as the constant-Q compliance); numpy copies: `restore()` in `fit_powerlaw.py`, `powerlaw_factors()` in `tests/adjoint_fd/fd_tools.py` |
| (27)-(28) forward equation, memory states | `WesterveltSolver` wraps `AcousticSolver`; p, p_t, p_tt live in chi, dchi, ddchi |
| (32) D_beta | `WesterveltSolver::assemble_nonlinear_mass_`, lumped, zero in absorbing elements |
| (35)-(39), (49) memory update, M_eff | the existing `compute_visco_conv_coefs`, `update_att_ddchi_ac`, `rmassinv` |
| (45)-(47), (50)-(53) second difference of P^2, nodal quadratic and root | `kernels::westervelt_solve_accel` (+ gpu/westervelt.cu) |
| (60)-(65) reversed-time adjoint, mass (63) | `WesterveltSolver` 'A' path with `set_forward`, `AdjointStepOrder` in adjoint/AdjointOpt.hpp |
| (66)-(69) interaction integrals | `WesterveltKernel`, `compute_nl_kl_ac` (I_beta), `compute_att_kl_ac`, `compute_rho_kl_ac` |
| (72), (73)-(80) kernels and factor derivatives | `set_powerlaw_model_dm`, one chain through eps0 = alpha0 c0 / w0 |

Where the code differs from the PDF, on purpose: y0 is one global constant from
config.yaml (no y0 field, no G_y0); the beta kernel is per absolute change (PDF (72)
is relative); a failed nodal solve aborts (the PDF retries with a smaller step); RK is
accepted for the forward run (algebraic acceleration); `tau_sls` holds a_l^0 >= 0;
the source forcing is held fixed in the kappa0 kernel.

Limits: fluid-only meshes; nonlinear adjoint needs `checkpointing` and Newmark;
constant-Q fluids are refused by `WesterveltKernel`, power-law fluids by
`AcousticKernel`; power-law attenuation needs the time unit 1 s.

`database.h5` marks the calibration of its power-law factors in `fluid/att_model`
(`FluidAttModel::POWER_LAW` = 2; 1 was the real-part-only one of 2026-11-12). A change of
`set_powerlaw_model` needs a new value: the kernels differentiate the current formulas
while the solver reads the stored factors, so an old database must be refused.

Tests: `tests/unit_tests/westervelt_kernel.cpp`, `AttenuationPowerLaw` in
`tests/unit_tests/attenuation.cpp`, `tests/unit_tests/test_fit_powerlaw.py` (Python, run
by hand, needs scipy), `tests/adjoint_fd/westervelt*`,
`EXAMPLES/westervelt` (Fubini, Mendousse, 1-D reference, MPI, rescaled units,
beta = 0 bitwise equal to `xfwd_ac`), `EXAMPLES/powerlaw_acoustic`.

## 16. GPU portability: CUDA and HIP from one source, Metal beside it (2026-11-20, rev. 2026-11-21)

Plan and decisions: `.claude/plans/gpu-portability.md` (S0-S3, S3b done; S4 AMD
hardware deferred; Metal MT0/MT1/MT2 sources, R1 restructure and K1 ports done on
the cluster, syntax-, signature- and link-checked only: the Metal backend is built,
run and validated on the user's Mac, plan 4.5 checklist, results 4.11).

Status: **HIP is compiled, never run.** Every GPU here is NVIDIA. The HIP build
compiles and links for `gfx90a;gfx942` (also checked: `gfx1030;gfx1100;gfx1201`)
and passes `test-host`; nothing has run on an AMD device. Do not claim AMD
results until S4 (device tests + examples on AMD, compared with CPU).

Layout (keep it this small; the user rejected extra layers and shared macro
tables):

| File | Role |
|---|---|
| `src/share/gpu/gpu.hpp` | vendor-free host API (`malloc_device`, `memcpy_async`, `stream_synchronize`, `Event`, `pointer_kind`, typed `allocate`/`copy*`, `backend()`). Host `.cpp` files include only this. Its only Metal part: the `gpu::metal::bind_buffer/bind_params/dispatch` declarations under `WSEM_GPU_METAL` |
| `src/share/gpu/resource.cpp` | the CUDA/HIP backend file; local `GPU(name)` = `cuda##name` / `hip##name`, `#ifdef WSEM_GPU_HIP` where names differ; start-up check that the device arch is in `WSEM_HIP_ARCH_LIST`. Globals, `initialize()`, `backend()` shared with METAL |
| `src/share/gpu/utils.cuh` | CUDA/HIP device side only: vendor include, `gpu::gpuStream_t`, `WSEM_LAUNCH_BOUNDS`, `gpu::warp_size = WSEM_WARP_SIZE`, `max_block_threads/warps`. Not included by any METAL file |
| `src/kernels/gpu/<family>.cu` (20) | CUDA/HIP kernels + launchers, plain `k<<<grid, block, shmem, stream>>>(...)`; streams as `auto stream = (gpu::gpuStream_t)gpu::stream_compute;`, runtime calls only through `gpu.hpp`. No Metal code. Not compiled under METAL |
| `src/share/quadrature/quadrature.cu` | `__constant__` tables; file-local `to_symbol` with its own `#ifdef`. Not compiled under METAL |
| `src/share/MemoryPool.cpp` | Thrust fill, `thrust::hip` / `thrust::cuda` by `#ifdef`; METAL: sync + `std::fill` |
| `src/share/gpu/resource_metal.cpp` | the Metal backend (metal-cpp): shared buffers + pointer registry, one queue, one open command buffer committed at sync points, metallib + pipeline cache, `gpu::metal::bind_buffer/bind_params/dispatch` |
| `src/kernels/metal/<family>.metal` (20, one per `.cu`) | two halves: under `#if defined(__METAL_VERSION__)` the MSL kernels (xcrun metal -> `wsem.metallib`); after `#else // the launchers` the Metal launchers, i.e. the `xxx_gpu` definitions that `kernels/<family>.cpp` declares, compiled as C++ (`-x c++`) into `libkernels`. Unported launchers are one-line `mpi::abort("<name>: not available on the Metal backend")` |
| `src/kernels/metal/common.h` | two halves too: MSL helpers (`DView`, `Fixed2/3/4`, the `mxm.cuh` derivative helpers, atomics, the constitutive models) / host: `gpu::metal::launch`, `kernel_name`, and the launcher helpers of `common.cuh`/`utils.cuh` (`grid_size`, `WAVESEM_BLOCK`, `warp_size`) |
| `src/share/quadrature/quadrature.metal` | launcher half only (C++): the GLL/GRL tables in ordinary device buffers |

Rules for GPU code:
- No new vendor names outside `resource.cpp`, `quadrature.cu`, `MemoryPool.cpp`
  and `utils.cuh`; a kernel file that needs the runtime calls `gpu.hpp`.
- A helper used by one or two kernels lives in that kernel (local lambda), not
  in `utils.cuh`.
- Warp reductions use `gpu::warp_size` lanes (`lane = tid % warp_size`,
  `[max_block_warps]` shared slots), never a literal 32/31/5, no `warpSize`, no
  `__AMDGCN_WAVEFRONT_SIZE`. Shuffles: `__shfl_down_sync(0xffffffffu, ...)` on
  CUDA, `__shfl_down(v, off, gpu::warp_size)` on HIP, `simd_shuffle_down` in
  MSL (`WARP_SIZE` = 32). The 4 reduction kernels:
  `reduceAbsMax` (utils), `wdot_kernel`/`wdot_sum_kernel` (spmat_blas),
  `hydrostatic_residual_kernel` (gravity).
- Block-level sharing goes through `__syncthreads()` (MSL:
  `threadgroup_barrier(mem_flags::mem_threadgroup)`); nothing may rely on
  warp-synchronous execution (wave64 on AMD).
- `__launch_bounds__` only via `WSEM_LAUNCH_BOUNDS` (HIP reads the second
  argument differently, so it is dropped there; MSL:
  `[[max_total_threads_per_threadgroup(N)]]`).
- CUDA/HIP launch with plain `<<<>>>`, 1-D `int` (or 1-D `dim3`) grid/block.
- **A launcher change in `gpu/<family>.cu` is mirrored in `metal/<family>.metal`**
  (same argument expressions, same grid/block/shmem), and a kernel parameter
  change in its MSL kernel. `msl_signature_check.py` enforces it (below).
- Metal launch: `gpu::metal::launch("k", grid, block, shmem)(args...)` with the
  CUDA argument list verbatim (`kernel_name<T...>("k")` for `k<T...>`, also when
  `T` is deduced in CUDA: MSL host name `k_<tag>`, `f`/`d`/the model's `name`).
  Arguments are `View`s, pointers, or 4-byte scalars (`int`, `unsigned`, `float`;
  `bool`/`char` widened): a View/pointer takes the next `[[buffer(i)]]` (View
  extents go to the params), the params struct takes the slot after the last
  buffer, one 4-byte field per word in argument order. Anything else (struct by
  value, `double`, `int64_t`) does not compile. A constitutive model is expanded
  through `args()` (`std::tie` of the members in declaration order); a new model
  used as a kernel template argument needs `args()`, `name`, its MSL struct in
  `common.h` and one thin `[[kernel]]` per instance.
- MSL ports: line for line with the CUDA kernel, same accumulation order (the
  metallib is compiled with `-fmetal-math-mode=safe`), `f` literals, no stdlib,
  small read-only tables `constant`, the rest `device`; `half` is a type in MSL.
- `gpu::backend()` (`Cuda`, `Hip`, `Metal`, `None`): on Metal the solvers refuse
  TASI, GASI, heat and every Krylov operator (`SpMatOpBase`) at init. `--adjoint`
  (acoustic, elastic, ASI, Westervelt) and the Westervelt solver are ported:
  `frechet_ac`, `frechet_el`, `adjoint_ops`, `westervelt`, `add_adjoint_source`,
  and of `spmat_blas` only `spmat_axpy_gpu<float,float>` (the psi integration of
  `AcousticKernel`), through the Metal-only `axpy_f32_kernel` (no double in MSL:
  `a = a_hi + a_lo`, two explicit fmas; a drift-check exception).

CMake: `WSEM_GPU_BACKEND=CUDA|HIP|METAL` (METAL: macOS only, fp32 only, no `.cu`
compiled; `kernels/*.cpp` + the launcher halves of `metal/*.metal` (C++, `-x c++`)
form `libkernels`, the kernel halves go to `wsem.metallib` next to the
executables (`$WSEM_METALLIB` overrides), `quadrature.metal` replaces
`quadrature.cu`; metal-cpp from `WSEM_METALCPP_DIR` or cloned at
`WSEM_METALCPP_TAG` into `external/metal-cpp`; build with
`benchmarks/build_metal.sh`), `WSEM_HIP_ARCH` (list, or empty/`native` =
`amdgpu-arch`), `WSEM_HIP_WAVEFRONT=AUTO|32|64`. The warp size is derived from
the archs: gfx8/9 -> 64, RDNA gfx10-12 -> 32; a mixed list is a FATAL_ERROR
(HIP 6.4's `hip_runtime.h` refuses wave64 on RDNA). CUDA is always 32.
`CUDA_SEPARABLE_COMPILATION` is off; there are no cross-file device symbols.

Build on this cluster: `sbatch benchmarks/build_hip.sh [build_dir [bin_dir]]`
(GPU node; keeps `fwi/work`, points CMake at the CVMFS HIP 6.4.1 / rocm-llvm 19,
does not load the `hip` module, which would drop OpenMPI/HDF5). CI has a
`backend: hip` entry that installs ROCm 6.4.1 (hip-dev, rocm-device-libs,
rocthrust-dev) from AMD's apt repository on ubuntu-24.04 (the rocm/dev container
did not fit the runner's disk) and compiles HIP objects with `-fPIC`.

CI Metal: the `macos` job (`name: metal`) on `macos-26` (Xcode 26 is needed for
`-std=metal4.0` and the macOS 26 metal-cpp): Homebrew cmake/ninja/open-mpi/hdf5-mpi,
`xcodebuild -downloadComponent MetalToolchain` if `xcrun metal` is missing, then
configure/build with `-DCXX=mpic++ -DWSEM_GPU_BACKEND=METAL`, check
`build/bin/wsem.metallib`, `ctest -L host`, and the three Metal device tests
(`unit_{gpu_api,acoustic_force,elastic_force}_device`) with `continue-on-error`,
since the hosted VM's paravirtual Metal device may be missing or limited.

CI warnings: every job tees its build into `build.log`, and the last step
("Check build warnings") fails the job on any `<file>:<line>:<col>: warning` /
nvcc `<file>(<line>): warning` from `${GITHUB_WORKSPACE}/{src,include,tests,benchmarks}`,
or any `ld: warning`, and turns each one into an annotation. It runs after the
tests, so a warning never hides a test result. Third-party output stays out of
the log: `build_dep_once` (CMakeLists.txt) prints a dependency's configure/build
output only when that step fails. AppleClang warns about more than GCC
(`-Wunused-const-variable`, `-Wunused-function`, `-Wmissing-braces`,
`-Wunneeded-internal-declaration`), and Apple ld warns about a static library
linked twice. Don't list `fmt` (or any other `ExternalLibraries` member)
again after `shared`. On the cluster, check with clang++ (rocm-llvm 19,
`--gcc-install-dir` gcc 12) `-Wall -fsyntax-only` over compile_commands.json
(`wsem_gpu_port/scripts/warn_cpu.sh`).

Metal checks on Linux (no Metal compiler here): `bash
/lustre10/scratch/nqdu/wsem_gpu_port/scripts/metal_checks.sh <src> <cpu_build>`
(the CPU build configured with `-DCMAKE_EXPORT_COMPILE_COMMANDS=ON`) runs:
- `metal_syntax.sh`: launcher halves of `metal/*.metal`, `quadrature.metal`,
  `MemoryPool.cpp` as C++ with the METAL defines (gcc, clang, and with
  `WSEM_USE_CURVSYS`), `resource_metal.cpp` against metal-cpp + stub macOS headers;
- `msl_syntax.sh`: kernel halves (`-D__METAL_VERSION__`) through two shims, C++17
  and C++ for OpenCL with real address spaces (`wsem_gpu_port/metal/mslshim{,_cl}`);
- `metal_link_check.sh`: every `*_gpu` undefined in `kernels/*.cpp` defined once
  in the metal launcher halves, and no `WaveSem3D::` symbol left undefined;
- `msl_signature_check.py` (drift check; `--table` prints the coverage table):
  CUDA launch vs Metal launch per kernel, and the MSL `[[buffer(i)]]` list and
  params struct vs the CUDA kernel parameters;
- a guard that no `DView`/`Fixed2/3/4` is back in `metal/`: the MSL halves use
  raw pointers only (user, 2026-11-21): a View is `device T *x` plus
  `const uint x_e1 = p.x_e1, ...`, indexed row-major by hand. xcrun metal also
  rejects `T*`/`T&` of a template parameter, so no generic wrapper works there.

Not part of `metal_checks.sh` because it needs a reference version:
`r2_exec_diff.py <old_metal_dir> <new_metal_dir> <work_dir>` runs every MSL
kernel of both versions as C++ on Linux (`wsem_gpu_port/metal/mslshim_exec`:
threads of a threadgroup run one at a time between barriers, deterministic)
on the same random data and compares all buffers bit for bit, plain and
`WSEM_USE_CURVSYS`. Use it for any mechanical rewrite of the MSL halves.

Validation: GPU seismograms are not run-to-run reproducible (float atomics in
the force scatter, 1e-7 to 4e-4 of peak), so "unchanged" means SASS identical
function by function (`cuobjdump -sass`, compared with
`/lustre10/scratch/nqdu/wsem_gpu_port/scripts/sass_compare.py`) plus test-device
and ctest on CUDA (10/10 and 42/42 after K1). HIP builds are checked with
`scripts/wavefront_check.py` (every kernel's `.wavefront_size` equals
`WSEM_WARP_SIZE`).

## 17. TASI solves for the accelerations (2026-12-20)

Plan and results: `.claude/plans/tasi-theory-fix.md`. Equation numbers are those of the
2026-12 `docs/theory/heat.pdf` everywhere in the code.

- **Unknowns are the Newmark corrections** `q A_u, q A_chi` and the temperature increment
  `Theta^{n+1} - Theta^n` (adjoint: `q Lambda.., M, E./b0`), `q = beta dt^2`. The matrix and
  the preconditioner are the ones of before. Solving for the new fields and differencing them
  amplified the GMRES error by `1/dt^2`: pressure 2.5 %, temperature 12 % off at dt 0.005.
  Solving for `Theta^{n+1}` itself (2026-12-20 to 21) let an error of rtol times the
  temperature into each step, which added up over the steps; the increment's right-hand side
  has the operator's temperature column at `Theta^n` on it instead of `b0 C^ Theta^n`.
- `K x` comes from `apply_stiffness()`, never from the block product minus `a0 M x`.
- A constrained dof's unknown is `g - U*`, not `g` (`apply_constraints_()`).
- The GMRES warm start is built from the state entering the step, so that a checkpoint
  replay repeats the forward run's solves.
- **Pressure adjoint source:** `xtasi` reads `BXR`, the residual itself, carried by the
  moment vector `Z = Mf M + D^T E. + r`. With that and a start from rest the kernels are
  the exact derivative of the discrete misfit (1e-6 in double precision). `semv`/`sema`
  need `misfit.py --implicit`, the transpose of the scheme's own velocity and acceleration.
- **Units:** `check_heat_units()` refuses factors under which the heat equation would need
  extra constants; `xfwd_heat` needs only the time unit to be 1. `xpde_smooth` is not checked.
- Test for all of it: `integration_tasi_step` (new step against the old formulas, adjoint
  against the transpose of the forward).
