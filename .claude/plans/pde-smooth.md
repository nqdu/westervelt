# PDE kernel smoothing with the heat solver (`xpde_smooth`)

Reference: specfem3d-cube2sph `src/tomography/postprocess_sensitivity_kernels/smooth_sem_sph_pde.F90`
(stable branch). Goal: the same smoother as a new executable, **driving the existing
`HeatSolver`** (no new diffusion solver, no new stiffness kernel), with each material
domain (fluid / solid / porous) smoothed **independently**.

## 1. What the reference does

- Anisotropic diffusion `ds/dt = div(D grad s)`, with `D = ch I + (cv - ch) r r^T` and `r = x/|x|`
  (radial unit vector at each GLL node).
- `cmax = hmin^2 / 9` (`hmin` = global min GLL spacing). The larger sigma gets `cmax`:
  `sigma_v >= sigma_h` → `cv = cmax, ch = cv sigma_h^2/sigma_v^2`; otherwise the reverse.
- `dt = 1`, `nstep = ceil(max(sigma_h,sigma_v)^2 / (2 cmax))`. The variance per direction is
  `sigma^2 = 2 c T`.
- Forward Euler with a lumped GLL mass: `s += M^-1 (-K s)`. Natural (zero-flux) boundaries.
- Initial field: mass-weighted projection of the discontinuous element kernel onto the nodes,
  `s_i = sum_e (k w J) / sum_e (w J)`. The result is read back per element as `s(conn(e,q))`.
  The field is not divided by a smoothed unit field.
- CPML nodes are reset after every step: to 0 by default (`ZERO_CPML=true`), or to the input.
- One kernel per call, `procNNNNNN_<name>.bin` → `procNNNNNN_<name>_smooth.bin`, with a CPU path
  and a GPU path.
- It runs over one domain only: every element is in the elastic phase lists.

## 2. What the heat solver already provides here

- `HeatSolver` (src/solver/heat): `build` → `initialize` → `iterate_time(it)` (forward Euler,
  `theta += dt C^-1 (F - K theta)`), lumped mass `C = sum rho*cv w J` over the enabled domains,
  halo exchange, and a CPU kernel plus a CUDA kernel. `theta` is public.
- `enable_phys[iph] = heat()->phys_mask[iph] && mesh.has_material[iph]`. The stiffness
  (`accumulate_heat_stiffness`) and the mass loop only over enabled domains; the comment there
  already anticipates "a single one when heat is used to smooth just that material".
- `MaterialHeat` is a whole-mesh material (`Cvxrho`, `xkappa_T(nelmnts,3,NGLLEM)`) that can be
  built in memory and installed with `MaterialDatabase::set_heat_material`.

Gaps:

1. **Conductivity is diagonal in Cartesian axes** (`k_cond(ispec,0..2,q)` multiplies
   `du/dx, du/dy, du/dz`). `D = ch I + (cv-ch) r r^T` has off-diagonal terms on a spherical or
   global mesh. Only the isotropic case (`sigma_h == sigma_v`) and the flat mesh (vertical = z)
   work without a kernel change.
2. **Boundary conditions.** `initialize()` builds a `BCManager` whenever `config.yaml` exists,
   and that reads the heat BC files of every named surface (for 'F' it aborts if they are
   missing). Smoothing must use natural BCs only.

## 3. Domain independence

The heat solver works on mesh-level node numbering, so nodes on the fluid–solid interface are
shared. One HeatSolver run per domain, with `phys_mask` = that domain only:

- The mass and stiffness at an interface node then come only from that domain's elements. The
  interface is a natural zero-flux boundary of the domain, so no kernel value crosses it.
- Nodes outside the domain have `C = 0` → `C^-1 = 0` and stay 0. They are never read back.
- Each domain gets its own `hmin`, `cmax` and `nstep` (computed over its own elements).

## 4. Changes to the heat solver (small, additive, off by default)

### 4a. `HeatSolver::use_boundary_conditions` (default `true`)
A public flag checked in `initialize()` before the `BCManager` is built. The smoother sets it to
`false`. Existing callers are unchanged.

### 4b. Optional off-diagonal conductivity
- `MaterialHeat`: add `View<Real,3> xkappa_T_off` and `d_xkappa_T_off`, shape
  `(nelmnts, 3, NGLLEM / NGLL3PAD)`, holding `(kxy, kxz, kyz)`. They are empty unless a caller
  allocates them, and `to_device()` mirrors them only when allocated. They are **not** persisted
  by the database I/O (only the smoother sets them).
- `kernels::compute_forces_heat` (CPU and `gpu/heat_eq.cu`) gets `View<const Real,3> k_off`. When
  `k_off.extent(0) == 0` the code path is exactly today's code, so the results are bit-identical.
  Otherwise the flux is `q = D grad u`, using the full symmetric D.
- `accumulate_heat_stiffness` passes `d_xkappa_T_off`. That covers the explicit step,
  `SpMatOpHeat` (Crank–Nicolson) and the TASI thermal block, all at once.
- `check_simu_parameters`: replace the per-component `alpha_max` with a Gershgorin row-sum bound
  when off-diagonals exist (this is conservative).
- Guard: `ThermalKernel` and the TASI adjoint abort if `xkappa_T_off` is allocated
  (`frechet_heat` knows only the three diagonal components).
- HIP: check that the change hipifies (compile-only, per the portability plan). Metal: HeatSolver
  already aborts.

## 5. New executable `xpde_smooth`

    mpirun -np NPROC bin/xpde_smooth SIGMA_1 SIGMA_2 SIGMA_3 KERNEL_NAMES INPUT_H5 OUTPUT_H5
                                     [--spherical] [--gpu_mode] [--keep_abs]

- `--spherical`: the three sigmas are `SIGMA_R SIGMA_THETA SIGMA_PHI`. Without the flag they are
  `SIGMA_X SIGMA_Y SIGMA_Z`. The usage message spells out both orders, and the run log prints
  which one applies (with the values).
- In a `WSEM_USE_CURVSYS` build `--spherical` is **mandatory**: without it the program aborts
  on rank 0 with a message telling the user to pass `--spherical` and give
  `SIGMA_R SIGMA_THETA SIGMA_PHI`. A Cartesian build accepts either, so the global
  elasto-gravity mesh (built without CURVSYS, Earth-centred) can be smoothed in `(r, theta, phi)`
  with `--spherical`.
- The sigmas are Gaussian standard deviations (`sigma^2 = 2cT`, the reference convention), in the
  mesh's physical length unit, divided by `mesh.SCALE_LENGTH` internally. `SIGMA_THETA` and
  `SIGMA_PHI` are lengths along the north–south and east–west directions, not angles. With
  `--spherical` and `SIGMA_THETA = SIGMA_PHI` the run is exactly the reference's
  (`sigma_h`, `sigma_v`) smoother.

Diffusivity per GLL point (generalises the reference's two-sigma rule to three):

- `cmax = hmin^2/9`, `nt = ceil(sigma_max^2 / (2 cmax))`, `dt = 1`, `c_k = sigma_k^2 / (2 nt)`.
  The largest `c_k` is at most `cmax`, which is the stability bound, because the largest
  eigenvalue of D is `max c_k`.
- `--spherical`: `D = c_r r r^T + c_theta e_theta e_theta^T + c_phi e_phi e_phi^T`, built from the node
  coordinates `x = (x, y, z)`. The radius is `r = sqrt(x^2 + y^2 + z^2)` (user decision,
  2026-12-12: geocentric, from the Cartesian coordinates, with no geodetic/ellipticity
  correction even on an ellipsoidal mesh). Then `r_hat = x / r`,
  `e_phi = z_hat x r_hat / |z_hat x r_hat|` and `e_theta = e_phi x r_hat`.
  This is the same `(theta, phi, r)` frame as the columns of `Cube2SphTransformer`'s
  `rot_matrix` in the spherical case (cube2sph/transform.cpp:340). It is computed for every
  domain, because `rot_matrix` exists only for the solid.
  - **Pole:** where `|z_hat x r| < eps` the horizontal frame is undefined. If
    `sigma_theta == sigma_phi` that does not matter, and D uses `c_h (I - r r^T)`. Otherwise the
    smoother aborts, naming the number of such points, and suggests equal horizontal sigmas.
  - D is full, so this mode uses the off-diagonal conductivity (§4b).
- Without `--spherical`: `D = diag(c_x, c_y, c_z)`, which goes into `xkappa_T` only; `xkappa_T_off` stays
  empty. This path needs no kernel change.
- `KERNEL_NAMES`: comma-separated dataset names, e.g. `kappa,mu,rho` (the reference takes one;
  a list costs nothing here because the mass and the diffusivity are reused).
- `INPUT_H5`: a kernel file in the `frechet.h5` layout, i.e. groups `<material>/` (`fluid/`,
  `solid/`, `porous/`), datasets `(nspec_mat, NGLLEM)`, ranks concatenated. Element `i` of a
  group is mesh element `mesh.elem_offset[iph] + i`. It needs the same mesh and NPROC as the run
  that wrote it.
- `OUTPUT_H5`: the same group/dataset layout and names (plus `nelmnts`), so downstream tools
  read it like `frechet.h5`.
- `--keep_abs`: by default, as in the reference (`ZERO_CPML=true`), absorbing-layer nodes are
  set to 0 after every step. The kernels are already 0 there.

Flow (code in `src/solver/heat/smooth.{hpp,cpp}`, so tests can call it; the app only parses
arguments):

1. `mesh.read()`, `to_device()`. `MaterialDatabase` gets only the in-memory heat material; the
   full database is not read.
2. Read every requested dataset of every domain group present in `INPUT_H5`. The list of
   (domain, name) pairs is decided identically on all ranks, and every rank calls `get_var`
   even when its local `nspec` is 0, because the HDF5 reads are collective.
3. For each domain `iph` that has at least one requested kernel:
   - build `MaterialHeat` (`Cvxrho = 1`, `phys_mask = {iph}`), compute `hmin` over the domain
     (allreduce min), then `nt` and `c_k` as above (`c_k = sigma_k^2/(2 nt)` hits the target
     sigma exactly rather than overshooting it: a small deviation from the reference, noted).
     Fill D per GLL point → `xkappa_T` (diagonal) and, with `--spherical`, `xkappa_T_off`.
   - `SolverConfig` filled in code (`nt`, `dt = 1`, `TIME_SCHEME = NEWMARK` → forward Euler,
     no snapshots), never read from `config.yaml`. `HeatSolver::build`,
     `use_boundary_conditions = false`, `initialize`, `check_simu_parameters` (the stability
     guard). No `setup_sources_receivers`, so `nevts = 0`.
   - For each kernel: projection `theta = assemble(k w J) * C^-1` (host, `mesh.synchronize`),
     copied to `solver.theta`; loop `iterate_time(it)`; if not `--keep_abs`, apply the 0/1 node
     mask with the existing `kernels::apply_massinv` (element-wise multiply, CPU and GPU); copy
     back and gather `theta(conn(e,q))` for the domain's elements.
   - Print the reference's diagnostics: `ch, cv, nt`, min/max before and after, timing, and
     progress every `NT_CHECK` steps.
4. Write `OUTPUT_H5`. Kernels of domains that have no requested dataset are not copied.

CMake: replace the commented `xpde_smooth` block in `app/CMakeLists.txt` with a working one
(links `solver kernels database mesh shared`; the old `tomo` library no longer exists).

## 6. Stages (each ends with a build and green tests)

- **S1** Heat solver hooks (§4): BC flag, off-diagonal conductivity on CPU and CUDA, guard,
  Gershgorin check. Existing heat/TASI ctest and regressions unchanged.
- **S2** `smooth.{hpp,cpp}` and `app/xpde_smooth.cpp`, CMake.
- **S3** Tests (`tests/unit_tests/pde_smooth.cpp`):
  1. Off-diagonal patch test: for `u = x^T B x`, the interior nodes of `C^-1(-K u)` equal
     `2 tr(DB)`, with a full rotated D.
  2. `k_off` empty vs `k_off = 0`: identical force.
  3. A constant kernel stays constant (`--keep_abs`), and `∫k dV` is conserved per domain.
  4. Independence: a kernel nonzero only in solid gives 0 in fluid after smoothing, and the
     reverse; the solid result is identical with and without the fluid run.
  5. Width, Cartesian (no `--spherical`): a point-like kernel on a box with three different sigmas gives
     measured second moments ≈ `sigma_x^2, sigma_y^2, sigma_z^2`.
  6. Width, `--spherical` (default build, and the CURVSYS build): a point-like kernel at mid-latitude on a small cube2sph chunk,
     moments taken in the local `(r, e_theta, e_phi)` frame, ≈ `sigma_r^2, sigma_theta^2,
     sigma_phi^2`. Run the frame builder on a point at the pole: the abort fires when the
     horizontal sigmas differ, and `c_h (I - r r^T)` is used when they are equal.
  7. `sigma_theta == sigma_phi` gives the same D as the reference's `ch I + (cv-ch) r r^T`.

  9. CURVSYS build without `--spherical` aborts with the message above.

  The CURVSYS tests need a `-DWSEM_USE_CURVSYS=ON` build (e.g. `build_curv/`), alongside the
  default build.
  8. GPU (GPU build, on a GPU node): CPU vs `--gpu_mode` agree to round-off.
- **S4** `docs/adjoint.md` section (usage, sigma convention, domain independence, differences
  from the reference), an example call in an existing adjoint example, and a Slurm smoke run
  (`rrg-liuqy`, small CPU job; plus a short MIG/GPU job for S3.6).

## 7. Deliberate differences from the reference

- Three sigmas, `(r, theta, phi)` with `--spherical` (mandatory under CURVSYS) or `(x, y, z)`,
  instead of `(sigma_h, sigma_v)`.
- HDF5 kernel file and a list of kernel names, instead of one `.bin` file per rank and kernel.
- Per-domain runs. The reference smooths one undivided domain.
- `c` adjusted to hit sigma exactly. The reference keeps `cmax` and rounds `nstep` up.
- The abs/PML mask zeroes every node an abs element touches. The reference resets each shared
  node to whichever element it visits last.
- Its usage-message bug on non-root ranks is not reproduced.

## 8. Decisions (2026-12-12)

1. Three sigmas. `--spherical` selects `(r, theta, phi)`, otherwise `(x, y, z)`. It is
   mandatory when `WSEM_USE_CURVSYS` is on. The off-diagonal conductivity (§4b) is therefore
   required.
2. `r = sqrt(x^2 + y^2 + z^2)`, geocentric, from the Cartesian node coordinates.
3. The executable is named `xpde_smooth`.
4. Absorbing layers are zeroed every step by default (as in the reference), with `--keep_abs`
   to opt out. Not discussed with the user; this follows the reference.
