# Infinite-element reference gravity

Reference (0-th order) self-gravity on a full PREM Earth, with the outer vacuum
capped by a single layer of **infinite elements** instead of a Robin truncation.
The example solves the Poisson problem once with `xfwd_grav0` and checks the
result against the analytic radial gravity of the same 1-D profile.

## Physics

The gravity weak form is posed on all of R^3, so the exterior cannot be meshed
directly. Here the vacuum is meshed as a finite buffer, sitting entirely above
the free surface, and the cell above it is a **mapped infinite element**: its
radial direction always has exactly two control nodes, the inner and outer
skeleton planes, read as the points at `zeta = -1` and `zeta = 0`, and the
radial map

```
r(zeta) = 2 R_IN / (1 - zeta)          R_out = 2 R_IN  =>  pole at the origin
```

sends `zeta = 1` to `r = infinity`. Radially the element carries Lagrange
interpolants on **Gauss-Radau-Legendre** (GRL) nodes, a Radau rule pinned at the
inner interface `zeta = -1` and left free at `zeta = 1`
(`src/share/quadrature/libgrl.cpp`), so neither a node nor an integration point
ever lands on the pole. The outer node layer carries the Dirichlet far-field
`phi = 0` on the `fixed_gravity` boundary.

```
r = 0 ................. 6371 (Earth) ... R_IN ...... 2 R_IN ....... inf
     [ central cube + solid + fluid ]  [vacuum buffer] [ infinite element ]
                                                     zeta=-1   zeta=0   zeta=1
```

- The infinite elements are flagged `is_inf_elem` in the mesh; the flag is
  derived from the `external_fixed_gravity_surface.dat` faces written by
  `global_mesh_cube.py`. The buffer-zone radius `R_IN` is measured from those
  elements and stored as `Mesh::inf_inner_radius`.
- `compute_jacobian_one_element` takes an `is_inf` flag that swaps the radial
  shape functions for the infinite ones; the Jacobian it returns is already the
  one of the infinite map, so nothing is rescaled afterwards.
- The gravity kernels use `libgrl::hprime` radially and `libgrl::wgrl_elem`
  quadrature for those elements; every finite element is unchanged.

## Run

```bash
cd EXAMPLES/global_infinite_gravity
./run.sh          # default 2 MPI ranks
./run.sh 4        # or choose the rank count
```

Environment overrides:

| variable        | default | meaning                                   |
|-----------------|---------|-------------------------------------------|
| `R_IN`          | 12742   | top of the vacuum buffer, above the free surface (km) |
| `R_OUT_FACTOR`  | 2       | `R_out = R_OUT_FACTOR * R_IN`, the `zeta = 0` node |
| `VAC_ELEMS`     | 4       | finite vacuum elements in `[6371, R_IN]`, the first as thick as the top mantle layer, the others growing by a constant ratio |
| `NE`            | 6       | lateral elements per chunk edge           |

The rank count must be the same for `xmesh3D`, `xgen_database` and `xfwd_grav0`,
because the mesh is partitioned for `NP` ranks.

## Expected output

```
global_mesh_cube: ... materials [1, 0, 3], outer faces 216
global_mesh_cube: vacuum buffer [6371.0, 12742.0] above the free surface, infinite
element skeleton [12742.0, 25484.0] (= 2.0 R_in) reaching r = inf, surface 'fixed_gravity'
...
infinite layer: buffer-zone radius R_in = 12742 (scaled), r(zeta) = 2 R_in / (1 - zeta)
...
GravitySolver: reference potential solved, CG iterations = ...
...
checked 489624 bulk points of 648000
radial error / g(b)   [p50 p90 p99 max] = 2.9e-03 8.6e-03 1.1e-02 1.5e-02
tangential / g(b)     [p50 p90 p99 max] = 6.2e-04 1.7e-03 3.0e-03 5.6e-03
exterior buffer   (r in [6671, 12742]) n=79680: radial err p50=1.4e-02 p90=2.0e-02 max=2.2e-02
exterior infinite (r in [12742, 223136]) n=22608: radial err p50=4.1e-04 p90=1.3e-02 max=1.9e-02
gravity_reference_check: OK
```

The bulk (solid + fluid) test is the acceptance criterion; the exterior bands
are informational. `xfwd_grav0` also prints the hydrostatic residual of the fluid
(6.6e-05) and the error of tr(H); the solid's (rms 6.9e-03) is above the warning
level of 5e-03 because the mantle elements are 290 km thick.

`DATA/prem.dat` writes each density jump of PREM as two rows at its radius
(`tools/wsem/prem_profile.py`). With the jumps at the inner-core and core-mantle
boundaries sampled 16 km apart instead, as before 2026-12-21, the fluid was not in
hydrostatic balance (residual 3.9e-03) and `xfwd_grav0` warned about it. The bulk
error above was smaller then (p50 4.4e-04): on these straight-edged elements the
core-mantle boundary is faceted, and the ramp let the mantle nodes below 3480 km
take core densities, which made up for it. The outermost GRL node sits at `2 R_IN / (1 - 0.8858)`, about
223,000 km (35 Earth radii), and the `1/(1-zeta)` map reproduces the exterior
`1/r` potential closely, so the exterior bands track the analytic field about as
well as the bulk does. The reference
field is written to `OUTPUT_FILES/gravity_field_inf.h5`, which a coupled `xgasi`
run would read with `read_reference()`.

## Files

- `DATA/prem.dat`  1-D PREM profile `r rho vp vs`
- `DATA/config.yaml`, `DATA/mesh.yaml`
- `run.sh`  mesh generation + reference solve
- analytic comparison: `tools/wsem/check_gravity.py` (shared with
  `benchmarks/regression_prem_cube`)
- `bin`  symlink to the repository `bin/`

`MESH/` (the `external_*.dat` files `run.sh` generates, byte-identical on every run) is tracked.
`OUTPUT_FILES/` and the reference `.h5` are not; re-run `./run.sh` to regenerate them.
