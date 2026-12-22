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

# curved elements, with binaries built with -DWSEM_USE_LINEAR_ELEMENT=OFF
ORDER=2 BIN=/path/to/quadratic/bin ./run.sh
```

Environment overrides:

| variable        | default | meaning                                   |
|-----------------|---------|-------------------------------------------|
| `R_IN`          | 12742   | top of the vacuum buffer, above the free surface (km) |
| `R_OUT_FACTOR`  | 2       | `R_out = R_OUT_FACTOR * R_IN`, the `zeta = 0` node |
| `VAC_ELEMS`     | 4       | finite vacuum elements in `[6371, R_IN]`, the first as thick as the top mantle layer, the others growing by a constant ratio |
| `NE`            | 6       | lateral elements per chunk edge           |
| `ORDER`         | 1       | 1: 8-node elements with straight edges; 2: 27-node elements with curved interfaces (see below) |
| `BIN`           | `bin`   | directory of `xmesh3D`, `xgen_database`, `xfwd_grav0` |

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

### Curved elements (`ORDER=2`)

With 8-node elements every spherical interface is a polyhedron with its corners
on the sphere, which here encloses 3.1 % less volume than the sphere. Since
`DATA/prem.dat` gives each density jump as two rows at its radius
(`tools/wsem/prem_profile.py`), each element takes the density of its own side,
so the core is that smaller polyhedron and the gap is mantle: the core lacks about
1.2 % of its mass, and that is most of the bulk error above. `ORDER=2` places all
27 nodes of every element on the sphere map (volume deficit 6.5e-05):

```
checked 479568 bulk points of 648000
radial error / g(b)   [p50 p90 p99 max] = 3.5e-04 1.0e-03 1.7e-03 1.7e-03
tangential / g(b)     [p50 p90 p99 max] = 1.4e-05 3.3e-05 1.3e-04 2.4e-04
exterior buffer   (r in [6671, 12742]) n=75576: radial err p50=1.4e-03 p90=2.0e-03 max=2.6e-02
exterior infinite (r in [12742, 223193]) n=26928: radial err p50=1.3e-03 p90=2.6e-02 max=2.6e-02
p0 error / p0(centre) [p50 p90 p99 max] = 8.5e-04 1.3e-03 1.3e-03 1.3e-03
gravity_reference_check: OK
```

| | `ORDER=1` | `ORDER=2` |
|---|---|---|
| bulk radial error p50 / p90 / max | 2.9e-03 / 8.6e-03 / 1.5e-02 | 3.5e-04 / 1.0e-03 / 1.7e-03 |
| radial error at the free surface (p50) | 1.3e-02 | 1.3e-03 |
| p0 error p50 | 1.2e-02 | 8.5e-04 |
| fluid hydrostatic residual | 6.6e-05 | 6.1e-06 |
| tr(H) rms, fluid / solid | 1.1e-03 / 6.9e-03 | 1.9e-04 / 1.4e-02 |

The solid's tr(H) is the one number that grows. Three quarters of it sits on the
free surface: the top mantle elements are 290 km thick and hold the whole crust
(the jumps at 6346.6 and 6356 km), which they cannot resolve. With straight edges
that crust was mostly outside the mesh (the surface lost the equivalent of a 65 km
shell), so it did not show. In the deeper mantle tr(H) improves (rms 4.3e-03 to
6.8e-04 above the core-mantle boundary). The largest exterior errors of g, about
2e-02 for both orders, sit at `r = R_IN` and just above it, where the finite
vacuum meets the infinite element.

Before 2026-12-21 the profile sampled the jumps at the inner-core and core-mantle
boundaries 16 km apart, so density followed the radius alone: mantle nodes below
3480 km took core densities, which made up for the faceting (bulk p50 4.4e-04),
but the fluid was not in hydrostatic balance (residual 3.9e-03) and `xfwd_grav0`
warned about it.

The outermost GRL node sits at `2 R_IN / (1 - 0.8858)`, about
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
