# typhoon_sphere — the same typhoon, on a spherical chunk

`EXAMPLES/typhoon_cart` with one extra stage: `xcube2sph` bends the Cartesian box
onto a chunk of a sphere of radius 6371 km centred on 22°N, 125°E, and the run
uses a `WSEM_USE_CURVSYS` build. Everything else — the PREM model with its Q taper,
the Holland cyclone, the prescribed free surface, the stations — is *literally*
the same code, reached through symlinks:

```
typhoon_setup.py             -> ../typhoon_cart/typhoon_setup.py
check_typhoon.py             -> ../typhoon_cart/check_typhoon.py
wind_field/                  -> ../typhoon_cart/wind_field
DATA/mesh_files/make_model.py-> ../../../typhoon_cart/DATA/mesh_files/make_model.py
bin                          -> ../../build_curv/bin
```

so the two cases cannot drift apart. Only `DATA/config.yaml` differs, in the
`cube2sph:` block. Read `../typhoon_cart/README.md` first — it explains the
model, the boundary conditions, the units and the Q taper; this file only covers
what the sphere adds.

## Build

`xcube2sph` aborts without `WSEM_USE_CURVSYS`, which also forces the 27-node
quadratic elements it needs:

```bash
cmake -S . -B build_curv -DCMAKE_BUILD_TYPE=Release -DWSEM_BUILD_TESTING=ON \
      -DWSEM_USE_CURVSYS=ON -DEXECUTABLE_OUTPUT_PATH=$PWD/build_curv/bin
cmake --build build_curv -j
```

## Run

```bash
./run.sh 4
```

Six stages instead of five, and **the order matters**:

| stage | command | note |
|---|---|---|
| 1 | `make_model.py` | tomography in **cube** coordinates; receivers in **geocentric** ones |
| 2 | `xmesh3D` | the Cartesian box, as before |
| 3 | `xgen_database` | interpolates the model — still in cube coordinates |
| 4 | **`xcube2sph`** | deforms the mesh, rebuilds the Jacobians, the coupling-surface and boundary-surface normals, and rewrites `mesh.h5` |
| 5 | `make_bc_fields.py` | **after** stage 4 — see below |
| 6 | `xasi` | |

**Stage 3 before stage 4** is why the tomography files need no change: the
material interpolation happens while the mesh is still the box the `.xyz` grids
are written in, so the Q taper still lands exactly on the PML.

**Stage 5 after stage 4** because `make_bc_fields.py` reads the face coordinates
and normals out of `mesh.h5`, and it is the *deformed* ones it needs. It detects
the spherical mesh from the `is_spherical` attribute `xcube2sph` sets — no flag
to forget — and then:

* inverts the cube→sphere map (`typhoon_setup.sph2cube`, the exact inverse of
  `cube2sph()` + `get_rot_matrix()` in `src/share/misc/transform.cpp`) to recover
  the chunk coordinates, so the storm, the load taper and the coast sit in the
  same place as in the Cartesian case. The round trip is exact to ~1e-12 km;
* leaves the normals alone. `t = -p n` uses whatever normal the face carries, and
  `xcube2sph` already recomputed those on the deformed mesh — they come out
  radial to 1e-6, which the generator's own readback confirms.

So the prescribed load is identical, point for point, to the Cartesian case:

```
rank3: nearest cube pt (xi=80.00, eta=-0.00, gama=-0.000) r=0.0 km -> p=-85.00 hPa; n.rhat=1.000000
```

## Receivers

`make_model.py` writes `DATA/receivers.in` from `typhoon_setup.STATIONS`, which
is in cube coordinates, and maps it through `cube2sph` + the target rotation
when `cube2sph.enabled` is true — because `xasi` locates receivers on the
deformed mesh. The same station therefore stands at the same place relative to
the coast and the storm in both examples, and `check_typhoon.py` needs no
per-case thresholds.

`xtrans_src_rec` does the equivalent job starting from geographic coordinates;
it is the route to use if you would rather specify stations as lon/lat/depth.

## What differs from the Cartesian case, physically

The chunk is 400 × 400 km, about 3.6° across, so sphericity is a small
correction: the free surface curves away by `R(1 - cos(1.8°)) ≈ 3.1` km over the
half-width, comparable to the 4 km ocean depth. So the two cases should agree to
a few percent — not to round-off, since the meshes are genuinely different
(27-node curvilinear elements here, 8-node boxes there) and the free surface is
no longer flat.

They do. Final displacement at the stations, with the spherical run rotated into
the local chunk frame (`ê_ξ`, `ê_η`, `r̂` from differentiating the cube2sph map):

| station | sphere `u_r` | cart `uz` | | sphere `u_ξ` | cart `ux` |
|---|---|---|---|---|---|
| LAND150 | 1.3900 mm | 1.3623 mm | +2.0% | −0.4512 | −0.4849 |
| LAND010 | 3.3137 | 3.2665 | +1.4% | −0.4947 | −0.5098 |
| OBS010 | 3.8900 | 3.8089 | +2.1% | −0.4707 | −0.4836 |
| OBS040 | 5.3436 | 5.2463 | +1.9% | −0.4231 | −0.4196 |
| OBS080 | 6.4762 | 6.4471 | +0.45% | +0.1304 | +0.1331 |
| OBS120 | 5.0570 | 5.0251 | +0.63% | +0.6793 | +0.6921 |

`u_η` is below 0.01 mm everywhere, as the north–south symmetry of the load
requires. That is the real validation of this case: the curvilinear path, the
driven boundary and the inverted cube2sph map together reproduce the Cartesian
answer to the accuracy sphericity allows.

**Components are in the global geocentric frame.** `BHZ` is not "up" here —
at 22°N, 125°E the radial direction has components `(-0.53, 0.76, 0.37)`, so a
purely radial 6.5 mm uplift appears as `uz = 2.4` mm. `check_typhoon.py` rotates
into the local frame before applying its thresholds; anything else reading these
seismograms must do the same.

## Fix this example needed

`xcube2sph` used to abort here with

```
H5F_open(): unable to truncate a file which is already open
cannot open file ./OUTPUT_FILES//mesh.h5
```

`Mesh::read` probed for the optional `is_inf_elem` dataset with
`HDF5File::inquire_var`, which *returns an open dataset*, and dropped the handle
— keeping `mesh.h5` open for the rest of the run. Harmless in the usual
pipeline, fatal for `xcube2sph`, which reads the mesh and then rewrites it. The
probe now goes through `HDF5File::has_var`, which closes the handle. The
`[HDF5] Before closing file: open object count = 2` line that every run used to
print is gone with it.
