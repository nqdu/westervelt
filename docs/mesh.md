# Building Meshes for WaveSem3D

## Overview

Mesh construction is driven entirely by `DATA/mesh.yaml`, read by
`MeshParams::read_mesh_file()` (`src/generate_mesh/initialize.cpp`). This is the
first stage of the pipeline run by `./bin/xmesh3D`:

1. `read_mesh_file()` — build the mesh skeleton (element corners, material id per
   element), either by internally generating a layered hexahedral grid or by
   reading a mesh exported from an external mesher.
2. `partition()` — partition elements across MPI ranks with METIS and auto-detect
   discontinuity (coupling) faces between different material types.
3. `get_mesh_structrue()`, `get_coupling_surfaces()`, `get_boundary_surfaces()`,
   `get_MPI_boundaries()`, `set_abs_parameters()` — build connectivity,
   coupling/boundary face tables, halo exchange lists, and CPML/Sponge profiles.
4. `mesh.write()` — serialize everything to `OUTPUT_FILES/DATABASES_MPI/` for the
   solver to read.

The very first key in `mesh.yaml` selects the mode:

```yaml
external: false   # true = read a mesh exported by an external mesher
                  # false = generate a layered structured grid internally
```

Everything below the `external` flag is either consumed by the internal mesh
generator ([Internal mesh generation](#internal-mesh-generation-external-false))
or ignored: for `external: true`, only `grid.scaling_length` is still read from
`mesh.yaml` ([External mesh](#external-mesh-external-true)); all the geometry is
instead taken from external mesh files placed in the run directory.

## Internal mesh generation (`external: false`)

This mode builds a structured mesh: a fixed number of elements in *x*/*y*, with
the vertical direction subdivided into *layers* bounded by user-supplied 2D
interfaces (each layer horizontally uniform but not necessarily flat), then
assigns a material tag to element index ranges. This mirrors the classical
SPECFEM-style "interfaces + layers" mesh definition.

### Grid extents and horizontal resolution

```yaml
grid:
  scaling_length: 1.0   # length used to non-dimensionalize all coordinates;
                        # if <= 0, computed automatically as the average of
                        # the domain's x/y/z half-widths
  bounds:
    x_min: -60.0
    x_max:  60.0
    y_min: -60.0
    y_max:  60.0
    z_min: -67.5        # z_max is NOT set here: it is determined by the
                        # topmost interface (see below)
  elements:
    nx: 32              # number of elements along x
    ny: 32              # number of elements along y
```

`x_min`/`x_max`/`y_min`/`y_max` fix the horizontal footprint of every layer (all
layers share the same *x*-*y* extent). `z_min` is the elevation of the mesh
floor; the mesh ceiling (`ZMAX`) is computed later from the highest interface.
All coordinates are divided by `scaling_length` once the mesh is built
(`MeshParams::create_coordinates_`), so every length quantity in the rest of the
input deck (source/receiver positions, PML thickness, etc.) is expressed in the
same non-dimensional units.

### Layers and interfaces

The vertical direction is split into *N* layers stacked from the ground up.
Layer *i* occupies the volume between interface *i* (its floor) and interface
*i+1* (its ceiling); it is meshed with `nz` elements, uniformly spaced in *z*
between the two (interpolated) interface elevations. There are always *N+1*
interfaces: an implicit flat floor at `z = z_min` (added automatically, do not
list it) plus one entry in `layers.list` per interface going upward.

```yaml
layers:
  enable_doubling: false   # mesh doubling across layers -- NOT implemented,
                           # must stay false

  # one interface per layer, ordered from the bottom of the domain upward
  list:
    - interface_file: "./DATA/mesh_files/interface_ocean_bottom.dat"
      nz: 13              # elements in z for the layer BELOW this interface
    - interface_file: "./DATA/mesh_files/interface_top.dat"
      nz: 5
```

Each entry's `interface_file` is the interface *above* that layer, and `nz` is
the element count *inside* that layer (i.e. between the previous interface, or
the floor for the first entry, and this one). With 2 entries above, the mesh has
2 layers: layer 0 from `z_min` to `interface_ocean_bottom` (13 elements), and
layer 1 from `interface_ocean_bottom` to `interface_top` (5 elements). The
elevation of the last interface in the list sets `ZMAX`.

`enable_doubling` must be `false`: element doubling across layers is not
implemented yet (`create_coordinates_` and `find_abs_elements_` abort with an
explicit message if `use_doubling_layer` ends up true, which only happens when
this flag is true *and* more than one layer is defined).

#### Interface file format

A plain-text file describing a bilinearly interpolated 2D surface *z(x,y)* on a
regular control grid:

```text
xmin xmax ymin ymax
nx ny
z(0,0)
z(0,1)
...
z(0,nx-1)
z(1,0)
...
z(ny-1,nx-1)
```

The first line gives the horizontal extent of the control grid (independent of
the main mesh's `grid.bounds`, but it must cover it — `Interface::interpolate`
performs bilinear interpolation and will extrapolate/clip if a query point falls
outside `[xmin,xmax]` × `[ymin,ymax]`, so in practice make it match or exceed
the mesh bounds). The second line gives the control grid size `nx ny`. The
remaining `nx*ny` lines list *z* values row-major in *y* then *x* (i.e. outer
loop over *y*, inner loop over *x*), one value per line. A flat interface is
simply a 2×2 grid with a constant *z*:

```text
-100.0 100.0 -100.0 100.0
2 2
-18.75
-18.75
-18.75
-18.75
```

Non-flat interfaces (e.g. bathymetry) can use a finer control grid; see
[Mesh helpers](example.md#mesh-helpers) for a script that writes one.

### Materials and domain assignment

```yaml
materials:
  - type: 0   # material tag 0 -> physics type 0
  - type: 1   # material tag 1 -> physics type 1
```

Each entry declares one *material tag* (its position in the list, 0, 1, 2, …)
and maps it to a physics type:

| `type` | physics            |
|:------:|:-------------------|
| 0      | acoustic (fluid)   |
| 1      | elastic (solid)    |
| 2      | poroelastic        |
| 3      | heat               |

(see `IO::PHYSICS_NAMES` / `MaterialType` for the authoritative list). A mesh may
mix multiple physics types, e.g. an elastic seabed under an acoustic water
column; the acoustic-elastic coupling surface between them is then detected automatically
during partitioning (any face shared by two elements whose material *types*
differ becomes a coupling face — no explicit interface list is needed for this).

`domain` assigns a material tag to element index ranges, using *element* indices
(not physical coordinates) in the structured grid described in
[Layers and interfaces](#layers-and-interfaces): `x`/`y` run over the horizontal
element indices `[0, nx-1]`/`[0, ny-1]`, and `z` runs over the *global* vertical
element index across all layers stacked bottom to top (so layer 1 starts right
after the last element of layer 0):

```yaml
domain:
  - material_tag: 1
    index_range:
      x: [0, 31]
      y: [0, 31]
      z: [0, 12]     # layer 0 (13 elements, indices 0..12) -> solid
  - material_tag: 0
    index_range:
      x: [0, 31]
      y: [0, 31]
      z: [13, 17]    # layer 1 (5 elements, indices 13..17) -> fluid
```

Every element must be covered by exactly one region; `MeshParams` checks that the
total element count implied by all `domain` entries matches `nelmnts` and aborts
otherwise. Regions may be finer than whole layers (e.g. to carve out a lens of
different material within one layer) as long as they tile the mesh exactly once.

### Absorbing boundaries

```yaml
boundaries:
  abc_type: "PML"       # "PML", "Sponge", or "None"
  abs_thickness:
    x: [2, 2]           # [nelem at x_min side, nelem at x_max side]
    y: [2, 2]
    z: [2, 0]           # e.g. no absorbing layer at the free surface (z max)
```

`abs_thickness` gives, per side, how many rows of *elements* adjacent to that
boundary are flagged absorbing (`is_abs_xmin`, … in `find_abs_elements_`); set a
side to `0` to leave it as a natural/free boundary (typically `z` at the top, for
a free surface). `abc_type: "None"` disables absorbing layers everywhere
regardless of the thicknesses given (all `is_abs*` flags are forced false). PML
gives CPML damping (frequency-dependent, needs `PhysicsHalo`-consistent
per-material `vpmax`, see `docs/CPML.pdf`); Sponge gives simple exponential
damping with no memory variables.

The PML frequency shift is configured by `materials.pml.f0` in
`DATA/config.yaml`, independently of `materials.sponge.f0`. After frequency
rescaling, the PML uses `alpha_max = pi * f0` and decreases the shift toward
the outer boundary. Regenerate the material database with `xgen_database`
after changing this parameter; editing the solver configuration alone does
not update the stored PML coefficients.

#### PML compatibility at coupling surfaces

With PML enabled, **both elements adjacent to every coupling face must have
the same PML membership**: either both are PML elements or both are outside
PML. This requirement applies to all coupling surfaces, including
acoustic–elastic and acoustic–poroelastic interfaces, in both internally
generated and externally supplied meshes. It does not require the two
materials to have identical properties or PML coefficients.

Extend material interfaces consistently through the absorbing layer. For
example, a water–solid interface may continue through a lateral PML with both
adjacent elements marked PML. A PML entrance coinciding with that interface,
with only the water or only the solid element marked PML, is unsupported.
Adjust the absorbing-layer thickness or the interface layout to avoid such
faces; for external meshes, also check the absorbing-element assignments.

`MeshParams::get_coupling_surfaces()` in
`src/generate_mesh/get_discon.cpp` checks this condition during `xmesh3D` and
aborts on a violation, reporting the material types, MPI rank, discontinuity
index, global element IDs, and each element's PML membership. This check
applies only to PML, not Sponge or disabled absorbing layers.

### Discontinuities and free surface (internal mode only)

The mesh generator automatically tags the outward faces of the outermost layer
(top/bottom/all four sides) as `"free"` surface faces (`find_free_surface_`,
gated by the same `NESIDE` used for the absorbing thickness: a side with zero
absorbing elements gets a `free` boundary there instead). Material-type
discontinuities (acoustic/elastic coupling, etc.) are detected independently
during `partition()` from element adjacency + differing material type, not from
the YAML.

Two further surfaces are configured through `physical_groups`, a map of named
groups, each with its own `enabled` switch and settings:

```yaml
physical_groups:
  discontinuity:
    enabled: true
    location:            # elements from each edge of the mesh to the box
      x: [4, 4]
      y: [4, 4]
      z: [4, 4]
    extrapolation: false
  prescribed_free_surface:
    enabled: false
```

A group that is missing is simply off, so `physical_groups` may be omitted
entirely.

`discontinuity` builds the `"discontinuity"` surface
(`find_discontinuity_surface_`) as the outer boundary of the element box
`[x0, nx - x1) × [y0, ny - y1) × [z0, nz - z1)`, so `location` counts elements
from each edge of the mesh inwards. A face is stored as the (element, side) pair
that owns it and normals always point out of the owning element, which fixes the
two modes: with `extrapolation: false` the faces belong to the elements *inside*
the box and the normals point outwards (with `x: [4, 4]`, the box's left plane is
element 4's xmin face); with `extrapolation: true` the same planes are named
through the neighbouring elements *outside* the box, whose outward normals point
back into it (that same plane becomes element 3's xmax face). Faces the free
surface already owns are dropped in both modes, so the two surfaces never overlap
— which is why this runs after `find_free_surface_`.

`prescribed_free_surface` stops the free surface from being a natural boundary
condition: in `get_boundary_surfaces` its solid faces become the surface
`"neumann_traction"` (a prescribed traction) and its acoustic faces
`"dirichlet_pressure"` (a prescribed pressure), and `"free"` itself is dropped so
no face is claimed twice. Faces of any other physics stay on `"free"`.

All three surfaces are driven ones, so they need the per-step field files of
[Boundary field files](#boundary-field-files-dirichlet-neumann-discontinuity) at
run time — named after the surface, e.g.
`BC_FIELD/neumann_traction_el.bin.rank.<id>` and
`BC_FIELD/dirichlet_pressure_ac.bin.rank.<id>`.
[Which faces belong to a rank and a physics](#which-faces-belong-to-a-rank-and-a-physics)
shows how to pull each rank's faces out of `mesh.h5` to build them.
[Examples with boundary fields](example.md#examples-with-boundary-fields) has a
worked case, a free surface driven by a tropical cyclone.

## External mesh (`external: true`)

Use this mode to import a mesh built by an external mesher/generator (e.g. Gmsh,
or a custom Python script) as a set of hexahedral elements. Only
`grid.scaling_length` is still read from `mesh.yaml`
(`MeshParams::read_external_mesh`); everything else is provided via plain-text
files that `xmesh3D` reads from the `MESH/` directory of its working directory,
beside `DATA/` and `OUTPUT_FILES/` (`IO::EXTERNAL_MESH_DIR`). All are read only
on rank 0 in serial fashion, so there is no need to pre-partition them.

```yaml
external: true
grid:
  scaling_length: 1.0   # or <= 0 to auto-compute from the mesh's own extent
```

A case directory then looks like:

```text
DATA/            mesh.yaml, config.yaml, models, sources, receivers
MESH/            external_mesh.dat, external_material.dat, and the optional
                 external_abs.dat, external_boundary_groups.dat and the
                 surface files it lists
OUTPUT_FILES/    written by xmesh3D and the later stages
```

The mesh generators in `tools/wsem/` (`global_mesh.py`, `global_mesh_cube.py`,
`specfem_globe_mesh.py`) write to `MESH/` by default (`--out`). Keep every
`external_*.dat` in `MESH/`: one left in the working directory instead stops the
run with a message to move it.

### `external_mesh.dat` (required)

Element corner geometry and connectivity:

```text
nelmnts npts
x_0 y_0 z_0
x_1 y_1 z_1
...
x_{npts-1} y_{npts-1} z_{npts-1}
<8 (or 27, quadratic) point ids for element 0, GMSH hex ordering>
<... for element 1>
...
<... for element nelmnts-1>
```

Line 1: total element count and total (possibly shared) point count. Next `npts`
lines: the point coordinates (in physical units — rescaled by `scaling_length` at
the end of loading). Remaining `nelmnts` lines: for each element, the 0-based
indices (into the point list above) of its corner control points, in **GMSH
hexahedron ordering**. Internally these are remapped to this code's own anchor
ordering via a fixed lookup table (`HEX_GMSH_TABLE` in
`src/generate_mesh/hex_gmsh_table.hpp`), which also supports 27-node
(quadratic) hexahedra in a build configured with `-DWSEM_USE_LINEAR_ELEMENT=OFF`
(or `-DWSEM_USE_CURVSYS=ON`, which implies it). The 27-node order is GMSH's too (corners, mid-edge nodes by corner
pair, face centres, volume centre), which is not the VTK triquadratic order. Coincident corner points shared between elements should reuse the same
point index — that is how element adjacency (and hence coupling/MPI faces) is
discovered.

### `external_material.dat` (required)

```text
nmaterial
type_0
type_1
...
type_{nmaterial-1}
matid_0 0
matid_1 1
...
matid_{nelmnts-1} (nelmnts-1)
```

First the number of material tags and one physics `type` per tag (same
0=acoustic/1=elastic/2=poroelastic/3=heat convention as
[Materials and domain assignment](#materials-and-domain-assignment)). Then one
line per element, in element order: its material tag followed by its own element
index (the second column is a redundant self-check — `read_external_mesh` aborts
if it does not match the running element counter, so this file's elements must be
listed 0, 1, …, `nelmnts`-1 in order).

### `external_abs.dat` (optional)

Omit this file entirely to disable absorbing layers (`ABS_TYPE = 0`, a message is
printed and the run proceeds with natural boundaries everywhere). If present:

```text
abc_type nelmnts_abs
ielem flag_xmin flag_xmax flag_ymin flag_ymax flag_zmin flag_zmax
...
```

`abc_type` is `1` for Sponge or `2` for PML (any other value aborts).
`nelmnts_abs` is how many of the following lines there are; each gives a global
element index and, per side, a nonzero flag if that element abuts the absorbing
layer on that side (an element can have several flags set, e.g. a corner
element). Elements not listed are left non-absorbing.

For PML, these assignments must satisfy the
[coupling-surface compatibility requirement](#pml-compatibility-at-coupling-surfaces).

### `external_boundary_groups.dat` and the boundary surface files (optional)

Boundary surfaces are *not* auto-discovered: `xmesh3D` loads exactly the files
you list in `external_boundary_groups.dat`, one file name per line. The names
are bare (no directory) and are looked up in `MESH/`, like the group file
itself. Blank lines
and everything after a `#` are ignored, and a leading count line (as used by the
other external files) is accepted but not required:

```text
# every boundary surface of this mesh
external_free_surface.dat
external_dirichlet_surface.dat
external_dirichlet_top_surface.dat
external_neumann_side_surface.dat
```

Every listed file must be named `external_<kind>_surface.dat` or
`external_<kind>_<tag>_surface.dat`, where `<kind>` is one of
`IO::VALID_BC_NAMES` (currently `free`, `fixed`, `discontinuity`, `dirichlet`,
`neumann`, `robin`). The part between `external_` and `_surface.dat` becomes the
**surface name**, so `external_dirichlet_top_surface.dat` registers the surface
`dirichlet_top`. The `<tag>` is free-form and is what lets one mesh carry several
surfaces of the same kind: the solver's `BCManager` treats `<kind>` and every
`<kind>_*` as separate boundary conditions of that kind, each with its own field
file ([Boundary field files](#boundary-field-files-dirichlet-neumann-discontinuity)).
A listed file that is missing, misnamed, of an unknown kind, or claiming a
surface name already taken aborts the run.

Omitting `external_boundary_groups.dat` is legal and simply means the mesh has no
boundary surface (a message is printed). Note that a file merely sitting in
`MESH/` is never picked up on its own — if a surface is not listed in
the group file, it does not exist as far as the mesher is concerned.

Each surface file itself holds the faces of that surface:

```text
nsurface
ielem_0 iside_0
ielem_1 iside_1
...
```

`ielem` is a global element index (`0 <= ielem < nelmnts`) and `iside` is the
local face index of that element on the boundary (0..5, in the same
xmin/xmax/ymin/ymax/zmin/zmax face-numbering convention used internally, see
`find_face_side` / `detail::find_surface_index_ranges`). Both are range-checked
while reading.

#### Keep the surfaces disjoint

Nothing checks this for you, and the consequence differs by kind, so it is worth
stating plainly: **a face `(ielem, iside)` should appear on at most one boundary
surface**. Every surface is applied independently, in the order the solver sorts
their names, so a face listed twice is applied twice:

- `neumann` and `discontinuity` *accumulate* into the force vector
  (`apply_traction_bc`, `apply_discontinuity_bc`). A face carried by two such
  surfaces contributes its surface integral twice, i.e. the load is silently
  doubled — no error, just a wrong answer.
- `dirichlet` *assigns* (`apply_dirichlet_bc`), so overlapping surfaces do not
  double, but the one applied last wins. Since the solver walks the surfaces in
  sorted name order, the winner is decided by the alphabetical order of the tags,
  which is not a good thing to depend on.
- `fixed` (and `free` in a fluid) clamps nodes to zero and runs *after*
  `dirichlet`, so a node on both a `fixed` and a `dirichlet` surface ends up
  zeroed and the prescribed value is lost.

The rule is about duplicated *faces*, not shared nodes: two surfaces that merely
meet along an edge are fine, because the GLL points on that edge belong to both
faces and summing their surface-integral contributions there is ordinary
assembly, not double counting. Overlapping `dirichlet` surfaces are the exception
— they share the edge nodes too, and if they prescribe different values on them,
one silently overwrites the other. Where two kinds must meet (a `dirichlet` strip
next to a `fixed` one, say), split the faces between them rather than letting the
surfaces overlap.

### Boundary field files (`dirichlet`, `neumann`, `discontinuity`)

`free` and `fixed` surfaces need nothing beyond the geometry above. The three
*driven* kinds — `dirichlet`, `neumann` and `discontinuity` — also read a time
series per face, which the solver expects in `BC_FIELD/` at run time
(`IO::BCFIELD_DIR`), one file per surface *and* physics:

```text
BC_FIELD/<surface_name>_<physics>.bin.rank.<mpi_rank>
```

`<surface_name>` is the name derived above (e.g. `dirichlet_top`) and
`<physics>` is `ac`, `el`, `poro` or `heat`. Each rank reads its own file, so the
files depend on the partition and must be regenerated whenever `NPROC` changes. A
rank owning no face of a surface needs no file at all.

A file is a sequence of **records, back to back, in time order**, one per step
under Newmark and one per stage under RK (`nstages` = 1 unless
`simulation.time_scheme` is `RK`, see below). One record is everything the surface
needs at one time,

```text
nfaces_local * NGLLSF * ncomp * nfield
```

reals, the fields stored one after another: `[u][v][a]` for `dirichlet`
(`nfield` = 3), `[traction]` for `neumann` (`nfield` = 1), `[u][a][traction]` for
`discontinuity` (`nfield` = 3). A run of `nstep` steps reads `nstep * nstages`
records, so a file written for it alone is

```text
nstep * nstages * nfaces_local * NGLLSF * ncomp * nfield * sizeof(Real)
```

bytes. A file may also be longer than the run. A job of a split run (see
[Long runs in several jobs](example.md#long-runs-in-several-jobs)) reads only its own
records, `it_begin * nstages` up to `(it_begin + nstep) * nstages - 1`, so the files
of a split run are written once for its total length. `BCManager` checks at start-up
that the file holds a whole number of records and at least
`(it_begin + nstep) * nstages` of them, and aborts with both counts if not. That
catches a stale `nstep`, a file written for another time scheme, or a partition the
files were not regenerated for. It cannot catch a file written for another `dt`,
`gamma` or `t0`.

#### Time axis of the records

`it` below is the **global** step, `it_begin` plus the job's local step, and `t0` is the
start time of the run: the physical `header/t0` of the seismograms of a straight
run or of the first job of a split one (job `k` writes `t0 + it_begin * dt`). It is the
earliest start of the point sources (`-1.5/f0 + timeshift`, or `-1.2/f0 + timeshift`
for a Ricker wavelet, minimised over the sources). It is 0 for a run without point
sources, such as the typhoon examples, and for an external source time function
(`source.use_external_stf`). Step `it` ends at `t0 + it * dt`, the time of
seismogram sample `it`.

Record `it * nstages + istage` holds the fields at the *end* of stage `istage` of
step `it`:

```text
t = t0 + (it - 1) * dt + gamma[istage + 1] * dt,    gamma[nstages] = 1
```

- **Newmark** (`nstages` = 1): record `it` is at `t0 + it * dt`.
- **RK**: the records of step `it` are at `gamma[1], …, gamma[nstages-1]` and 1 of
  the way from `t0 + (it - 1) * dt` to `t0 + it * dt`, so the last stage lands on the
  sample time. The first step's records (`it` = 0) are at
  `t0 - dt + gamma[1] * dt, …, t0 - dt + gamma[nstages-1] * dt, t0`.

The state before the first step is at `t0 - dt`, `gamma[0]` = 0, and it is the rest
state, so the fields there have to be zero; they have no record, under either scheme.
Records start just after `t0 - dt` and end at `t0 + (it_begin + nstep - 1) * dt`.

The solver loads a record at the top of its stage. Each RK stage first advances the
state with the right-hand side of the previous evaluation, which reaches the
record's time, then imposes `u` and `v` and evaluates the forces there, using `a`,
`traction` and the discontinuity fields. So after a step the displacement, velocity
and acceleration (and the pressure) are all at the sample's time. A job starting at
`it_begin > 0` does not need the record before its window: under RK, the loads the
previous job evaluated last are part of the right-hand side the restart file
restores.

`nstages` and `gamma` are `simulation.RK.stages` and `simulation.RK.gamma` in
`config.yaml`. `gamma[0]` has to be 0, or the solver aborts when it opens a boundary
file. For reference, the standard choice is the optimized 6-stage, 4th-order low-storage
LDDRK of `docs/theory/CPML.pdf` Table 1. Its `ci` column is what `config.yaml` calls
`gamma`, the stage time nodes; the table's own `γi` column is not used here.

```yaml
RK:
  stages: 6
  alpha: [0.0, -0.737101392796, -1.634740794341, -0.744739003780, -1.469897351522, -2.813971388035]
  beta:  [0.032918605146, 0.823256998200, 0.381530948900, 0.200092213184, 1.718581042715, 0.27]
  gamma: [0.0, 0.032918605146, 0.249351723343, 0.466911705055, 0.582030414044, 0.847252983783]
```

With these, record `it * 6 + istage` is at `t0 + (it + s) * dt`, where `s` is:

| `istage` | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `s` = `gamma[istage+1] - 1` | -0.967081394854 | -0.750648276657 | -0.533088294945 | -0.417969585956 | -0.152747016217 | 0 |

So a generator writes, in this order (`nstep` the total length of a split run),

```text
gamma_ext = gamma + [1]                                  # gamma[nstages] = 1
for it in 0 .. nstep-1:                                  # global step
    for istage in 0 .. nstages-1:
        t = t0 + (it - 1) * dt + gamma_ext[istage + 1] * dt
        write the record of the fields at t
```

with `nstages` = 1 and `gamma_ext` = `[0, 1]` for Newmark, which gives `t0 + it * dt`.

[Examples with boundary fields](example.md#examples-with-boundary-fields) lists
which example generators write which layout.

`simulation.boundary_conditions.nt_dump` (`config.yaml`) does *not* enter that
formula. It is purely an I/O device: the reader (`WavefieldIO`) fetches
`nt_dump` steps (`nt_dump * nstages` records) at a time on a background thread so the transfer overlaps with
compute, and the last batch is simply short when `nstep` is not a multiple of it.
Nothing about the file on disk is blocked or padded, so whoever generates these
files can ignore `nt_dump` entirely — and changing it later does not invalidate
them. Raising it trades memory (one buffered batch per surface) for fewer, larger
reads.

### Which faces belong to a rank and a physics

To write those files you need, for each rank, the list of faces that rank owns on
a given surface *and* in a given physics — in the order the solver will read
them. All of it is in the mesher's output, `OUTPUT_FILES/mesh.h5`, under the
surface's own group:

```text
boundary_surfaces/<surface_name>/
    nfaces      (nproc,)                  faces owned by each rank
    face_ptr    (nproc*(NPHYS+1),)        per rank: CSR range of each physics
    face_ielem  (sum(nfaces),)            element index of each face
    gll_nodes   (sum(nfaces), NGLLSF)     element-local GLL index of each face point
    jacoSFw     (sum(nfaces), NGLLSF)     surface Jacobian * quadrature weight
    norm        (sum(nfaces), NGLLSF, 3)  outward unit normal
```

Every dataset is the per-rank arrays concatenated along the first axis, so rank
*r*'s faces start at `sum(nfaces[:r])`. `NPHYS` is `MaterialType::SIZE` = 4 and
the physics index is the position in `IO::PHYSICS_SUFFIX`: `0 = ac`, `1 = el`,
`2 = poro`, `3 = heat`.

Two facts make this work. First, the faces of each surface are stored already
sorted by (physics, element index) — the mesher calls `BoundaryFaces::sort`
before writing, and the solver applies the same sort after reading — so the file
order *is* the order in which `BCManager` walks the faces, i.e. the order of the
records you write. Second, `face_ptr` is the CSR index of that sorted array:
within rank *r*, the faces of physics *p* are `[face_ptr[p], face_ptr[p+1])`,
exactly the `face_start`/`nfaces` pair `BCManager::initialize` takes. A physics
with no face on that surface gets an empty range, and a surface that lies
entirely in another physics simply yields `nfaces = 0` for this one — that rank
then needs no file at all.

The number of faces you get from this slice is precisely the `nfaces_local` of
[Boundary field files](#boundary-field-files-dirichlet-neumann-discontinuity).
Putting it together (the field values are usually evaluated at the GLL points, so
the snippet also resolves their coordinates through `connectivity` and
`globcoord`):

```python
import h5py, numpy as np

NGLLSF, NPHYS = 25, 4          # NGLL^2 for NGLL=5, and MaterialType::SIZE
PHYS = {"ac": 0, "el": 1, "poro": 2, "heat": 3}

f     = h5py.File("OUTPUT_FILES/mesh.h5", "r")
nproc = f.attrs["nprocs"][0]

# per-rank sizes: every dataset is the ranks' arrays concatenated along axis 0
nelmnts = f["nelmnts"][:]                       # (nproc,)
ndof    = f["ndof"][:]                          # (nproc,)
elem_o, dof_o = np.cumsum([0, *nelmnts]), np.cumsum([0, *ndof])

def faces_of(surface, rank, physics):
    g   = f["boundary_surfaces/" + surface]
    nf  = g["nfaces"][:]                        # (nproc,)
    off = np.cumsum([0, *nf])[rank]             # start of this rank's faces
    fp  = g["face_ptr"][rank*(NPHYS+1):(rank+1)*(NPHYS+1)]
    p   = PHYS[physics]
    sl  = slice(off + fp[p], off + fp[p+1])     # this rank + this physics
    return g["face_ielem"][sl], g["gll_nodes"][sl], fp[p+1] - fp[p]

def coords(rank, ielem, gll_nodes):
    conn = f["connectivity"][elem_o[rank]:elem_o[rank+1]]   # (nelmnts, NGLLEM)
    xyz  = f["globcoord"][dof_o[rank]:dof_o[rank+1]]        # (ndof, 3), scaled
    ig   = conn[ielem[:, None], gll_nodes]                  # (nfaces, NGLLSF)
    return xyz[ig]                                          # (nfaces, NGLLSF, 3)

for rank in range(nproc):
    ielem, gll, nfaces_local = faces_of("dirichlet_top", rank, "el")
    xyz = coords(rank, ielem, gll)               # where to evaluate the field
    # ... build u/v/a of shape (nstep, nfaces_local, NGLLSF, ncomp) here ...
    # and write them to BC_FIELD/dirichlet_top_el.bin.rank.%05d % rank
```

Within one record the face axis is the slice order above and the point axis is
the `gll_nodes` order (both C-contiguous, points varying fastest), which is the
same indexing `bc_field(iface, igll2, icomp)` the kernels use. Note `globcoord`
in `mesh.h5` is in physical units (already multiplied by `SCALE_LENGTH`), and
that these slices depend on the partition — rerunning `xmesh3D` with a different
`NPROC` reshuffles both which rank owns a face and the order within a rank, so
the field files must be regenerated with it.

One element may well carry several faces of the same surface — a corner element
of a closed box carries three. The sort key is (physics, element index) only, so
those faces are a tie; the sort is stable (`BoundaryFaces::sort`), which makes the
tie resolve to the order they already have in `mesh.h5`. Reading the datasets in
file order, as above, therefore gives the solver's order in every case.

### Coupling surfaces

Coupling faces between different physics domains (e.g. acoustic-elastic) do *not*
need an external file: exactly as in internal mode, they are auto-detected during
`partition()` from element face adjacency combined with the per-element material
*type* read from `external_material.dat` — any face shared by two elements of
different physics type becomes a coupling face.

## Building the material database

Once a mesh exists, `xgen_database` turns it into a material database: it reads
`DATA/config.yaml`, interpolates one tomography file per material tag onto the
GLL points of the elements carrying that tag, non-dimensionalises the result,
derives the attenuation arrays, and writes everything to
`OUTPUT_FILES/database.h5`. Nothing here depends on which mesh mode was used.

### Assigning materials to material tags

```yaml
materials:
  domain:
    - tag: 0
      fileorstr: "./tomo_files/tomo_1layer_water.xyz"
      type: "tomo"                                   # a tomography file
    - tag: 1
      fileorstr: "1 0 2720 5800 3460"
      type: "str"                                    # a constant material
```

`tag` is the material tag of
[Materials and domain assignment](#materials-and-domain-assignment). Every tag
present in the mesh must appear exactly once, or `MaterialDatabase::build`
aborts. Both keys are required on every entry: `fileorstr` gives the model, and
`type` says which of the two forms it is written in.

`fileorstr` takes either form:

- a **path** to a tomography file ([Tomography file format](#tomography-file-format)),
  resolved relative to `DATA/`; or
- a **property string** that sets one constant material over every element
  carrying this tag, so a uniform layer needs no file at all.

The property string is the tomography file's tag line followed by the per-point
property list, with the `x y z` columns dropped:

```text
tag_mat tag_att p1 p2 ...
```

with the same meaning as in [Tomography file format](#tomography-file-format), so
the property order matches the corresponding file layout exactly:

| `tag_mat` | material    | properties                    |
|:---------:|:------------|:------------------------------|
| 0         | acoustic    | `rho vp`                      |
| 1         | isotropic   | `rho vp vs`                   |
| 2         | anisotropic | `rho c11 … c66` (21 moduli)   |

and `tag_att = 1` appends `Qk` for the acoustic case, or `Qk Qmu` for the other
two. So `"1 1 2720 5800 3460 60 40"` is an isotropic solid with $Q_\kappa = 60$,
$Q_\mu = 40$. A wrong property count is reported with the layout it expected.

The two forms are equivalent downstream: a property string is expanded internally
into a 2×2×2 tomography grid whose eight corners carry the same values, which the
trilinear interpolation then reproduces exactly at every point. A model given
inline therefore produces a bit-identical database to the equivalent one-value
file.

Two notes on the inline form:

- `tag_mat = 3` is a heat model, not a mechanical one, and is rejected here
  whichever form it is given in. Heat properties belong to the entry's `heat` key
  below.
- `tag_mat = 2` is verbose inline: 21 elastic moduli on one line. Anisotropic
  regions are usually better given as a file.

#### The `type` key

`type` is required on every entry, and states which form `fileorstr` is written
in rather than leaving it to be worked out. Its value is case-insensitive, and
each form has several accepted spellings:

| form             | accepted values                                                  |
|:-----------------|:-----------------------------------------------------------------|
| tomography file  | `tomo`, `tomography`, `file`, `path`                             |
| property string  | `str`, `string`, `const`, `constant`, `property`, `props`        |
| infer from shape | `auto`                                                           |

`"auto"` recovers the shape-based rule: three or more whitespace-separated tokens
whose first two are integers is read as a property string, anything else as a
path — a filename such as `0.txt` is a single token, so it is never mistaken for
one. The rule is reliable, but naming the form is clearer at the point of use,
which is why the key is not optional.

A missing `type`, an unrecognised value, and an entry whose `type` contradicts
its content are all rejected, naming the tag they came from: `type: "str"` on a
path reports that the entry is not a property string, and `type: "tomo"` on a
property string reports that no such file can be opened.

#### The `heat` key

Every region the heat operator runs over states its own heat model, through a
second pair of keys with exactly the same two forms:

```yaml
materials:
  domain:
    - tag: 0
      fileorstr: "1 0 2700 5800 3400"
      type: "str"
      heat: "3 0 1.0 12500.0 3.0e-5"   # rhocv k alpha
      heat_type: "str"
    - tag: 1
      fileorstr: "./tomo_files/crust.xyz"
      type: "tomo"
      heat: "./tomo_files/crust_heat.xyz"
      heat_type: "tomo"
heat:
  materials: ["solid"]
```

A heat model is `tag_mat = 3`, and its second header field is not attenuation but
`aniso_k`, the conductivity anisotropy flag:

| `aniso_k` | properties              |
|:---------:|:------------------------|
| 0         | `rhocv k alpha`         |
| 1         | `rhocv kx ky kz alpha`  |

`rhocv` is the volumetric heat capacity $\rho c_v$ given directly, not as $\rho$
and $c_v$ separately: when heat is used as a smoothing operator it is a
fictitious weight, so inheriting the mechanical $\rho$ would be wrong
(`rhocv` = 1, $k = \sigma^2/2$ gives a Gaussian of width $\sigma$).

`alpha` is the linear thermal expansion coefficient $\alpha$ (1/K), which sets
the thermoelastic coupling $\gamma = 3\kappa\alpha$ of the TASI solver, with
$\kappa$ the bulk modulus of the region's mechanical model. It comes last so its
column does not move when `aniso_k` changes the conductivity's width. A pure heat
or smoothing run never reads it, but the column is still required — one layout
per `aniso_k` — so give 0 when it does not apply. A file one column short is
rejected by name rather than read with every row shifted.

The keys are required on exactly the regions `heat.materials` selects, and
`heat_type` is required whenever `heat` is present. A selected region without
them is an error naming the tag, as is a mechanical model given to `heat` or a
heat model given to `fileorstr` — the two tag sets are disjoint, so neither can
stand in for the other.

Note that the selection is by *material*, not by tag: with
`materials: ["solid"]`, every solid tag needs its own `heat` key. That is
deliberate — regions of one material may well differ in $\rho c_v$ and $k$, so
there is nothing global to fall back on.

### Tomography file format

The files are plain ASCII on a regular Cartesian grid. Three header lines are
followed by one line per grid point, varying *z* fastest:

```text
xmin xmax ymin ymax zmin zmax
nx ny nz
tag_mat tag_att
x y z  <parameters...>
...
```

`tag_mat` selects how the remaining columns are read, and `tag_att` is 1 when the
file carries quality factors:

| `tag_mat` | model               | columns after `x y z`         | with `tag_att = 1`  |
|:---------:|:--------------------|:------------------------------|:--------------------|
| 0         | acoustic            | `rho vp`                      | + `Qkappa`          |
| 1         | isotropic elastic   | `rho vp vs`                   | + `Qkappa Qmu`      |
| 2         | anisotropic elastic | `rho` + 21 $c_{ij}$           | + `Qkappa Qmu`      |

An acoustic model (`tag_mat = 0`) may carry two more columns at the end of
either layout, `rho vp [Qkappa] alpha0 beta`, read whenever they are present
(the column count of the first row decides, and any other count is an error):

- `alpha0` — the attenuation $\alpha(\omega_0)$ in 1/length at `freq_ref`, of
  the power-law fluid (`materials.attenuation.fluid.model: power_law`, see
  [Power-law fluid](#power-law-fluid)). It is required there and ignored
  otherwise. Under the power law `vp` is the phase speed $c_0 = c_p(\omega_0)$
  and `Qkappa` is not used (give any value, e.g. 9999); the database then holds
  the $Q^{-1}(\omega_0)$ the restored model implies in its place.
- `beta` — the dimensionless nonlinearity coefficient $\beta = 1 + B/2A$ of the
  Westervelt equation, 0 for a linear fluid. Stored as is; no solver uses it yet.

Without the pair a fluid is linear and has $\alpha_0 = 0$, so every existing
model reads exactly as before. A 1-D radial profile has no such columns and
cannot describe a power-law fluid.

`tag_mat = 3` is a heat model and reads the same way, with `aniso_k` in place of
`tag_att` ([The `heat` key](#the-heat-key)); it is given to a domain entry's
`heat` key rather than its `fileorstr`.

`tag_mat` must be consistent with the physics type the tag was given in
`mesh.yaml`: 0 for acoustic, 1 or 2 for elastic. Values are trilinearly
interpolated and clamped to the range present in the file, so a point outside the
tomography box takes the nearest edge value rather than extrapolating.

Attenuation is enabled for the run only if *every* tomography file sets
`tag_att = 1`; a single file without it disables attenuation globally. Elements
of an attenuating material that fall outside their tomography box are given
$Q = 9999$ (effectively elastic).

### Non-dimensionalisation

```yaml
scaling:
  density: 1.     # SCALE_RHO
  modulus: 1.     # SCALE_MODULUS
  force: 1.0      # SCALE_FORCE
```

Material properties are divided by these factors on the way in, so the solver
works in non-dimensional units. Use unit values to keep the tomography units
(typically g/cm³ and km/s) throughout.

### Attenuation

Anelasticity is represented by $N$ standard linear solids (SLS), following
Section 6.5 of `docs/CPML.pdf`. The quantities the solver needs are the
relaxation frequencies $\omega_p$ and the anelastic coefficients $\tau_p$;
because $\tau_p \propto Q^{-1}$ to leading order, a single *reference* model
$\{\tau'_p, \omega_p\}$ fitted at $Q = 1$ is stored once and rescaled per grid
point, so no optimisation runs per point.

Solid and fluid are configured independently and keep their own reference model —
including a *different* number of mechanisms if wanted:

```yaml
materials:
  attenuation:
    freq_ref: 1.        # omega_0: frequency the tomography moduli refer to

    user_att: false     # false -> fit automatically; true -> read the lists
    solid:
      nsls: 5
    fluid:
      nsls: 3
```

**`freq_ref`** — the frequency, in Hz, at which the moduli in the tomography
files are defined ($\omega_0$ in eq. (6.37) of `CPML.pdf`). It is used on both
paths to convert $M(\omega_0)$ into the relaxed modulus $M_R$ the viscoelastic
stress is written in terms of, and so accounts for physical dispersion. 1 Hz is
the usual convention for seismic velocity models.

**`user_att: false`** — the reference model is fitted automatically. The
absorption band is derived from the mesh: it ends at the shortest period the mesh
resolves and extends downwards by as many decades as `nsls` mechanisms can cover
(table below). `freq_range` is *not* read on this path.

**`user_att: true`** — the coefficients are taken verbatim from the configuration
and no fit is performed; see below.

| `nsls` | band covered (decades) |
|:------:|:----------------------:|
| 1      | 0.00                   |
| 2      | 0.75                   |
| 3      | 1.75                   |
| 4      | 2.25                   |
| 5      | 2.85                   |

Bandwidth $N$ mechanisms reproduce constant $Q$ over at roughly percent accuracy.
Beyond 5, a further 0.7 decades is assumed per mechanism. Stretching a given
`nsls` over a wider band degrades the fit at the band edges first.

#### The solid and the fluid fit different quantities

This is the single most important thing to know before writing `w_sls` /
`tau_sls` by hand: the two materials use the *same keys* for coefficients of
*different* functional forms, and the lists are not interchangeable.

**`solid`** fits the complex **modulus** $M(\omega)$, Section 6 of `CPML.pdf`.
With $x_p = \omega/\omega_p$,

$$
\frac{M(\omega)}{M_R} = 1 + \sum_p \tau_p \frac{i x_p}{1 + i x_p},
\qquad
Q^{-1}(\omega) = \frac{\operatorname{Im} M}{\operatorname{Re} M}
  = \frac{\sum_p \tau_p x_p/(1+x_p^2)}{1 + \sum_p \tau_p x_p^2/(1+x_p^2)} .
$$

$M$ *rises* across the absorption band, from the relaxed $M_R$ to
$M_R(1 + \sum_p \tau_p)$.

**`fluid`** fits the **compliance** $J = M^{-1}$, Section 7 of `CPML.pdf`
(eqs. (7.5)–(7.8)). The viscoacoustic equation is divided by $M$ so that the
material property multiplies a zeroth-order (mass) term and no derivative of it
is ever taken — which is what lets $J$ be discontinuous across material
interfaces without smoothing. With $y_p = \omega/\omega_p$ and the coefficients
written $a_p$ in that section,

$$
\frac{J(\omega)}{J_R} = 1 - \sum_p a_p \frac{i y_p}{1 + i y_p},
\qquad
Q^{-1}(\omega) = \frac{-\operatorname{Im} J}{\operatorname{Re} J}
  = \frac{\sum_p a_p y_p/(1+y_p^2)}{1 - \sum_p a_p y_p^2/(1+y_p^2)} .
$$

$J$ *falls* across the band, from the relaxed $J_R$ to the unrelaxed
$J_U = J_R(1 - \sum_p a_p) = 1/\kappa_U$ of eq. (7.7). The sign in the
denominator is the only difference, but it is not cosmetic: it adds the
constraint

$$\sum_p a_p < 1 ,$$

without which $J$ crosses zero inside the band and $\kappa_U$ is non-positive.
Eq. (7.7) notes it holds automatically for $\tau_\varepsilon > \tau_\sigma$; the
fitting tool enforces it explicitly.

#### Both lists are positive; the sign lives in the code

The two forms share the *same* numerator, so the linearised problem the reference
model is fitted on is *identical*: for a given band and `nsls`, the $\tau'_p$ and
the $\omega_p$ come out the same numbers. What separates the conventions is a
single sign, because substituting $\tau_p \to -a_p$ in the modulus form
reproduces the compliance form exactly,

$$
1 + \sum_p (-a_p) \frac{i x_p}{1 + i x_p}
= 1 - \sum_p a_p \frac{i x_p}{1 + i x_p}
= \frac{J(\omega)}{J_R} .
$$

That sign is applied inside `set_sls_model`, which takes an `is_modulus` flag —
`true` for the solid, `false` for the fluid — and negates the reference
coefficients internally. A `tau_sls` list in `config.yaml` is therefore always
the physical, *positive* coefficient ($\tau'_p$ or $a_p$); which convention it
obeys follows from the material it sits under, not from how it is written.

With the coefficients negated internally, every downstream expression becomes its
compliance counterpart with no further branching:

- the correction recursion (6.43) in `get_sls_model`,
  $\delta_1 = 1/(1 - \tau_1/2)$,
  $\delta_{p+1} = \delta_p (1 + \tau_p/2)/(1 - \tau_{p+1}/2)$, turns into its
  compliance counterpart $1/(1 + a_1/2)$, $\delta_p (1 - a_p/2)/(1 + a_{p+1}/2)$;
- `band` $= 1 + \sum_p \tau_p k_p$ becomes $\operatorname{Re} J(\omega_c)/J_R$;
- `sum_sls` $= 1 + \sum_p \tau_p$ becomes $J_U/J_R$ of eq. (7.7), so the sum rule
  is enforced by construction;
- `scale_kappa` becomes $J_U/J(\omega_0)$ and `Dfactor_k` picks up the
  $+ (J_R/J_0) a_p \omega_p$ sign the memory term of eq. (7.10) carries.

It is also better conditioned: the denominator $1 - \tau_p/2$ becomes
$1 + a_p/2 > 1$, so `DELTA_DEN_FLOOR` can never engage on the fluid path.

#### The one expression the substitution does not cover

The physical dispersion factor of eq. (6.37),

$$\mathrm{disp} = 1 + x, \qquad x = \frac{2}{\pi} Q^{-1} \ln\frac{\omega_c}{\omega_0},$$

relates the stored $M(\omega_0)$ to $M_R$. Since $J = 1/M$ *exactly*, the
compliance takes the reciprocal $1/(1+x)$, and `set_sls_model` forms it that way
under `is_modulus = false`. Note this is *not* the same as flipping the sign of
the logarithm: $1/(1+x)$ and $1-x$ agree only to first order, and differ by
$O(x^2)$ — 0.13 % at $Q = 20$, but 0.54 % at $Q = 10$ and 2.1 % at $Q = 5$, over
a 0.01–10 Hz band with $f_\mathrm{ref} = 1$ Hz. Using the modulus factor
unchanged for the fluid, rather than either form, would be wrong by
$|\mathrm{disp}^2 - 1| \approx 7$ % at $Q = 20$.

`tools/attenuation/fit_sls.py` produces either, selected with `--fit`:

```bash
# coefficients for materials.attenuation.solid
python fit_sls.py --fmin 0.01 --fmax 10 --Q 20 --N 5 --fit modulus

# coefficients for materials.attenuation.fluid
python fit_sls.py --fmin 0.01 --fmax 10 --Q 20 --N 5 --fit compliance
```

`--fit modulus` is the default. Both print `w_sls` and `tau_sls` ready to paste,
and the compliance run additionally reports $\sum_p a_p$ and $J_U/J_R$ so that
the sum rule can be checked at a glance.

#### Supplying a model by hand

With `user_att: true`, each material reads its own $\{\omega_p, \tau'_p\}$ and
the number of mechanisms follows the length of the lists (the two must agree):

```yaml
materials:
  attenuation:
    freq_ref: 1.

    user_att: true
    freq_range: [0.001, 1.]        # band centre -> omega_c in eq. (6.37)
    solid:                         # MODULUS coefficients, eq. (6.1)
      w_sls:   [1.,2.,3.,4.,5.]    # relaxation frequencies, rad/s, ascending
      tau_sls: [0.1,0.05,0.02,0.01,0.005]   # tau_p at Q = 1
    fluid:                         # COMPLIANCE coefficients, eq. (7.5)
      freq_range: [0.05, 5.]       # optional per-material override
      w_sls:   [0.2,1.5,7.]
      tau_sls: [0.03,0.02,0.03]    # a_p at Q = 1, positive like the solid
```

Both lists are positive and, for the same band and `nsls`, numerically the same;
only the material they sit under decides which convention `set_sls_model` applies
to them. Nothing validates the pairing, so a list generated for one material and
pasted under the other is accepted silently — the resulting $Q$ is wrong by the
size of the correction and of the dispersion term, not obviously broken. Generate
each with the matching `--fit` and keep them labelled.

`w_sls` must be ascending in both cases: the closed-form correction (6.43) that
turns the linearised coefficients into the ones the solver uses accumulates from
low to high frequency, and its compliance counterpart does too. `freq_range` is
only consulted here, where there is no fit to define a band; it supplies
$\omega_c = 2\pi\sqrt{f_\mathrm{min} f_\mathrm{max}}$ for eq. (6.37). If it is
omitted the band is taken to be the span of `w_sls` itself.

#### Power-law fluid

Instead of constant $Q$, the fluid can follow a power law in frequency with its
causal (Szabo) dispersion, `docs/theory/Westervelt.pdf` eqs. (7)–(8):

$$
\alpha(\omega) = \alpha_0 \left|\frac{\omega}{\omega_0}\right|^{y_0},
\qquad
\frac{1}{c_p(\omega)} = \frac{1}{c_0}
  + \frac{\alpha_0}{\omega_0}\tan\frac{\pi y_0}{2}
    \left[\left(\frac{\omega}{\omega_0}\right)^{y_0-1} - 1\right]
$$

(the logarithmic limit at $y_0 = 1$), with $\omega_0 = 2\pi\,$`freq_ref`,
$c_0$ = `vp` and $\alpha_0$ = `alpha0` of the model (above). The SLS series is
the same compliance series as for constant $Q$, eq. (11) of that note; only how
its coefficients are obtained differs:

```yaml
materials:
  attenuation:
    freq_ref: 1.0e6            # omega_0, Hz: where vp = c0 and alpha0 are given
    user_att: true             # required
    solid:                     # required by user_att even with no solid (unused then)
      w_sls: [1.]
      tau_sls: [0.]
    fluid:
      model: power_law         # constant_q (default) | power_law
      y0: 1.1                  # the exponent, (0, 2]; one value for the whole fluid
      freq_range: [2.0e5, 5.0e6]   # here or shared; its centre is omega_c of (21)
      w_sls:   [...]           # poles omega_l of (13), rad/s
      tau_sls: [...]           # normalized strengths a_l^0(y0) of (18), >= 0
      fit_inputs: {freq_ref: 1.0e6, freq_range: [2.0e5, 5.0e6], y0: 1.1}
```

The poles and strengths are computed outside the code, by
`tools/wsem/attenuation/fit_powerlaw.py`, which prints the block above:

```bash
python fit_powerlaw.py --fmin 2e5 --fmax 5e6 --fref 1e6 --y0 1.1 --N 8 \
    [--pad-decades 0] [--pole-pad-decades 1] [--alpha0 5.76 --c0 1540]
```

It fits $a_l^0 \ge 0$ by non-negative least squares of (18) — a problem that
depends on the band, the poles, `freq_ref` and $y_0$ but not on $\alpha_0$ —
over samples padded by `--pad-decades` and poles spread `--pole-pad-decades`
beyond the band, eqs. (12)–(13). With `--alpha0` and `--c0` it also restores the
model the way `xgen_database` does, rebuilds $\alpha(\omega)$ and $c_p(\omega)$
from it via (6), reports their errors against (7)–(8) over the band and plots
them. Check that report for your $\alpha_0$: the strengths are normalized to
first order in the loss, so the error grows with $\epsilon_0 = \alpha_0 c_0/\omega_0$.

`tools/wsem/attenuation/powerlaw_table.py` runs the same fit for a list of
exponents and writes the table $a_l^0(y)$ to an HDF5 file: `y` (n), `a`
(n, n_mech), `w_sls` (n_mech) and the fit residual `rel_residual` (n), with the
band, `fref` and the paddings as attributes.

```bash
python powerlaw_table.py --fmin 2e5 --fmax 5e6 --fref 1e6 --N 8 \
    [--ymin 1 --ymax 2 --ny 41 | --y 1.0 1.1 1.5] [-o powerlaw_a0_table.h5]
```

The solver does not read this table (it takes one global `y0` from the config).

`xgen_database` fits nothing. Per GLL point it forms
$\epsilon_0 = \alpha_0 c_0/\omega_0$ with $c_0 = \sqrt{\kappa_0/\rho}$, restores
$a_l = \epsilon_0 a_l^0$ (15) and $\kappa_R$ from the untruncated spectrum at the band
centre (21), and stores `scale_kappa` $= \kappa_0/\kappa_U$ and `Dfactor_k`
$= (\kappa_0/\kappa_R)\, a_l \omega_l$ (22) — the same quantities, in the same
convention, as the constant-$Q$ compliance, so the solvers do not know which law
produced them. A point with $\alpha_0 = 0$ is exactly lossless there. It refuses:

- `power_law` without `user_att: true`, without `y0`, with $y_0 \notin (0, 2]$,
  without both `w_sls` and `tau_sls`, without `freq_range`, or without
  `fit_inputs`;
- `fit_inputs` whose `freq_ref`, `freq_range` or `y0` differ from the config's own
  by more than $10^{-6}$ relatively — the strengths were fitted for other inputs;
- attenuation off (some model has `tag_att = 0`), or a fluid model without the
  `alpha0` column, or a 1-D radial fluid;
- $\sum_l a_l \ge 1$ at some point ($\kappa_U^{-1} \le 0$; the script prints the
  largest $\epsilon_0$ its strengths allow);
- a time unit `SCALE_LENGTH * sqrt(scaling.density / scaling.modulus)` other than
  1 s: like the constant-$Q$ path, the attenuation path uses `w_sls` in rad/s with
  the nondimensional time step;
- `y0` or `fit_inputs` under a `constant_q` fluid.

It warns when $\alpha c_0/\omega$ exceeds 0.1 at a band edge. Kernels for a
power-law fluid are not implemented: the adjoint stops with an error.

`EXAMPLES/powerlaw_acoustic` checks the whole path through `xfwd_ac`: it measures
$\alpha(f)$ and $c_p(f)$ between receivers on a line and compares them with the
restored model and with (7)–(8).

#### What ends up in the database

For each attenuating material, `database.h5` stores `nsls_att`, `f_ref_att`,
`fmin_att` / `fmax_att`, and the reference model `tau_ref_sls` / `w_sls` as
attributes of its own group (`solid/` or `fluid/`), alongside the per-point
arrays `Qkinv`, `Qminv`, `scale_kappa`, `scale_mu` and `Dfactor_k` /
`Dfactor_m`. The `scale_*` and `Dfactor_*` arrays already carry the
$M_R/M(\omega_0)$ factor of eq. (6.37), so the kernels obtain the unrelaxed
modulus and the memory-variable terms by multiplying them with the stored modulus
directly.

A power-law fluid additionally stores `alpha0` (dataset) and the attributes
`att_model` (1), `y0_att` and `SCALE_LENGTH` in `fluid/`; a fluid with a nonzero
`beta` anywhere stores `beta`. Both datasets are optional on reading, so a
constant-$Q$, linear database is unchanged.

A database written by an older build will not read back: the reference model
moved from file-level attributes into the per-material groups when solid and
fluid gained independent mechanism counts. Re-run `xgen_database` after
upgrading.

## Curvilinear chunk on the sphere (`WSEM_USE_CURVSYS=ON`)

A regional model on the curved Earth is built in two stages: the mesh and the
material database are made on a **rectangular box**, exactly as for a Cartesian
run, and `xcube2sph` then bends that box onto a chunk of the sphere. Internal
and external meshes go through the same path.

### Build

```bash
cmake .. -DWSEM_USE_CURVSYS=ON
```

`WSEM_USE_CURVSYS=ON` forces `WSEM_USE_LINEAR_ELEMENT=OFF`: the geometry needs
27-node (quadratic) elements, and `xcube2sph` refuses to run in any other build.
It also switches the PML and the fluid-solid coupling kernels to their
curvilinear form. The mesher is the same as for a Cartesian run.

### The box

The box is laid out in "cube" coordinates (xi, eta, gamma), in the same length
unit as `cube2sph.radius` below:

| axis | range | meaning |
|---|---|---|
| x = xi | [-Lx/2, Lx/2] | arc length along the chunk, centred on 0 |
| y = eta | [-Ly/2, Ly/2] | arc length across the chunk, centred on 0 |
| z = gamma | [-depth, height] | height above the reference sphere; the free surface is at about 0 |

with **Lx = R theta_x and Ly = R theta_y**, where R is the sphere radius and
theta_x, theta_y are the angular widths of the chunk in radians. The two
widths are independent, so the chunk may be rectangular. For the internal
mesher this means

```yaml
grid:
  bounds:
    x_min: -1000.0   # Lx = 2000 = R * theta_x
    x_max:  1000.0
    y_min: -500.0    # Ly = 1000 = R * theta_y
    y_max:  500.0
    z_min: -400.0    # 400 below the surface; the top comes from the interfaces
```

An external mesh must be written in the same coordinates, with 27-node
elements ([External mesh](#external-mesh-external-true)).

`xgen_database` runs on this box: interfaces, tomography files and the
absorbing-layer profiles are all evaluated in (xi, eta, depth), so models are
prepared against those coordinates, not geographic ones.

### The transform: `xcube2sph`

```bash
mpirun -np $NPROC ./bin/xmesh3D
mpirun -np $NPROC ./bin/xgen_database
mpirun -np $NPROC ./bin/xcube2sph      # after the database, before the solver
mpirun -np $NPROC ./bin/xasi           # or the relevant solver binary
```

`xcube2sph` (`app/cube2sph_trans.cpp`, `src/cube2sph/`) rewrites
`OUTPUT_FILES/` in place. Each control node is mapped onto a gnomonic chunk
centred on the north pole,

    r = sqrt(1 + tan^2(xi/R) + tan^2(eta/R))
    z = (R + gamma) / r,   x = -z tan(eta/R),   y = z tan(xi/R)

so a node lands at radius R + gamma. The chunk is then rotated to
(`central_lat`, `central_lon`) and turned by `rot_angle` about the local
vertical, and, with `ellipsoidal_mesh`, stretched into an ellipsoid. After the
mapping it recomputes the volume Jacobians, the Jacobians and normals of every
coupling and boundary surface, the local rotation matrices of anisotropic
solids, and the PML transforms (`Rsum`, `Rtrans`). The material values are not
re-interpolated: each point keeps what it was given in the box. It writes
`material_cube2sph.vtkhdf` and `boundaries.vtkhdf` for a visual check.

The parameters are read from the `cube2sph` block of `DATA/config.yaml`:

```yaml
cube2sph:
  central_lat: 22.0             # degrees, geodetic, centre of the chunk
  central_lon: 125.0            # degrees
  radius: 6371.0                # R, in the mesh's length unit
  rot_angle: 0.0                # degrees, rotation about the local vertical
  surface_flattening: 0.0033528 # (a - c)/a of the reference body; default 1/298.257
  ellipsoidal_mesh: false       # stretch the mesh into the ellipsoid
```

- **`surface_flattening`** is the flattening of the reference body at its
  surface: the Earth's 1/298.257 by default, **0 for a sphere or any body that
  is not the Earth**. It is always used to turn geodetic latitudes into
  geocentric ones, theta = 90 - atan((1 - f)^2 tan(lat)), for `central_lat`
  and for every source and receiver, whether or not the mesh is stretched.
- **`ellipsoidal_mesh`** only stretches the geometry: the mesh nodes, and the
  source and receiver depths in `xtrans_src_rec`, are moved to the ellipsoid
  given by a flattening profile scaled to `surface_flattening`, and the local
  frame of anisotropic solids follows that shape. Off, the mesh stays a sphere.


### Sources and receivers

Sources and receivers are given in geographic coordinates, (longitude,
latitude, depth) in degrees and positive-down depth, in place of (x, y, z) in
`source.in` / `receivers.in`. `xtrans_src_rec` converts them, and the force and
moment-tensor components, to the Earth-centred Cartesian frame of the bent mesh
and writes the two files back in place, so keep the geographic originals:

```bash
cp DATA/source.in.geo DATA/source.in
cp DATA/receivers.in.geo DATA/receivers.in
./bin/xtrans_src_rec
```

Anything else that needs the deformed geometry, such as prescribed boundary
fields, has to be produced after `xcube2sph`.

[Curvilinear examples](example.md#curvilinear-examples) run this workflow end to end.

## Common workflow

Regardless of mode, running the mesh + database + solver pipeline is the same:

```bash
mpirun -np $NPROC ./bin/xmesh3D
mpirun -np $NPROC ./bin/xgen_database
mpirun -np $NPROC ./bin/xasi        # or the relevant solver binary
```

A curvilinear (`WSEM_USE_CURVSYS=ON`) run adds `xcube2sph` between the database
and the solver; see [Curvilinear chunk on the sphere](#curvilinear-chunk-on-the-sphere-wsem_use_curvsyson).

`xmesh3D` (`app/gen_mesh.cpp`) reads `DATA/mesh.yaml` (and, for external mode,
the `external_*.dat` files in `MESH/`), builds the skeleton, partitions it with
METIS, derives coupling / boundary / MPI-halo / absorbing-layer tables, and writes everything to `OUTPUT_FILES/DATABASES_MPI/`
for the later stages to consume. Both modes converge on exactly the same
in-memory `Mesh` representation, so nothing downstream (material database
generation, solvers) needs to know which mesh mode was used.
