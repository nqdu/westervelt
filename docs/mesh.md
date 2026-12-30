# Meshes, material models and boundary conditions

This page is the reference for the inputs of the first two steps of a run:

1. `xmesh3D` reads `DATA/mesh.yaml` (and, for an imported mesh, the files in `MESH/`),
   builds the mesh, splits it into one part per MPI rank, and writes
   `OUTPUT_FILES/mesh.h5`.
2. `xgen_database` reads the `materials` and `scaling` blocks of `DATA/config.yaml`,
   puts the material model on the mesh, and writes `OUTPUT_FILES/database.h5`.

It also covers prescribed boundary data (`BC_FIELD/`) and curved meshes on a sphere.
For building the code and the overall workflow, see the [README](../README.md).

**Terms used on this page:**

- *Element*: one hexahedron (brick) of the mesh.
- *GLL points*: the 5 x 5 x 5 grid of points inside each element where the wavefield
  and the model are stored.
- *Material tag*: an integer label (0, 1, 2, ...) attached to every element. You give
  each tag a material type in `mesh.yaml` and a material model in `config.yaml`.
- *Material type*: the kind of medium a tag is (fluid, solid, ...). It decides which
  equations run in its elements.
- *Coupling surface*: a face between two elements of different material types, for
  example the sea floor between water and rock.

## Contents

- [Choosing a mesh mode](#choosing-a-mesh-mode)
- [Internal mesher (`external: false`)](#internal-mesher-external-false)
- [Imported mesh (`external: true`)](#imported-mesh-external-true)
- [Partition weights](#partition-weights)
- [Boundary field files](#boundary-field-files)
- [Building the material database](#building-the-material-database)
- [Attenuation](#attenuation)
- [Curvilinear chunk on the sphere (`WSEM_USE_CURVSYS=ON`)](#curvilinear-chunk-on-the-sphere-wsem_use_curvsyson)
- [Limitations](#limitations)

## Choosing a mesh mode

The first key of `mesh.yaml` selects how the mesh is made:

```yaml
external: false   # false: the built-in mesher makes a layered structured mesh
                  # true:  read a mesh exported from another mesher, from MESH/
```

- Use the **internal mesher** for box-shaped models made of layers whose boundaries
  are surfaces z(x, y), such as a water layer over a seabed with bathymetry.
- Use an **imported mesh** for anything else, such as meshes from Gmsh, from a custom
  script, or from the global-Earth mesh generators in `tools/wsem/`.

Both modes produce the same kind of mesh, so everything after `xmesh3D` works the same
way in both.

## Internal mesher (`external: false`)

The internal mesher builds a structured mesh: a fixed number of elements in x and y,
and a stack of *layers* in z. Each layer lies between two interfaces z(x, y), which
need not be flat, and has its own number of elements in z.

### A complete example

This is `EXAMPLES/coupling_ac_el/DATA/mesh.yaml`, a 13-element solid layer under a
5-element water layer:

```yaml
external: false

grid:
  scaling_length: 1.0
  bounds:
    x_min: -60.0
    x_max:  60.0
    y_min: -60.0
    y_max:  60.0
    z_min: -67.5          # the top of the mesh comes from the last interface
  elements:
    nx: 32
    ny: 32

layers:
  enable_doubling: false  # must be false
  list:                   # from the bottom up
    - interface_file: "./DATA/mesh_files/interface_ocean_bottom.dat"
      nz: 13
    - interface_file: "./DATA/mesh_files/interface_top.dat"
      nz: 5

materials:                # one entry per material tag: tag 0, tag 1, ...
  - type: 0               # tag 0 is a fluid
  - type: 1               # tag 1 is a solid

domain:                   # which elements carry which tag
  - material_tag: 1
    index_range:
      x: [0, 31]
      y: [0, 31]
      z: [0, 12]          # layer 0: elements 0..12 in z -> solid
  - material_tag: 0
    index_range:
      x: [0, 31]
      y: [0, 31]
      z: [13, 17]         # layer 1: elements 13..17 in z -> water

boundaries:
  abc_type: "PML"
  abs_thickness:
    x: [2, 2]
    y: [2, 2]
    z: [2, 0]             # no absorbing layer at the top: a free surface

physical_groups:          # optional
  discontinuity:
    enabled: false
  prescribed_free_surface:
    enabled: false
```

### Keys

| Key | Meaning |
|---|---|
| `grid.scaling_length` | Length unit used internally. All coordinates are divided by it. A value `<= 0` means the average half-width of the domain. See [Units and scaling](#units-and-scaling). |
| `grid.bounds.x_min` ... `y_max` | Horizontal extent of the mesh. Every layer has the same footprint. |
| `grid.bounds.z_min` | Elevation of the bottom of the mesh. The top is set by the last interface. |
| `grid.elements.nx`, `ny` | Number of elements in x and y. |
| `layers.enable_doubling` | Must be `false`. Element doubling between layers is not implemented. |
| `layers.list[].interface_file` | File describing the interface at the **top** of this layer. |
| `layers.list[].nz` | Number of elements in z inside this layer. |
| `materials[].type` | Material type of each material tag, in tag order (see [Material types](#material-types)). |
| `domain[].material_tag` | Tag given to a block of elements. |
| `domain[].index_range.x/y/z` | The block, as inclusive element-index ranges (see [Assigning material tags](#assigning-material-tags-to-elements)). |
| `boundaries.abc_type` | `"PML"`, `"Sponge"` or `"None"` (see [Absorbing boundaries](#absorbing-boundaries)). |
| `boundaries.abs_thickness.x/y/z` | `[min side, max side]`: number of absorbing element rows on each side. |
| `physical_groups` | Optional special surfaces (see [Free surface and special surfaces](#free-surface-and-special-surfaces)). |

### Layers and interfaces

The mesh has N layers stacked from the bottom up, and N + 1 interfaces. The lowest
interface is the flat floor `z = z_min`, which is added automatically, so do not list
it. Each entry of `layers.list` adds the interface at the top of one more layer, and
`nz` gives the number of elements between that interface and the one below. The
elements of a layer are spaced evenly in z between its two interfaces.

In the example above, layer 0 runs from `z_min` to `interface_ocean_bottom.dat` with 13
elements, and layer 1 runs from there to `interface_top.dat` with 5 elements.

#### Interface file format

An interface is a surface z(x, y) given on a regular grid of control points and
interpolated bilinearly between them. The file is plain text:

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

- Line 1 is the extent of the control grid. It is independent of `grid.bounds`, but
  it should cover the mesh, because points outside it are extrapolated.
- Line 2 is the number of control points in x and y.
- Then come `nx * ny` elevations, one per line. x varies fastest: all the points of the
  first row in y, then the next row, and so on.

A flat interface is a 2 x 2 grid with a constant z:

```text
-100.0 100.0 -100.0 100.0
2 2
-18.75
-18.75
-18.75
-18.75
```

For a non-flat interface such as bathymetry, use a finer grid. See
[Mesh helpers](example.md#mesh-helpers) for a script that writes one.

### Material types

Each entry of `materials` declares one material tag (its position in the list: 0, 1,
2, ...) and gives it a material type:

| `type` | Material | Notes |
|:---:|---|---|
| 0 | fluid (acoustic) | |
| 1 | solid (elastic) | |
| 2 | porous | Not implemented: `xgen_database` stops if the mesh has one. |
| 3 | gravity | The vacuum region around a global model, used by the self-gravity solvers. It has no mechanical properties. |

Heat is not a material type. The heat equation runs over the fluid or solid elements
you select in `config.yaml` (see [Heat models](#heat-models)).

A mesh may mix types, for example a solid seabed under a water column. The coupling
surfaces between different types are found automatically: any face shared by two
elements of different types becomes a coupling face.

### Assigning material tags to elements

`domain` gives a material tag to blocks of elements. The blocks are given by element
*index*, not by coordinates:

- `x` runs over `[0, nx-1]` and `y` over `[0, ny-1]`.
- `z` runs over the element index counted through all layers from the bottom, so layer
  1 starts right after the last element of layer 0.
- The ranges are inclusive.

Every element must be covered by exactly one block. `xmesh3D` stops if the blocks do
not add up to the number of elements. Blocks may be smaller than whole layers, for
example to place a lens of another material inside a layer, as long as they cover the
mesh exactly once.

### Absorbing boundaries

Absorbing layers stop waves from reflecting off the edges of the model. `abc_type`
chooses the kind:

- `"PML"`: a convolutional perfectly matched layer (CPML; theory in
  [CPML.pdf](theory/CPML.pdf)). This is the recommended choice.
- `"Sponge"`: simple exponential damping. It is cheaper, but it reflects more.
- `"None"`: no absorbing layer anywhere, whatever thicknesses are given.

`abs_thickness` gives, for each side, how many rows of elements next to that boundary
form the absorbing layer. Set a side to `0` to leave it without an absorbing layer;
that side is then a free surface. The usual setting for a model with a free surface on
top is `z: [2, 0]`.

The damping profile is set in `config.yaml`, which `xgen_database` reads:

```yaml
materials:
  pml:
    f0: 0.4      # dominant frequency of the simulation (Hz); sets the PML frequency shift
    order: 2     # power of the damping profile across the layer
    k0: 1.0      # PML stretching: kappa = k0 + k1 * abs_damping
    k1: 0.0
  sponge:
    f0: 0.4      # dominant frequency for the sponge damping
    order: 2
```

`abs_damping` is the distance into the PML divided by the layer thickness: 0 where
the PML starts and 1 at the outer boundary, so `kappa` grows from `k0` to `k0 + k1`.

Both blocks are read, so keep both even if you use only one kind of layer. The PML
uses the frequency shift `alpha_max = pi * f0`, decreasing toward the outer boundary.
The coefficients are stored in the database, so **rerun `xgen_database` after changing
these values.**

For PML, `database.h5` stores one `uint8` value per absorbing element in `pml_mask`.
Bits 0, 1 and 2 represent the three local damping directions. A bit is set if any
entry in that direction's `Rtrans` block is exactly nonzero at any GLL point.
The database recomputes the mask on every write, including after `xcube2sph`
transforms the coefficients. When an older file lacks `pml_mask`, the reader
derives it from `Rtrans`.

With Newmark time stepping, the elastic and acoustic kernels on CPU and CUDA/HIP skip
the memory variables of the undamped directions. RK and Metal update every direction.

#### PML at coupling surfaces

With a PML, **the two elements on either side of every coupling face must both be
inside the PML or both be outside it.** This applies to every coupling surface, such as
a water-solid interface, and to internal and imported meshes alike. The two materials
may still have different properties.

In practice, extend material interfaces straight through the absorbing layer. For
example, a sea floor may continue through a lateral PML with the elements on both sides
marked PML. An interface that coincides with the inner edge of the PML, so that only
the water element or only the solid element is in the PML, is not supported. Change the
absorbing-layer thickness or the interface layout to avoid it. For an imported mesh,
also check the absorbing-element flags.

`xmesh3D` checks this and stops on a violation. The message names the material types,
the MPI rank, the global element IDs, and each element's PML membership. The check
applies only to PML, not to a sponge.

### Free surface and special surfaces

The mesher marks the outer faces of the mesh that have no absorbing layer (thickness 0
in `abs_thickness`) as the `free` surface. A free surface needs no input data. The
coupling surfaces between material types are found separately, as described in
[Material types](#material-types).

Two more surfaces can be switched on under `physical_groups`. A group that is missing is
off, so the whole block may be omitted:

```yaml
physical_groups:
  discontinuity:
    enabled: true
    location:          # distance from each edge of the mesh to the box, in elements
      x: [4, 4]
      y: [4, 4]
      z: [4, 4]
    extrapolation: false
  prescribed_free_surface:
    enabled: false
```

**`discontinuity`** creates a closed box-shaped surface inside the mesh, used to inject
an incoming wavefield (see the `injection` example). The box is
`[x0, nx - x1) x [y0, ny - y1) x [z0, nz - z1)` in element indices, so `location` counts
elements inward from each edge. Each face is owned by one element, and its normal points
out of that element:

- With `extrapolation: false`, the faces belong to the elements *inside* the box, and
  the normals point outward. With `x: [4, 4]`, the left side of the box is the xmin face
  of element 4.
- With `extrapolation: true`, the same planes belong to the elements *outside* the box,
  and the normals point inward. The left side becomes the xmax face of element 3.

Faces that are already part of the free surface are left out, so the two surfaces never
overlap.

**`prescribed_free_surface`** replaces the free surface by a surface with prescribed
values. Its solid faces become the surface `neumann_traction` (a prescribed traction),
and its fluid faces become `dirichlet_pressure` (a prescribed pressure). Faces of other
material types stay on `free`.

These surfaces need time series of the prescribed values at run time, in the files
described in [Boundary field files](#boundary-field-files), named after the surface:
for example `BC_FIELD/neumann_traction_el.bin.rank.00000` and
`BC_FIELD/dirichlet_pressure_ac.bin.rank.00000`.
[Which faces belong to a rank](#which-faces-belong-to-a-rank) shows how to get each
rank's faces from `mesh.h5` in order to write them.
[Examples with boundary fields](example.md#examples-with-boundary-fields) has a worked
case: a free surface driven by a tropical cyclone.

## Imported mesh (`external: true`)

Use this mode to import a hexahedral mesh made by another program, such as Gmsh, your
own Python script, or the generators in `tools/wsem/`. In `mesh.yaml`, only
`grid.scaling_length` and the optional [`partition`](#partition-weights) section are read:

```yaml
external: true
grid:
  scaling_length: 1.0   # or <= 0 to compute it from the mesh's own extent
```

The geometry comes from plain-text files in the `MESH/` directory of the run directory:

```text
DATA/            mesh.yaml, config.yaml, models, sources, receivers
MESH/            external_mesh.dat and external_material.dat (required),
                 external_abs.dat, external_boundary_groups.dat and
                 external_weights.dat (optional),
                 and the surface files listed in external_boundary_groups.dat
OUTPUT_FILES/    written by xmesh3D and the later steps
```

Write the files for the whole mesh; `xmesh3D` partitions it. Keep every
`external_*.dat` in `MESH/`: a file left in the run directory itself stops the run with
a message to move it.

The mesh generators in `tools/wsem/` (`global_mesh.py`, `global_mesh_cube.py`,
`specfem_globe_mesh.py`) write to `MESH/` by default (option `--out`). Run them with
`--help` for their options.

With `--inf-inner-radius` they add a vacuum region of `--vacuum-elements` layers above the
free surface. Its first layer is as thick as the top layer of the body, and each further
one thicker by a constant ratio. If you build such a mesh yourself, do the same: gravity at
the surface is an average over the elements on both sides, weighted by their volume, so a
first vacuum layer much thicker than the top layer of the body spoils the gravity gradient
in that layer. `xfwd_grav0` prints a check of it (`tr(H) + 4 pi G rho`).
`--vacuum-grading equal` gives the equal spacing of earlier versions.

`global_mesh_cube.py --order 2` and `specfem_globe_mesh.py --order 2` write 27-node
elements, for a build with `-DWSEM_USE_LINEAR_ELEMENT=OFF`. With 8-node elements a
spherical interface is a polyhedron with its corners on the sphere: on the 6-element
cubed sphere of `EXAMPLES/global_infinite_gravity` it encloses 3.1 % less volume than the
sphere, so a density jump there misplaces mass. The 27 nodes of each element all sit on
the generator's sphere map, which brings that deficit down to 6.5e-05.

### `external_mesh.dat` (required)

Element geometry and connectivity:

```text
nelmnts npts
x_0 y_0 z_0
x_1 y_1 z_1
...
x_{npts-1} y_{npts-1} z_{npts-1}
<8 (or 27) point indices of element 0>
<8 (or 27) point indices of element 1>
...
<8 (or 27) point indices of element nelmnts-1>
```

- Line 1: the number of elements and the number of points.
- The next `npts` lines: point coordinates, in physical units.
- The last `nelmnts` lines: for each element, the 0-based indices of its points in
  **Gmsh hexahedron order**.
- Elements have 8 points (linear) in a default build, or 27 points (quadratic) in a
  build with `-DWSEM_USE_LINEAR_ELEMENT=OFF` (or `-DWSEM_USE_CURVSYS=ON`). Each element
  is one line, and `xmesh3D` stops if a line has a different number of points. The 27-node
  order is Gmsh's as well: corners, then mid-edge nodes, then face centres, then the
  volume centre. It is not the VTK triquadratic order.
- Elements that touch must share point indices. That is how the code finds which
  elements are neighbours, and hence the coupling surfaces and the MPI boundaries.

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
matid_{nelmnts-1} nelmnts-1
```

- First the number of material tags, then the material type of each tag (same codes as
  in [Material types](#material-types)).
- Then one line per element, in element order: its material tag, then its own element
  index. The second column is a check: the elements must be listed in order 0, 1, ...,
  `nelmnts-1`, or `xmesh3D` stops.

### `external_abs.dat` (optional)

Without this file there are no absorbing layers (a message is printed). If present:

```text
abc_type nelmnts_abs
ielem flag_xmin flag_xmax flag_ymin flag_ymax flag_zmin flag_zmax
...
```

- `abc_type` is `1` for a sponge or `2` for a PML. Any other value stops the run.
- `nelmnts_abs` is the number of lines that follow.
- Each line gives a global element index and, for each side, a nonzero flag if that
  element is part of the absorbing layer on that side. A corner element can have
  several flags set. Elements not listed do not absorb.

With a PML, these flags must satisfy the
[rule at coupling surfaces](#pml-at-coupling-surfaces).

### `external_weights.dat` (optional)

The cost of every element, for the split into MPI ranks. It is read only with
`partition.use_external_weights: true`, see [Partition weights](#partition-weights):

```text
nelmnts
weight_0 0
weight_1 1
...
weight_{nelmnts-1} nelmnts-1
```

- The second column is the element index, as in `external_material.dat`: the elements
  must be listed in order.
- Weights are positive numbers on any scale, for example measured seconds per step. Only
  their ratios matter. The largest may be at most 10^6 times the smallest.
- Each value is the final weight of its element. The mesher does not multiply it by a PML
  or coupling factor.

### `external_boundary_groups.dat` and the surface files (optional)

Boundary surfaces are not found automatically. `xmesh3D` loads exactly the surface
files listed in `external_boundary_groups.dat`, one file name per line. The names
have no directory and are looked up in `MESH/`. Blank lines and anything after `#` are
ignored. A leading count line is accepted but not required:

```text
# every boundary surface of this mesh
external_free_surface.dat
external_dirichlet_surface.dat
external_dirichlet_top_surface.dat
external_neumann_side_surface.dat
```

Without `external_boundary_groups.dat` the mesh has no boundary surfaces (a message is
printed). A surface file that sits in `MESH/` but is not listed is ignored.

**File names.** Each listed file must be named `external_<kind>_surface.dat` or
`external_<kind>_<tag>_surface.dat`. The part between `external_` and `_surface.dat`
is the **surface name**, so `external_dirichlet_top_surface.dat` defines the surface
`dirichlet_top`. `<kind>` is the boundary condition:

| `<kind>` | Boundary condition | Needs a [boundary field file](#boundary-field-files) |
|---|---|---|
| `free` | Free surface (zero traction in a solid, zero pressure in a fluid) | no |
| `fixed` | Clamped: the field is held at zero | no |
| `dirichlet` | Prescribed field: displacement in a solid, the acoustic potential in a fluid (the pressure for `xwestervelt`) | yes |
| `neumann` | Prescribed traction in a solid, or prescribed normal displacement in a fluid | yes |
| `discontinuity` | Wavefield injection | yes |
| `robin` | Accepted by `xmesh3D`, but no solver applies a condition on it | no |

The optional `<tag>` lets one mesh carry several surfaces of the same kind, each with its
own field file. A listed file that is missing, wrongly named, of an unknown kind, or
reusing a surface name stops the run.

**Surface file format.** Each surface file lists its faces:

```text
nsurface
ielem_0 iside_0
ielem_1 iside_1
...
```

`ielem` is a global element index (`0 <= ielem < nelmnts`), and `iside` is the local
face of that element (0 to 5, in the order xmin, xmax, ymin, ymax, zmin, zmax). Both are
range-checked.

#### Keep the surfaces disjoint

**A face `(ielem, iside)` should appear on at most one boundary surface.** Nothing
checks this, and each surface is applied independently, in alphabetical order of the
surface names. A face listed twice is therefore applied twice:

- `neumann` and `discontinuity` add to the forces. A face on two such surfaces gets its
  load twice. There is no error, just a wrong answer.
- `dirichlet` sets values, so the surface applied last wins. Which one that is depends
  on the alphabetical order of the names.
- `fixed` (and `free` in a fluid) sets values to zero after `dirichlet`, so a point on
  both a `fixed` and a `dirichlet` surface ends up at zero.

Surfaces that only meet along an edge are fine for `neumann`, `discontinuity` and
`fixed`. For two `dirichlet` surfaces, a shared edge means the edge points get the value
of whichever surface is applied last. Where two kinds must meet (a `dirichlet` strip next
to a `fixed` one, say), split the faces between them rather than letting the surfaces
overlap.

### Coupling surfaces

As with the internal mesher, coupling surfaces need no file. They are found from the
element neighbours and the material types in `external_material.dat`.

## Partition weights

**This is an advanced option. Most users can skip it:** without the `partition` section,
`xmesh3D` uses the defaults below. The weights change only the speed, not the solution.

`xmesh3D` uses METIS to give every MPI rank about the same amount of work. The work of an
element is its *weight*, its cost per time step relative to other elements. The defaults are:

```yaml
partition:
  use_external_weights: false     # true: read MESH/external_weights.dat (external: true only)
  weights: {fluid: 10, solid: 12, porous: 30, gravity: 5, default: 10}
  pml_factor: {fluid: 1.5, solid: 1.5}    # {fluid: 2.5, solid: 2} with WSEM_USE_CURVSYS=ON
  coupling_factor: 1.2
```

| Key | Meaning |
|---|---|
| `use_external_weights` | `true` takes every weight from [`MESH/external_weights.dat`](#external_weightsdat-optional) and ignores the keys below. Needs `external: true`. |
| `weights` | Weight of an element of each [material type](#material-types). `default` is for the types not named. |
| `pml_factor` | Multiplies the weight of PML elements: one number, or one for the fluid and one for all other types (`solid`). |
| `coupling_factor` | Multiplies the weight of both elements at a fluid-solid face. |

Only ratios matter, and a key left out keeps its default. An unknown key or a value that is not
a positive number stops the run. The log of `xmesh3D` shows the weights used (`partition
weights: ...`).

**To get better weights for your machine**, run `xscan_weights` on the hardware of the real
run. It needs no input file and takes less than a minute:

```sh
mpirun -np 192 ./bin/xscan_weights     # CPU, all cores of a node
./bin/xscan_weights --gpu_mode         # GPU
```

It times one element of each type and prints four `partition` sections, for runs with and
without attenuation and anisotropy. Copy the one that fits your run into `mesh.yaml`. On a CPU
the values for the solid tend to be too high, so smaller ones may be faster still.

After changing the weights, **rerun every step after `xmesh3D` and make the
[boundary field files](#boundary-field-files) again**, because each rank then owns other
elements. Measurements are in
[benchmarks/partition_weights](../benchmarks/partition_weights/README.md).

## Boundary field files

`free` and `fixed` surfaces need nothing beyond their faces. The three *driven* kinds,
`dirichlet`, `neumann` and `discontinuity`, also need a time series of values on every
face. The solver reads them from `BC_FIELD/` in the run directory, one file per surface,
per material and per MPI rank:

```text
BC_FIELD/<surface_name>_<physics>.bin.rank.<rank>
```

- `<surface_name>` is the surface name, e.g. `dirichlet_top` or `neumann_traction`.
- `<physics>` is `ac` (fluid), `el` (solid), `poro` (porous), `gr` (gravity) or `heat`
  (the heat solver, which reads the faces of every material it runs over).
- `<rank>` is the MPI rank, zero-padded to 5 digits: `00000`, `00001`, ...

Each rank reads only its own file. A rank that owns no face of a surface needs no file.
The files depend on the partition, so **regenerate them whenever the number of ranks
changes**.

### File layout

A file is raw binary (no header) in the precision of the build: 4-byte floats, or 8-byte
doubles in a `WSEM_USE_DOUBLE=ON` build. It is a sequence of **records in time order**,
one per time step for Newmark and one per Runge-Kutta stage for `RK`. One record holds
everything the surface needs at one time:

```text
nfaces_local * NGLLSF * ncomp * nfield   values
```

| Symbol | Meaning |
|---|---|
| `nfaces_local` | Number of faces of this surface on this rank and material ([Which faces belong to a rank](#which-faces-belong-to-a-rank)). |
| `NGLLSF` | GLL points per face: 25. |
| `ncomp` | Components: 3 in a solid, 1 in a fluid or for heat. |
| `nfield` | Fields stored one after another: `[u][v][a]` (value, first and second time derivative) for `dirichlet` (3), `[traction]` for `neumann` (1; the normal displacement in a fluid), `[u][a][traction]` for `discontinuity` (3). |

Within one field block, the face index varies slowest and the component fastest:
`[face][GLL point][component]`.

A run of `nstep` steps reads `nstep * nstages` records, with `nstages` = 1 for Newmark
and `simulation.RK.stages` for RK. A file written for that run alone is

```text
nstep * nstages * nfaces_local * NGLLSF * ncomp * nfield * sizeof(Real)   bytes
```

A file may be longer than the run. Each job of a
[split run](example.md#long-runs-in-several-jobs) reads only its own records, so write
the files once for the total length. At start-up the solver checks that the file holds
a whole number of records and enough of them, and stops with both counts if not. That
catches a stale `nstep`, a file written for another time scheme, or files not
regenerated after a change of the number of ranks. It cannot catch a file written for
another `dt` or another set of RK coefficients.

### Time of each record

Let `it` be the global time step (counted from 0 over the whole run, including earlier
jobs of a split run), `dt` the time step, and `t0` the start time of the run:

- With built-in source wavelets, `t0` is the earliest source start,
  `-1.5/f0 + timeshift` (or `-1.2/f0 + timeshift` for a Ricker wavelet), minimised over
  the sources. It is the attribute `header/t0` of the seismogram files.
- Without point sources (as in the typhoon examples), or with an external source time
  function, `t0 = 0`.

Step `it` ends at `t0 + it * dt`, the time of seismogram sample `it`. Record
`it * nstages + istage` holds the fields at the end of stage `istage` of step `it`:

```text
t = t0 + (it - 1) * dt + gamma[istage + 1] * dt,    with gamma[nstages] = 1
```

- **Newmark** (`nstages` = 1): record `it` is at `t0 + it * dt`.
- **RK**: the records of step `it` fall between `t0 + (it - 1) * dt` and
  `t0 + it * dt`, at the fractions `gamma[1], ..., gamma[nstages-1], 1` of the step.
  The last stage of each step lands on the sample time.

`gamma` is `simulation.RK.gamma` in `config.yaml`, and `gamma[0]` must be 0. The state
before the first step is at rest and has no record. The examples use the standard
optimised 6-stage, 4th-order low-storage Runge-Kutta scheme of
[CPML.pdf](theory/CPML.pdf) Table 1. In that table, the `ci` column is what
`config.yaml` calls `gamma`:

```yaml
simulation:
  RK:
    stages: 6
    alpha: [0.0, -0.737101392796, -1.634740794341, -0.744739003780, -1.469897351522, -2.813971388035]
    beta:  [0.032918605146, 0.823256998200, 0.381530948900, 0.200092213184, 1.718581042715, 0.27]
    gamma: [0.0, 0.032918605146, 0.249351723343, 0.466911705055, 0.582030414044, 0.847252983783]
```

With these coefficients, record `it * 6 + istage` is at `t0 + (it + s) * dt`, where:

| `istage` | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|---|
| `s` = `gamma[istage+1] - 1` | -0.967081394854 | -0.750648276657 | -0.533088294945 | -0.417969585956 | -0.152747016217 | 0 |

A generator therefore writes, in this order (`nstep` = the total length of the run):

```text
gamma_ext = gamma + [1]                    # Newmark: nstages = 1, gamma_ext = [0, 1]
for it in 0 .. nstep-1:
    for istage in 0 .. nstages-1:
        t = t0 + (it - 1) * dt + gamma_ext[istage + 1] * dt
        write the record of the fields at time t
```

[Examples with boundary fields](example.md#examples-with-boundary-fields) lists which
example generators support which time scheme.

`simulation.boundary_conditions.nt_dump` in `config.yaml` only sets how many steps of
records the solver reads at a time. It does not change the file layout, so you can
ignore it when you write the files. A larger value uses more memory and makes fewer,
larger reads.

### Which faces belong to a rank

To write the files you need, for each rank, the faces it owns on a surface in a given
material, in the order the solver reads them. All of this is in `OUTPUT_FILES/mesh.h5`,
under the surface's group:

```text
boundary_surfaces/<surface_name>/
    nfaces      (nproc,)                  faces owned by each rank
    face_ptr    (nproc*5,)                per rank: where each material's faces start and end
    face_ielem  (sum(nfaces),)            element index (on the rank) of each face
    gll_nodes   (sum(nfaces), NGLLSF)     index of each face point within its element
    jacoSFw     (sum(nfaces), NGLLSF)     surface Jacobian times quadrature weight
    norm        (sum(nfaces), NGLLSF, 3)  outward unit normal
```

- Every dataset is the per-rank arrays one after another, so rank `r`'s faces start at
  `sum(nfaces[:r])`.
- The faces are stored in the order the solver reads them: sorted by material, then by
  element index. Two faces of the same element (a corner element of a closed box has
  three) keep their order in the file.
- Within rank `r`, the faces of material `p` are `[face_ptr[p], face_ptr[p+1])`, with
  `p` = 0 fluid (`ac`), 1 solid (`el`), 2 porous (`poro`), 3 gravity (`gr`). The length
  of that range is `nfaces_local`. An empty range means the rank needs no file for that
  material.

This script finds the faces and the coordinates of their GLL points, where you usually
evaluate the prescribed field:

```python
import h5py, numpy as np

NGLLSF, NPHYS = 25, 4                      # points per face; number of material types
PHYS = {"ac": 0, "el": 1, "poro": 2, "gr": 3}

f     = h5py.File("OUTPUT_FILES/mesh.h5", "r")
nproc = f.attrs["nprocs"][0]

# per-rank sizes: every dataset is the ranks' arrays one after another
nelmnts = f["nelmnts"][:]                       # (nproc,)
ndof    = f["ndof"][:]                          # (nproc,)
elem_o, dof_o = np.cumsum([0, *nelmnts]), np.cumsum([0, *ndof])

def faces_of(surface, rank, physics):
    g   = f["boundary_surfaces/" + surface]
    nf  = g["nfaces"][:]                        # (nproc,)
    off = np.cumsum([0, *nf])[rank]             # start of this rank's faces
    fp  = g["face_ptr"][rank*(NPHYS+1):(rank+1)*(NPHYS+1)]
    p   = PHYS[physics]
    sl  = slice(off + fp[p], off + fp[p+1])     # this rank, this material
    return g["face_ielem"][sl], g["gll_nodes"][sl], fp[p+1] - fp[p]

def coords(rank, ielem, gll_nodes):
    conn = f["connectivity"][elem_o[rank]:elem_o[rank+1]]   # (nelmnts, 125)
    xyz  = f["globcoord"][dof_o[rank]:dof_o[rank+1]]        # (ndof, 3), physical units
    ig   = conn[ielem[:, None], gll_nodes]                  # (nfaces, NGLLSF)
    return xyz[ig]                                          # (nfaces, NGLLSF, 3)

for rank in range(nproc):
    ielem, gll, nfaces_local = faces_of("dirichlet_top", rank, "el")
    if nfaces_local == 0:
        continue                                 # this rank needs no file
    xyz = coords(rank, ielem, gll)               # where to evaluate the field
    # ... build u, v, a of shape (nstep, nfaces_local, NGLLSF, ncomp) here,
    # and write them to "BC_FIELD/dirichlet_top_el.bin.rank.%05d" % rank
```

`globcoord` in `mesh.h5` is in physical units. Rerunning `xmesh3D` with a different
number of ranks changes which rank owns each face and the order within a rank, so
regenerate the field files with it.

## Building the material database

`xgen_database` reads the `materials` block of `config.yaml`, puts a material model on
the GLL points of each material tag, and writes `OUTPUT_FILES/database.h5`. It works the
same way for internal and imported meshes.

### Assigning models to material tags

```yaml
materials:
  domain:
    - tag: 0
      fileorstr: "./tomo_files/tomo_1layer_water.xyz"
      type: "tomo"                       # a tomography file
    - tag: 1
      fileorstr: "1 0 2720 5800 3460"
      type: "str"                        # a constant material
```

- `tag` is a material tag from `mesh.yaml`. Every tag in the mesh must appear exactly
  once.
- `fileorstr` is the model: a file path (relative to `DATA/`) or a property string.
- `type` is required. It says which form `fileorstr` is in. It is case-insensitive, and
  several spellings are accepted:

| Form | Accepted `type` values | `fileorstr` |
|---|---|---|
| Tomography file on a 3-D grid | `tomo`, `tomography`, `file`, `path` | path to a [tomography file](#tomography-file-format) |
| Constant material | `str`, `string`, `const`, `constant`, `property`, `props` | a [property string](#property-strings) |
| 1-D radial profile | `1d`, `radial`, `profile`, `r` | path to a [radial profile](#1-d-radial-profiles) |
| Vacuum (gravity) region | `gravity`, `gr`, `vacuum` | none: leave `fileorstr` out |
| Guess from the content | `auto` | a property string or a path |

With `auto`, three or more numbers whose first two are integers are read as a property
string, and anything else as a path. Naming the form explicitly is clearer, which is why
the key is required.

A missing `type`, an unknown value, or a `type` that does not match the content stops
`xgen_database` with a message naming the tag. A tag of material type 3 (gravity) must
use `type: "gravity"`, and no other tag may.

### Property strings

A property string sets one constant material for every element of the tag, so a uniform
region needs no file. It has the form

```text
tag_mat tag_att p1 p2 ...
```

with the same meaning as the header and columns of a
[tomography file](#tomography-file-format) (without the `x y z` columns):

| `tag_mat` | Material | Properties | With `tag_att = 1`, append |
|:---:|---|---|---|
| 0 | acoustic | `rho vp` | `Qkappa` |
| 1 | isotropic elastic | `rho vp vs` | `Qkappa Qmu` |
| 2 | anisotropic elastic | `rho c11 c12 ... c66` (21 moduli) | `Qkappa Qmu` |

For example, `"1 1 2720 5800 3460 60 40"` is an isotropic solid with Qkappa = 60 and
Qmu = 40. A wrong number of values is reported together with the layout that was
expected. A property string gives exactly the same database as a tomography file with
the same constant values.

`tag_mat = 3` (heat) is not accepted here; heat properties go in the `heat` key (see
[Heat models](#heat-models)).

### Tomography file format

A tomography file is plain ASCII on a regular Cartesian grid. It has three header lines
and then one line per grid point:

```text
xmin xmax ymin ymax zmin zmax
nx ny nz
tag_mat tag_att
x y z <properties...>
...
```

- **Point order: x varies fastest, then y, then z.** The `x y z` columns are read but
  not used; the positions come from the header.
- `tag_mat` selects how the property columns are read, and `tag_att = 1` means the file
  carries quality factors (Q):

| `tag_mat` | Model | Columns after `x y z` | With `tag_att = 1` |
|:---:|---|---|---|
| 0 | acoustic | `rho vp` | + `Qkappa` |
| 1 | isotropic elastic | `rho vp vs` | + `Qkappa Qmu` |
| 2 | anisotropic elastic | `rho` + 21 `cij` | + `Qkappa Qmu` |

- `tag_mat` must match the material type of the tag in `mesh.yaml`: 0 for a fluid, 1 or
  2 for a solid.
- Values are interpolated trilinearly. A point outside the grid takes the nearest edge
  value.

**Two optional columns for fluids.** An acoustic model may carry two more columns at the
end, `rho vp [Qkappa] alpha0 beta`. The column count of the first data row decides
whether they are present:

- `alpha0` is the attenuation alpha(omega_0) in 1/length at `freq_ref`, for a
  [power-law fluid](#power-law-fluid). It is required there and ignored otherwise.
  With the power law, `vp` is the phase speed at `freq_ref`, and `Qkappa` is not used
  (give any value, e.g. 9999).
- `beta` is the nonlinearity coefficient `beta = 1 + B/2A` of the Westervelt equation,
  used by `xwestervelt`. Use 0 for a linear fluid.

Without these columns, a fluid is linear and has no power-law attenuation.

**Attenuation is on only if every model has Q.** If any model of the run has
`tag_att = 0`, attenuation is off for the whole run. Elements of an attenuating material
that fall outside their tomography grid get Q = 9999 (practically no attenuation).

**Anisotropy is on if any solid model is anisotropic** (`tag_mat = 2`). It then holds for
all solids of the run: the isotropic ones are stored with their equivalent 21 moduli, which
gives the same result but costs their memory. Fluids are not affected.

### 1-D radial profiles

A radial profile describes an isotropic model as a function of the distance r from the
origin, for example a global Earth model. The file is plain text with one row per
radius, in increasing order:

```text
# r rho vp vs [Qkappa Qmu]
0.000000000e+00 1.308850000e+04 1.124094000e+01 3.564540000e+00 1.0e+09 8.46e+01
3.042500000e+01 1.308829844e+04 1.124084657e+01 3.564461265e+00 1.0e+09 8.46e+01
...
```

- Each row has 4 values (`r rho vp vs`) or 6 (with `Qkappa Qmu`). All rows must have the
  same count.
- `#` starts a comment, and blank lines are skipped.
- `r` is in the mesh's physical length unit.
- A discontinuity is two rows at the same radius, the values below it first.
- A radial profile cannot describe a power-law fluid.

`EXAMPLES/global_point_force` and `EXAMPLES/global_infinite_gravity` use radial
profiles, together with a `gravity` region:

```yaml
materials:
  domain:
    - {tag: 0, fileorstr: "iasp91.dat", type: "1d"}
    - {tag: 1, fileorstr: "iasp91.dat", type: "1d"}
    - {tag: 2, type: "gravity"}
```

### Heat models

The heat equation (`xfwd_heat`, `xtasi`) runs over the materials you list in the
top-level `heat` block of `config.yaml`. Every tag of those materials needs its own heat
model, given with the `heat` and `heat_type` keys. These take the same forms as
`fileorstr` and `type`:

```yaml
materials:
  domain:
    - tag: 0
      fileorstr: "1 0 2700 5800 3400"
      type: "str"
      heat: "3 0 1.0 12500.0 3.0e-5"     # rhocv k alpha
      heat_type: "str"
    - tag: 1
      fileorstr: "./tomo_files/crust.xyz"
      type: "tomo"
      heat: "./tomo_files/crust_heat.xyz"
      heat_type: "tomo"
heat:
  materials: ["solid"]                   # any of fluid, solid, porous
```

A heat model has `tag_mat = 3`. Its second header field is not attenuation but
`aniso_k`, which says whether the conductivity is anisotropic:

| `aniso_k` | Properties |
|:---:|---|
| 0 | `rhocv k alpha` |
| 1 | `rhocv kx ky kz alpha` |

- `rhocv` is the volumetric heat capacity rho * c_v, given directly. It is not computed
  from the mechanical density. When heat conduction is used as a smoothing operator,
  `rhocv` = 1 and `k = sigma^2 / 2` give a Gaussian of width sigma.
- `k` (or `kx ky kz`) is the thermal conductivity.
- `alpha` is the linear thermal expansion coefficient (1/K). It sets the thermoelastic
  coupling `gamma = 3 kappa alpha` of `xtasi`, with kappa the bulk modulus. A pure heat
  run does not use it, but the column is still required, so give 0 when it does not
  apply.

Rules:

- `heat` and `heat_type` are required on exactly the regions whose material is listed in
  `heat.materials`, and `heat_type` is required whenever `heat` is given.
- The selection is by material, not by tag. With `materials: ["solid"]`, every solid tag
  needs its own `heat` key.
- A mechanical model in `heat`, or a heat model in `fileorstr`, is rejected.

The thermoelastic examples (`EXAMPLES/thermoelastic`, `EXAMPLES/thermo_acoustic_solid`)
have fully commented configurations, including the temperature scaling.

### Units and scaling

The solvers work in non-dimensional units. You give the model in your own units, and the
code divides by these factors:

```yaml
# mesh.yaml
grid:
  scaling_length: 1.0     # length unit L

# config.yaml
scaling:
  density: 1.             # density unit
  modulus: 1.             # modulus (stress) unit
  force: 1.0              # force unit, for the source amplitudes
```

- Give every length (mesh, interfaces, tomography files, sources, receivers) in the same
  physical unit, and times in seconds.
- With all factors equal to 1, the solver works in your units directly. For a model in
  g/cm^3, km/s and km, for example, unit factors keep those units throughout.
- The time unit is `L * sqrt(density / modulus)`. **An attenuating model needs this to
  be 1 s**, because the relaxation frequencies are in rad/s.

**Heat and thermoelastic runs need consistent units.** `xfwd_heat` needs the time unit
to be 1 s. `xtasi` needs four numbers to be 1, because the mechanical and the heat
equation exchange energy and the temperature is read and written unscaled:

| Must be 1 | Meaning |
|---|---|
| `L * sqrt(density / modulus)` | time unit, s |
| `force * L / modulus` | energy unit of the sources |
| `density * cv * temperature^2 / modulus` | energy unit of the heat equation |
| `temperature` | temperature unit, K |

Factors that are all 1 always satisfy this. So do, for example, `density: 8`,
`modulus: 8`, `force: 8`, `cv: 1`, `temperature: 1` with `scaling_length: 1.0`. Otherwise
the programs stop at start-up and print these numbers (tolerance 1e-5): other factors
would give wrong amplitudes or a wrong coupling. Leave `scaling.k` at 1.

`config.yaml` may also contain `scaling.cv`, `scaling.k`, `scaling.temperature` (heat
problems) and `scaling.G` (Newton's constant, for gravity). The thermoelastic and
gravity examples show their use.

## Attenuation

*Attenuation* is the loss of wave energy to internal friction. It is described by the
quality factor Q, which is roughly constant over the frequencies of a seismic
simulation. The code represents it with N *standard linear solids* (SLS): N relaxation
mechanisms, each with a relaxation frequency omega_p and a strength tau_p. Their sum
approximates a constant Q over a frequency band (theory: section 6.5 of
[CPML.pdf](theory/CPML.pdf)).

To turn attenuation on, give every model Q values (`tag_att = 1`, or the Q columns of a
radial profile). The SLS coefficients are then set in `config.yaml`. Solids and fluids
are configured separately, and may use different numbers of mechanisms.

### Automatic fit (the usual choice)

```yaml
materials:
  attenuation:
    freq_ref: 1.        # Hz: the frequency at which the model's velocities are given
    user_att: false     # fit the mechanisms automatically
    solid:
      nsls: 5           # mechanisms for the solid (default 5)
    fluid:
      nsls: 3           # mechanisms for the fluid (default 5)
```

- **`freq_ref`** is the frequency (Hz) at which the velocities in your model files are
  defined. It is used to account for velocity dispersion. 1 Hz is the usual convention
  for seismic models. Default 1.
- With **`user_att: false`**, the absorption band is chosen from the mesh. It ends at the
  shortest period the mesh resolves and extends downward by as many decades as `nsls`
  mechanisms can cover:

| `nsls` | 1 | 2 | 3 | 4 | 5 | each extra |
|---|---|---|---|---|---|---|
| band (decades) | 0 | 0.75 | 1.75 | 2.25 | 2.85 | + 0.7 |

Spreading a given `nsls` over a wider band degrades the fit at the band edges first.

### Supplying the mechanisms yourself

With `user_att: true`, each material takes its relaxation frequencies `w_sls` and
strengths `tau_sls` from the configuration, and the number of mechanisms is the length
of the lists. The two lists must have the same length:

```yaml
materials:
  attenuation:
    freq_ref: 1.
    user_att: true
    freq_range: [0.001, 1.]        # Hz, the absorption band
    solid:                         # modulus coefficients
      w_sls:   [1.,2.,3.,4.,5.]    # rad/s, ascending
      tau_sls: [0.1,0.05,0.02,0.01,0.005]
    fluid:                         # compliance coefficients
      freq_range: [0.05, 5.]       # optional per-material band
      w_sls:   [0.2,1.5,7.]
      tau_sls: [0.03,0.02,0.03]
```

- `w_sls` must be in ascending order.
- `tau_sls` are the strengths at Q = 1; they are rescaled for each point's Q. Both lists
  are positive.
- `freq_range` sets the centre of the band (used for the dispersion correction). It can
  be given per material. Without it, the band is the span of `w_sls`.
- With `user_att: true`, both the `solid` and the `fluid` block are required.

**The solid and the fluid lists are not interchangeable.** The solid's coefficients fit
the complex *modulus* M(omega) (section 6 of [CPML.pdf](theory/CPML.pdf)). The fluid's
fit the *compliance* J = 1/M (section 7), which keeps material discontinuities in fluids
free of artefacts. With x_p = omega / omega_p:

```text
solid:  Q^-1 = sum_p tau_p x_p/(1+x_p^2)  /  (1 + sum_p tau_p x_p^2/(1+x_p^2))
fluid:  Q^-1 = sum_p a_p   x_p/(1+x_p^2)  /  (1 - sum_p a_p   x_p^2/(1+x_p^2))
```

The fluid form also needs `sum_p a_p < 1`. Nothing checks which form a list was made
for, so a solid list pasted under `fluid` gives a slightly wrong Q without any error.
Generate each list with the matching option of the fitting script:

```bash
# coefficients for materials.attenuation.solid
python3 tools/wsem/attenuation/fit_sls.py --fmin 0.01 --fmax 10 --Q 20 --N 5 --fit modulus

# coefficients for materials.attenuation.fluid
python3 tools/wsem/attenuation/fit_sls.py --fmin 0.01 --fmax 10 --Q 20 --N 5 --fit compliance
```

`--fit modulus` is the default. Both print `w_sls` and `tau_sls` ready to paste. The
compliance run also prints `sum_p a_p`, so you can check the constraint. The script needs
`numpy`, `scipy` and `matplotlib`.

### Power-law fluid

Instead of constant Q, a fluid can follow a power law in frequency, as in medical and
underwater acoustics. The attenuation and phase speed are (theory:
[Westervelt.pdf](theory/Westervelt.pdf) eqs. (7)-(8)):

```text
alpha(omega)   = alpha0 * |omega / omega0|^y0
1 / c(omega)   = 1/c0 + (alpha0/omega0) tan(pi y0 / 2) [ (omega/omega0)^(y0-1) - 1 ]
```

with omega0 = 2 pi `freq_ref`, c0 = `vp` and alpha0 = the `alpha0` column of the fluid
model (see [Tomography file format](#tomography-file-format)). The configuration is:

```yaml
materials:
  attenuation:
    freq_ref: 1.0e6            # Hz: where vp = c0 and alpha0 are given
    user_att: true             # required
    solid:                     # required by user_att even without a solid (then unused)
      w_sls: [1.]
      tau_sls: [0.]
    fluid:
      model: power_law         # constant_q (default) or power_law
      y0: 1.1                  # the exponent, in (0, 2]; one value for the whole fluid
      freq_range: [2.0e5, 5.0e6]
      w_sls:   [...]           # printed by fit_powerlaw.py
      tau_sls: [...]           # printed by fit_powerlaw.py
      fit_inputs: {freq_ref: 1.0e6, freq_range: [2.0e5, 5.0e6], y0: 1.1}
```

The mechanisms are fitted outside the code by `fit_powerlaw.py`, which prints the
`fluid` block above:

```bash
python3 tools/wsem/attenuation/fit_powerlaw.py --fmin 2e5 --fmax 5e6 --fref 1e6 --y0 1.1 --N 8 \
    [--pad-decades 0] [--pole-pad-decades 1] [--alpha0 5.76 --c0 1540]
```

- The fit does not depend on alpha0, so one fit serves every point of the fluid.
- `xgen_database` calibrates the fitted strengths at each point, so that the attenuation
  **and** the phase speed are exactly those of the power law at the centre of the band,
  `sqrt(fmin * fmax)` ([Westervelt.pdf](theory/Westervelt.pdf) eqs. (19)-(25)). Away from
  the centre, the error is that of the fit.
- With `--alpha0` and `--c0`, the script also rebuilds alpha(omega) and c(omega) the way
  `xgen_database` will, reports their error against the exact power law over the band,
  and plots them. Check that report for your alpha0: the accuracy decreases as
  `alpha0 * c0 / omega0` grows. The exact match at the band centre does not mean that the
  fit is good elsewhere: too few mechanisms for a wide band show up only in this report.
- `powerlaw_table.py` runs the same fit for a list of exponents and writes a table to an
  HDF5 file. The solver does not read this table; it uses the single `y0` from the
  configuration.

  ```bash
  python3 tools/wsem/attenuation/powerlaw_table.py --fmin 2e5 --fmax 5e6 --fref 1e6 --N 8 \
      [--ymin 1 --ymax 2 --ny 41 | --y 1.0 1.1 1.5] [-o powerlaw_a0_table.h5]
  ```

`xgen_database` stops with an error for:

- `power_law` without `user_att: true`, without `y0`, with `y0` outside (0, 2], or
  without `w_sls`, `tau_sls`, `freq_range` or `fit_inputs`;
- `fit_inputs` that differ from the configuration's `freq_ref`, `freq_range` or `y0`,
  meaning the coefficients were fitted for other inputs;
- attenuation turned off (some model has `tag_att = 0`), a fluid model without the
  `alpha0` column, or a fluid given as a radial profile;
- an `alpha0` too large for the fitted coefficients (the script prints the largest
  `eps0 = alpha0 * c0 / omega0` they allow), or a nonzero `alpha0` with `tau_sls` all zero;
- a time unit other than 1 s (see [Units and scaling](#units-and-scaling));
- `y0` or `fit_inputs` under a `constant_q` fluid.

It warns when `alpha * c0 / omega` exceeds 0.1 at a band edge. A point with alpha0 = 0 is
lossless.

`EXAMPLES/powerlaw_acoustic` checks the whole path through `xfwd_ac`: it measures the
attenuation and phase speed between receivers on a line and compares them with the
power law.

### What is stored in the database

For each attenuating material, `database.h5` has a group (`solid/` or `fluid/`) with the
attributes `nsls_att`, `f_ref_att`, `fmin_att`, `fmax_att`, `tau_ref_sls` and `w_sls`,
and the per-point datasets `Qkinv`, `Qminv`, `scale_kappa`, `scale_mu`, `Dfactor_k` and
`Dfactor_m`. A power-law fluid also stores the dataset `alpha0` and the attributes
`att_model`, `y0_att` and `SCALE_LENGTH` in `fluid/`. A fluid with a nonzero `beta`
anywhere stores `beta`.

A `database.h5` written by an older version of the code may not read back. Rerun
`xgen_database` after updating the code. In particular, the solvers refuse a power-law
database with `att_model` = 1, whose strengths were calibrated differently (current: 2).
The mesh and `config.yaml` stay valid, with the same `w_sls` and `tau_sls`.

## Curvilinear chunk on the sphere (`WSEM_USE_CURVSYS=ON`)

A regional model on the curved Earth is built in two stages. First, the mesh and the
material database are made on a **rectangular box**, exactly as for a Cartesian run.
Then `xcube2sph` bends the box onto a chunk of the sphere. Internal and imported meshes
both work.

### Build

```bash
cmake .. -DWSEM_USE_CURVSYS=ON -DEXECUTABLE_OUTPUT_PATH=$PWD/bin
```

`WSEM_USE_CURVSYS=ON` forces quadratic (27-node) elements, which the curved geometry
needs. `xcube2sph` refuses to run in any other build. Give the build its own output
directory, so it does not replace your Cartesian binaries.

### The box

The box is laid out in "cube" coordinates (xi, eta, gamma), in the same length unit as
`cube2sph.radius`:

| Axis | Range | Meaning |
|---|---|---|
| x = xi | [-Lx/2, Lx/2] | arc length along the chunk, centred on 0 |
| y = eta | [-Ly/2, Ly/2] | arc length across the chunk, centred on 0 |
| z = gamma | [-depth, height] | height above the reference sphere; the free surface is near 0 |

Here **Lx = R theta_x and Ly = R theta_y**, where R is the sphere radius and theta_x,
theta_y are the angular widths of the chunk in radians. The two widths are independent,
so the chunk may be rectangular. For the internal mesher this means, for example:

```yaml
grid:
  bounds:
    x_min: -1000.0   # Lx = 2000 = R * theta_x
    x_max:  1000.0
    y_min: -500.0    # Ly = 1000 = R * theta_y
    y_max:  500.0
    z_min: -400.0    # 400 below the surface; the top comes from the interfaces
```

An imported mesh must use the same coordinates and 27-node elements (see
[Imported mesh](#imported-mesh-external-true)).

`xgen_database` runs on the box, so interfaces, tomography files and absorbing layers are
all given in (xi, eta, gamma), not in geographic coordinates.

### The transform: `xcube2sph`

```bash
mpirun -np 4 ./bin/xmesh3D
mpirun -np 4 ./bin/xgen_database
mpirun -np 4 ./bin/xcube2sph      # after the database, before the solver
mpirun -np 4 ./bin/xasi           # or another solver
```

`xcube2sph` rewrites the files in `OUTPUT_FILES/` in place. It maps each point onto a
gnomonic chunk centred on the north pole,

```text
r = sqrt(1 + tan^2(xi/R) + tan^2(eta/R))
z = (R + gamma) / r,   x = -z tan(eta/R),   y = z tan(xi/R)
```

so a point lands at radius R + gamma. The chunk is then rotated to
(`central_lat`, `central_lon`), turned by `rot_angle` about the local vertical, and,
with `ellipsoidal_mesh`, stretched into an ellipsoid. The geometric quantities of the
mesh, the surfaces, anisotropic materials and the PML are recomputed for the new shape.
The material values are not re-interpolated: each point keeps the value it had in the
box. For a visual check, it writes `material_cube2sph.vtkhdf` and `boundaries.vtkhdf`.

The parameters are in the `cube2sph` block of `config.yaml`:

```yaml
cube2sph:
  central_lat: 22.0             # degrees (geodetic), centre of the chunk
  central_lon: 125.0            # degrees
  radius: 6371.0                # R, in the mesh's length unit
  rot_angle: 0.0                # degrees, rotation about the local vertical
  surface_flattening: 0.0033528 # optional: (a - c)/a of the reference body; default 1/298.257
  ellipsoidal_mesh: false       # optional: stretch the mesh into the ellipsoid
```

- **`surface_flattening`** is the flattening of the reference body at its surface: the
  Earth's 1/298.257 by default, **0 for a sphere or for a body other than the Earth**.
  It is always used to convert geodetic latitudes to geocentric ones,
  theta = 90 - atan((1 - f)^2 tan(lat)), for `central_lat` and for every source and
  receiver, whether or not the mesh is stretched.
- **`ellipsoidal_mesh`** only stretches the geometry. The mesh points, and the source and
  receiver depths in `xtrans_src_rec`, are moved onto the ellipsoid. With `false`, the
  mesh stays a sphere.

### Sources and receivers

In a curvilinear run, `source.in` and `receivers.in` give (longitude, latitude, depth)
in place of (x, y, z): degrees, and depth positive downward. `xtrans_src_rec` converts
them, and the force and moment-tensor components, to the Earth-centred Cartesian frame
of the bent mesh. **It overwrites both files**, so keep the geographic originals and
copy them in before each conversion:

```bash
cp DATA/source.in.geo DATA/source.in
cp DATA/receivers.in.geo DATA/receivers.in
./bin/xtrans_src_rec
```

Anything else that depends on the bent geometry, such as
[boundary field files](#boundary-field-files), must be produced after `xcube2sph`.

[Curvilinear examples](example.md#curvilinear-examples) run this workflow end to end.

## Limitations

- The internal mesher does not support element doubling between layers
  (`layers.enable_doubling` must be `false`).
- Porous materials (type 2) are not implemented.
- Nothing checks that boundary surfaces are disjoint (see
  [Keep the surfaces disjoint](#keep-the-surfaces-disjoint)).
- Nothing checks that the solid and fluid SLS coefficient lists were generated for the
  right material.
- Boundary field files are tied to the partition: changing the number of ranks means
  regenerating them.
- An adjoint run cannot use `adjoint.save_state.type: checkpointing` when the mesh has
  surfaces driven by boundary field files (see [adjoint.md](adjoint.md#saving-the-forward-run)).
- A `robin` surface is accepted by the mesher, but no solver applies a condition on it.
- A power-law fluid cannot be given as a radial profile, and `xwestervelt` is the only
  solver with kernels for it (see [adjoint.md](adjoint.md#power-law-fluid)).
