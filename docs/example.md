# Examples

Every directory under `EXAMPLES/` is a self-contained run deck. The input files are in
`DATA/` (`mesh.yaml`, `config.yaml`, `source.in`, `receivers.in`, plus
`mesh_files/` and `tomo_files/` where used). Output goes to `OUTPUT_FILES/`. `bin` is a
symlink to the top-level `bin/`, so build the code first (see the top-level README).
The mesh and database formats are in [mesh.md](mesh.md).

## Common workflow

Unless the example says otherwise, run it from its own directory:

```bash
cd EXAMPLES/<example>
mpirun -np $NPROC ./bin/xmesh3D
mpirun -np $NPROC ./bin/xgen_database
mpirun -np $NPROC ./bin/<solver>          # add --gpu_mode for a CUDA build
```

`<solver>` is the binary that matches the physics in `DATA/mesh.yaml`:

| solver | physics |
|---|---|
| `xfwd_el` | elastic only |
| `xfwd_ac` | acoustic only |
| `xasi` | acoustic and elastic, coupled |
| `xgasi` | `xasi` with self-gravity |
| `xtasi` | thermoelastic, implicit (`time_scheme: "NewmarkImplicit"`) |
| `xfwd_heat` | heat conduction |
| `xfwd_grav0` | the reference gravity field only, a single Poisson solve |

Many decks come with numbered helper scripts. `step1_get_profile.sh` (or `.py`) cuts a
vertical slice with `xcreate_slice`, `step2_plot.sh` interpolates a snapshot onto it
with `xinterp_slice` and plots it, `step3_plot_movie.sh` turns the snapshots into
`animation.gif`, and `step4_benchmark.py` (or `benchmark.py`) compares the
seismograms against a reference solution.

## The examples

| example | solver | what it shows | how to run |
|---|---|---|---|
| `solid_model` | `xfwd_el` | elastic layered model, internal mesh | common workflow, then `step1`–`step4` |
| `fluid_model` | `xfwd_ac` | acoustic counterpart of `solid_model` | common workflow, then `step1`–`step4` |
| `half_space` | `xfwd_el` | elastic half-space against an analytic solution, `time_scheme: "RK"` | common workflow, then `step4_benchmark.py` |
| `viscoelastic` | `xfwd_el` | SLS attenuation in a solid, against a reference solution | common workflow, then `benchmark.py` |
| `viscoacoustic` | `xfwd_ac` | SLS attenuation in a fluid | `./run.sh [NPROC]` (includes the benchmark) |
| `coupling_ac_el` | `xasi` | water over a seabed: the acoustic-elastic coupling, against SPECFEM | common workflow, then `step1`–`step4` |
| `injection` | `xasi` | an FK plane wave injected through discontinuity surfaces | see [below](#injection) |
| `heat_point_source` | `xfwd_heat` | diffusion of a point heat source | `./step1_run.sh [NPROC]`, then `step2_benchmark.py` |
| `thermoelastic` | `xtasi` | heat pulse in a solid cube, coupled implicit solve | `./run.sh`, see its `README.md` |
| `thermo_acoustic_solid` | `xtasi` | `thermoelastic` with a water layer, all six coupling terms | `./run.sh`, see its `README.md` |
| `global_infinite_gravity` | `xfwd_grav0` | PREM self-gravity with infinite elements | `./run.sh [NP]`, see its `README.md` |
| `global_point_force` | `xgasi` | the SPECFEM3D_GLOBE `point_force` benchmark | see its `README.md` (quadratic build) |
| `typhoon_cart` | `xasi` | free surface driven by a tropical cyclone | `./run.sh NPROC [--gpu_mode]`, see its `README.md` |
| `cube2sph` | `xasi` | a 35° chunk on a sphere of radius 3271 | see [below](#curvilinear-examples) |
| `typhoon_sphere` | `xasi` | `typhoon_cart` on a 3.6° chunk of the Earth | `./run.sh NPROC`, see its `README.md` |

`solid_model/run.sh` and `fluid_model/run.sh` still call `xgenerate_mesh`, which no
longer exists, and `fluid_model/run.sh` calls `xfwd_el`. Use the common workflow
for these two instead.

## Mesh helpers

`coupling_ac_el` defines its two materials in `mesh.yaml`: tag 1 is elastic for the
seabed and tag 0 is acoustic for the water column. The mesher finds the coupling
surface between them by itself (see
[Materials and domain assignment](mesh.md#materials-and-domain-assignment)).
`EXAMPLES/coupling_ac_el/DATA/mesh_files/benchmark.py` shows how to write a non-flat
interface file, such as bathymetry, on a finer control grid with `numpy` (format in
[Interface file format](mesh.md#interface-file-format)).

## Examples with boundary fields

Driven surfaces (`dirichlet`, `neumann`, `discontinuity`) read per-rank time series
from `BC_FIELD/`, in the layout of
[Boundary field files](mesh.md#boundary-field-files-dirichlet-neumann-discontinuity).
Two examples generate them.

### typhoon_cart and typhoon_sphere

These drive the prescribed free surface
([Discontinuities and free surface](mesh.md#discontinuities-and-free-surface-internal-mode-only))
with the pressure of a Holland tropical cyclone: `neumann_traction` on the solid side
and `dirichlet_pressure` on the acoustic side. `wind_field/make_bc_fields.py` (one
file, shared by both through a symlink) reads the face geometry from `mesh.h5` and
writes both files.

It follows `simulation.time_scheme` in `config.yaml`:

- **Newmark:** one record per step. `chi.` and `chi` are trapezoid integrals of
  `chi..`, which is the rule Newmark applies.
- **RK:** one record per stage, at the end-of-stage times set by
  `simulation.RK.gamma`. They are integrated with Simpson's rule, using the stage
  midpoints, so the load keeps the scheme's 4th order. With the standard LDDRK
  coefficients, the error at dt = 0.02, 0.01, 0.005 against dt = 0.0025 fell at
  order 4.0–4.1 in both `chi` and the displacement.

`python3 wind_field/make_bc_fields.py --key` prints `nstep dt scheme`. `run.sh` stores
that, together with `NPROC`, in `.nproc` and regenerates `BC_FIELD/` when any of
them change.

### injection

`step1_prepare_fk_filed.py` computes an FK plane-wave solution (`DATA/FKMODEL`) on the
discontinuity surfaces with `wsem.fk` and writes their `BC_FIELD/` files, in parallel
over faces under MPI (single node only, see the note in the script).
`step2_benchmark.py` compares the result with the FK solution at the receivers:

```bash
mpirun -np $NPROC ./bin/xmesh3D
mpirun -np $NPROC ./bin/xgen_database
mpirun -np $N python3 step1_prepare_fk_filed.py
mpirun -np $NPROC ./bin/xasi
python3 step2_benchmark.py
```

The script writes one record per step, so its files only work with
`time_scheme: "Newmark"`.

## Curvilinear examples

`cube2sph` and `typhoon_sphere` need a `WSEM_USE_CURVSYS=ON` build and run the
workflow of [Curvilinear chunk on the sphere](mesh.md#curvilinear-chunk-on-the-sphere-wsem_use_curvsyson):
`xcube2sph` runs between the database and the solver. For `cube2sph` the
sources and receivers are given in geographic coordinates and converted with
`step0_get_src_recv.sh`, which copies `DATA/*.in.geo` over `DATA/*.in` and runs
`xtrans_src_rec`. In `typhoon_sphere` the boundary fields are generated after
`xcube2sph`, because they need the deformed geometry.
