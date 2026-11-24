# Examples

Every directory under `EXAMPLES/` is a complete run directory. You can run it as it is,
or copy it as a starting point for your own model. The inputs are in `DATA/`:
`mesh.yaml`, `config.yaml`, `source.in`, `receivers.in`, and the `mesh_files/` and
`tomo_files/` they refer to where used. Output goes to `OUTPUT_FILES/`.

Build the code first (see the [README](../README.md)). The commands below assume the
binaries are in the repository's `bin/`, which is `../../bin` seen from an example
directory. Many examples also have a `bin` link pointing there. The file formats are
described in [mesh.md](mesh.md).

## Contents

- [Running an example](#running-an-example)
- [The examples](#the-examples)
- [Mesh helpers](#mesh-helpers)
- [Examples with boundary fields](#examples-with-boundary-fields)
- [Curvilinear examples](#curvilinear-examples)
- [Long runs in several jobs](#long-runs-in-several-jobs)
- [The Westervelt solver (`xwestervelt`)](#the-westervelt-solver-xwestervelt)
- [Limitations](#limitations)

## Running an example

Unless the example has its own script, run these three steps from its directory:

```bash
cd EXAMPLES/solid_model
mkdir -p OUTPUT_FILES
mpirun -np 4 ../../bin/xmesh3D
mpirun -np 4 ../../bin/xgen_database
mpirun -np 4 ../../bin/xfwd_el           # add --gpu_mode in a GPU build
```

Use the same number of ranks for all three steps. Replace `xfwd_el` by the solver that
matches the physics of the example:

| Solver | Physics |
|---|---|
| `xfwd_el` | Elastic solid only |
| `xfwd_ac` | Acoustic fluid only |
| `xwestervelt` | Fluid only, nonlinear (Westervelt equation); see [below](#the-westervelt-solver-xwestervelt) |
| `xasi` | Fluid and solid, coupled |
| `xgasi` | `xasi` with self-gravity |
| `xtasi` | Thermoelastic, implicit (`time_scheme: "NewmarkImplicit"`) |
| `xfwd_heat` | Heat conduction |
| `xfwd_grav0` | Reference gravity field only (a single Poisson solve) |

Many examples come with numbered helper scripts:

| Script | What it does |
|---|---|
| `step1_get_profile.sh` (or `.py`) | Makes a vertical slice of points and locates it in the mesh with `xcreate_slice`. |
| `step2_plot.sh <snapshot>` | Interpolates a snapshot onto the slice with `xinterp_slice` and plots it (needs GMT). |
| `step3_plot_movie.sh` | Turns the snapshots into `animation.gif`. |
| `step4_benchmark.py` (or `benchmark.py`) | Compares the seismograms with a reference solution. |

## The examples

| Example | Solver | What it shows | How to run |
|---|---|---|---|
| `solid_model` | `xfwd_el` | Elastic half-space, internal mesh, constant model given inline | three steps, then `step1`-`step4` |
| `fluid_model` | `xfwd_ac` | Acoustic counterpart of `solid_model` | three steps, then `step1`-`step4` |
| `half_space` | `xfwd_el` | Elastic half-space against an analytic solution, `time_scheme: "RK"` | three steps, then `step4_benchmark.py` |
| `viscoelastic` | `xfwd_el` | Attenuation in a solid, against a reference solution | three steps, then `benchmark.py` |
| `viscoacoustic` | `xfwd_ac` | Attenuation in a fluid | `./run.sh [NPROC] [--gpu_mode]` (includes the benchmark) |
| `powerlaw_acoustic` | `xfwd_ac` | Power-law attenuation: measured attenuation and phase speed against [Westervelt.pdf](theory/Westervelt.pdf) (7)-(8) | `./run.sh [NPROC] [BINDIR]` |
| `westervelt` | `xwestervelt` | Finite-amplitude plane wave against the Fubini and Mendousse solutions | `./run.sh [BINDIR]`; see [below](#the-example) |
| `coupling_ac_el` | `xasi` | Water over a seabed: fluid-solid coupling, against SPECFEM | three steps, then `step1`-`step4` |
| `injection` | `xasi` | A plane wave injected through `discontinuity` surfaces | see [below](#injection) |
| `heat_point_source` | `xfwd_heat` | Diffusion of a point heat source | `./step1_run.sh [NPROC] [--gpu_mode]`, then `python3 step2_benchmark.py` |
| `thermoelastic` | `xtasi` | Heat pulse in a solid cube, coupled implicit solve | `./run.sh`; see its `README.md` |
| `thermo_acoustic_solid` | `xtasi` | `thermoelastic` with a water layer: all the fluid-solid-heat coupling terms | `./run.sh`; see its `README.md` |
| `global_infinite_gravity` | `xfwd_grav0` | Self-gravity of a PREM Earth, with infinite elements outside | `./run.sh [NP]`; see its `README.md` |
| `global_point_force` | `xgasi` | The SPECFEM3D_GLOBE `point_force` benchmark | see its `README.md` (needs a quadratic build) |
| `typhoon_cart` | `xasi` | Free surface driven by a tropical cyclone | `./run.sh NPROC [--gpu_mode]`; see its `README.md` |
| `cube2sph` | `xasi` | A 35-degree chunk of a sphere of radius 3271 | see [below](#curvilinear-examples) |
| `typhoon_sphere` | `xasi` | `typhoon_cart` on a 3.6-degree chunk of the Earth | `./run.sh NPROC [--gpu_mode]`; see its `README.md` |
| `adjoint/` | `xfwd_el`, `xfwd_ac`, `xasi` | Sensitivity kernels of a waveform and a traveltime misfit | see [adjoint.md](adjoint.md) and `EXAMPLES/adjoint/README.md` |

`solid_model/run.sh` and `fluid_model/run.sh` are out of date: they call `xgenerate_mesh`,
which no longer exists, and `fluid_model/run.sh` calls `xfwd_el`. Use the three steps
above for these two.

## Mesh helpers

`coupling_ac_el` defines two materials in `mesh.yaml`: tag 1 is the solid seabed and tag
0 the water column. The mesher finds the coupling surface between them by itself (see
[Material types](mesh.md#material-types)).

`EXAMPLES/coupling_ac_el/DATA/mesh_files/benchmark.py` shows how to write a non-flat
interface file, such as bathymetry, on a finer control grid with `numpy` (format in
[Interface file format](mesh.md#interface-file-format)).

## Examples with boundary fields

*Driven* surfaces (`dirichlet`, `neumann`, `discontinuity`) read time series of
prescribed values from `BC_FIELD/`, in the layout of
[Boundary field files](mesh.md#boundary-field-files). Two examples show how to generate
them.

### typhoon_cart and typhoon_sphere

These drive the free surface (a
[prescribed free surface](mesh.md#free-surface-and-special-surfaces)) with the pressure of
a model tropical cyclone (the Holland model): `neumann_traction` on the solid side and
`dirichlet_pressure` on the water side. `wind_field/make_bc_fields.py` reads the face
geometry from `mesh.h5` and writes both files.

It supports both time schemes, following `simulation.time_scheme` in `config.yaml`:

- **Newmark:** one record per step.
- **RK:** one record per stage, at the times set by `simulation.RK.gamma`. The fields are
  integrated accurately enough to keep the scheme's 4th order in time.

`python3 wind_field/make_bc_fields.py --key` prints `nstep dt scheme`. `run.sh` stores
that, together with the number of ranks, and regenerates `BC_FIELD/` when any of them
change.

### injection

`step1_prepare_fk_filed.py` computes a plane-wave solution in a layered model
(`DATA/FKMODEL`) on the discontinuity surfaces with the frequency-wavenumber (FK) method,
and writes their `BC_FIELD/` files. It runs in parallel under MPI, on a single node (see
the note in the script). `step2_benchmark.py` compares the result with the FK solution at
the receivers:

```bash
mpirun -np 4 ./bin/xmesh3D
mpirun -np 4 ./bin/xgen_database
mpirun -np 4 python3 step1_prepare_fk_filed.py
mpirun -np 4 ./bin/xasi
python3 step2_benchmark.py
```

The script writes one record per step, so its files only work with
`time_scheme: "Newmark"`. It imports the `wsem` Python package (`tools/wsem`, linked
into the example directory), whose FK module needs a compiled Python extension. Build it
once as described in `tools/wsem/_internal/README.md` (it needs `pybind11`).

## Curvilinear examples

`cube2sph` and `typhoon_sphere` need a `WSEM_USE_CURVSYS=ON` build. They run the workflow
of [Curvilinear chunk on the sphere](mesh.md#curvilinear-chunk-on-the-sphere-wsem_use_curvsyson),
in which `xcube2sph` runs between the database and the solver.

- In `cube2sph`, the sources and receivers are given in geographic coordinates.
  `step0_get_src_recv.sh` copies `DATA/*.in.geo` over `DATA/*.in` and runs
  `xtrans_src_rec` to convert them.
- In `typhoon_sphere`, the boundary fields are generated after `xcube2sph`, because they
  need the bent geometry. Its `bin` link points to `build_curv/bin`, a separate
  curvilinear build; set `BIN=...` to use another directory.

## Long runs in several jobs

A forward run can be split into consecutive jobs, each shorter than your batch system's
time limit. Two optional keys of the `simulation` block control it:

```yaml
simulation:
  nstep: 5000          # steps of THIS job
  it_begin: 0          # global index of this job's first step (default 0)
  save_restart: true   # write the state after the last step (default false)
```

- A job with `save_restart: true` writes its final state, at global step
  `it_begin + nstep - 1`, to `OUTPUT_FILES/RESTART/<physics>_it<step>.h5`. `<physics>` is
  `acoustic` (`xfwd_ac`), `elastic` (`xfwd_el`), `asi` (`xasi`), `gasi` (`xgasi`) or
  `westervelt` (`xwestervelt`), and `<step>` has 8 digits.
- A job with `it_begin > 0` loads the restart file of step `it_begin - 1` before its first
  step. It stops if that file is missing, or was written with another `dt`, time scheme
  or number of ranks.
- Sources and boundary fields are evaluated at the global step. So the jobs together give
  the same traces as one straight run; with the same binary and the same number of ranks
  they agree bit for bit.

For example, 10000 steps in two jobs of 5000:

```bash
# job 1: it_begin: 0,    nstep: 5000, save_restart: true
mpirun -np 4 ./bin/xasi      # -> seismograms_el.h5, seismograms_ac.h5
# job 2: it_begin: 5000, nstep: 5000 (and save_restart: true to continue)
mpirun -np 4 ./bin/xasi      # -> seismograms_el_it00005000.h5, seismograms_ac_it00005000.h5
```

**Seismograms.** Each job writes its own seismogram files, so no job overwrites those of
the jobs before it. The first job (`it_begin: 0`) writes the usual
`seismograms_<el|ac>.{h5,bin}`. A later job adds its first global step to the name:
`seismograms_<el|ac>_it<step>.{h5,bin}`. Each file holds `nstep` samples per trace. The
full record of a trace is the per-job traces joined in order of `it_begin`. Each file
records the time of its first sample and its first global step:

- in an h5 file, as the attributes `header/t0` and `header/it_begin`;
- in a `.bin` file, as a header `dt, t0` (floating point, in the build's precision) and
  `npts, nrecvs, it_begin` (integers), followed by one record per trace:
  `[name length (int), name, npts samples]`.

Snapshots are named by the global step, so they do not collide either.

**Input time series** must cover the whole run:

- Boundary field files: generate them with `nstep` set to the total (10000 here), then set
  `nstep` back to the job length. The typhoon `run.sh` regenerates `BC_FIELD/` whenever
  `nstep` changes, so run the solver of each job directly, as above.
- An external source time function (`source.use_external_stf`) needs at least
  `it_begin + nstep` samples. Every job reads the same file.

**Restrictions.**

- Only forward runs can be split, and only with `adjoint.save_state.type: "none"`.
- `xfwd_el`, `xfwd_ac`, `xasi`, `xgasi` and `xwestervelt` support it. `xtasi` and
  `xfwd_heat` refuse both keys.

## The Westervelt solver (`xwestervelt`)

`xwestervelt` solves the Westervelt equation, which describes sound waves of finite
amplitude in a fluid: the wave steepens as it travels, and energy moves into higher
harmonics. It is written in pressure form ([Westervelt.pdf](theory/Westervelt.pdf)
eq. (5)), with the fluid's attenuation (constant Q, or a
[power law](mesh.md#power-law-fluid)):

```text
d2/dt2 (g_kappa * p) - div(rho^-1 grad p) - (beta / kappa0^2) d2/dt2 (p^2) = f
```

Here `p` is the pressure, `g_kappa * p` the attenuation operator applied to it, and
`kappa0 = rho vp^2` the bulk modulus (the phase modulus at `freq_ref` for a power-law
fluid).

**Inputs.** The workflow is the usual one, with `xwestervelt` as the solver. The mesh
must contain fluid elements only. The nonlinearity coefficient `beta = 1 + B/2A` comes
from the optional last column of the fluid model, `rho vp [Qkappa] alpha0 beta` (see
[Tomography file format](mesh.md#tomography-file-format)). Without it, the fluid is
linear.

**Time stepping.** Use `time_scheme: "Newmark"` or `"RK"`. With `beta = 0`, the result is
identical to the linear step. The run stops, naming the step and the largest `|p|`, when
the wave is about to form a shock on the mesh, which the equation cannot represent. The
absorbing layers (PML or sponge) stay linear.

**Sources.** A pressure source (type 0) of amplitude `P` with time function `S(t)` is the
load `f = (P / kappa0(x_s)) S(t) delta(x - x_s)`. In a homogeneous fluid this means

```text
p_tt - kappa0 div(rho^-1 grad p) - ... = P S(t) delta(x - x_s)
```

in the solver's units (SI when every `scaling.*` factor and `scaling_length` is 1). In
other units, the physical load is `(P L^3/T^2) S(t) delta(x - x_s) / kappa0`, with `L` =
`scaling_length` and `T = L sqrt(scaling.density / scaling.modulus)` the time unit. Because
the nonlinearity depends on the amplitude, **rescale `P` when you change units**. A force
source (type 1) `F` is the dipole `f = div(F delta(x - x_s))`. Both are the same loads
`xfwd_ac` uses. So for the same source, the linear `p` of `xwestervelt` equals the
*potential* `chi` of `xfwd_ac` (not its pressure). `EXAMPLES/westervelt/equivalence.py`
checks this.

**Boundary conditions.**

- `dirichlet` surfaces prescribe `[p][dp/dt][d2p/dt2]`, and `neumann` surfaces prescribe
  `rho^-1 dp/dn`. Both are in the solver's units: pressure unit `scaling.force * L`, time
  unit `L sqrt(scaling.density / scaling.modulus)`.
- `free` and `fixed` set `p = 0`.
- A surface without a condition is rigid: `rho^-1 dp/dn = 0`.

`EXAMPLES/westervelt/make_bc.py` writes a prescribed pressure.

**Outputs.**

- Seismograms: `OUTPUT_FILES/seismograms_wv.{h5,bin}`, laid out like `seismograms_ac`.
  `NET.STA.BXP.semp` is the pressure (`seismograms.fields.pressure`), and
  `NET.STA.BXP.sema` its second time derivative (`seismograms.fields.acceleration`), both
  in physical units.
- Snapshots: `snap_wv_it<step>`, field `"pressure"` only.
- Restart files: `RESTART/westervelt_it<step>.h5`.

Displacement, velocity and strain seismograms, and the other snapshot fields, do not
exist in the pressure form and are refused at start-up.

**Units.** `beta` is stored as given, and the solver converts it to its own units. Any
consistent scaling works for a lossless fluid. An attenuating fluid needs a time unit of
1 s, like `xfwd_ac` (see [Units and scaling](mesh.md#units-and-scaling)).

**Not supported** (refused at start-up): solids or other materials in the mesh (there is
no fluid-solid coupling), a `discontinuity` (wavefield injection) surface,
`time_scheme: "NewmarkImplicit"`, and `adjoint.save_state.type: "backward"`. The adjoint
run, `xwestervelt --adjoint`, is described in
[adjoint.md](adjoint.md#westervelt-xwestervelt---adjoint).

### The example

`EXAMPLES/westervelt/run.sh` drives a column of fluid from its top surface with a 10 Hz
sine wave of amplitude 5.1 MPa, chosen so that a shock would form after 3000 m. Then
`benchmark.py check` compares the harmonics at five receivers (at 0.1 to 0.9 of the shock
distance) with:

- the Fubini solution (lossless);
- the Mendousse solution (`y0 = 2`, Gol'dberg number 4);
- `reference1d.py`, an independent 1-D finite-difference solution of the same equation.

It also checks that 4 ranks give the same result as 1, and that rescaled units give the
same result as unit scaling. It writes `westervelt_lossless.png` and
`westervelt_lossy.png` (waveforms against the 1-D reference).

The other figures in the directory were made from the same runs and are not regenerated
by `run.sh`: `westervelt_fubini.png` (waveforms and harmonic amplitudes against Fubini),
`westervelt_p_vs_t.png` (the record at 0.9 of the shock distance, linear, lossless and
lossy), `westervelt_p_vs_x.png` (pressure along the column from 320 receivers), and
`westervelt_gaussian_*.png` (a Gaussian pulse instead of the sine: `make_bc.py --stf
gaussian`, `drive_gaussian` in `params.py`).

## Limitations

- `solid_model/run.sh` and `fluid_model/run.sh` are out of date; use the three-step
  workflow for these two examples.
- The `injection` generator writes Newmark records only, and runs on a single node.
- Some examples (`global_point_force`, `typhoon_sphere`) need a quadratic or curvilinear
  build, kept in its own output directory. Their `README.md` files and scripts also
  contain settings for one particular cluster, which you will need to adapt.
- `xwestervelt` runs on fluid-only meshes, without injection surfaces.
