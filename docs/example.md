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
mpirun -np $NPROC ./bin/<solver>          # add --gpu_mode for a GPU build (CUDA or HIP)
```

`<solver>` is the binary that matches the physics in `DATA/mesh.yaml`:

| solver | physics |
|---|---|
| `xfwd_el` | elastic only |
| `xfwd_ac` | acoustic only |
| `xwestervelt` | acoustic only, nonlinear (Westervelt), pressure form; see [below](#the-westervelt-solver-xwestervelt) |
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
| `powerlaw_acoustic` | `xfwd_ac` | power-law attenuation: measured alpha(f), c_p(f) against Westervelt.pdf (7)-(8) | `./run.sh [NPROC] [BINDIR]` |
| `westervelt` | `xwestervelt` | finite-amplitude plane wave against Fubini and Mendousse, MPI and rescaling checks; `equivalence.py`: beta = 0 against `xfwd_ac` | `./run.sh [BINDIR]` |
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

## Long runs in several jobs

A forward run can be split into consecutive jobs, each one shorter than the
allocation limit. Two optional keys of the `simulation` block control it:

```yaml
simulation:
  nstep: 5000                    # steps of THIS job
  it_begin: 0                    # global index of this job's first step, default 0
  save_restart: true             # write the state after the last step, default false
```

- A job with `save_restart: true` writes its state after its last step,
  global step `it_begin + nstep - 1`, to `OUTPUT_FILES/RESTART/<physics>_it%08d.h5`,
  where `<physics>` is `acoustic` (`xfwd_ac`), `elastic` (`xfwd_el`), `asi` (`xasi`),
  `gasi` (`xgasi`) or `westervelt` (`xwestervelt`).
- A job with `it_begin > 0` loads `<physics>_it<it_begin - 1>.h5` before its first step,
  and aborts if that file is missing or was written with another `dt`, time scheme
  or number of ranks.
- Sources are evaluated, and boundary fields read, at the global step
  `it_begin + it`. So the jobs together give the same traces as one straight run;
  on the same binary and partition they agree bit for bit.
- Each job writes its own seismogram files, so a job never overwrites those of
  the jobs before it. The first job, `it_begin: 0`, writes the usual
  `seismograms_<el|ac>.{h5,bin}`; a later job adds its first global step to the
  name, `seismograms_<el|ac>_it%08d.{h5,bin}`. Each file holds `npts = nstep`
  samples per trace, with `t0` the physical time of the first sample and `it_begin`
  its global step: the h5 attributes `header/t0` and `header/it_begin`, or in a
  `.bin` file the header `dt, t0` (`Real`), `npts, nrecvs, it_begin` (`int`), before
  the records `[name length (int), name, npts samples]`. Rerunning a job overwrites
  only its own file. Snapshots are named by the global step, so they do not collide either.

For example, 10000 steps in two jobs of 5000:

```bash
# job 1: it_begin: 0,    nstep: 5000, save_restart: true
mpirun -np $NPROC ./bin/xasi      # -> seismograms_el.h5, seismograms_ac.h5
# job 2: it_begin: 5000, nstep: 5000 (and save_restart: true to continue)
mpirun -np $NPROC ./bin/xasi      # -> seismograms_el_it00005000.h5, seismograms_ac_it00005000.h5
```

The whole record of a trace is the per-job traces concatenated in order of
`it_begin`.

Boundary-field files have to cover the total length: generate them with `nstep` set
to the total, here 10000, then set `nstep` back to the job length. The same holds
for an external source time function (`source.use_external_stf`): every job reads
the one file, which needs at least `it_begin + nstep` samples, so the total length,
and may be longer. The solvers evaluate the source time functions on this global axis, but keep only
one chunk of `source.nt_chunk` steps of it on the device at a time (0, the default,
is the whole job), so a late job of a long run does not hold the samples of the
jobs before it. Adjoint sources are chunked the same way. With
`adjoint.save_state.type: "checkpointing"`, `nt_chunk` is lowered to a divisor of
`nt_dump`, so each replayed segment starts a chunk. The typhoon
`run.sh` regenerates `BC_FIELD/` whenever `nstep` changes, so run the solver of
each job directly as above. Only
`SIMU_TYPE = F` with `adjoint.save_state.type: "none"` can use `it_begin > 0`.
`xfwd_el`, `xfwd_ac`, `xasi`, `xgasi` and `xwestervelt` support it; `xtasi` and
`xfwd_heat` refuse both keys.

## The Westervelt solver (`xwestervelt`)

`xwestervelt` integrates the Westervelt equation in pressure form,
`docs/theory/Westervelt.pdf` (5), with the fluid's attenuation (constant Q, or the
power law of [Power-law fluid](mesh.md#power-law-fluid)) and the nonlinear
coefficient `beta / kappa0^2`:

$$
\partial_t^2 (g_\kappa * p) - \nabla\cdot(\rho^{-1}\nabla p)
  - \frac{\beta}{\kappa_0^2}\,\partial_t^2 (p^2) = f .
$$

`kappa0 = rho vp^2` is the stored modulus (the phase modulus at `freq_ref` for a
power-law fluid) and `beta = 1 + B/2A` comes from the optional last column of the
fluid model, `rho vp [Qk] alpha0 beta` ([Tomography file format](mesh.md#tomography-file-format));
without it the fluid is linear. The workflow is the common one, with `xwestervelt` as
the solver; the mesh must hold fluid elements only.

**How it steps.** It wraps the acoustic solver: the pressure lives where `xfwd_ac`
keeps its potential (`chi`, `dchi`, `ddchi`), so the mass, stiffness, memory
variables, PML, sponge and boundary conditions are the acoustic ones. Only the mass
inverse is replaced, by a nodal solve for explicit Newmark
(`beta_N = 0`, `gamma_N = 1/2`): per node, with the lumped mass `m`, the lumped
`D_beta = sum jw beta/kappa0^2`, the predicted `P` and `v = Pdot^pr` and the force
`r`,

    a A^2 + b A + c = 0,  a = -d h^2,  b = m - 2 d (P + h v),  c = -(r + 2 d v^2),
    A = -2 c / (b + sqrt(b^2 - 4 a c)),

and under `time_scheme: "RK"` the algebraic `A = (r + 2 d v^2)/(m - 2 d P)`.
This is the step of Westervelt.pdf (47)-(50): `d^2(p^2)/dt^2` is the centred second
difference `[P^2_{n+2} - 2 P^2_{n+1} + P^2_n]/h^2` of (42)-(44), which equals
`2 P A + (v + h A)^2 + v^2`. (A product-rule form, `2 (Pdot^2 + P A)`, would drop
`h^2 A^2/2`, a term with a positive time average under which the mean pressure
drifts as the wave steepens: 6 % of the amplitude at 0.9 shock distances in this
example's setting.)

`beta = 0` is the linear step bit for bit. The run stops, naming the step and the
largest `|p|`, if the nonlinear mass `kappa_U^-1 - 2 beta p/kappa0^2` (26) or the
Jacobian of the step stops being positive -- in practice when the wave is about to
shock on the mesh. `D_beta` is zero in absorbing (PML or sponge) elements, so the
layers stay linear.

**Sources.** `f` is the plain load: unlike `xfwd_ac`, a pressure source is never
filtered by the compliance. A pressure-type source (type 0) of amplitude `P` and
time function `S(t)` is `f = (P/kappa0(x_s)) S(t) delta(x - x_s)`, i.e. in a
homogeneous fluid

    p_tt - kappa0 div(rho^-1 grad p) - ... = P S(t) delta(x - x_s),

in the solver's units (with every `scaling.*` and `scaling_length` equal to 1, SI). In
other units the physical load is `(P L^3/T^2) S(t) delta(x - x_s)/kappa0`, `L` the
`scaling_length` and `T = L sqrt(scaling.density/scaling.modulus)` the time unit: the
amplitude, which the nonlinearity depends on, has to be rescaled with the units (the
same holds for `xfwd_ac`'s pressure source, where only the linear amplitude moves). A
force-type source (type 1) `F` is the dipole `f = div(F delta(x - x_s))`, a body force
`-rho F`. Both are the nodal loads `xfwd_ac` assembles, so for the same source the
linear `p` of `xwestervelt` *is* `xfwd_ac`'s potential `chi` (not its pressure
`-chi_tt`): `EXAMPLES/westervelt/equivalence.py` checks that bit for bit.

**Boundary conditions.** `dirichlet` surfaces prescribe `[p][dp/dt][d2p/dt2]`,
`neumann` ones `rho^-1 dp/dn`, both in the solver's units (pressure unit
`scaling.force * L`, time unit `L sqrt(scaling.density / scaling.modulus)`);
`free` and `fixed` clamp `p = 0`; a surface without a condition is rigid,
`rho^-1 dp/dn = 0`. `EXAMPLES/westervelt/make_bc.py` writes a prescribed pressure.

**Outputs.** `OUTPUT_FILES/seismograms_wv.{h5,bin}`, laid out like
`seismograms_ac`: `<NET>.<STA>.BXP.semp` is `p` (`seismograms.fields.pressure`), and
`<NET>.<STA>.BXP.sema` its second time derivative (`seismograms.fields.acceleration`),
both physical. Snapshots `snap_wv_it<step>` offer `"pressure"` only. Restart files are
`RESTART/westervelt_it<step>.h5`. Displacement, velocity and strain seismograms and
the other snapshot fields do not exist in the pressure form and are refused at
start-up.

**Scaling.** `beta` is stored as given; the solver multiplies it by
`scale_pressure / scaling.modulus` (`scale_pressure = scaling.force * L`), the
nondimensional form of `beta p^2/kappa0^2`. Any consistent scaling works for a
lossless fluid; an attenuating one needs the time unit 1 s, like `xfwd_ac`
([Power-law fluid](mesh.md#power-law-fluid)).

**Not supported** (refused at start-up): solids or other materials in the mesh (no
fluid-solid coupling), a `discontinuity` (wavefield injection) surface,
`time_scheme: "NewmarkImplicit"` and `adjoint.save_state.type: "backward"`. The
adjoint run, `xwestervelt --adjoint`, is described in
[adjoint.md](adjoint.md#westervelt-xwestervelt---adjoint).

**The example.** `EXAMPLES/westervelt/run.sh` drives a column from its top surface
with a 10 Hz sine of amplitude `P0 = 5.1 MPa`, chosen for a shock-formation distance
of 3000 m, and `benchmark.py check` compares the harmonics at five receivers
(`sigma = z / 3000 m` from 0.1 to 0.9) with the Fubini solution (lossless), the
Mendousse solution (`y0 = 2`, Gol'dberg number 4) and `reference1d.py`, an independent
1-D finite-difference integration of the same equation and Prony model; it also
compares 4 ranks with 1 and rescaled units with unit scaling. It writes
`westervelt_lossless.png` and `westervelt_lossy.png` (waveforms against the 1-D
reference). The other figures in the directory were made from the same runs and are
not regenerated by `run.sh`: `westervelt_fubini.png` (waveforms and harmonic
amplitudes against Fubini), `westervelt_p_vs_t.png` (the record at `sigma = 0.9`,
linear, lossless and lossy), `westervelt_p_vs_x.png` (pressure along the column from
320 receivers), and `westervelt_gaussian_*.png` (a Gaussian pulse in place of the
sine: `make_bc.py --stf gaussian`, `drive_gaussian` in `params.py`).

## Curvilinear examples

`cube2sph` and `typhoon_sphere` need a `WSEM_USE_CURVSYS=ON` build and run the
workflow of [Curvilinear chunk on the sphere](mesh.md#curvilinear-chunk-on-the-sphere-wsem_use_curvsyson):
`xcube2sph` runs between the database and the solver. For `cube2sph` the
sources and receivers are given in geographic coordinates and converted with
`step0_get_src_recv.sh`, which copies `DATA/*.in.geo` over `DATA/*.in` and runs
`xtrans_src_rec`. In `typhoon_sphere` the boundary fields are generated after
`xcube2sph`, because they need the deformed geometry.
