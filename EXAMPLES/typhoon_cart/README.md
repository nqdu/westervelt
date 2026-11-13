# typhoon_cart — an ocean/land box driven by a tropical cyclone

A coupled acoustic–solid (`xasi`) run whose **free surface is driven** rather
than free: the pressure anomaly of a Holland tropical cyclone is prescribed on
the sea surface and on the land, and the seismic response is what comes out.

```
     land (elastic)          |          ocean (4 km of water)
 ------------------------ z=0 --------------------------------
  neumann_traction          |         dirichlet_pressure
        t = -p n            |        chi.. = -p, chi./chi integrated
 ========================================================== z=-4 km
                    crust / LID / asthenosphere (PREM)
 ========================================================== z=-100 km
```

* 400 × 400 × 100 km, 40 × 40 × 14 elements (10 km horizontally; 8 km in the
  solid, 2 km in the top layer), coast at `x = 0`.
* PREM with its own `Q_kappa`/`Q_mu`, tapered up to 9999 before every absorbing
  layer.
* C-PML on all five sides except the top.
* **No point source.** Everything the solver sees comes through the boundary.

## Run it

```bash
./run.sh 4                 # NPROC
./run.sh 4 --gpu_mode      # ... on GPU (from a build with CUDA)
```

or, under slurm with a CPU/GPU cross-check, `sbatch benchmarks/slurm_typhoon_cart.sh`.

The five stages, if you want them separately:

| stage | command | writes |
|---|---|---|
| 1 | `python3 DATA/mesh_files/make_model.py` | interfaces + `DATA/tomo_files/*.xyz` |
| 2 | `mpirun -np N ./bin/xmesh3D` | `OUTPUT_FILES/mesh.h5` |
| 3 | `mpirun -np N ./bin/xgen_database` | `OUTPUT_FILES/database.h5` |
| 4 | `python3 wind_field/make_bc_fields.py` | `BC_FIELD/*.bin.rank.*` |
| 5 | `mpirun -np N ./bin/xasi` | seismograms, snapshots |

`python3 check_typhoon.py` runs the physics checks; `make_model.py --check`
audits the Q taper; both are called by `run.sh`.

`BC_FIELD/` is **partition dependent** — which rank owns a free-surface face,
and the order within a rank, both come from METIS — so it is regenerated
whenever `NPROC` changes. It also depends on `nstep`, `dt` and the time scheme,
so `run.sh` keeps all of them in `.nproc` and regenerates the files when any
changes.

Both time schemes are supported. With `time_scheme: "Newmark"` there is one
record per step and `chi.`/`chi` are trapezoid integrals, the same rule Newmark
applies. With `"RK"` there is one record per stage, at the end-of-stage times
of `simulation.RK.gamma` (see `docs/mesh.md`), integrated with Simpson's rule so
the load keeps the scheme's 4th order.

## How the load gets in

`physical_groups.prescribed_free_surface.enabled: true` in `DATA/mesh.yaml` tells
the mesher to stop treating the free surface as a natural boundary. It splits it
by material (`src/generate_mesh/get_discon.cpp`):

| faces | surface | physics | `ncomp` | record per step (per stage under RK) |
|---|---|---|---|---|
| solid | `neumann_traction` | `el` | 3 | `[traction]` |
| acoustic | `dirichlet_pressure` | `ac` | 1 | `[chi][chi.][chi..]` |

`wind_field/make_bc_fields.py` fills both from one pressure field, reading the
face geometry out of `mesh.h5` with `tools/wsem` so the record order matches what
`BCManager` will read. Files go to `BC_FIELD/<surface>_<physics>.bin.rank.%05d`
(`IO::BCFIELD_DIR`) — note `docs/mesh.md` used to say `DATA/`.

**Sign and units, the two things worth getting right:**

* the fluid is written in the pressure potential with `u = grad(chi)/rho`, so
  `p = -rho psi.. = -chi..`; the prescribed acceleration is `chi.. = -p` and
  `chi.`, `chi` are its time integrals, both starting from zero.
* the solid takes the physical traction `t = sigma.n = -p n`, with `n` the
  outward normal stored on the surface. Under a low, `p < 0`, so `t` points
  **up** — the inverted barometer.
* every `scaling.*` is 1 and the mesh is in km with `rho` in g/cm³, so the
  solver's natural unit of stress is `km^2 (g/cm^3) / s^2 = 1 GPa`. The Holland
  model returns Pa, hence the `1e-9` in `typhoon_setup.PA_TO_CODE`.

> **Pressure seismograms carry the opposite sign.** `XX.*.BXP.semp` is `+chi..`,
> while the snapshot field named `pressure` is `-chi..`
> (`AcousticSolver::assemble_global_field`). The physical pressure is `-chi..`,
> so the seismogram channel is its negative. `check_typhoon.py` converts with an
> explicit `P_FROM_SEISMO = -1` rather than assuming either convention.

## The Q taper

The C-PML in this code is derived for an *elastic* medium and runs the elastic
law inside the layer even when attenuation is on, so intrinsic attenuation
reaching the PML leaves a spurious interface reflection of order `1/(4Q)`.
`xgen_database` checks for this and warns below `Q = 250`.

`typhoon_setup.taper_q` therefore ramps `Q` linearly up to 9999 over the **two
element rows before each absorbing side**, and the tomography grids put nodes
exactly on the ramp's breakpoints so the trilinear interpolation reproduces it
rather than approximating it. The target is `max(Q, 9999)`, never 9999 itself —
PREM's `Q_kappa` is 57823 and ramping *down* to 9999 would add attenuation to
the PML instead of removing it.

To see what it is for:

```bash
python3 DATA/mesh_files/make_model.py --no-taper && mpirun -np 4 ./bin/xgen_database
#   WARNING: attenuation is not tapered out before the PML.
#     min(Q) over absorbing elements = 80          <- PREM's asthenosphere
python3 DATA/mesh_files/make_model.py && mpirun -np 4 ./bin/xgen_database
#   (no warning)
python3 DATA/mesh_files/make_model.py --check
#   solid/Qminv: min(Q) in the PML = 9999 (model min = 600, floor = 250) -> OK
```

## The load is also tapered

The free surface runs over the PML columns too, so the prescribed pressure is
brought to zero with a cosine window over the three element rows before each PML
inner face (`typhoon_setup.load_taper`). Without it the absorbing layer is driven
directly, and with this geometry ~15% of the central anomaly still reaches the
`+x` layer. `make_bc_fields.py --no-taper` turns it off for comparison; the cost
of the taper is that the load has finite support instead of the true Holland
tail.

## What the checks assert

```
$ python3 check_typhoon.py
  [PASS] A prescribed pressure reaches the water: HYD080S -84.958 hPa vs prescribed -85.000 hPa (0.05%)
  [PASS] B seafloor uplift under the storm: OBS080 uz = +6.447 mm, half-space estimate 9.179 mm (ratio 0.70)
  [PASS] C displacement continuous across the coast: LAND010 +3.266 mm, OBS010 +3.809 mm (ratio 0.86)
  [PASS] C uz decays away from the storm
  [PASS] D u_xi reverses across the storm centre: OBS040 -0.4196 mm, OBS120 +0.6921 mm
  [PASS] E no growth in the last quarter: worst rms growth 1.0402 (limit 1.15)
```

Check A is the end-to-end one: the water column is 4 km against an acoustic
wavelength of ~58 km at the forcing frequency, so it is hydrostatic and the
hydrophone 200 m down must read exactly what the boundary files prescribe. It
tests the face ordering out of `mesh.h5`, the `BC_FIELD` byte layout, the
Pa → GPa scaling and the sign of `chi..` in one number.

Check B is the physics: for a uniform pressure `p` over a disc of radius `a` on
an elastic half space the centre deflection is `2 p a (1-nu^2) / E`, about 9 mm
for −85 hPa over 40 km of PREM crust.

The displacement checks read the *chunk* frame, not the raw components
(`typhoon_setup.local_frame`). On this Cartesian case that rotation is the
identity; `../typhoon_sphere` needs it, and sharing the code is what lets both
cases use the same thresholds.

## CPU vs GPU

`benchmarks/slurm_typhoon_cart.sh` runs the case both ways on the same partition
and the same boundary fields, and `check_typhoon.py --compare` diffs them. At
NP=4 the GPU is about 65× faster here (5.0 s of compute against 5 m 36 s).

The two agree to `2.7e-4` of peak on displacement and `3.0e-3` on pressure at
t = 30 s — and then drift apart, to `1.4e-2` and `3.6e-1` by t = 100 s. That
drift is round-off amplification, not a defect. The evidence is the shape of it:
the difference in the elastic `uz` at OBS080 starts at machine epsilon and grows
smoothly by sixteen orders of magnitude,

| t (s) | 0.2 | 2 | 5 | 10 | 20 | 40 | 60 | 100 |
|---|---|---|---|---|---|---|---|---|
| elastic `uz` | 1.9e-19 | 1.2e-13 | 3.8e-09 | 2.6e-08 | 4.9e-05 | 1.6e-04 | 1.2e-03 | 3.4e-03 |
| acoustic `chi..` | 5.9e-12 | 1.5e-09 | 4.8e-07 | 1.6e-05 | 1.4e-04 | 1.2e-03 | 1.4e-02 | 1.1e-01 |

and the first samples of every trace are bit-identical. A wrong index, stride or
sign would be O(1) from the first sample instead. The pressure drifts furthest
because `chi..` is a second time derivative — the least smooth quantity in the
system, and the one that amplifies a perturbation fastest.

The CPU does the same thing to itself. Running this case at NP=4 and at NP=2 —
same binary, same model, same boundary fields, only the reduction order differs —
gives, at t = 20 s: `9.9e-6` on elastic `uz` and `1.3e-3` on `chi..`, both grown
from zero, with the same ~100× ratio between the two channels. That is the same
size as the CPU-vs-GPU difference at the same time. For further scale, the
`regression_gasi` case documents 5.5e-3 between NP=1 and NP=2 on the CPU alone in
this float build.

So the comparison, and check A, are applied at 1.5 × `t_grow`, where the cyclone
is at full intensity but the drift has not taken over; the end-of-run figure is
printed alongside as information. Build with `WSEM_USE_DOUBLE=ON` if you need the two
to track each other over the whole run.

## Known limitations

1. **The storm's growth time is compressed.** A real cyclone deepens over hours;
   at a seismic time step that is ~10^5 steps and tens of GB of boundary fields,
   and the response would be entirely quasi-static — wavelengths far larger than
   any affordable domain, which a C-PML absorbs poorly. `typhoon_setup.STORM`
   therefore uses `t_grow_s = 20`, putting the dominant forcing at ~0.025 Hz
   where the 400 km domain and the PML can represent it. Every other parameter
   (Δp = −85 hPa, `rmax` = 40 km, `b` = 2, 10 m/s translation) is realistic.
   Raise `t_grow_s` and `nstep` together to move towards the real thing.
2. **This is not the double-frequency microseism source.** That comes from the
   *interaction* of opposing ocean waves, not from the surface pressure anomaly.
   What is modelled here is the direct loading — the "inverted barometer"
   deformation and the seismic transient from the storm's intensification.
3. **The storm barely translates.** At a realistic 10 m/s it moves 1 km in the
   100 s the case runs, so the signal is the intensification. A landfall run
   needs `nstep` an order of magnitude larger.
4. `dt = 0.02` s comes from `xgen_database`'s recommended step, which for this
   mesh is set by the 2 km-thick *land* elements at `vp = 5.8` km/s, not by the
   water.

## Files

```
typhoon_setup.py                geometry, PREM+Q, the two tapers, the storm. The
                                single definition the other scripts import.
DATA/mesh.yaml                  box, layers, materials, PML, prescribed_free_surface
DATA/config.yaml                materials, attenuation, dt/nstep, outputs
DATA/source.in                  zero sources
DATA/receivers.in               13 stations across the coast
DATA/mesh_files/make_model.py   interfaces + tomography (+ --check, --plot, --no-taper)
wind_field/holland_model.py     the cyclone pressure field
wind_field/make_bc_fields.py    -> BC_FIELD/*.bin.rank.*
check_typhoon.py                physics checks (+ --compare for CPU vs GPU)
run.sh                          all of the above
```
