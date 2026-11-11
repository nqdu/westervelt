# thermo_acoustic_solid — TASI with a fluid: water over a heated solid

The companion to [`../thermoelastic`](../thermoelastic). That deck is a solid
cube, and it exercises the solid half of the monolithic system of
[`docs/theory/heat.pdf`](../../docs/theory/heat.pdf) (29). This one adds a water layer,
which is what it takes to reach the other half.

```
   z = +4   free surface
            ~~~~~~~~~~~~~~~~  water, rho = 1, vp = 2
   z =  0   seafloor  =  Gamma_I, the "fluid_solid" coupling surface
            ################  solid, rho = 2, vp = 3, vs = 1.5
   z = -2   * heat source
   z = -8   bottom
```

16 × 16 × 12 units, 10 × 10 × 12 elements, closed on every side. A heat pulse
2 units under the seafloor: the temperature diffuses, the thermal stress
`-gamma theta` lifts the seafloor, the lift radiates into the water, and the
water's pressure changes feed back into the thermal field. Displacement,
acoustic potential and temperature are solved together each step.

The fluid heat equation is the selected one of heat.pdf section 3: capacity
`h_f + gamma_f^2 T0 / kappa_f` and the acoustic acceleration coupling
`D = T0 B_f^T`, integrated over a step through the difference of the Newmark
accelerations (45). There is no fluid dilatation flux and no thermal interface
term any more.

## Why it exists

The coupling kernels implement heat.pdf (32)-(34). The solid-only deck runs two
of them end to end. This one runs them all:

| term | kernel | reached here by |
|---|---|---|
| `C_s` | `add_thermal_stress_force` | the solid, as in `../thermoelastic` |
| `H_s = T0 C_s^T` | `add_strain_rate_heat_solid` | the solid |
| `B_f` | `add_thermo_acoustic_coupling` | **the water** — `heat.materials` names `fluid` |
| `D = T0 B_f^T` | `add_thermo_acoustic_coupling_transpose` | **the water** |
| `Q` | `add_interface_normal_scatter` | **the seafloor** |
| `Q^T` | `add_interface_normal_gather` | **the seafloor** |

It is also the first deck to run `xtasi` with a fluid at all, which is how the
two solver bugs recorded in `.claude/AGENT.md` were found.

## Run it

```bash
./run.sh 4                # nprocs; add --gpu_mode for a CUDA build
python3 benchmark.py 4    # the six checks below (~15 min at 4 ranks)
```

| stage | command | writes |
|---|---|---|
| 1 | `mpirun -np N ../../bin/xmesh3D` | `OUTPUT_FILES/mesh.h5` |
| 2 | `mpirun -np N ../../bin/xgen_database` | `OUTPUT_FILES/database.h5` |
| 3 | `mpirun -np N ../../bin/xtasi` | `seismograms_{el,ac,heat}.h5`, snapshots |

## The restrictions, and why the deck looks like this

`TASISolver::build()` refuses rather than working around them:

* **`time_scheme: "NewmarkImplicit"`** names the whole coupled scheme —
  Newmark-β for the displacement *and* for the acoustic potential, Crank–Nicolson
  for the temperature.
* **No PML, no sponge, no attenuation.** Those kernels advance memory variables
  as they form the stress, and a Krylov solver applies its operator many times
  per step on arbitrary vectors, so calling them from `Adotx` would march those
  variables on Krylov noise. Hence `abc_type: "None"` and a closed box.

`dt = 0.02` is well under the recommended `0.0288` not because the implicit step
needs it — it has no stability limit — but because `benchmark.py` runs the same
deck through the **explicit** `xasi`, which does.

## What the benchmark checks

No closed form exists for a heat pulse under a water layer, so `benchmark.py` does
not compare against one. It leans on eight things that do have known answers,
and each is chosen so that some specific part of the assembly is what fails it.

```
$ python3 benchmark.py 4
A  xtasi vs xasi, alpha = 0, explosion source
  pass  solid displacement: 0.18% of peak (TE.S000.BHZ.semd), corr 1.0000  [tol 1.5%]   (raw, unfiltered: 5.1%)
  pass  fluid displacement: 0.39% of peak (OC.W005.BHZ.semd), corr 1.0000  [tol 1.5%]   (raw, unfiltered: 6.9%)
  pass  fluid pressure: 2.06% of peak (OC.W005.BXP.semp), corr 0.9957  [tol 5.0%]   (raw, unfiltered: 118.6%)

B  alpha = 0, heat source: nothing may move
  pass  all 21 mechanical channels are identically zero at every sample

C  weak coupling is linear in alpha (alpha = 0.0001)
  pass  doubling alpha scales solid |u| by x1.9973 (expected x2)
  pass  doubling alpha scales water |p| by x1.9982 (expected x2)

D  heating lifts the seafloor and compresses the water
  pass  TE.S000 uz = +1.4735e-05 (up is +), OC.W005 p = +2.1285e-04 (compression is +)
  pass  TE.S002 u_radial = +8.7875e-06 (heating expands, so outward is +)

E  strong coupling (alpha = 0.01) drains the thermal peak into the mechanics
  pass  peak |theta| 2.7007e-01 vs 2.9886e-01 uncoupled (9.6% lower)
  pass  TE.S002 max |theta| 1.7609e-02 vs 9.0942e-03 uncoupled (x1.94, largest excursion is cooling; uncoupled it can only warm)

F  each path into the water carries the signal on its own
  pass  solid alpha only (interface Q_uchi): max |p| = 2.3753e-03
  pass  fluid alpha only (volume C_thetachi): max |p| = 2.6676e-04

G  the heat that came out is the heat that went in
  pass  quadrature: sum(w*J) = 3071.99993 vs the exact volume 3072
  pass  alpha = 0: int rho*cv*theta dV = 0.996692 vs the injected 1 (-0.33%)
  pass  alpha_solid = 0.05: heat -0.650483 + T0*int(gamma div u) +1.649451 = 0.998968 (-0.10%); the mechanical term is 165% of the budget

H  the coupling surface
  pass  jacoSFw integrates to 256.000000 vs the exact area 256
  pass  the paired points coincide: worst |x_fluid - x_solid| = 0.000e+00
  pass  normal displacement across it: int u_z dS = 4.436968e-04 (fluid) vs 4.415962e-04 (solid), 0.47% apart [weak condition, bound 10%; read from the alpha = 0.05 run above]

thermo_acoustic_solid: OK
```

**A is the one that matters most.** With `alpha = 0` the thermal row decouples
completely and the TASI system collapses to the plain acoustic–elastic problem
— which `xasi` solves explicitly, through a different assembly, a different time
scheme and a different interface implementation. It is the only check here that
tests the fluid block and `Q_uchi` against code that shares none of theirs.

**B** is the precision check: `gamma = 3 kappa alpha` multiplies every path out
of the thermal row, so at `alpha = 0` a leak anywhere — a stray term, a sign on
the wrong block, a load built from the wrong history vector — shows at full
precision instead of as a small discrepancy.

**F** exists because C, D and E all have both routes into the water open at
once, and would pass with either one dead.

**G is the only check that fixes a scale.** A to F are ratios, signs, and a
comparison against another run at `alpha = 0` — between them they would accept
any consistent rescaling of the coupling. G integrates over the mesh with the
solver's own quadrature and compares against a number that is known in advance:

```
int rho*cv*theta dV  +  T0 int gamma*div(u) dV  =  Q_injected
```

the thermal equation integrated over an insulated domain and then over time. At
`alpha = 0` it reduces to *the heat that came out is the heat that went in*, and
fixes the source magnitude, the thermal mass and the zero-flux boundary across
two materials at once. At `alpha_solid = 5e-2` the mechanical term reaches
**165%** of the injected heat — the thermal content has gone *negative*, the
mechanics having taken more than everything that was put in — and the budget
still closes to 0.10%. That is what pins the `T0 C^T` pairing: the two coupling
blocks have to be exact transpose partners with that factor, or the mechanical
term cannot pay for the heat the thermal row lost.

**What G cannot do** is fix the constant in `gamma = 3 kappa alpha`, because the
identity is a property of the equations and holds for any gamma used
consistently. That constant is pinned instead on one element, against a closed
form, by two unit tests in `tests/unit_tests/thermoelastic.cpp`:
`ThermoelasticKernel.SolidCouplingMagnitudeMatchesVolumeIntegral` and
`.ThermoAcousticCouplingIsDiagonal`. Before the first of those existed, changing
`3*kappa*alpha` to `1*kappa*alpha` left seven of the nine solid kernel tests
passing and every check in this file passing.

**H** checks the surface the interface operators integrate over: its quadrature
weights sum to the exact area, and the two sides' node lists refer to the same
physical points. The displacement comparison is a *weak* condition — the
coupling enforces it through the equations, not pointwise — so it bounds rather
than pins; what a 10% bound excludes is an interface that is decoupled,
mis-paired, or wrongly signed.

### Two things the numbers say about the solver

**The pressure channel needs filtering, and that is not a dodge.** A point
source radiates into every wavenumber the mesh can hold; what sits above the
resolved frequency is grid-scale content that neither solver represents, and
each carries its own. In the displacement that is a few percent of peak. In the
pressure it is everything: `BXP` is `chi''`, so the second time derivative
weights it by `omega^2`. Raw, the two pressure traces differ by **118% of peak**
and correlate at 0.06; below 0.5 Hz they differ by **2.1%** and correlate at
0.996. `benchmark.py` prints both, so the filter can never flatter the result
without saying so.

**A weakly coupled TASI run has a noise floor set by the thermal row.**
`gmres_rtol` is relative to the whole residual. The thermal row is `O(theta)`
whatever `alpha` is; the mechanical rows are `O(alpha)`. So the mechanical
response is only resolved to `gmres_rtol` *relative to the thermal scale*, and
shrinking `alpha` walks it into that floor. The linearity ratio makes it
visible, because it is spoiled from both sides:

| alpha | 1e-6 | 1e-5 | **1e-4** | 3e-4 | 1e-3 |
|---|---|---|---|---|---|
| solid `max|u(2a)|/max|u(a)|` | 1.869 | 1.909 | **1.9973** | 1.985 | 1.830 |
| water `max|p(2a)|/max|p(a)|` | 1.615 | 1.984 | **1.9982** | 1.965 | 1.686 |

Above `1e-4` the genuine two-way feedback — the `O(alpha^2)` part, which is what
check E is about — stops being negligible. Below it, the Krylov floor takes
over. `1e-4` is the bottom of the U, which is why C and D use it.

## Limits worth knowing

1. **`alpha` cannot be pushed as far here as in `../thermoelastic`.** That deck
   sweeps to `5e-2`; this one diverges there. `kappa` is larger (12 in the
   solid, 4 in the water, against 2.67), and with a large `alpha` in the
   **fluid** the run blows up outright — `max |p|` reached `2.6e+14`. `1e-2` is
   strongly coupled (GMRES 2.8 -> 5.3 iterations per step) and stable; the
   boundary is somewhere between `1e-2` and `5e-2` and has not been mapped.
2. **The box is closed**, because the TASI operator forbids an absorbing layer.
   Everything after the first couple of transits is reverberation — visible as
   the ringing in `benchmark.png`. The checks are amplitude ratios and signs,
   which survive that; a travel-time check would not.
3. **The storm of unresolved content above `0.75` Hz** is inherent to a point
   source on a 10x10x12 mesh. A wider source or a finer mesh would shrink it,
   at a cost the example does not need to pay.

## Files

```
DATA/mesh.yaml                  two layers, the seafloor as a material discontinuity
DATA/config.yaml                materials + heat for BOTH regions, NewmarkImplicit
DATA/source.in                  the heat pulse -- the deck's own driver
DATA/source_mech.in             an explosion, for benchmark.py's check A only
DATA/receivers.in               3 in the solid, 3 in the water
run.sh                          mesh -> database -> xtasi
benchmark.py                    the eight checks (+ benchmark.png)
```

## On GPU

`benchmarks/slurm_tasi_gpu.sh` step 4 runs this deck on CPU and on GPU and
compares the three seismogram files. That is what takes the fluid-volume and
interface kernels of `src/kernels/gpu/thermoelastic.cu` from kernel-level tests
to end-to-end ones — `../thermoelastic` has no fluid, so before this deck
existed those four kernels had never run on a device inside a real solve.

Last run (job 1043809, 4 ranks on 4 GPUs):

| file | worst CPU-vs-GPU difference |
|---|---|
| `seismograms_el.h5` (displacement) | 3.4e-05 of peak |
| `seismograms_ac.h5` (displacement + pressure) | 2.5e-04 of peak |
| `seismograms_heat.h5` (temperature) | 0, bit-identical |

GMRES averaged 3.5 iterations per step on both, and `max norm displacement`
agreed to 7 figures (1.6744625e-06 against 1.6744535e-06). The GPU ran the 150
implicit steps in 13.1 s against 31.1 s — a modest 2.4x, because at 1200
elements the per-step Krylov work is small enough that the launch overhead of a
GMRES iteration is a real fraction of it.

The acoustic file's figure moves between runs — 3.7e-04, 2.0e-04, 2.5e-04 over
three submissions of the same deck — because the GPU's reduction order is not
fixed and `chi''` amplifies a round-off perturbation faster than anything else
in the system. The tolerance in the slurm script is set with that in mind, and
a single run's number should not be read as a fixed property.
