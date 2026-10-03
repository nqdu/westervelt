# Thermoelastic (TASI) example

Monolithic implicit solve of the coupled system of
[`docs/theory/heat.pdf`](../../docs/theory/heat.pdf): Newmark-β for the
displacement, Crank–Nicolson for the temperature (§5), assembled as the block
system of eq. (29) and solved each step with block-Jacobi preconditioned GMRES
(§6).

```
./run.sh          # mesh -> database -> xtasi
python3 benchmark.py
```

A unit heat pulse is released at the centre of a uniform 10×10×10 elastic cube.
The temperature diffuses; the thermal stress `-γθδ_ij` pushes the solid outwards;
the solid's strain rate feeds back into the thermal field. `xtasi` is the ordinary
forward driver — same shape as `xasi` and `xfwd_el` — so sources, receivers,
seismograms and snapshots all work the usual way. `TASISolver` owns the step and
drives `ElasticSolver` and `HeatSolver` as state containers rather than through
their own time loops.

Outputs: `seismograms_el.h5` (displacement), `seismograms_heat.h5` (the **total**
`T₀ + θ`), `snap_it*.h5` (mechanical) and `snap_heat_it*.h5` (temperature).

## Restrictions the deck is built around

These are real, and `TASISolver::build()` refuses rather than working around
them:

* **`time_scheme: "NewmarkImplicit"`.** It names the whole coupled scheme. The
  explicit solvers refuse it in turn, so it cannot be run through the wrong loop.
* **No PML, no sponge, no attenuation.** The PML and viscoelastic force kernels
  advance memory variables *as they form the stress*. A Krylov solver applies its
  operator many times per step on arbitrary vectors, so calling them from
  `Adotx` would march those variables on Krylov noise. Hence `abc_type: "None"`.
* **Host only, for now.** `--gpu_mode` is accepted but refuses, with a message
  naming what is unfinished. The thermoelastic coupling kernels themselves DO
  run on the device (`src/kernels/gpu/thermoelastic.cu`, checked against the
  host kernels by the `ThermoelasticKernelGpu` cases in
  `tests/unit_tests/thermoelastic.cpp`); what is not finished is the
  preconditioned Krylov path this solver drives. See AGENT.md section 12.
  `benchmarks/slurm_tasi_gpu.sh` treats the refusal as a pass and turns into a
  CPU-vs-GPU seismogram comparison the moment the guard is removed -- the whole
  signal in this deck *is* the coupling, so agreement is exactly the check that
  it is present on the device.

The fluid block and the acoustic–elastic interface terms of eq. (25) are carried
by `SpMatOpTASI` and covered by `tests/integration_tests/tasi_operator.cpp`, but
this deck has no acoustic region, so it exercises the solid + temperature system.

## What the benchmark checks

No closed form exists for this problem, so `benchmark.py` sweeps the thermal
expansion coefficient α — the last field of the `heat` property string,
`"3 0 rhocv k alpha"` — rebuilding the database for each value, and checks five
things that do have known answers.

| check | why it bites |
|---|---|
| `α = 0` leaves the solid **exactly** at rest | `γ = 3κα` multiplies every path from Θ into the U row, so any leak shows at full precision, not as a small discrepancy |
| doubling `α` doubles `max\|u\|` | `γ` enters the U row linearly while the coupling is weak |
| heating pushes the solid **outward** | linearity fixes the magnitude of `C_uθ`; only the direction fixes its sign |
| strong coupling **cools the peak** | the `T₀C_uθᵀ` term of eq. (21) row 3 drains the thermal peak into the solid |
| strong coupling **warms the far field** | the dilatation it drives carries energy outward far faster than conduction |

The last two must hold *together*: a sign error on that term would reverse both
at once. Reading a single receiver cannot show both, and the peak lives at the
source, which is why the peak is taken from the solver's own `max norm
temperature perturbation` line rather than from a seismogram.

Last run, at `α = 5×10⁻²` against the uncoupled reference: the peak is 27.2 %
lower, the receiver at `r = 2` is 3.83× warmer, and doubling `α` gives ×2.0000.
GMRES averages 2.0 iterations per step uncoupled and 8.4 strongly coupled — the
preconditioner working as §6 intends.
