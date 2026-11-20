# Adjoint kernels

Sensitivity (Frechet) kernels of a misfit with respect to the model, for the elastic
(`xfwd_el`), acoustic (`xfwd_ac`), coupled fluid-solid (`xasi`),
thermo-acoustic-solid (`xtasi`, see below) and Westervelt (`xwestervelt`, lossless
nonlinear fluid, see below) solvers. GASI has no adjoint yet: its
kernels have to be derived first, and `--adjoint` refuses to run there. Its
reconstruction of the forward field (SIMU_TYPE 'C') is in place for `subsample` and
`checkpointing`, as is TASI's (not `backward`: TASI's implicit step and conduction
cannot run backward in time, and GASI's auxiliary field has no absorbing-layer
cache); `tests/integration_tests/replay_coupled.sh` checks it.

## Workflow

```bash
# 1. forward run in the current model, saving its state for the adjoint run
#    (config.yaml: adjoint.save_state.type = checkpointing, backward or subsample)
mpirun -np $NPROC ./bin/xfwd_el

# 2. misfit and adjoint sources, from the synthetics and the data (same format)
python3 tests/adjoint_fd/misfit.py --type cc --syn OUTPUT_FILES/seismograms_el.h5 \
                                   --obs OBS/seismograms_el.h5 --tmin 5 --tmax 40 --taper 2

# 3. adjoint run: the forward field is rebuilt backward in time next to the adjoint
#    field, and the kernels go to OUTPUT_FILES/frechet.h5
mpirun -np $NPROC ./bin/xfwd_el --adjoint          # add --gpu_mode for a GPU build (CUDA or HIP)
```

For `xasi`, run `misfit.py` once per seismogram file (`seismograms_el.h5` with the
displacement, `seismograms_ac.h5` with `--measure semp`): the adjoint run reads the
adjoint sources of both. The total misfit is the sum of the two `misfit.txt`.

For `xtasi` there is a third file, the temperature (`seismograms_heat.h5`, measure
`semt`, written as `seismograms_adj_heat.h5`); it is optional, without it the
temperature has no adjoint source.

The adjoint run holds two solvers, the rebuilt forward field and the adjoint field,
so it needs about twice the memory of the forward run. It uses the same mesh, number
of ranks and config as the forward run; `simulation.it_begin` must be 0.

## Misfits (`misfit.py`)

`tests/adjoint_fd/misfit.py` (numpy, scipy, h5py) is a Python script, not a binary:
copy it to the working directory of a run, or call it from there. `--selftest` checks
both misfits against central differences of themselves.

| `--type` | misfit | adjoint source g = dchi/ds |
|---|---|---|
| `l2` | chi = 1/2 sum w^2 (s - d)^2 dt | w^2 (s - d) |
| `cc` | chi = 1/2 dT^2, dT the lag of the largest cross-correlation (d later than s: dT > 0) | -dT D'(t+dT) / sum s D''(t+dT) dt |

`w` is the window of `--tmin/--tmax/--taper`; without a window the whole record is
used, with cosine tapers on its first and last 5%. The adjoint source must vanish,
with its slope, at the end of the record, where the adjoint run starts from rest:
that is the adjoint field's terminal state only for such a source (a pressure source
that does not vanish there leaves an error around the pressure receivers). Keep a
taper on any window that reaches the end of the record.

The cross-correlation lag is refined below a sample on a cubic spline D of the data,
and the adjoint source is the exact derivative of that measurement; for small dT it is
the classical dT s'(t) / int s'^2 dt. `--max_lag` bounds the search. A trace with
less windowed energy than `--min_energy` (default 1e-4) of the largest one, or with
no correlation maximum within `--max_lag`, has no traveltime and is skipped (listed
as `skipped` in `misfit.txt`), e.g. a component on a nodal plane of the source.

`--measure` says which seismogram is compared: `semd` (displacement, the default for
the solid), `semv`, `sema`, `semp` (pressure, the fluid) or `semt` (temperature,
the heat file, which records theta = T - T0). The adjoint source is
converted to what the solver's adjoint run reads: dchi/du for the solid, so -dg/dt for
a velocity and d2g/dt2 for an acceleration; and -d2g/dt2 for a pressure (P = -chi..),
because the fluid's adjoint run integrates the adjoint potential mu itself. Across a
fluid-solid interface the adjoint run couples the other way round from the forward
one: the solid is loaded by mu itself, the fluid by the solid's adjoint
acceleration, so it computes the solid first (`ASISolver::advance_step()`, see
`src/adjoint/AcousticKernel.hpp`). The files are written next to the solver output in
the layout the solver reads (`seismograms_adj_<el|ac>.h5`, or `NET.STA.BX?.adj.bin`
for the bin format), in physical units; the solver converts them to its own units
when it reads them.

## Kernel file

`OUTPUT_FILES/frechet.h5` has the layout of `database.h5`, one group per physics,
so a kernel lines up entry by entry with the model array of the same name:

```
solid/  rho, kappa, mu  (or cij, 21 entries)   d chi / d ln(m)
        Qkappa, Qmu                           d chi / d Q^-1   (attenuation only)
        hess                                  pseudo-Hessian, int a.a dt
fluid/  rho, kappa, Qkappa, hess
        beta                                  d chi / d beta       (xwestervelt only)
        alpha0                                d chi / d ln(alpha0) (xwestervelt, power law)
heat/   Cvxrho, xkappa_T (3 components), xalpha_T   d chi / d ln(m), xtasi, every element
boundary/<surface>/bdry                       interface kernels (adjoint.boundary_kernels)
```

They are densities in physical units: d chi = sum K dln(m) dV over the GLL points,
with dV the physical volume weight (`Qkappa`/`Qmu` are with respect to Q^-1 itself,
not its logarithm). A spherical mesh's cij kernel is in the local frame of the cij
`database.h5` stores. Entries in the absorbing layer are zero.

`hess` is the adjoint-adjoint pseudo-Hessian, int a.a dt with a the adjoint
acceleration (grad(mu)/rho in the fluid), available whatever the save mode. It is a
preconditioner: it also collects the near-Nyquist noise of the adjoint acceleration,
so it is not reproducible to the last digits between builds.

The interface kernels (`adjoint.boundary_kernels`) use the formulas of
`kernels/frechet_el.cpp` as they stand; unlike the volume kernels they are not checked
against finite differences (moving an interface is not a perturbation the test can
make), only for being finite.

With `adjoint.boundary_kernels: true` the interface kernels of the mesh's coupling
surfaces are added: `solid_solid` and, for `xasi`,
`fluid_solid`. They are one value per surface GLL point, with the surface's
`face_ielem1` and `gll_nodes1` to locate them.

## TASI (`xtasi --adjoint`)

The continuous adjoint of the selected formulation of `docs/theory/heat.pdf` (section
7): the transposed semidiscrete system (86)-(88) in reversed time, stepped with the
forward run's own schemes. Its step matrix is the transpose of the forward one
(`SpMatOpTASI` with `transpose`), solved by the same preconditioned GMRES. The
unknowns are the multipliers Lambda, mu and eta (in the adjoint solver's `displ`,
`chi` and `theta`); the fluid row's time derivatives act on the assembled moment
vector Y = Mf M + D^T E. (85), which is advanced by Newmark in place of M, so no third
time derivative is formed. Y is a vector of weighted moments of the elementwise
y = kappa^-1 mu + d_f eta., never divided by the mass; the kernels and the interface
take mu itself. As the gradient of the continuous problem it carries an O(dt^2)
error against the derivative of the discrete misfit, which grows with the large
steps the implicit scheme allows; resolve the dominant period with about 8 steps or
more. The run starts from rest, which is exact for adjoint sources that vanish at
the end of the record (heat.pdf (99)-(102)); `misfit.py` tapers them.

Kernels (heat.pdf (104)-(114)), with respect to ln(rho), ln(kappa), ln(mu),
ln(rho cv), ln(k) and ln(alpha), gamma = 3 kappa alpha (so the kappa kernels hold the
thermal part at fixed alpha). Every rate term is integrated by parts in time onto the
adjoint, so the forward record needs no rate: the solid and fluid kernels are those
of `xasi`, plus `kernels/frechet_heat.hpp`. An anisotropic solid, the interface
kernels and attenuation (which TASI refuses anyway) are not supported.

## GASI (`xgasi --adjoint`)

The reversed continuous adjoint of `docs/theory/Elasto_Gravity.pdf` (2026-11-11),
Eqs. (124)-(127), stepped with the forward Newmark in the order (144)-(146): predict;
the adjoint potential from rho lam and rho_F mu (the forward Poisson routine, which
returns psi~ = 4 pi G psi); the solid acceleration; the element-local auxiliary
acceleration and its velocity; then the scalar one, which needs both. Every block
is the transpose of its forward kernel, checked by dot products in
`tests/unit_tests/gravity_poisson.cpp` (`GasiAdjoint`, `GasiReference`). The
adjoint solver's `displ`, `chi` and `w` hold minus the PDF's multipliers
(lam, eta, mu), the sign the other solvers' kernels use.

The fluid receivers record the Lagrangian pressure p = q.g - chi.. (the q.g part is
added to the acoustic receiver's -chi..). Its adjoint load needs the residual r
itself as well as -r'', so `misfit.py` writes r as component `BXR` next to `BXP`;
`xgasi --adjoint` stops if it is missing.

Kernels (Eq. 131 with Eq. 129), with respect to ln(rho), ln(kappa) and ln(mu):

- solid kappa, mu: those of `xasi`;
- fluid kappa: + int kappa^-1 (chi.. - q.g)(eta + rho g.mu) dt;
- rho (both): the density terms of every block, including the Sigma_FS traction
  rho_F (n.s) g and the grad(ln rho) of the stratification A (through the
  transposed element derivative);
- `adjoint.reference_fields: total` (default) adds the change of the reference
  fields with rho: the run accumulates d/dg, d/dH and d/dgrad(p0) of the
  residual, and `GravitySolver::reference_adjoint` pulls them back through the
  pressure solve, the lumped projection of g and the potential solve (two adjoint
  CG solves at the end). `frozen` holds g, H and p0 fixed.

Only CPU, Newmark, `checkpointing` or `subsample`, no attenuation, no fluid density
jump and no fluid free surface (the forward refuses the last two too). No interface
kernels. The finite-difference cases are `tests/adjoint_fd/gasi` (kappa, mu) and
`gasi_rho` (rho, frozen reference); their rotation is exaggerated in the dynamics
only (the reference field is computed without it and its OMEGA attribute set
afterwards), so the auxiliary field u carries a sizable part of the signal.

## Westervelt (`xwestervelt --adjoint`)

Kernels of the Westervelt equation (`docs/theory/Westervelt.pdf` sec. 7, with the
plan's choice of `beta/kappa0^2` as the nonlinear coefficient) for a lossless or a
**power-law** fluid (a constant-Q fluid is refused). The workflow is the one above:

```bash
mpirun -np $NPROC ./bin/xwestervelt                    # adjoint.save_state.type: checkpointing
python3 tests/adjoint_fd/misfit.py --type l2 --measure semp \
        --syn OUTPUT_FILES/seismograms_wv.h5 --obs OBS/seismograms_wv.h5
mpirun -np $NPROC ./bin/xwestervelt --adjoint          # -> OUTPUT_FILES/frechet.h5
```

**The adjoint field is the PDF's multiplier** `lambda^dagger` (57)-(62), not an
adjoint potential: the solver records the pressure itself, so `misfit.py` (which tells
the file apart by its name, `seismograms_wv`) writes the residual `g` directly, not
`-d2g/dt2`, to `seismograms_adj_wv.h5` (`NET.STA.BXP.wv.adj.bin` for the bin format).
It is in physical units (pressure per unit time of the misfit); the solver multiplies
it by `scale_pressure * scale_t` on reading, which makes it `dchi/dp` per unit
nondimensional time.

**The 'A' run's mass** is (60), `M_eff - 2 D_beta p(tau - t)`, with the reconstructed
forward pressure of the same sample, solved node by node like the forward step. This is
the continuous adjoint discretised with the forward scheme, not the exact transpose of
the implemented nonlinear Newmark step: that transpose would have the step's Jacobian
`m - 2 d (P + h Pdot) - 2 d h^2 A` and further terms from the dependence of `P` and
`Pdot` on earlier accelerations. The difference is first order in the time step, and
only in the nonlinear part of the gradient; `tests/unit_tests/westervelt_kernel.cpp`
measures it for one step, and the finite-difference cases below show it is far below
their tolerance at `2 beta p / kappa0 ~ 0.1`.
Because the mass needs the forward pressure at **every** adjoint step, a nonlinear
fluid needs `adjoint.save_state.type: checkpointing` and `time_scheme: Newmark`
(`subsample` keeps the pressure every `nt_dump` steps only, RK would need it between
the samples); a linear fluid (beta = 0) accepts `subsample` and RK. `backward` is
refused. The driver steps the reconstruction before the adjoint solver for this solver
only (`AdjointStepOrder`), so that the pressure of the matching sample exists.

**Kernels** (`fluid/` group, AcousticKernel's conventions, densities per physical
volume, zero in the absorbing layers): with `I_0 = int lambda p.. dt`,
`I_beta = int lambda.. p^2 dt` (65) and `I_rho = int grad(lambda).grad(p) dt` (66),

| dataset | kernel | |
|---|---|---|
| `rho` | `I_rho / rho` | d chi / d ln(rho) |
| `kappa` | `I_0 / kappa0 - 2 beta I_beta / kappa0^2` | d chi / d ln(kappa0), beta held fixed |
| `beta` | `I_beta / kappa0^2` | d chi / d beta, **not** its logarithm (beta = 0 is a linear fluid) |
| `hess` | `int |grad(lambda)/rho|^2 dt` | pseudo-Hessian |

The `beta` kernel is per absolute change, while Westervelt.pdf (74) writes it per
relative change, `G_beta = beta I_beta / kappa0^2`: they differ by the factor beta,
and the absolute one is kept because beta = 0 is a valid linear fluid, where a
relative kernel vanishes.

In the solver's units beta enters as `beta * scale_pressure / scale_modulus`,
and so does every `I_beta` above.

**Power-law fluid.** The compliance operator is `kappa0^-1 [scale p.. + sum_l
Dfactor_l M_l]` with the factors of [Power-law fluid](mesh.md#power-law-fluid)
(`a_l = eps0 a_l^0`, `eps0 = alpha0 c0 / w0`, `c0 = sqrt(kappa0/rho)`). The factors depend
on the material through `eps0` alone, and `d ln eps0 / d(ln kappa0, ln rho, ln alpha0) =
(1/2, -1/2, 1)`, so with

    A = int p [scale lambda.. + sum Dfactor_l M_l^dagger] / kappa0 dt        (I_0, I_l of (63)-(64))
    B = int p [eps0 dscale/deps0 lambda.. + sum eps0 dDfactor_l/deps0 M_l^dagger] / kappa0 dt

(`M_l^dagger` the 'A' run's own memory variables, driven by `lambda..` through (62)
in reverse time; `set_powerlaw_model_dm()` gives the derivatives) the kernels become

| dataset | kernel |
|---|---|
| `kappa` | `A - B/2 - 2 beta I_beta / kappa0^2`   (d chi / d ln(kappa0)) |
| `rho` | `I_rho / rho + B/2`   (d chi / d ln(rho)) |
| `alpha0` | `-B`   (d chi / d ln(alpha0) = alpha0 d chi / d alpha0, zero where alpha0 = 0) |
| `beta` | `I_beta / kappa0^2` as above |

All three of ln(kappa0), ln(rho), ln(alpha0) are **relative** changes, as in
Westervelt.pdf (67); beta is absolute. `y0` has no kernel (it is one global constant
here, not the field of the PDF). The
reconstruction rebuilds the attenuating forward field from checkpoints (memory
variables included) or subsampled snapshots (linear only); `backward` is refused.
The forcing is held fixed, as in sec. 7.1: a pressure source's load is
`(P/kappa0(x_s)) S(t) delta`, so a `kappa0` change AT the source also changes the
forcing, which the `kappa` kernel does not contain (nor does `xfwd_ac`'s). A finite
difference test sees this as an l2 kappa error where its bump overlaps the source
(7 to 8 % in the attenuating cases), so `westervelt_att` keeps its bump off the source.

## Save modes

| `adjoint.save_state.type` | forward field in the adjoint run | notes |
|---|---|---|
| `checkpointing` | every step, re-simulated from a checkpoint every `nt_dump` steps | any scheme, attenuation included |
| `backward` | every step, the forward run walked back from its final state | Newmark only, no attenuation |
| `subsample` | every NT_SAMP-th step, each standing for NT_SAMP steps | cheapest, kernels are approximate |

`backward` rebuilds the forward field by running it back in time; its small error
is multiplied by the singular adjoint field at the receivers, so its kernels differ
from checkpointing there (about 1-2% in a volume-weighted norm). `subsample` samples
the adjoint acceleration every NT_SAMP steps for the solid's density kernel, which
aliases its near-Nyquist part into a checkerboard pattern: smooth model updates come
out right (the gradient tests pass), the kernel pointwise does not. The fluid's
record holds chi and chi.., so its kernels pair them with the adjoint potential
itself, which subsampling does not alias. Prefer `checkpointing`.

## Tests

`tests/adjoint_fd` checks each kernel against a central difference of the misfit on
small elastic, acoustic, coupled and thermo-acoustic-solid (`tasi`) models, for both
misfits: the kernel's
prediction sum K b dV of a smooth bump b against (chi(m e^{+eps b}) - chi(m e^{-eps b}))/(2 eps),
one parameter at a time (the Q^-1 kernels with an additive bump, the test rebuilding
the attenuation factors). The cases cover Newmark and RK, attenuation, scaled units
(scaling.* and grid.scaling_length not 1), perturbations on a receiver, the three save
modes and the GPU build, whose kernels are also compared with the CPU ones. A
comparison passes within 5% (15% for `backward`, 30% for `subsample`), or within 1% of
the largest central difference of the same misfit, for sensitivities hundreds of
times smaller than the largest one. `COMPARE_ONLY=1 bash tests/adjoint_fd/run.sh
<case> <work_dir>` re-evaluates a finished run without simulating.

The Westervelt cases are `westervelt` (beta = 3.5 tapered to 0 around the source,
peak `2 beta p / kappa0` about 0.1 between source and receivers), `westervelt_scaled`
(scaled units) and `westervelt_linear` (beta = 0, which also runs `subsample`); their
FD parameters are ln(rho), ln(kappa0) and beta (additive). `westervelt_att` and
`westervelt_att_linear` are the same box with a power-law fluid (`alpha0 = 0.02`,
`y0 = 1.5`, `eps0 = 0.024`), nonlinear and linear, and add ln(alpha0); their bump is
kept off the source. `westervelt_vs_acoustic.sh`
compares, at beta = 0, the kernels of `xwestervelt --adjoint` with those of
`xfwd_ac --adjoint` for the same recorded pressure (agreement ~1e-3, the time
discretisation of the two conventions).

```bash
sbatch tests/adjoint_fd/slurm_build.sh     # build_cpu and build_gpu on a GPU node
sbatch tests/adjoint_fd/slurm_cpu.sh       # CPU, the save modes and RK
sbatch tests/adjoint_fd/slurm_gpu.sh       # GPU, compared with the CPU kernels
```
