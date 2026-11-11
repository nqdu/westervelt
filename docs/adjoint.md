# Adjoint kernels

Sensitivity (Frechet) kernels of a misfit with respect to the model, for the elastic
(`xfwd_el`), acoustic (`xfwd_ac`), coupled fluid-solid (`xasi`) and
thermo-acoustic-solid (`xtasi`, see below) solvers. GASI has no adjoint yet: its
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
mpirun -np $NPROC ./bin/xfwd_el --adjoint          # add --gpu_mode for a CUDA build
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

```bash
sbatch tests/adjoint_fd/slurm_build.sh     # build_cpu and build_gpu on a GPU node
sbatch tests/adjoint_fd/slurm_cpu.sh       # CPU, the save modes and RK
sbatch tests/adjoint_fd/slurm_gpu.sh       # GPU, compared with the CPU kernels
```
