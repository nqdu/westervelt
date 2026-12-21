# Sensitivity kernels (adjoint runs)

A *sensitivity kernel* shows how a misfit between synthetic and observed seismograms
changes when the model changes at each point of the mesh. Kernels are the gradients used
in full-waveform inversion. The code computes them with the *adjoint method*: a forward
run, followed by an *adjoint run* that propagates the misfit residuals backward in time
from the receivers. The forcing of the adjoint run, built from the residuals, is called
the *adjoint source*.

These solvers can compute kernels:

| Solver | Kernels |
|---|---|
| `xfwd_el` | Solid: density, bulk and shear modulus (or the 21 anisotropic moduli), Q |
| `xfwd_ac` | Fluid: density, bulk modulus, Q |
| `xasi` | Fluid and solid, coupled; optional interface kernels |
| `xtasi` | Fluid and solid, plus heat capacity, conductivity and thermal expansion ([TASI](#tasi-xtasi---adjoint)) |
| `xgasi` | Fluid and solid with self-gravity ([GASI](#gasi-xgasi---adjoint)) |
| `xwestervelt` | Nonlinear fluid: density, bulk modulus, nonlinearity, power-law attenuation ([Westervelt](#westervelt-xwestervelt---adjoint)) |

`xfwd_heat` and `xfwd_grav0` have no adjoint.

## Contents

- [Workflow](#workflow)
- [Saving the forward run](#saving-the-forward-run)
- [Misfits and adjoint sources (`misfit.py`)](#misfits-and-adjoint-sources-misfitpy)
- [The kernel file](#the-kernel-file)
- [TASI (`xtasi --adjoint`)](#tasi-xtasi---adjoint)
- [GASI (`xgasi --adjoint`)](#gasi-xgasi---adjoint)
- [Westervelt (`xwestervelt --adjoint`)](#westervelt-xwestervelt---adjoint)
- [Smoothing kernels (`xpde_smooth`)](#smoothing-kernels-xpde_smooth)
- [Checking kernels against finite differences](#checking-kernels-against-finite-differences)
- [Limitations](#limitations)

## Workflow

Run the mesh and database steps as usual (see the [README](../README.md)), then:

```bash
# 1. Forward run in the current model, saving its state for the adjoint run.
#    In config.yaml: adjoint.save_state.type: "checkpointing" (see below)
mpirun -np 4 ./bin/xfwd_el

# 2. Misfit and adjoint sources, from the synthetics and the observed data.
#    The observed data must be in the same format, for the same receivers.
python3 tests/adjoint_fd/misfit.py --type cc \
    --syn OUTPUT_FILES/seismograms_el.h5 --obs OBS/seismograms_el.h5 \
    --tmin 5 --tmax 40 --taper 2

# 3. Adjoint run. The forward field is rebuilt backward in time next to the
#    adjoint field, and the kernels are written to OUTPUT_FILES/frechet.h5.
mpirun -np 4 ./bin/xfwd_el --adjoint        # add --gpu_mode for a GPU run
```

`EXAMPLES/adjoint/` runs this workflow for an elastic, an acoustic and a coupled model,
with both misfits, and plots the kernels. See `EXAMPLES/adjoint/README.md`.

**Requirements for the adjoint run:**

- Use the same mesh, number of ranks and `config.yaml` as the forward run.
- `simulation.it_begin` must be 0: a [split run](example.md#long-runs-in-several-jobs)
  cannot save its state for an adjoint run.
- The adjoint run holds two copies of the solver, the rebuilt forward field and the
  adjoint field, so it needs about twice the memory of the forward run.

**Solvers with more than one seismogram file:**

- `xasi`: run `misfit.py` once per seismogram file, `seismograms_el.h5` (displacement)
  and `seismograms_ac.h5` (pressure, `--measure semp`). The adjoint run reads the
  adjoint sources of both. The total misfit is the sum of the two `misfit.txt` totals.
  The adjoint run reads both adjoint-source files even if one material has no receivers.
  In that case, copy that material's (empty) seismogram file to its adjoint-source name,
  as `EXAMPLES/adjoint/asi/step1_run_adjoint.sh` does:
  `cp OUTPUT_FILES/seismograms_el.h5 OUTPUT_FILES/seismograms_adj_el.h5`.
- `xtasi`: optionally also the temperature file `seismograms_heat.h5` (`--measure semt`).
  Without it, the temperature has no adjoint source. The fluid's adjoint source is read
  from the component `BXR`, the pressure residual itself, which `misfit.py` writes next to
  `BXP`; `xtasi --adjoint` stops if it is missing. For a velocity or acceleration misfit
  (`semv`, `sema`) pass `--implicit` to `misfit.py`.
- `xgasi`: as `xasi`. The fluid's adjoint source also needs the component `BXR`, which
  `misfit.py` writes automatically (see [GASI](#gasi-xgasi---adjoint)).
- `xwestervelt`: one file, `seismograms_wv.h5` (see
  [Westervelt](#westervelt-xwestervelt---adjoint)).

## Saving the forward run

The adjoint run needs the forward wavefield at every time step, in reverse order. The
forward run saves what is needed to rebuild it, as set by the `adjoint` block of
`config.yaml`:

```yaml
adjoint:
  save_state:
    type: "checkpointing"     # none | checkpointing | backward | subsample
    nt_dump: 40               # checkpointing, backward: steps per saved segment
    points_per_period: 8      # subsample only
    kernel_f0: 1.2            # subsample only: highest frequency of interest (Hz)
    tmp_dir: "OUTPUT_FILES/TMP/"   # optional: where the saved state goes (this is the default)
  boundary_kernels: false     # optional: also compute interface kernels
  reference_fields: total     # optional, xgasi only: total (default) or frozen
```

| `type` | How the forward field is rebuilt | Use it when |
|---|---|---|
| `checkpointing` | The state is saved every `nt_dump` steps, and each segment is re-simulated during the adjoint run. Exact at every step. | Recommended. Works with any time scheme, with attenuation. |
| `backward` | The forward run is stepped backward in time from its final state, using a record of the field at the inner edge of the absorbing layer. | Newmark only, no attenuation. Kernels match `checkpointing` to about 1e-5 (1e-3 in the fluid of a coupled model). A PML mesh made by an `xmesh3D` from before 2026-11-30 gives errors of a few percent with several MPI ranks: re-mesh it. |
| `subsample` | The whole wavefield is saved every `NT_SAMP` steps, and each sample stands for `NT_SAMP` steps. `NT_SAMP` is chosen so that a period of `kernel_f0` has `points_per_period` samples. | Cheapest: no re-simulation. Kernels are approximate. |
| `none` | Nothing is saved. | Forward runs that need no kernels. |

**Choosing `nt_dump`.** With `checkpointing`, a smaller `nt_dump` stores more checkpoints
and re-simulates shorter segments. `source.nt_chunk` is lowered automatically to a divisor
of `nt_dump`.

**Accuracy of `subsample`.** The solid's density kernel is built from the adjoint
acceleration sampled every `NT_SAMP` steps. This folds its high-frequency part into a
checkerboard pattern. Smooth model updates come out right, but the kernel is not accurate
point by point. The fluid kernels are not affected.

**Restrictions by solver:**

- `backward` is not available for `xtasi` (the implicit heat step cannot run backward),
  `xgasi`, or `xwestervelt`.
- `xwestervelt` with a nonlinear fluid needs `checkpointing` and Newmark (see
  [Westervelt](#westervelt-xwestervelt---adjoint)).

## Misfits and adjoint sources (`misfit.py`)

`tests/adjoint_fd/misfit.py` computes the misfit and writes the adjoint sources in the
format the solver reads. It is a Python script (it needs `numpy`, `scipy` and `h5py`), not
a compiled program. Run it from the run directory.

```bash
python3 tests/adjoint_fd/misfit.py --type l2|cc --syn <synthetics> --obs <data> [options]
python3 tests/adjoint_fd/misfit.py --selftest     # check both misfits against finite differences
```

| Option | Meaning |
|---|---|
| `--type` | `l2` (waveform difference) or `cc` (cross-correlation traveltime). |
| `--syn` | Synthetic seismograms: `OUTPUT_FILES/seismograms_<el\|ac\|wv>.{h5,bin}` or `seismograms_heat.h5`. |
| `--obs` | Observed seismograms, in the same format and for the same receivers. |
| `--measure` | Which seismogram is compared: `semd` (displacement), `semv` (velocity), `sema` (acceleration), `semp` (pressure) or `semt` (temperature). Default: `semp` for a fluid file, `semt` for the heat file, `semd` otherwise. |
| `--tmin`, `--tmax` | Time window, in s. Default: the whole record. |
| `--taper` | Cosine taper at each end of the window, in s. |
| `--max_lag` | `cc` only: largest time shift searched, in s (default half the record). |
| `--min_energy` | `cc` only: skip traces whose windowed energy is below this fraction of the largest (default `1e-4`). |
| `--components` | Solid only: use only these components, e.g. `Z` (default all). |
| `--implicit` | For `xtasi` with `semv` or `sema`: convert the adjoint source with the transpose of the implicit scheme's own velocity and acceleration, instead of centred differences. No effect on other measures. |
| `--out` | Directory for the adjoint sources and `misfit.txt` (default `OUTPUT_FILES`). |

A negative number in scientific notation needs the `=` form: `--tmin=-1e1`.

**The misfits.** For one trace with synthetic `s`, data `d`, time step `dt` and window
`w`:

| `--type` | Misfit chi | Adjoint source g = dchi/ds |
|---|---|---|
| `l2` | chi = 1/2 sum w^2 (s - d)^2 dt | w^2 (s - d) |
| `cc` | chi = 1/2 dT^2, with dT the time shift of the largest cross-correlation (dT > 0 when the data arrive later) | -dT D'(t+dT) / sum s D''(t+dT) dt, with D a spline of the data |

For a small shift, the `cc` adjoint source tends to the classical dT s'(t) / int s'^2 dt.
The shift is measured to a fraction of a sample. A trace with too little energy, or with no
correlation peak within `--max_lag` (for example a component on a nodal plane of the
source), is skipped and listed as `skipped` in `misfit.txt`.

**Taper the end of the record.** The adjoint run starts from rest at the end of the
record, which is correct only if the adjoint source vanishes there, together with its
slope. Without a window, the whole record is used with 5 % cosine tapers at both ends.
Keep a taper on any window that reaches the end of the record. Otherwise, a pressure
residual in particular leaves an error around the pressure receivers. (`xtasi` is the
exception: its adjoint is exact for any adjoint source, see [TASI](#tasi-xtasi---adjoint).)

**Output files.** The adjoint sources are written next to the solver output, in physical
units; the solver converts them to its own units when it reads them:

| Seismogram file | Adjoint-source file (h5) | Adjoint-source files (bin) |
|---|---|---|
| `seismograms_el` | `seismograms_adj_el.h5` | `NET.STA.BX?.adj.bin` |
| `seismograms_ac` | `seismograms_adj_ac.h5` | `NET.STA.BX?.adj.bin` |
| `seismograms_heat` | `seismograms_adj_heat.h5` | (h5 only) |
| `seismograms_wv` | `seismograms_adj_wv.h5` | `NET.STA.BXP.wv.adj.bin` |

`misfit.txt` holds the misfit of every trace and the total (`# total <chi>`).

## The kernel file

`OUTPUT_FILES/frechet.h5` is laid out like `database.h5`, with one group per material. A
kernel therefore lines up point by point with the model array of the same name:

```text
solid/  rho, kappa, mu   (or cij, 21 entries)   dchi / dln(m)
        Qkappa, Qmu                              dchi / dQ^-1   (attenuation only)
        hess                                     pseudo-Hessian
fluid/  rho, kappa, Qkappa, hess
        beta                                     dchi / dbeta          (xwestervelt only)
        alpha0                                   dchi / dln(alpha0)    (xwestervelt, power law)
heat/   Cvxrho, xkappa_T (3 components), xalpha_T    dchi / dln(m)   (xtasi)
boundary/<surface>/bdry                          interface kernels (adjoint.boundary_kernels)
```

- **Units.** Kernels are densities in physical units:
  `dchi = sum K * dln(m) * dV` over the GLL points, with `dV` the physical volume weight
  of each point. The `Qkappa` and `Qmu` kernels are with respect to Q^-1 itself, not its
  logarithm.
- **Absorbing layers.** Kernels are zero there.
- **Anisotropy.** On a spherical (curvilinear) mesh, the `cij` kernel is in the local frame
  of the `cij` stored in `database.h5`.
- **`hess`** is the pseudo-Hessian, the time integral of the squared adjoint acceleration.
  It is meant as a preconditioner for inversion. It also collects high-frequency noise, so
  it differs between builds in the last digits.

**Interface kernels.** With `adjoint.boundary_kernels: true`, the run also computes the
sensitivity to moving the mesh's coupling surfaces (theory:
[Boundary_kernel.pdf](theory/Boundary_kernel.pdf)): `solid_solid` for `xfwd_el` and
`xasi`, and `fluid_solid` for `xasi`. They are one value per surface GLL point; the
datasets `face_ielem1` and `gll_nodes1` of the same group locate them. Unlike the volume
kernels, they are not checked against finite differences, only for being finite. The other
solvers have no interface kernels and print a message saying so.

## TASI (`xtasi --adjoint`)

The adjoint of the thermo-acoustic-solid equations of [heat.pdf](theory/heat.pdf)
(section 7), stepped backward in time with the forward run's own implicit scheme.

**Kernels** (heat.pdf (94)-(104)) are with respect to ln(rho), ln(kappa), ln(mu),
ln(rho c_v), ln(k) and ln(alpha). The thermoelastic coupling is gamma = 3 kappa alpha, so
the `kappa` kernels include the thermal part at fixed alpha. The forward run needs to save
no time derivatives.

**Accuracy.** Every `xtasi` run starts from rest, and for such runs the kernels are the
exact derivative of the discrete misfit: they agree with finite differences of the misfit
to the accuracy of the linear solves, at any time step and for any adjoint source
(including one that does not vanish at the end of the record). This needs the state of
every step, so `checkpointing`; `subsample` stays approximate. For a velocity or
acceleration misfit it also needs `misfit.py --implicit`.

The time step still limits how well the run itself represents the waves: **resolve the
dominant period with about 8 time steps or more.**

**Not supported:** anisotropic solids, interface kernels, attenuation (which `xtasi`
refuses anyway), and the `backward` save mode.

**GPU.** `xtasi --adjoint --gpu_mode` runs on NVIDIA GPUs, with `checkpointing` or
`subsample`, solid-only or with a fluid. Its kernels match the CPU's to within 2e-4 of
each kernel's peak (the fluid kernels; at most 1e-4 for the others), on one rank and on
several. Not on the Metal backend (`xtasi` stops at start-up there), and not yet run on
an AMD GPU.

## GASI (`xgasi --adjoint`)

The adjoint of the elasto-gravity equations of
[Elasto_Gravity.pdf](theory/Elasto_Gravity.pdf), Eqs. (138)-(141), stepped backward in
time with the forward Newmark scheme.

**Fluid receivers.** With gravity, a fluid receiver records the Lagrangian pressure
`p = q.g - chi..`: the acoustic pressure plus the effect of the displacement through the
reference gravity. Its adjoint source needs the residual `r` itself as well as its second
derivative, so `misfit.py` writes `r` as component `BXR` next to `BXP`. `xgasi --adjoint`
stops if `BXR` is missing.

**Kernels** (Eq. 155 with Eq. 143) are with respect to ln(rho), ln(kappa) and ln(mu):

- solid `kappa`, `mu`: as for `xasi`;
- fluid `kappa`: includes the gravity term of the Lagrangian pressure;
- `rho` (solid and fluid): includes every density term of the equations, including the
  gravity terms.

`adjoint.reference_fields` decides how the reference gravity field enters the density
kernels:

- `total` (default): includes the change of the reference fields (gravity, its gradient,
  and the reference pressure) with density. This adds three solves at the end of the run:
  one for the potential, and one each for the fluid and the solid reference pressure.
- `frozen`: holds the reference fields fixed.

**GPU:** `--gpu_mode` works with CUDA and HIP builds (not Metal, which refuses GASI). The
time loop runs on the GPU. With `total`, the solves at the end of the run also
run on the GPU, and the steps around them run once on the host. GPU and CPU kernels agree
to rounding (see `.claude/plans/gasi-gpu-adjoint.md` for the measured differences).

**Restrictions:** Newmark time stepping, the `checkpointing` or `subsample` save mode, no attenuating fluid, no density jump inside the
fluid, and no fluid free surface (the forward run refuses the last two as well). No
interface kernels.

## Westervelt (`xwestervelt --adjoint`)

Kernels of the Westervelt equation ([Westervelt.pdf](theory/Westervelt.pdf) section 7,
with `beta / kappa0^2` as the nonlinear coefficient), for a lossless or a **power-law**
fluid. A constant-Q fluid is refused. The workflow is the usual one:

```bash
mpirun -np 4 ./bin/xwestervelt                    # adjoint.save_state.type: checkpointing
python3 tests/adjoint_fd/misfit.py --type l2 --measure semp \
        --syn OUTPUT_FILES/seismograms_wv.h5 --obs OBS/seismograms_wv.h5
mpirun -np 4 ./bin/xwestervelt --adjoint          # -> OUTPUT_FILES/frechet.h5
```

**Adjoint source.** `xwestervelt` records the pressure itself, so `misfit.py` (which
recognises the file by its name, `seismograms_wv`) writes the residual directly as the
adjoint source, to `seismograms_adj_wv.h5` (or `NET.STA.BXP.wv.adj.bin` for the bin
format), in physical units.

**Save mode.** The adjoint step of a nonlinear fluid needs the forward pressure at
**every** step. So a nonlinear fluid needs `adjoint.save_state.type: checkpointing` and
`time_scheme: Newmark`. A linear fluid (`beta = 0`) also accepts `subsample` and RK.
`backward` is refused.

**Accuracy.** The adjoint is the continuous adjoint discretised with the forward scheme,
not the exact transpose of the nonlinear time step. The difference is first order in the
time step and affects only the nonlinear part of the gradient. In the finite-difference
tests, at `2 beta p / kappa0` about 0.1, it is far below their tolerance.

**Kernels** (in `fluid/`, densities per physical volume, zero in the absorbing layers).
With lambda the adjoint field and p the forward pressure, define
`I_0 = int lambda p.. dt`, `I_beta = int lambda.. p^2 dt` (Westervelt.pdf (68)) and
`I_rho = int grad(lambda).grad(p) dt` (69):

| Dataset | Kernel | With respect to |
|---|---|---|
| `rho` | `I_rho / rho` | ln(rho) |
| `kappa` | `I_0 / kappa0 - 2 beta I_beta / kappa0^2` | ln(kappa0), at fixed beta |
| `beta` | `I_beta / kappa0^2` | beta itself, **not** its logarithm |
| `hess` | `int |grad(lambda)/rho|^2 dt` | pseudo-Hessian |

The `beta` kernel is with respect to an absolute change of beta, while Westervelt.pdf (72)
writes it for a relative change, `G_beta = beta I_beta / kappa0^2`. They differ by the
factor beta. The absolute form is used because beta = 0 is a valid linear fluid, where a
relative kernel would vanish.

### Power-law fluid

For a [power-law fluid](mesh.md#power-law-fluid), the attenuation depends on the material
through `eps0 = alpha0 c0 / omega0`, with `c0 = sqrt(kappa0 / rho)`. Its contribution is
split between the kernels as follows, with `A` the attenuation term of Westervelt.pdf
(66)-(67) and `B` its derivative with respect to ln(eps0), which includes the change of
the calibration at the band centre (73)-(76):

| Dataset | Kernel | With respect to |
|---|---|---|
| `kappa` | `A - B/2 - 2 beta I_beta / kappa0^2` | ln(kappa0) |
| `rho` | `I_rho / rho + B/2` | ln(rho) |
| `alpha0` | `-B` | ln(alpha0); zero where alpha0 = 0 |
| `beta` | `I_beta / kappa0^2` | beta (absolute) |

ln(kappa0), ln(rho) and ln(alpha0) are relative changes, as in Westervelt.pdf (70); beta is
absolute. The exponent `y0` has no kernel: it is one constant for the whole fluid. The
forward field, memory variables included, is rebuilt from checkpoints, or from subsampled
snapshots for a linear fluid.

**The source term is held fixed.** A pressure source's load is
`(P / kappa0(x_s)) S(t) delta`, so changing `kappa0` *at* the source also changes the load.
The `kappa` kernel does not include that effect (neither does the `xfwd_ac` one). Keep this
in mind if you perturb the model at the source position.

## Smoothing kernels (`xpde_smooth`)

`xpde_smooth` smooths kernels by diffusion: each kernel is the initial temperature of a
heat-conduction run (the `HeatSolver`, forward Euler, natural zero-flux boundaries), and
the result after time T is a Gaussian-like average of it. It follows specfem3d-cube2sph's
`smooth_sem_sph_pde`.

```bash
mpirun -np NPROC bin/xpde_smooth SIGMA_1 SIGMA_2 SIGMA_3 KERNEL_NAMES INPUT_H5 OUTPUT_H5 \
                                 [--spherical] [--gpu_mode] [--keep_abs]
# e.g. 3 km vertically, 10 km laterally, on a spherical mesh
mpirun -np 4 bin/xpde_smooth 3000 10000 10000 kappa,mu,rho \
       OUTPUT_FILES/frechet.h5 OUTPUT_FILES/frechet_smooth.h5 --spherical
```

Run it in the directory of the run that wrote the kernels: it reads the mesh from
`OUTPUT_FILES/mesh.h5`, and needs the same mesh and the same number of MPI ranks. It reads
neither `config.yaml` nor `database.h5`.

- **`KERNEL_NAMES`** is a comma-separated list of dataset names. Each one is smoothed in
  every material group of `INPUT_H5` (`fluid/`, `solid/`, `porous/`) that has it; a name
  in no group is an error. `OUTPUT_H5` has the same groups and dataset names (plus
  `nelmnts`), so it reads like `frechet.h5`. Datasets that were not named are not copied.
  `OUTPUT_H5` must be a different file.
- **Sigmas.** They are Gaussian standard deviations, `sigma^2 = 2 c T` per direction
  (the reference's convention), in the mesh's physical length unit (they are divided by
  `grid.scaling_length` internally). Without `--spherical` they are `SIGMA_X SIGMA_Y
  SIGMA_Z` and the diffusivity is `diag(c_x, c_y, c_z)`.
- **`--spherical`.** The sigmas are `SIGMA_R SIGMA_THETA SIGMA_PHI`: radial, north-south
  and east-west, all lengths (not angles). The frame at each GLL point comes from its
  Cartesian position x: `r = |x|` (geocentric, no ellipticity correction),
  `e_phi = z x r_hat / |z x r_hat|`, `e_theta = e_phi x r_hat`, and
  `D = c_r r r^T + c_theta e_theta e_theta^T + c_phi e_phi e_phi^T`. With
  `SIGMA_THETA = SIGMA_PHI` this is the reference's `ch I + (cv - ch) r r^T`.
  A `WSEM_USE_CURVSYS` build (cube2sph meshes) refuses to run without `--spherical`. The
  globe mesh (Cartesian build, Earth-centred) may use either.
- **Poles and the centre.** On the polar axis the horizontal frame is undefined: with
  `SIGMA_THETA = SIGMA_PHI` that does not matter (`D = c_r r r^T + c_h (I - r r^T)`),
  otherwise the run stops and reports how many points are affected. A point at the centre
  of the Earth (`x = 0`) needs all three sigmas equal.
- **Domains are independent.** Each material domain is smoothed on its own, with its own
  time step: nothing diffuses across a fluid-solid interface, which is a zero-flux
  boundary of both sides. The integral of the kernel over each domain is conserved
  (except for what the absorbing layers remove, below).
- **Steps.** Per domain, `hmin` is the smallest GLL spacing, `cmax = hmin^2 / 9`,
  `nt = ceil(sigma_max^2 / (2 cmax))`, `dt = 1` and `c_k = sigma_k^2 / (2 nt)`. The cost
  grows as `(sigma / hmin)^2`.
- **Absorbing layers.** Every node an absorbing element touches is set to 0 after each
  step, as in the reference (the kernels are already 0 there). `--keep_abs` turns this off.
- **Initial field.** The element kernel is projected onto the nodes with the mass
  weighting `s_i = sum_e (k w J) / sum_e (w J)`, so a kernel that jumps between elements
  is averaged at shared nodes. The output is not normalised by a smoothed unit field.

Differences from the reference: three sigmas instead of `(sigma_h, sigma_v)`; an HDF5 file
and a list of names instead of one `.bin` file per rank and kernel; one run per domain
instead of one undivided domain; `c` adjusted so the width is exactly sigma, where the
reference keeps `cmax` and rounds `nstep` up (slightly overshooting); the absorbing-layer
reset zeroes every node an absorbing element touches, where the reference resets each
shared node to whichever element it visits last.

## Checking kernels against finite differences

`tests/adjoint_fd/run.sh` checks the kernels on small models. For each misfit (`l2` and
`cc`), it compares the kernel's prediction `sum K b dV` for a smooth perturbation `b` with
the central difference `(chi(m e^{+eps b}) - chi(m e^{-eps b})) / (2 eps)`, one parameter
at a time.

```bash
bash tests/adjoint_fd/run.sh <case> <work_dir>
```

`<case>` is one of the directories in `tests/adjoint_fd/`:

| Cases | What they cover |
|---|---|
| `elastic`, `acoustic`, `asi` | The basic solid, fluid and coupled models |
| `elastic_att`, `acoustic_att`, `acoustic_att_q10` | Attenuation (Q^-1 kernels) |
| `elastic_scaled`, `acoustic_scaled` | Non-unit `scaling.*` and `grid.scaling_length` |
| `elastic_receiver`, `acoustic_receiver` | A perturbation on a receiver |
| `tasi`, `tasi_fine`, `tasi_mech` | Thermo-acoustic-solid: all measurements, at half the time step, mechanical measurements only |
| `tasi_layered` | Thermo-acoustic-solid with density and expansion jumps inside the water and the solid |
| `tasi_semv`, `tasi_sema` | Thermo-acoustic-solid, velocity and acceleration misfits |
| `gasi`, `gasi_rho`, `gasi_rho_total` | Elasto-gravity: kappa and mu; rho with frozen and total reference fields |
| `gasi_rho_3d` | Elasto-gravity, rho in a model with a lateral density anomaly (`REFERENCE_FIELDS=total` or `frozen`) |
| `westervelt`, `westervelt_scaled`, `westervelt_linear` | Westervelt: nonlinear (beta = 3.5), scaled units, linear (also runs `subsample`) |
| `westervelt_att`, `westervelt_att_linear` | Westervelt with a power-law fluid, nonlinear and linear |

Environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `BIN` | `<repo>/bin` | Directory of the binaries. |
| `NP` | 4 | MPI ranks. |
| `GPU` | 0 | 1: run the solvers with `--gpu_mode` (`BIN` must be a GPU build). |
| `SAVE_STATE` | `checkpointing` | Save mode of the forward run. |
| `SCHEME` | `Newmark` | Time scheme. |
| `EPS` | 0.02 | Perturbation amplitude in ln(m). |
| `TOL` | 0.05 | Relative tolerance of each comparison. |
| `BOUNDARY` | 0 | 1: also compute the interface kernels (checked for finiteness only). |
| `COMPARE_ONLY` | 0 | 1: redo only the comparisons of a finished run in `<work_dir>`. |

A comparison passes within `TOL` of the central difference, or within 1 % of the largest
central difference of the same misfit; the second rule covers sensitivities hundreds of
times smaller than the largest one. `SAVE_STATE=backward` passes at the default tolerance;
`subsample` is less exact, so loosen it there: `SAVE_STATE=subsample TOL=0.30`.
The script exits with a nonzero status if any comparison fails.

`tests/adjoint_fd/westervelt_vs_acoustic.sh <work_dir>` compares, at beta = 0, the kernels
of `xwestervelt --adjoint` with those of `xfwd_ac --adjoint` for the same recorded pressure.
They agree to about 1e-3, the difference between the time discretisations of the two
solvers.

## Limitations

- `xgasi --adjoint` runs on the CPU or a CUDA/HIP GPU (not Metal), with Newmark,
  `checkpointing` or `subsample`, no attenuating fluid, and no interface kernels.
- `xwestervelt --adjoint` does not support a constant-Q fluid. A nonlinear fluid needs
  `checkpointing` and Newmark.
- Kernels of a power-law fluid exist only for `xwestervelt`. `xfwd_ac` and `xasi` stop with
  an error for such a fluid.
- TASI kernels do not support anisotropic solids.
- Interface kernels exist only for `xfwd_el` and `xasi`, and are not checked against finite
  differences.
- The `backward` save mode works only with Newmark and without attenuation, and not at all
  for `xtasi`, `xgasi` and `xwestervelt`.
- On the Metal (Apple silicon) backend, `--adjoint` works for `xfwd_ac`, `xfwd_el`, `xasi`
  and `xwestervelt` in single precision, but has not yet been run on Mac hardware. `xtasi`
  and `xgasi` stop at start-up there.
- A split run (`simulation.it_begin > 0`) cannot save its state for an adjoint run.
- `xpde_smooth` does not run on the Metal backend (the heat solver stops at start-up there).
