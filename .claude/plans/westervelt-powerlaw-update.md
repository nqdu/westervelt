# Westervelt power law: review of the 2026-12-18 document and plan for the code

Written 2026-12-20. S1-S6 implemented and tested the same day, not committed: status and results in section 10.
Sections 1-9 are the plan as written before that.

- **New document:** `docs/theory/theory/pdf/westervelt.pdf`, source `latex/westervelt/westervelt.tex`.
- **Old document:** `docs/theory/Westervelt.pdf` (2026-11-13). The code cites its equation numbers.
- **Scripts behind the numbers:** `/lustre10/scratch/nqdu/theory_review_work/westervelt/`
  (`compare.py`, `scan.py`, `resolved.py`, `derive.py`, `cxxform.py`, `onemode.py`, `unitref.py`, `effect.py`).
- "Verified" means re-derived or computed with those scripts. "Read" means checked by reading only.
- No solver was built or run.

## 1. Summary

The target law, poles, samples and least-squares fit are unchanged. What changed is how the fitted strengths are
turned into physical coefficients at each grid point (the calibration).

| | Old (15), (21), (22) | New (19)-(25) |
|---|---|---|
| Strengths | `a_l = eps0 a_l^0` | `a_l = gamma eps0 a_l^0` |
| Matched at `w_c` | real part of `1/kappa` only | real and imaginary parts |
| Error in the loss at `w_c` | `1/gamma - 1` (to first order in the loss) | 0 |

The new document is correct; I found no mathematical error in it or in the new script.
The code needs new formulas in two C++ functions and their two Python copies. It needs no new config keys, no new
fitted numbers, and no kernel or GPU change. Databases must be regenerated.

## 2. What changed, old document against new (part A)

Notation: `D_c = tan(pi y0/2)[(w_c/w0)^(y0-1) - 1]`, `r = (w_c/w0)^(y0-1)`, `s = 1 + eps0 D_c` (= c0/c_p(w_c)),
`t = eps0 r` (= alpha(w_c) c0/w_c).

| Item | Old eq. | New eq. | Change |
|---|---|---|---|
| Fourier convention, constitutive law | (1)-(3) | (1)-(3) | None; (2) is now labelled as the linearised law |
| Westervelt closure and PDE | (4)-(5) | (4)-(5) | None; `f` is introduced as a prescribed source |
| `k = w/c_p - i alpha`, `1/kappa = k^2/(rho w^2)` | (6) | (6) | None |
| Power law, `eps0`, dispersion, y = 1 branch | (7)-(8) | (7)-(8) | None; the range `0 < y0 <= 2` is now stated |
| Exact and first-order target | (9)-(10) | (9)-(10) | None |
| Prony series, samples, poles | (11)-(13) | (11)-(13) | None |
| Fit objective and normalised fit | (14), (16)-(18) | (14), (16)-(18) | None |
| `a_l = eps0 a_l^0` | (15), the definition | (15), a trial form for the fit only | **Meaning changed** |
| Physical strengths | (15) | (19) `a_l = gamma eps0 a_l^0` | **New** |
| Matching at `w_c` | (19)-(21), real part | (20), complex | **Changed** |
| Loss sum `B = sum a_l^0 w_c w_l/(w_l^2 + w_c^2)` | none | (21) | **New** |
| Weighted strengths `kappa_R^-1 a_l` | `kappa_R^-1 eps0 a_l^0` | (22) `[2 alpha_c/(rho w_c c_p,c)] a_l^0/B` | **Changed** |
| `kappa_R^-1` | (21), a ratio | (23), a sum | **Changed** |
| `gamma` (diagnostic) | none | (24) | **New** |
| `kappa_U^-1`, memory weights | (22) | (25) | Same form, new inputs |
| Table in y | "smooth fit to the table" | "nonnegativity-preserving interpolant", differentiate the same one | **Changed** |
| Memory ODE, forward system, weak form, Newmark, P^2 stencil | (23)-(52) | (26)-(55) | None |
| Adjoint equations and workflow | (53)-(62) | (56)-(65) | None; adds that the kernels need the unweighted adjoint memory |
| Correlations | (63)-(66) | (66)-(69) | None |
| Elementary kernels | (68)-(69), for `kappa_R^-1` and `a_l` | (71), for `kappa_R^-1` and `kappa_R^-1 a_l` | Re-parametrised |
| Model kernels | (70)-(74) | (72) | Same structure, new coefficient derivatives |
| Coefficient derivatives | (75)-(79), (84) | (73)-(76) | **Changed**; include the variation of gamma |
| alpha and slowness derivatives | (80)-(83) | (77)-(80) | None |
| Series near y = 1 | none | (81) | **New** |

- The stored `kappa` is still `kappa0 = rho c0^2`, the phase modulus at `w0`. The nonlinear term still uses `beta/kappa0^2`.
- The change settles open point O1 of `.claude/plans/westervelt.md`. On 2026-11-12 the decision there was
  "a_l = eps0 a_l^0, no further factor". The new document replaces that decision.

## 3. Is the new version right? (part B)

| Check | Result |
|---|---|
| Causality: `-i (i w)^y / cos(pi y/2)` has imaginary part -1 and real part `tan(pi y/2)`, the sign of (8) | Verified (sympy) |
| y = 1 limit and series (81) | Verified (sympy, exact agreement) |
| (20) splits into (22) and (23) | Verified (sympy) |
| Fit and calibration numbers of the document's section 8 (strengths, gamma, both table rows) | Verified; the script reproduces them |
| Memory coefficients (36), (38), (39); stencil identities (46), (47) | Verified (sympy) |
| Coefficient derivatives (73)-(80) | Verified: the author's finite-difference test passes; my independent form agrees to 4e-11 |
| Kernels (66)-(72), all five parameters | Verified on a nonlinear one-mode model, `2 beta p/kappa0` = 0.10, y = 1, 1.0001, 1.52: 1e-9 to 4e-5 relative to central differences |
| One-sided alpha0 kernel at alpha0 = 0 | Verified: -5.98831 against -5.98819 |
| Passivity | Guaranteed when `kappa_U^-1 > 0`; not automatic, so it must be checked per point |

Passivity limit: `kappa_U^-1 > 0` up to the smallest positive root of
`(D_c^2 - r^2 - 2 D_c r V/B) e^2 + 2 (D_c - r V/B) e + 1 = 0`, with `V = sum a_l^0 w_l^2/(w_l^2 + w_c^2)` (verified).

| y (band 2-40 Hz, f0 = 10 Hz, N = 8) | 0.5 | 1 | 1.1 | 1.5 | 1.7 | 2 |
|---|---|---|---|---|---|---|
| Largest eps0, old | 0.0336 | 0.0816 | 0.0793 | 0.0376 | 0.0228 | 0.01252 |
| Largest eps0, new | 0.443 | 0.161 | 0.123 | 0.0400 | 0.0231 | 0.01250 |

The weak-loss assumption fails before the new limit is reached for small y, so a large limit is not a licence to use it.

### Status of the author's review notes (`latex/westervelt/review.md`)

| Note | Status in the current text and script |
|---|---|
| 1. Two constitutive laws contradict | Fixed |
| 2. A real modulus cannot give complex equality; loss can be 35% low | Fixed by gamma. I reproduced it: the old calibration gives 0.649 of the target at `w_c`, the new one 1.000 (largest error over the band 0.43%) |
| 3. Dropping a zero-weight mechanism can erase a sensitivity | Fixed in the text; the script has `--keep-zero` |
| 4. Exponent derivative loses digits near y = 1 | Fixed. `_dispersion_dy` is accurate to 2.4e-8; the direct formula gives +0.416 instead of -0.153 at y = 1 + 1e-8 |
| 5. Passivity between exponent samples | Fixed in the text. The test uses PCHIP; `powerlaw_table.py` still advises a smooth fit |
| 6. Missing reproduction files | Mostly fixed: section 8 is self-contained. The manufactured-solution and discrete Taylor tests are described but not supplied |

### Limits of the new version (not errors)

- **Only `w_c` is pinned.** If the fit itself is poor, matching at `w_c` can make the band error larger. Over 1411
  combinations (7 bands, N = 4-10, y = 0.3-2, eps0 = 1e-4 to 4e-2) the maximum attenuation error rose in 283.
  The worst ones use 4 poles over 3 decades, where it went from 34% to 83%. Where the new error is below 2%,
  it rose in 33 of 699 cases, by at most 0.4 percentage points.
- **The script reports spectral errors but does not judge them.** There is no tolerance and no non-zero exit status.
- **The script no longer prints the largest allowed eps0**, which `docs/mesh.md` says it does.

## 4. Scripts (part C)

| | Old `fit_powerlaw.py` | New |
|---|---|---|
| Fit (`fit_normalized`) and defaults (N = 8, nf = 200, paddings 0 and 1 decade) | - | Identical; `a_l^0` agree to 1e-14 |
| YAML block | - | Same keys and values; comments differ |
| `restore()` | (15), (21), (22) | (22)-(25), returns gamma, checks B, kappa_R and passivity |
| `material_derivatives()`, `model_kernels()` | none | New; pointwise, includes y0 |
| alpha0 = 0 | Divides by zero in the check | Handled |
| Bad input | Traceback | Message, exit status 2 |
| JSON | - | Adds gamma, relaxed, sum_a, a and more errors |

- `test_fit_powerlaw.py`: 4 tests, all pass.
- `powerlaw_table.py` is not part of the new delivery. It works unchanged with the new script.
- The only generated file is the optional HDF5 table of `powerlaw_table.py`. **The solver does not read it.**
  The solver takes `w_sls` and `tau_sls` from `config.yaml`.

### Accuracy over the band (maximum/RMS attenuation error, maximum c_p error)

At the settings used in the repository:

| Case | eps0 | Old alpha | New alpha | Old c_p | New c_p | Old loss error at `w_c` |
|---|---|---|---|---|---|---|
| `powerlaw_acoustic`, y = 1.5 | 0.0048 | 1.28% / 0.78% | 0.60% / 0.27% | 1.5e-3% | 1.9e-3% | +0.67% |
| `powerlaw_acoustic`, y = 1.0 | 0.0048 | 3.37% / 2.86% | 0.51% / 0.27% | 1.5e-2% | 2.2e-3% | +2.8% |
| `westervelt` lossy, y = 2 | 0.0020 | 0.10% / 0.05% | 0.06% / 0.02% | 2.2e-2% | 2.2e-2% | -0.04% |
| FD case `westervelt_att`, y = 1.5 | 0.024 | 6.09% / 4.21% | 2.00% / 0.89% | 2.5e-2% | 4.6e-2% | +3.8% |
| Unit test, soft tissue, y = 1.1 | 0.0014 | 0.68% / 0.50% | 0.21% / 0.12% | 1.2e-3% | 5.0e-4% | +0.46% |
| Document example, y = 1.5, N = 6 | 0.019 | 6.99% / 4.70% | 3.06% / 1.21% | 4.6e-2% | 3.5e-2% | +4.0% |

Grid in y (band 2-40 Hz, f0 = 10 Hz, N = 8, c0 = 1500 m/s), maximum attenuation error, old -> new:

| y | alpha0 = 2e-4 (eps0 0.0048) | alpha0 = 8e-4 (eps0 0.019) |
|---|---|---|
| 0.5 | 15.5% -> 0.47% | 119% -> 2.1% |
| 0.8 | 5.9% -> 0.45% | 29% -> 2.0% |
| 1 - 1e-4, 1, 1 + 1e-4 | 3.4% -> 0.51% | 15.6% -> 1.9% |
| 1.1 | 2.6% -> 0.55% | 11.9% -> 2.0% |
| 1.3 | 1.8% -> 0.60% | 7.6% -> 2.2% |
| 1.5 | 1.3% -> 0.60% | 5.4% -> 2.1% |
| 1.7 | 2.0% -> 1.8% | 3.3% -> 2.3% |
| 1.9 | 7.4% -> 4.8% | both refuse (not passive) |
| 2.0 | 0.97% -> 0.78% | both refuse (not passive) |

So the failure in review note 2 does affect the present code, mildly at the repository's settings (up to 3.8% too much
loss at `w_c`) and severely for y < 1 or eps0 near 0.02.

The fitted shape does not depend on the reference frequency: `a_l^0` is proportional to `(w_c/w0)^(y-1)` (verified to
1e-15). The new calibration uses only `a_l^0/B`, so that factor cancels.

## 5. What the code must change (part D)

### 5.1 Pipeline

| Stage | Status |
|---|---|
| `tools/wsem/attenuation/fit_powerlaw.py` | **Must change** (replace by the new script) |
| `powerlaw_table.py` | Text only |
| `config.yaml` keys, `w_sls`, `tau_sls`, `fit_inputs` | As is; existing values stay valid |
| Config reader, `create_databases.cpp:342-449`, `:888-933` | As is |
| Interpolation in y | Does not exist: y0 is one constant for the fluid (decision U5) |
| `set_powerlaw_model` | **Must change** |
| `set_powerlaw_model_dm` | **Must change** |
| Database layout, `io.cpp:148-172`, `:430-452` | Layout as is; the stored numbers change. Add a version mark |
| Forward memory update, effective mass, source filter, nonlinear solve | As is; they only read `scale_kappa` and `Dfactor_k` |
| Adjoint equations, `compute_att_kl_ac`, `compute_nl_kl_ac` | As is |
| `WesterveltKernel` formulas (`A`, `B`, +-1/2) | As is; see 5.3 |
| CUDA, HIP, Metal kernels | As is; all factors are computed on the host in double and uploaded |
| `tests/adjoint_fd/fd_tools.py` | **Must change** |
| `tests/unit_tests/attenuation.cpp` | **Must change** |
| Examples, docs, equation numbers | Must be updated |

### 5.2 Must change, ranked by effect

**M1. `src/database/attenuation_model.cpp:386-462`, `set_powerlaw_model`.**

    now:  R = (s^2 - t^2) / (1 - eps0 sum a_l^0 k_l)
          scale = R (1 - eps0 sum a_l^0),   Dfactor_l = R eps0 a_l^0 w_l

    new:  B = sum a_l^0 w_c w_l/(w_l^2 + w_c^2),   V = sum a_l^0 w_l^2/(w_l^2 + w_c^2)
          G = 2 s t / B                       (kappa0/kappa_R a_l = G a_l^0)
          scale = s^2 - t^2 - G V,    Dfactor_l = G a_l^0 w_l

This form is algebraically (22), (23), (25) and agrees with the new script to 2e-16.

- `scale > 0` is the passivity condition. It replaces the test `eps0 sum a_l^0 < 1` at `:416-427`.
- Keep the test `s > 0`. Drop `num > 0` (`:435`), and require `kappa0/kappa_R = scale + G sum a_l^0 > 0`,
  which follows from `scale > 0`.
- `eps0 > 0` with `B = 0` must be an error. `eps0 = 0` must skip the division so that it gives exactly
  `scale = 1`, `Dfactor = 0`.
- `Qkinv` (`:453-462`) must use the new `scale` and `Dfactor`.
- Effect (model amplitudes, computed from the spectra, not from a run):

| Case | Change of alpha | Amplitude change |
|---|---|---|
| FD case `westervelt_att`, 0.2 / 0.4 Hz, 50 length units | -3.8% | +4% / +12% |
| `powerlaw_acoustic` y = 1, 10 / 25 Hz, 900 m | -2.8% | +0.5% / +1.3% |
| `powerlaw_acoustic` y = 1.5, 10 / 25 Hz, 900 m | -0.7% | +0.1% / +0.5% |
| `westervelt` lossy | +0.04% | below 0.1% |

**M2. `src/database/attenuation_model.cpp:528-564`, `set_powerlaw_model_dm`.** It must change together with M1. With `f = eps0 dln(eps0)/dm`:

    dG     = 2 r (1 + 2 eps0 D_c) / B
    dscale = f [2 s D_c - 2 t r - dG V],     dDfactor_l = f dG a_l^0 w_l

- Agrees with the new script's derivatives to 4e-11.
- If only M1 is done, the `alpha0` kernel is wrong by about 7.5% in `westervelt_att`, 5.7% at y = 1 and 1.5% at y = 1.5
  in `powerlaw_acoustic`.

**M3. Old databases.** `scale_kappa` and `Dfactor_k` are stored, and the solvers read them as they are.
After M1 and M2 an old database would run forward with the old calibration, while `--adjoint` would compute the
derivatives with the new one. That gives the M2 error without any message.

- Proposed: save `att_model = 2` for the new calibration (`material.hpp:133`). The existing check at `io.cpp:441-447`
  then refuses an old database. Only its message needs rewording, to say "regenerate with xgen_database".
- Meshes, config files and constant-Q databases are not affected. Saved power-law kernels, checkpoints and waveforms
  belong to the old model.

**M4. `tools/wsem/attenuation/fit_powerlaw.py`.** Replace it. It must move together with M1:
`EXAMPLES/powerlaw_acoustic/benchmark.py:188` compares the database with the script's `restore()` at a tolerance of 1e-5,
and the two calibrations differ by 0.7-2.8%. When copying it, also:

- restore the "largest eps0" line, using the quadratic of section 3;
- change the printed comment "Apply (22)-(25) at each grid point in set_powerlaw_model()", which is a note to
  developers, not to users;
- copy `test_fit_powerlaw.py` as well.

**M5. `tests/adjoint_fd/fd_tools.py:110-134`, `powerlaw_factors`.** The same formulas as M1. `checksls` fails at 1e-5 until it is done.

**M6. `tests/unit_tests/attenuation.cpp`.**

| Test | Change |
|---|---|
| `FactorsMatchThePythonReference` | New references (below) |
| `RestoredModelReproducesAlphaAndPhaseSpeed` | New `err_alpha`, `err_cp`; the bounds 0.015 and 2e-5 still hold (case 1 c_p is 1.87e-5) |
| `RejectsWhatIsNotAPassiveModel` (`:590-594`) | **Breaks**: `1.01/sum a_l^0` is now accepted (sum a_l = 0.951). The limit of that case is `1.0649/sum a_l^0` |
| `DerivativesMatchCentralDifferences` | No edit; tests M2 |
| `ZeroAlphaIsLossless`, continuity and dispersion tests | No edit |

Reference values (new `restore()` with the strengths as float):

    case 1: scale 0.88108511182462834, Qkinv 0.0095534233320288212, err_alpha 5.988923e-03, err_cp 1.866742e-05
      D = 0.0059387829263431446, 0.019952944985094132, 0.11273366282955898, 0.54690980578075854,
          3.1211259073985542, 4.9044216668648506, 246.40902980037882
    case 2: scale 0.98807410633207948, Qkinv 0.0028235418085981331, err_alpha 2.131223e-03, err_cp 5.027785e-06
      D = 162.1374181270528, 689.06143692111459, 1910.8525975345708, 6793.8943100030792,
          23006.833294369524, 79490.627188111073, 248842.68675339667, 1608750.1399170537

**M7. Text and example numbers.**

- `EXAMPLES/powerlaw_acoustic/DATA/config.yaml`: the comment "1.28 % in alpha and 1.5e-5 in c_p" becomes 0.60 % and 1.9e-5.
- The tracked figures in `EXAMPLES/powerlaw_acoustic` and the lossy ones in `EXAMPLES/westervelt` need regenerating.
- `tests/adjoint_fd/westervelt_att/case.sh:2`: `sum a_l` is 0.53, not 0.55.
- `docs/mesh.md` (power-law section), `docs/adjoint.md`, `.claude/AGENT.md` section 15, and the O1 entry of
  `.claude/plans/westervelt.md`.
- `powerlaw_table.py`: the docstring ("Differentiate a smooth fit to the table") and the printed limit `1/sum a_l^0`
  no longer hold.
- Warning text at `attenuation_model.cpp:633-648`.

### 5.3 Stays as it is, with the specific points asked for

- **Split of the kernels.** The new factors still depend on the material only through
  `eps0 = alpha0 sqrt(kappa0/rho)/w0`. So `K_kappa = A - B/2 - ...`, `K_rho = I_rho/rho + B/2`, `K_alpha0 = -B`
  (`WesterveltKernel.cpp:139-145`) remain exact (verified against the script's separate derivatives).
- **Passivity between exponent samples.** Not applicable: nothing is interpolated in y. Offline, PCHIP of a 41-point
  table (y = 1-2) stays non-negative and adds at most 0.27 percentage points to the attenuation error. Linear
  interpolation adds 0.03.
- **Dropping zero-strength mechanisms.** Safe today. The drop is per exponent, and `a_l^0 = 0` makes every derivative
  with respect to kappa0, rho and alpha0 vanish.
- **alpha0 = 0 in part of the model.** No state is lost. `att_ddchi` is unweighted and element-wise
  (`acoustic.cpp:919-970`), as the new section 7.3 requires. The `ln(alpha0)` kernel is zero there by definition.
- **Precision near y = 1.** `powerlaw_dispersion` is already stable. The code has no exponent derivative.
- **Shared poles.** One pole list per fluid, with memory variables per element. This matches the document.
- **Time step.** `kappa_U` falls by up to 4% in `westervelt_att` (the safe direction) and rises by up to 1.4% for
  y near 1.9 (0.7% in wave speed).

### 5.4 Optional

- O-a. Let `xgen_database` print the maximum attenuation and c_p error over the band at the largest eps0, and warn above
  5%. This covers the under-resolved fits of section 3.
- O-b. `opt_coef4th` (`memory_variables.cpp:21`) switches to its series on `beta < 1e-6`, not on `beta dt`. The relative
  error is 6e-11 at `w dt` = 1e-3, 1e-7 at 1e-5 and 3e-5 at 1e-6. This is older than the change and harmless for the
  examples.
- O-c. An exponent field with its kernel (72). It would need a table in the solver, `--keep-zero`, PCHIP and its
  derivative, and the series (81).

## 6. Implementation plan (part E)

S1 to S3 belong in one branch, because the cross-checks fail when only one side has moved.

| Stage | Work | Validation |
|---|---|---|
| S1. Script | M4; move the test; text of `powerlaw_table.py` | 4 Python tests; the five repository configs reproduce `w_sls` and `tau_sls` |
| S2. C++ factors and derivatives | M1, M2, M6 | `AttenuationPowerLaw` unit tests; constant-Q tests unchanged |
| S3. Database mark and FD helper | M3, M5 | Old database refused with a clear message; new one round-trips; `checksls` below 1e-5; constant-Q database unchanged byte for byte |
| S4. Solver validation (Slurm) | Run the cases, no code | `EXAMPLES/powerlaw_acoustic` (all checks pass, SEM against target improves at y = 1); `EXAMPLES/westervelt` lossy; FD cases `westervelt_att` and `westervelt_att_linear` at TOL 0.05 on 1 and 4 ranks; `equivalence.py`; lossless cases bitwise unchanged |
| S5. GPU | No kernel edits | The same FD cases and `powerlaw_acoustic` on the GPU against the CPU; HIP compiles; the Metal signature check passes unchanged |
| S6. Documents | M7; equation numbers by the map below; figures | grep finds no old number; the links resolve |
| S7. Optional | O-a, O-b | Unit test with 4 poles over 3 decades triggers the warning |

## 7. Decisions for the user

| | Question | Recommendation |
|---|---|---|
| Q1 | Replace the decision of 2026-11-12 (`a_l = eps0 a_l^0`, no factor) by the new calibration, with no switch for the old one? | Yes. The old one is less accurate in every repository case |
| Q2 | Refuse old power-law databases, or accept them for forward runs with a warning? | Refuse. `xgen_database` rebuilds them, and accepting them leaves a silent adjoint error |
| Q3 | Add the exponent as a field with its kernel now? | No. Keep one y0 and plan it separately |
| Q4 | Print and warn about the spectral error in `xgen_database` (O-a)? | Yes. Matching at `w_c` hides a poor fit at that frequency |
| Q5 | Which PDF should the code cite, and does the old `docs/theory/Westervelt.pdf` go? | Replace the old file by the new PDF under the same name, so that links keep working |

## 8. Equation map, old Westervelt.pdf -> new westervelt.pdf (part F)

Numbers read from both PDFs with pdftotext.
**Rule: (1)-(18) are unchanged, and old (23)-(67) are new (26)-(70), that is +3.**

| Old | New | Content |
|---|---|---|
| (1)-(14), (16)-(18) | same | through the normalised fit |
| (15) | (15) for the fit, **(19)** for the physical strengths | |
| (19), (20) | (20) | matching at `w_c` |
| (21) | (23), with (21), (22) | `kappa_R` |
| (22) | (25) | `kappa_U`, memory weights |
| (23) / (24) / (25) / (26) | (26) / (27) / (28) / (29) | kernel / memory ODE / forward system / mass margin |
| (27) / (28), (29) / (30) / (31) | (30) / (31), (32) / (33) / (34) | weak form / matrices, D_beta / semi-discrete / initial acceleration |
| (32) / (33) / (34) / (35), (36) | (35) / (36) / (37) / (38), (39) | memory update |
| (37)-(39) / (40), (41) | (40)-(42) / (43), (44) | predictors / two steps |
| (42) / (43) / (44) | (45) / (46) / (47) | P^2 stencil |
| (45) / (46) / (47)-(49) / (50) | (48) / (49) / (50)-(52) / (53) | Newmark step and root |
| (51), (52) | (54), (55) | corrector |
| (53)-(56) | (56)-(59) | misfit, operators, tangent |
| (57) / (58) / (59) / (60) / (61) / (62) | (60) / (61) / (62) / (63) / (64) / (65) | adjoint |
| (63) / (64) / (65) / (66) | (66) / (67) / (68) / (69) | I_0 / I_l / I_beta / I_rho |
| (67) | (70) | first variation |
| (68), (69) | (71) | elementary kernels |
| (70)-(74) | (72), rows 1-5 | model kernels |
| (75), (76) | (73), (74) | strength derivatives |
| (77) | (75), first line | `kappa_R^-1` derivative |
| (78), (79) | (76) | target derivative |
| (80) / (81) / (82) / (83) | (77) / (78) / (79) / (80) | alpha and slowness derivatives |
| none | (81) | series near y = 1 |
| (84) | (75), second line | `kappa_U` derivative |
| (85) | (82) | `beta/kappa0^2` variation |

Section numbers are unchanged through 7.4. The coefficient derivatives are now section 7.5.

### Where the old numbers are cited

| File | Old -> new |
|---|---|
| `src/database/attenuation_model.cpp` | (15) -> (19); (21) -> (21)-(23); (22) -> (25); (70)-(72) -> (72); (75)-(83) -> (73)-(80); (77), (79) -> (75), (76); (80), (81) -> (77), (78); (6)-(10), (13), (18) same. Lines 288-441, 471-499, 633-646 |
| `src/database/create_databases.cpp:323-330`, `:411` | (21) -> (12)-(13) text for `w_c`, or (20); others same |
| `src/database/material.hpp:131-171` | (21) -> (20); (7), (9), (18) same |
| `src/database/attenuation_table.hpp:48-49`, `model_source.hpp:48` | same |
| `src/solver/westervelt/WesterveltSolver.hpp` | (24) -> (27); (25) -> (28); (29) -> (32); (42)-(44) -> (45)-(47); (46) -> (49); (47)-(50) -> (50)-(53); (57)-(62) -> (60)-(65); (60) -> (63) |
| `src/solver/westervelt/init.cpp` | (26) -> (29); (29) -> (32); (47)-(50) -> (50)-(53); (60) -> (63) |
| `src/solver/westervelt/time_evolution.cpp` | (26) -> (29); (47)-(50) -> (50)-(53); (60)-(61) -> (63)-(64) |
| `src/kernels/westervelt.hpp`, `westervelt.cpp` | (26) -> (29); (40)-(44) -> (43)-(47); (47)-(50) -> (50)-(53); (65) -> (68) |
| `src/adjoint/WesterveltKernel.hpp` | (57)-(62) -> (60)-(65); (60) -> (63); (62) -> (65); (63)-(66) -> (66)-(69); (63)-(85) -> (66)-(82); (74) -> (72) |
| `src/adjoint/AdjointOpt.hpp:68-82`, `AdjointOpt.cpp:147` | (57)-(66) -> (60)-(69); (60) -> (63) |
| `src/adjoint/AcousticKernel.cpp:45` | (63)-(84) -> (66)-(80) |
| `tests/unit_tests/westervelt_kernel.cpp` | (26) -> (29); (47)-(50) -> (50)-(53); (60) -> (63) |
| `tests/adjoint_fd/westervelt/make_model.py:7` | (26) -> (29) |
| `tests/adjoint_fd/westervelt_att/case.sh` | `a_l = eps0 a_l^0` -> (19); sections 7.1, 7.4 same |
| `EXAMPLES/westervelt/reference1d.py:3` | (24) -> (27); (25) -> (28) |
| `EXAMPLES/westervelt/equivalence.py:10`, `EXAMPLES/powerlaw_acoustic/*`, `docs/example.md`, `docs/mesh.md` | (5)-(8) same |
| `docs/adjoint.md:303-332` | (63)-(64) -> (66)-(67); (65) -> (68); (66) -> (69); (67) -> (70); (74) -> (72) |
| `.claude/AGENT.md` section 15 table | by the rule and the map above; "revision 2026-11-13" as well |
| `.claude/plans/westervelt.md` | historical; add a note at the top instead of renumbering |

CPML.pdf and Boundary_kernel.pdf numbers (for example (6.37), (7.12), (8.17)) are in the same files and must not be renumbered.

## 9. Not checked

- No build, solver run, FD case or GPU run. The effects on waveforms in M1 are computed from the model spectra.
- The new C++ formulas were tested in Python, not compiled.
- The spatial parts of the document (interfaces, PML) were read and compared with the old text, not tested.
- The literature references were not looked up.
- The document's claim of second-order time convergence rests on the author's one-mode test, which I did not repeat.

## 10. Status and results (2026-12-20)

| Stage | State |
|---|---|
| S1 scripts | Done. `fit_powerlaw.py` also prints the largest `eps0` of the calibrated model (`largest_eps0`); `test_fit_powerlaw.py` is not registered in ctest |
| S2 C++ and unit tests | Done |
| S3 database mark, FD helper | Done, `att_model` = 2 |
| S4, S5 validation | Done, below |
| S6 documentation, citations, figures | Done, except `docs/theory/Westervelt.pdf`, still the old document (for the user) |
| S7 accuracy warning, y0 kernel | Not part of this work |

Logs: `/lustre10/scratch/nqdu/westervelt_powerlaw_work/logs/wpl-<name>-<job>.out`. Old = 6e44327.

| Check | Job | Result |
|---|---|---|
| Build and ctest, final sources | build-29835129 | CPU 35/35, GPU 49/49, no compiler warning |
| New unit tests on the old code | extra-29834357 | The 5 tests of the calibration fail, as they must |
| `powerlaw_acoustic`, SEM against the law, 4-25 Hz, max alpha error | pl-29834410 old, pl-29834637 new | y = 1.5: 1.35% -> 0.67%; y = 1: 3.59% -> 0.73% |
| Same, alpha0 = 8e-4, alpha error at `w_c` (8.94 Hz) | same jobs | y = 0.5: +114.6% -> +0.29%; y = 1: +13.8% -> +0.61% (SEM against its own Prony model: 0.29%, 0.61%) |
| Same, c_p error, max over 4-25 Hz | same jobs | y = 0.5: 1.3e-2 -> 1.9e-4; y = 1: 1.8e-3 -> 1.4e-4 |
| `westervelt` example, lossy, against Mendousse | wv-29834413 old, wv-29834638 new | 4.2e-5 -> 1.1e-5 of P0; all checks pass |
| FD kernels, CPU 1 and 4 ranks, GPU | fd-29834639 to 29834644 | All pass; largest 4.4e-3 (l2, kappa), alpha0 at most 6.5e-4 |
| GPU against CPU, `westervelt_att(_linear)` | same runs | Seismograms 8.7e-7, kernels 1.2e-5 (max norm) |
| `powerlaw_acoustic`, GPU 1 rank against CPU 16 ranks | plgpu-29834797 | Seismograms 2.4e-5 |
| Cases without a power law, CPU | bitid-29834636, wv | All datasets and attributes identical; the files differ only in HDF5 time stamps |
| Old power-law database | refuse-29834688 | Refused by `xwestervelt`, `xwestervelt --adjoint`, `xfwd_ac`, `fd_tools.py`; runs after a new `xgen_database` on the old mesh and config |
| Old constant-Q database | refuse-29834688 | Read and run by the new `xfwd_ac` |
| HIP build, Metal checks | hip-29834647, metal-29834659 | Pass (compile and link only, nothing run on those devices) |

Found on the way, both already in the old code:

- `AttenuationPowerLaw.FactorsMatchThePythonReference` fails in a double-precision build (dblbase-29835338 old,
  dbl-29835130 new). Its reference values were computed from inputs rounded to float (`unitref.py`).
  The code itself is right there: for case 1 the double build and the script in double agree to at least 1e-14.
- With the FD bump on the source, the l2 kappa check misses its 5% tolerance: 7.4% / 7.9% old (srcold-29835464),
  7.1% / 7.6% new (refuse-29834688). `westervelt_att/case.sh` explains why and keeps the bump off the source.

The passivity limit is not `eps0 sum a_l^0 < 1` any more: with `gamma` < 1 it lies higher (by 6% and 54% in the two
unit-test models). The sign test on `1 + eps0 D_c` is needed as well, since beyond its zero the scale turns positive again.
