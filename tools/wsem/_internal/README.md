FK coupling core (C++)
======================

Sources for the FK injection solver behind `wsem.fk`. Not a python package --
`wsem/__init__.py` never imports from here.

Build the python extension (writes `../lib/libfk.cpython-*.so`):

    cd wsem/_internal
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
          -DPython3_EXECUTABLE=$(which python) \
          -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
    cmake --build build -j

Build it with the SAME interpreter you import `wsem` with. The extension is
linked against a specific CPython, and a mismatch shows up only at import time
as e.g. `undefined symbol: PyThreadState_GetUnchecked`.

`compute_fk_receiver` and `compute_fk_injection_field` are standalone CLI
programs built alongside it and left in `build/`.

Intrinsic attenuation
---------------------

`wsem.fk.fk()` and `fk_bc()` accept an optional `attenuation` dictionary.
The default attenuating law is Kjartansson constant Q:

    attenuation = dict(
        model="kjartansson",  # optional: this is the default
        qkappa=[40., 80.], qmu=[30., 60.], freq_ref=1.)

For q=1/Q and alpha=2*atan(q)/pi, the normalized modulus is

    s(omega) = (1j*omega/omega0)**alpha / cos(pi*alpha/2)

with omega0=2*pi*freq_ref. On the positive real-frequency axis this equals
`(1 + 1j/Q)*(omega/omega0)**alpha`. M0 is the real storage modulus at
omega0: the supplied reference velocities and density determine the real
bulk/shear moduli, not exact phase velocities in the dissipative medium.
Fluid compliance is the exact reciprocal of this complex modulus factor.
The principal complex power is evaluated at the FK contour omega-i*sigma;
frequency is never replaced by its absolute value on that contour.
Negative real frequencies obey conjugate symmetry. Q arrays have one entry
per layer; omitted arrays or positive infinity mean lossless.

The original finite-SLS model is retained and can be selected explicitly:

    attenuation = dict(
        model="sls", qkappa=[40., 80.], qmu=[30., 60.],
        freq_ref=1., freq_range=[0.1, 2.],
        w_solid=[...], tau_solid=[...],
        w_fluid=[...], tau_fluid=[...])

For SLS, frequencies in `w_*` are angular frequencies (rad/s); `tau_*` are
positive Q=1 reference fits, not already-corrected layer strengths. Finite Q
requires the corresponding spectrum. Its signed-strength correction and
band-centre reference normalization continue to match
`src/database/attenuation_model.cpp`. These spectrum and band parameters
are unused by the Kjartansson law. The default has changed: to reproduce
older matched-SLS FK calculations, add `model="sls"` explicitly.

Propagators, impedances, incident polarization and all solid stress
components use the selected frequency-dependent moduli. Numerical
complex-frequency damping remains distinct from intrinsic attenuation.

The horizontal slowness is set by the supplied reference velocity and takeoff.
Incident amplitude is specified at `z_ref`, the top of the bottom half-space;
`z0` specifies the reference wavefront crossing at physical time zero. Thus amplitude is not
renormalized at an arbitrarily relocated source plane.

Both the C++ and Python FKMODEL readers accept `ATTENUATION_MODEL kjartansson` (default) or `ATTENUATION_MODEL sls`, plus optional `QKAPPA`, `QMU`,
`W_SOLID`, `TAU_SOLID`, `W_FLUID`, `TAU_FLUID` array lines, plus `FREQ_REF`
and `FREQ_RANGE`. Use large finite Q values in C++ text inputs. Existing model
files remain lossless when no attenuation is supplied. Rebuild the extension
after changing these sources. Do not relink the extension while workers import
it.

FK repairs verified by the paper experiments
------------------------------------------

`t0` (legacy FKMODEL name `ORIGIN_TIME`) is the physical start of the returned
window: `time[i] = t0 + i*dt`. Negative values provide pre-arrival samples.
The shift is applied as a continuous spectral phase, including its Laplace
factor; there is no integer circular shift. The Gaussian source is evaluated
on the same complex-frequency contour as the material response.

The DFT grid satisfies `df = 1/(N_fft*dt_fk)` and inversion is normalized by
`dt_fk`, independently of the SEM timestep. Tractions are reconstructed over
the complete FFT record before spline filtering. The spline prefilter uses
correct causal initialization and contour-consistent padded endpoint samples;
all producers allocate the two coefficient halos needed even at resampling 1.

The acoustic propagator has the corrected normal-displacement/pressure sign
and initializes the entire matrix used in cached products. Incident SV waves
place the reflected SV amplitude in the downward-SV column, not upward P.
The SV vertical source delay uses the SV slowness. The standalone MPI injection
program includes the integer type header and builds successfully.

Analytical P/SV pulses, fictitious identical layers, signed fractional origins,
FFT normalization, spline knots, acoustic transfer determinants and ASan/UBSan
checks are in `paper/experiment/fk_fix_review/`. Remaining SEM issues are listed
in `paper/experiment/issues.md`; the SEM sources were not changed.

Displacement acceleration is now differentiated spectrally (`-omega**2`) on
the shifted contour, then spline-interpolated. Python previously used second
finite differences of float32 displacement, amplifying quantization at small
SEM time steps. `fk()` and `fk_bc()` retain their dictionary API; low-level
`fk_core()` retains its four-value return by default and can append spectral
acceleration with `derivatives=True`. The MPI writer uses the same coefficients.
The CLI/Python record comparison is in `fk_fix_review/cli_checks.json`.

The requested FK spectral window is retained for short SEM outputs; it is no
longer clipped to the number of returned samples. Two-sample outputs are
checked against the corresponding long-record prefix. The sizing repair leaves
the DFT grids of the 19 paper GPU cases unchanged.
