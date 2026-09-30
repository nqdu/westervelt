"""Compare the SEM result with the homogeneous viscoacoustic Green function."""

from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np
import yaml


ROOT = Path(__file__).resolve().parent


def correct_compliance_coefficients(coefficients, quality_factor):
    """Apply the compliance counterpart of the SLS correction recursion.

    The input coefficients are the positive, Q=1 values stored under
    ``materials.attenuation.fluid``.  The minus sign that distinguishes
    compliance from modulus is represented by the signs in this recursion.
    """
    a0 = np.asarray(coefficients, dtype=float) / quality_factor
    delta = np.empty_like(a0)
    delta[0] = 1.0 / (1.0 + 0.5 * a0[0])
    for index in range(a0.size - 1):
        delta[index + 1] = (
            delta[index]
            * (1.0 - 0.5 * a0[index])
            / (1.0 + 0.5 * a0[index + 1])
        )
    return delta * a0


def complex_compliance(relaxed_compliance, a_sls, w_sls, omega):
    """Return J(omega) for the generalized SLS compliance model."""
    y = omega / np.asarray(w_sls)
    real = 1.0 - np.sum(a_sls * y**2 / (1.0 + y**2))
    imag = -np.sum(a_sls * y / (1.0 + y**2))
    return relaxed_compliance * (real + 1j * imag)


def displacement_spectrum(rho, vp, qkappa, frequencies, offset, force):
    """Frequency-domain displacement from the acoustic solver's force source.

    This is the irrotational (P-wave) part of the three-dimensional dynamic
    Green tensor, evaluated with the complex wave speed implied by J(omega).
    In the displacement-potential formulation the input field is F, with the
    physical body force f = d^2 F/dt^2 (CPML.pdf, equation 7.1).  Consequently,
    the usual physical-force Green tensor is multiplied by -rho*omega^2.
    """
    with (ROOT / "DATA/config.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    attenuation = config["materials"]["attenuation"]
    w_sls = np.asarray(attenuation["fluid"]["w_sls"], dtype=float)
    a_sls = correct_compliance_coefficients(
        attenuation["fluid"]["tau_sls"], qkappa
    )
    fmin, fmax = attenuation["freq_range"]
    fref = attenuation["freq_ref"]

    offset = np.asarray(offset, dtype=float)
    radius = np.linalg.norm(offset)
    radial = offset / radius
    omega = 2.0 * np.pi * frequencies

    # Match set_sls_model(is_modulus=false): the stored vp is defined at fref,
    # and compliance takes the reciprocal of the modulus dispersion factor.
    j0 = 1.0 / (rho * vp**2)
    wc = 2.0 * np.pi * np.sqrt(fmin * fmax)
    w0 = 2.0 * np.pi * fref
    dispersion = 1.0 / (
        1.0 + 2.0 / (np.pi * qkappa) * np.log(wc / w0)
    )
    x = wc / w_sls
    band = 1.0 - np.sum(a_sls * x**2 / (1.0 + x**2))
    relaxed_compliance = j0 * dispersion / band

    result = np.zeros((3, frequencies.size), dtype=complex)
    for index, angular_frequency in enumerate(omega):
        # The Ricker spectrum vanishes quadratically at DC.  A small positive
        # value avoids evaluating the removable 0/0 singularity in the near field.
        w = max(angular_frequency, 2.0 * np.pi * 5.0e-5)
        compliance = complex_compliance(
            relaxed_compliance, a_sls, w_sls, w
        )
        wave_speed = 1.0 / np.sqrt(rho * compliance)
        phase = np.exp(-1j * w * radius / wave_speed)
        radial_force = radial @ force[:, index]

        far_field = (
            radial
            * radial_force
            * phase
            / (4.0 * np.pi * rho * wave_speed**2 * radius)
        )
        time_integral = (
            1j
            * (-w * radius + 1j * wave_speed)
            * phase
            / (wave_speed * w**2)
        )
        near_field = (
            (3.0 * radial * radial_force - force[:, index])
            * time_integral
            / (4.0 * np.pi * rho * radius**3)
        )
        result[:, index] = (
            -rho * angular_frequency**2 * (far_field + near_field)
        )

    return result


def main():
    with (ROOT / "DATA/config.yaml").open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)

    nt = config["simulation"]["nstep"]
    dt = config["simulation"]["dt"]
    time = np.arange(nt) * dt
    frequencies = np.fft.rfftfreq(nt, dt)
    omega = 2.0 * np.pi * frequencies

    f0 = 10.0
    t0 = 1.2 / f0
    a = (np.pi * f0) ** 2
    force = np.zeros((3, frequencies.size), dtype=complex)
    force[2] = (
        np.sqrt(np.pi)
        * np.exp(-1j * omega * t0)
        * omega**2
        * np.exp(-(omega**2) / (4.0 * a))
        / (2.0 * a ** 1.5)
    )

    spectrum = displacement_spectrum(
        rho=2000.0,
        vp=3297.849,
        qkappa=10.0,
        frequencies=frequencies,
        offset=(500.0, 500.0, 500.0),
        force=force,
    )
    analytical = np.fft.irfft(spectrum, nt, axis=1) / dt

    sem = np.empty_like(analytical)
    output = ROOT / "OUTPUT_FILES/seismograms_ac.h5"
    with h5py.File(output, "r") as h5file:
        for component, name in enumerate("XYZ"):
            sem[component] = h5file[f"CE.1.BH{name}.semd"][:, 0]

    for component, name in enumerate("XYZ"):
        relative_l2 = np.linalg.norm(sem[component] - analytical[component])
        relative_l2 /= np.linalg.norm(analytical[component])
        print(f"{name}: relative L2 error = {relative_l2:.4%}")

    figure, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    for component, (axis, name) in enumerate(zip(axes, "XYZ")):
        axis.plot(time, analytical[component], label="analytical", color="C0")
        axis.plot(time, sem[component], label="SEM", color="C1", linestyle="--")
        axis.set_title(f"Seismogram {name}")
        axis.set_ylabel("Displacement")
        axis.grid()
        axis.legend()
    axes[-1].set_xlabel("Time [s]")
    figure.tight_layout()
    figure.savefig(ROOT / "seismograms_comparison.png", dpi=300)


if __name__ == "__main__":
    main()
