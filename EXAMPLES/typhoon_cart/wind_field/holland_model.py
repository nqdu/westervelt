import numpy as np


def holland_radius_km(x_km, y_km, t_s, v_ms=10.0, x0_km=0.0, y0_km=0.0):
    """
    Compute radial distance r (km) from the moving storm center.

    The storm center moves along the x direction:

        x_c(t) = x0 + v * t
        y_c(t) = y0

    Parameters
    ----------
    x_km, y_km : float or ndarray
        Spatial coordinates in km.

    t_s : float
        Time in seconds.

    v_ms : float
        Translation speed of the storm center in m/s.

        v_ms > 0 : move toward +x
        v_ms < 0 : move toward -x

    x0_km, y0_km : float
        Position of the storm center at t = 0, in km. Defaults to the origin,
        so leaving them out reproduces the original behaviour.

    Returns
    -------
    r_km : float or ndarray
        Distance from the storm center in km.
    """

    v_km_s = v_ms / 1000.0

    x_center_km = x0_km + v_km_s * t_s
    y_center_km = y0_km

    r_km = np.hypot(
        x_km - x_center_km,
        y_km - y_center_km
    )

    return r_km


def micro_seis_hpa(
    x_km,
    y_km,
    t_s,
    k=0.3,
    pmin_hpa=920.0,
    pn_hpa=1005.0,
    rmax_km=8.0,
    b=2.5,
    v_ms=-10.0,
    r_min_km=1e-6,
    t_grow_s=200.0,
    x0_km=0.0,
    y0_km=0.0,
):
    """
    Compute the pressure perturbation produced by a growing
    Holland-type tropical cyclone.

    The cyclone pressure structure starts from ZERO intensity:

        t = 0:
            Pc = Pn
            P(r,t) = Pn everywhere
            DeltaP = 0

    and gradually grows to full intensity:

        t >= t_grow_s:
            Pc = Pmin

    using a cubic Smoothstep function.

    Parameters
    ----------
    x_km, y_km : float or ndarray
        Spatial coordinates in km.

    t_s : float
        Time in seconds.

    k : float
        Retained only for compatibility with the old code.
        It is NOT used in the new Smoothstep formulation.

    pmin_hpa : float
        Target minimum central pressure after the cyclone
        reaches full intensity, in hPa.

        Example:
            900 hPa

    pn_hpa : float
        Background/environmental atmospheric pressure, in hPa.

        Example:
            1000 hPa

    rmax_km : float
        Holland characteristic radius / radius of maximum wind,
        in km.

    b : float
        Holland B parameter controlling the sharpness of the
        radial pressure gradient.

    v_ms : float
        Storm-center translation velocity along x, in m/s.

    r_min_km : float
        Minimum numerical radius used to avoid division by zero.

    t_grow_s : float
        Time required for the cyclone pressure structure
        to grow from zero intensity to full intensity.

        Default:
            5 hours

    Returns
    -------
    dp_hpa : float or ndarray
        Pressure perturbation relative to background pressure:

            DeltaP = P(r,t) - Pn

        Therefore:

            far field:
                DeltaP -> 0

            cyclone center at full intensity:
                DeltaP -> pmin_hpa - pn_hpa

        For example:

            pmin = 900 hPa
            pn   = 1000 hPa

            DeltaP_center = -100 hPa
    """

    # ==========================================================
    # 0. Parameter checks
    # ==========================================================

    if t_grow_s <= 0.0:
        raise ValueError(
            "t_grow_s must be greater than zero."
        )

    if rmax_km <= 0.0:
        raise ValueError(
            "rmax_km must be greater than zero."
        )

    if b <= 0.0:
        raise ValueError(
            "Holland B parameter must be greater than zero."
        )

    if r_min_km <= 0.0:
        raise ValueError(
            "r_min_km must be greater than zero."
        )

    if pmin_hpa > pn_hpa:
        raise ValueError(
            "For a low-pressure tropical cyclone, "
            "pmin_hpa should be <= pn_hpa."
        )

    # ==========================================================
    # 1. Distance from the moving cyclone center
    # ==========================================================

    r_km = holland_radius_km(
        x_km,
        y_km,
        t_s,
        v_ms=v_ms,
        x0_km=x0_km,
        y0_km=y0_km
    )

    # Avoid division by zero at the exact cyclone center.
    r_safe_km = np.maximum(
        r_km,
        r_min_km
    )

    # ==========================================================
    # 2. Normalized cyclone-growth time
    #
    #              t
    # tau = ----------------
    #          t_grow
    #
    # and constrain:
    #
    #       0 <= tau <= 1
    #
    # Therefore:
    #
    # t <= 0:
    #       tau = 0
    #
    # 0 < t < t_grow:
    #       tau = t / t_grow
    #
    # t >= t_grow:
    #       tau = 1
    # ==========================================================

    tau = np.clip(
        np.asarray(t_s, dtype=float) / t_grow_s,
        0.0,
        1.0
    )

    # ==========================================================
    # 3. Smoothstep growth function
    #
    #       S(tau) = 3*tau^2 - 2*tau^3
    #
    # Important properties:
    #
    #       S(0)  = 0
    #       S(1)  = 1
    #
    #       S'(0) = 0
    #       S'(1) = 0
    #
    # Therefore the pressure forcing does not switch on
    # abruptly at t=0 and does not abruptly stop changing
    # when full intensity is reached.
    # ==========================================================

    growth = (
        3.0 * tau**2
        - 2.0 * tau**3
    )

    # ==========================================================
    # 4. Time-dependent central pressure
    #
    # Pc(t) =
    #
    #   Pn + (Pmin - Pn) * S(tau)
    #
    #
    # At t = 0:
    #
    #   S = 0
    #
    #   Pc = Pn
    #
    # so there is NO cyclone pressure anomaly.
    #
    #
    # At t >= t_grow:
    #
    #   S = 1
    #
    #   Pc = Pmin
    #
    # so the cyclone reaches its prescribed full intensity.
    # ==========================================================

    pc_hpa = (
        pn_hpa
        + (pmin_hpa - pn_hpa) * growth
    )

    # ==========================================================
    # 5. Holland radial pressure structure
    #
    #                 /                 \
    # P(r,t) = Pc(t) + [Pn - Pc(t)] *
    #
    #             exp[
    #
    #                  - (Rmax/r)^B
    #
    #                ]
    #
    #
    # At the center:
    #
    #       r -> 0
    #
    #       exp[-(Rmax/r)^B] -> 0
    #
    #       P -> Pc(t)
    #
    #
    # Far away:
    #
    #       r -> infinity
    #
    #       exp[-(Rmax/r)^B] -> 1
    #
    #       P -> Pn
    # ==========================================================

    radial_factor = np.exp(
        -(
            rmax_km / r_safe_km
        ) ** b
    )

    pressure_hpa = (
        pc_hpa
        + (pn_hpa - pc_hpa)
        * radial_factor
    )

    # ==========================================================
    # 6. Pressure perturbation relative to background
    #
    # DeltaP = P - Pn
    #
    # This removes the constant atmospheric background
    # pressure and leaves only the cyclone-induced anomaly.
    #
    # t = 0:
    #
    #       DeltaP = 0 everywhere
    #
    #
    # Fully developed cyclone center:
    #
    #       DeltaP = Pmin - Pn
    #
    # Example:
    #
    #       900 - 1000 = -100 hPa
    # ==========================================================

    dp_hpa = (
        pressure_hpa
        - pn_hpa
    )

    return dp_hpa


def micro_seis_pa(
    x_m,
    y_m,
    t_s,
    *args,
    **kwargs
):
    """
    Compute cyclone-induced atmospheric pressure perturbation
    in Pa.

    Input spatial coordinates are in meters.
    """

    # meter -> km
    x_km = x_m / 1000.0
    y_km = y_m / 1000.0

    # hPa -> Pa
    #
    # 1 hPa = 100 Pa
    dp_pa = (
        micro_seis_hpa(
            x_km,
            y_km,
            t_s,
            *args,
            **kwargs
        )
        * 100.0
    )

    return dp_pa


def micro_seis_ddchi(
    x_m,
    y_m,
    t_s,
    *args,
    **kwargs
):
    """
    Compute ddchi from the cyclone-induced pressure anomaly.

    Current sign convention:

        ddchi = -DeltaP

    where:

        DeltaP = P - P_background

    Therefore, for a tropical cyclone:

        DeltaP < 0

    and consequently:

        ddchi > 0

    Note
    ----
    The sign should ultimately be consistent with the
    governing PDE / traction convention of the seismic solver.
    """

    return -micro_seis_pa(
        x_m,
        y_m,
        t_s,
        *args,
        **kwargs
    )