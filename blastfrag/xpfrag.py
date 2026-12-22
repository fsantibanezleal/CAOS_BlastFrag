"""The xP-frag model of Sanchidrian and Ouchterlony 2017, as pure functions.

Source: Sanchidrian, J.A. and Ouchterlony, F. (2017). A distribution-free description of fragmentation
by blasting based on dimensional analysis. Rock Mechanics and Rock Engineering 50:781-806,
doi:10.1007/s00603-016-1131-9 (CC BY 4.0). Equation numbers below are the paper's: the size model is Eq.
42, the delay function Eq. 43, the dimensionless burden ratio Eq. 44 and the P-functions of its Table 8
are Eqs. 45 to 53. The P-functions are printed on 169 sieved blasts (its Table 1) and are not refitted
here.

For a fraction passing ``P`` (0.05 to 1, a fraction and not a percent)::

    x_P / Lc = k [min(sj / B, a_s) + a_o jo] k2^h (sigma_bar / (q e))^kappa Lc^(-lambda kappa) ft(Pi_t)

with ``Lc = sqrt(H S)``, ``k2 = B / (Lc cos(theta))`` (Eq. 44, ``theta`` the hole inclination from the
vertical), ``Pi_t = cP dt / S`` and ``sigma_bar = sigma_c^2 / (2 E)``. ``q`` is the TOTAL powder factor
(the 2023 paper, section 4: "xP-frag uses total powder factor"), so ``q e`` is the total energy per
cubic metre; ``jo`` is Lilly's index normalised to one (``JO / 40``).

Units: sizes in metres; energies in MJ/m3 (= MPa); stresses in MPa; Young's modulus ``E`` is given in
GPa at the interface and converted to MPa once, inside :func:`xp_frag_size`; the in-row delay ``dt`` is
given in milliseconds and converted to seconds once, inside :func:`xp_frag_size`; the P-wave velocity
``cP`` is in m/s; angles in degrees.
"""

from __future__ import annotations

import math

__all__ = [
    "XP_FRAG_INPUTS",
    "XP_FRAG_P_GRID",
    "xp_frag_parameters",
    "delay_function",
    "xp_frag_size",
    "xp_frag_curve",
]

XP_FRAG_INPUTS: tuple[str, ...] = (
    "burden_m",
    "spacing_m",
    "bench_height_m",
    "joint_spacing_m",
    "joint_orientation_index",
    "total_powder_factor_kg_m3",
    "explosive_energy_MJ_kg",
    "p_wave_velocity_m_s",
    "in_row_delay_ms",
    "ucs_MPa",
    "youngs_modulus_GPa",
    "hole_inclination_deg",
)
"""The ``Blast.meta`` keys the arm reads. ``total_energy_factor_MJ_m3`` is an optional alternative that
replaces the product of ``total_powder_factor_kg_m3`` and ``explosive_energy_MJ_kg``;
``youngs_modulus_GPa`` falls back to ``Blast.E_GPa`` when the key is absent and that value is finite and
positive. A zero delay and a vertical hole
(inclination 0) are valid values."""

XP_FRAG_P_GRID: tuple[float, ...] = tuple(round(i / 100.0, 2) for i in range(5, 101))
"""The fractions passing of the curve: 0.05, 0.06, ..., 1.00 (96 points), the range the paper fits."""


def xp_frag_parameters(P: float) -> dict[str, float]:
    """The P-functions of Table 8 (Eqs. 45 to 53) at a fraction passing ``P``."""
    k = 4.873 * P ** 1.280
    a_s = 0.4539 + 0.1557 * P ** -1.123 * (1.0 - P) ** 0.1
    a_o = 0.05431 + 0.1737 * P ** -1.012
    kappa = 0.161 + 0.373 * (1.0 / P - 1.0) ** 0.3648
    h = 1.207 * (P - 0.04744) ** (0.3152 * (1.0 - P) ** 1.25)
    lam = 0.8201 + 2.773 * P - 22.33 * P ** 2 + 59.62 * P ** 3 - 65.06 * P ** 4 + 25.79 * P ** 5
    d1 = 0.7811 - 0.06989 * P
    product = 0.000836 + 0.003832 * P - 0.0137 * P ** 2 + 0.0217 * P ** 3 - 0.012 * P ** 4
    ratio = P ** -0.09161 * (1.01 - P) ** 0.2062 * math.exp(0.3034 * P)
    return {
        "k": k, "a_s": a_s, "a_o": a_o, "kappa": kappa, "h": h, "lam": lam, "d1": d1,
        "d2": math.sqrt(product * ratio), "d3": math.sqrt(product / ratio),
    }


def delay_function(pi_t: float, P: float) -> float:
    """Eq. 43: ``ft(Pi_t) = d1 + (1 - d1 - d2 Pi_t) exp(-d3 Pi_t)``, equal to 1 at ``Pi_t = 0``."""
    p = xp_frag_parameters(P)
    return p["d1"] + (1.0 - p["d1"] - p["d2"] * pi_t) * math.exp(-p["d3"] * pi_t)


def xp_frag_size(P: float, *, H: float, S: float, B: float, sj: float, JO: float, energy_MJ_m3: float,
                 cP: float, dt_ms: float, sigma_c_MPa: float, E_GPa: float, theta_deg: float) -> float:
    """The size ``x_P`` in metres at fraction passing ``P`` (Eq. 42); ``energy_MJ_m3`` is ``q e``, total q."""
    p = xp_frag_parameters(P)
    lc = math.sqrt(H * S)
    k2 = B / (lc * math.cos(math.radians(theta_deg)))
    sigma_bar = sigma_c_MPa ** 2 / (2.0 * E_GPa * 1000.0)
    pi_t = cP * (dt_ms / 1000.0) / S
    ft = p["d1"] + (1.0 - p["d1"] - p["d2"] * pi_t) * math.exp(-p["d3"] * pi_t)
    joint = min(sj / B, p["a_s"]) + p["a_o"] * JO / 40.0
    return (lc * p["k"] * joint * k2 ** p["h"] * (sigma_bar / energy_MJ_m3) ** p["kappa"]
            * lc ** (-p["lam"] * p["kappa"]) * ft)


def xp_frag_curve(*, H: float, S: float, B: float, sj: float, JO: float, energy_MJ_m3: float, cP: float,
                  dt_ms: float, sigma_c_MPa: float, E_GPa: float,
                  theta_deg: float) -> tuple[list[float], list[float]]:
    """The curve ``x_P`` for P = 0.05 to 1, as ``(P list, size list in metres)``."""
    kw = dict(H=H, S=S, B=B, sj=sj, JO=JO, energy_MJ_m3=energy_MJ_m3, cP=cP, dt_ms=dt_ms,
              sigma_c_MPa=sigma_c_MPa, E_GPa=E_GPa, theta_deg=theta_deg)
    return list(XP_FRAG_P_GRID), [xp_frag_size(P, **kw) for P in XP_FRAG_P_GRID]
