"""The fragment size-energy fan model of Sanchidrian and Ouchterlony 2023, as pure functions.

Source: Sanchidrian, J.A. and Ouchterlony, F. (2023). Blast-fragmentation prediction derived from the fragment
size-energy fan concept. Rock Mechanics and Rock Engineering 56:8869-8889, doi:10.1007/s00603-023-03496-9
(CC BY 4.0). Equation numbers below are the paper's: the size model is Eq. 20, the cooperation function
Eq. 17, the
exponent function of the first variant Eq. 4, of the second Eq. 24, of the third Eqs. 25 and 26, and the
reduced
energy ``E*`` Eq. 19c. The parameters are the paper's Table 3 as printed (186 sieved full-scale blasts);
nothing here
is refitted.

For a percentage passing ``P`` (3 to 100)::

    x_P = Lc JS^xi JO^omega x0* (E fC(Pi) Lc^lambda / (sigma^beta E0*))^(-alpha(P))

Units: sizes in metres; energies in MJ/m3 (= MPa); stresses in MPa; the rock Young's modulus ``Y`` is
given in GPa
at the interface and converted to MPa once, inside :func:`fan_size`; the in-row delay ``dt`` is given in
milliseconds and converted to seconds once, inside :func:`fan_size`; the P-wave velocity ``cP`` is in m/s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

__all__ = [
    "FAN_ENERGY_INPUTS",
    "FAN_PARAMETERS",
    "FAN_P_GRID",
    "FanParameters",
    "alpha",
    "cooperation_function",
    "fan_size",
    "fan_curve",
    "fan_state",
]

FAN_ENERGY_INPUTS: tuple[str, ...] = (
    "burden_m",
    "spacing_m",
    "bench_height_m",
    "joint_spacing_m",
    "joint_orientation_index",
    "powder_factor_above_grade_kg_m3",
    "explosive_energy_MJ_kg",
    "p_wave_velocity_m_s",
    "in_row_delay_ms",
    "ucs_MPa",
    "youngs_modulus_GPa",
)
"""The ``Blast.meta`` keys the arm reads. ``energy_factor_above_grade_MJ_m3`` is an optional alternative that
replaces the product of ``powder_factor_above_grade_kg_m3`` and ``explosive_energy_MJ_kg``;
``youngs_modulus_GPa``
falls back to ``Blast.E_GPa`` when the key is absent and that value is finite and positive."""

FAN_P_GRID: tuple[int, ...] = tuple(range(3, 101))
"""The percentages passing of the curve: the integers 3 to 100, the range the paper fits."""


@dataclass(frozen=True, slots=True)
class FanParameters:
    """One column of the paper's Table 3. ``a50`` is the exponent at P = 50 (first variant) or ``aP*``
    (the others)."""

    variant: str
    xi: float
    omega: float
    x0: float
    E0: float
    lam: float
    d1: float
    d2: float
    d3: float
    beta: float
    a100: float
    a50: float
    b: float
    zeta: float | None = None
    mu: float | None = None


FAN_PARAMETERS: dict[str, FanParameters] = {
    "par-12": FanParameters(
        "par-12", xi=0.4194, omega=0.4988, x0=3434.0, E0=9.38e-07, lam=1.5207, d1=0.7590, d2=0.0346,
            d3=0.0354,
        beta=0.5952, a100=0.5784, a50=0.6992, b=3.0309,
    ),
    "par-13": FanParameters(
        "par-13", xi=0.4182, omega=0.5021, x0=4281.0, E0=6.54e-07, lam=1.5270, d1=0.7575, d2=0.0342,
            d3=0.0353,
        beta=0.5874, a100=0.6067, a50=0.8405, b=1.6078, mu=0.2775,
    ),
    "par-14": FanParameters(
        "par-14", xi=0.4175, omega=0.4982, x0=1773.0, E0=1.29e-06, lam=1.5161, d1=0.7561, d2=0.0342,
            d3=0.0352,
        beta=0.5863, a100=0.5780, a50=0.8430, b=1.0781, zeta=0.0230, mu=0.2508,
    ),
}


def cooperation_function(pi: float, params: FanParameters) -> float:
    """Eq. 17: ``fC(Pi) = 1 / (d1 + (1 - d1 - d2 Pi) exp(-d3 Pi))``."""
    return 1.0 / (params.d1 + (1.0 - params.d1 - params.d2 * pi) * math.exp(-params.d3 * pi))


def alpha(P: float, params: FanParameters, e_star: float | None = None) -> float:
    """The exponent function at a percentage passing ``P`` (Eq. 4, 24 or 25 and 26 by variant).

    The third variant needs the reduced energy ``e_star`` (Eq. 19c) because its shape parameter is
    ``b = b0 (E*/E0*)^zeta``; the others ignore it.
    """
    ratio = 100.0 / P
    if params.variant == "par-12":
        return params.a100 + (params.a50 - params.a100) * (ratio - 1.0) ** (1.0 / params.b)
    b = params.b
    if params.variant == "par-14":
        if e_star is None:
            raise ValueError("par-14 needs the reduced energy e_star")
        b = params.b * (e_star / params.E0) ** params.zeta
    return params.a100 + (params.a50 - params.a100) * (ratio ** params.mu - 1.0) ** (1.0 / b)


def fan_state(*, H: float, S: float, B: float, SJ: float, JO: float, energy_MJ_m3: float, cP: float,
    dt_ms: float,
              sigma_c_MPa: float, Y_GPa: float, params: FanParameters) -> dict[str, float]:
    """The P-independent quantities of one blast: ``Lc``, ``JS``, ``Pi``, ``fC``, ``sigma`` and ``E*``."""
    lc = math.sqrt(H * S)
    js = min(SJ, B)
    pi = cP * (dt_ms / 1000.0) / S
    sigma = sigma_c_MPa ** 2 / (2.0 * Y_GPa * 1000.0)
    fc = cooperation_function(pi, params)
    e_star = energy_MJ_m3 * fc * lc ** params.lam / sigma ** params.beta
    return {"Lc": lc, "JS": js, "Pi": pi, "fC": fc, "sigma": sigma, "E_star": e_star, "JO": JO}


def _size(P: float, state: dict[str, float], params: FanParameters) -> float:
    a = alpha(P, params, e_star=state["E_star"])
    return (state["Lc"] * state["JS"] ** params.xi * state["JO"] ** params.omega * params.x0
            * (state["E_star"] / params.E0) ** (-a))


def fan_size(P: float, *, H: float, S: float, B: float, SJ: float, JO: float, energy_MJ_m3: float, cP: float,
             dt_ms: float, sigma_c_MPa: float, Y_GPa: float, params: FanParameters) -> float:
    """The size ``x_P`` in metres at percentage passing ``P`` (Eq. 20)."""
    state = fan_state(H=H, S=S, B=B, SJ=SJ, JO=JO, energy_MJ_m3=energy_MJ_m3, cP=cP, dt_ms=dt_ms,
                      sigma_c_MPa=sigma_c_MPa, Y_GPa=Y_GPa, params=params)
    return _size(P, state, params)


def fan_curve(*, H: float, S: float, B: float, SJ: float, JO: float, energy_MJ_m3: float, cP: float,
    dt_ms: float,
              sigma_c_MPa: float, Y_GPa: float, params: FanParameters) -> tuple[list[int], list[float]]:
    """The curve ``x_P`` for P = 3 to 100, as ``(P list, size list in metres)``."""
    state = fan_state(H=H, S=S, B=B, SJ=SJ, JO=JO, energy_MJ_m3=energy_MJ_m3, cP=cP, dt_ms=dt_ms,
                      sigma_c_MPa=sigma_c_MPa, Y_GPa=Y_GPa, params=params)
    return list(FAN_P_GRID), [_size(float(P), state, params) for P in FAN_P_GRID]
