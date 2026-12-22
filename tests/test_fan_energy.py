"""The fragment size-energy fan model of Sanchidrian and Ouchterlony 2023, as a published arm.

Parity with the paper's printed numbers (Table 2 for Pi, Fig. 12 for the cooperation function, the El
Aljibe 2018
blasts for x50), the monotone curve on a grid, and the abstention where the inputs are missing.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import pytest

import blastfrag as bf
from blastfrag.fanmodel import (
    FAN_ENERGY_INPUTS,
    FAN_PARAMETERS,
    alpha,
    cooperation_function,
    fan_curve,
    fan_size,
)
from blastfrag.models import LADDER, FanEnergy2023
from blastfrag.types import Blast

VARIANTS = ("par-12", "par-13", "par-14")

# El Aljibe 2018, B1 (Segarra et al. 2018 Table 1 for geometry and energy, Sanchidrian and Ouchterlony
# 2023 Table 2
# for the rock and the delay).
B1 = dict(H=16.5, S=2.6, B=2.6, SJ=0.79, JO=28.3, energy_MJ_m3=1.434, cP=5564.0, dt_ms=25.0,
          sigma_c_MPa=171.0, Y_GPa=75.0)

# B, S, H, energy factor above grade (MJ/m3), measured x50 (m): Segarra et al. 2018 Table 1 (the six
# blasts of the
# reference script fan2023.py); the measured x50 is the sieved value of the same table.
EL_ALJIBE_2018 = [
    (2.6, 2.6, 16.5, 1.434, 0.199), (2.6, 2.7, 16.3, 1.709, 0.168), (2.6, 2.7, 16.2, 1.66, 0.176),
    (2.8, 2.7, 17.5, 1.476, 0.178), (2.5, 2.7, 14.7, 1.223, 0.185), (2.5, 2.6, 14.6, 1.156, 0.207),
]


def _meta(**over):
    meta = {
        "burden_m": 2.6, "spacing_m": 2.6, "bench_height_m": 16.5, "joint_spacing_m": 0.79,
        "joint_orientation_index": 28.3, "powder_factor_above_grade_kg_m3": 1.434,
        "explosive_energy_MJ_kg": 1.0, "p_wave_velocity_m_s": 5564.0, "in_row_delay_ms": 25.0,
        "ucs_MPa": 171.0, "youngs_modulus_GPa": 75.0,
    }
    meta.update(over)
    return meta


def _blast(meta=None, E_GPa=float("nan")):
    return Blast(blast_id="EA18-B1", site="El Aljibe", S_over_B=1.0, H_over_B=6.3, B_over_D=25.0,
        T_over_B=1.0,
                 Pf_kg_m3=0.5, XB_m=1.0, E_GPa=E_GPa, x50_m=0.199, meta=_meta() if meta is None else meta)


def test_t1_the_cooperation_function_peaks_near_two_at_pi_35():
    for v in VARIANTS:
        p = FAN_PARAMETERS[v]
        grid = [i * 0.05 for i in range(0, 4001)]
        vals = [cooperation_function(x, p) for x in grid]
        peak = max(vals)
        at = grid[vals.index(peak)]
        assert 30.0 <= at <= 40.0, (v, at)
        assert 2.0 <= peak <= 2.15, (v, peak)


def test_t2_pi_of_el_aljibe_matches_table_2():
    for S in (2.6, 2.7):
        pi = 5564.0 * 0.025 / S
        assert 51.4 <= pi <= 53.6, (S, pi)


def test_t3_alpha_end_points_and_monotone_in_p():
    for v in VARIANTS:
        p = FAN_PARAMETERS[v]
        assert abs(alpha(100.0, p, e_star=1e-3) - p.a100) < 1e-12
    p12 = FAN_PARAMETERS["par-12"]
    assert abs(alpha(50.0, p12) - p12.a50) < 1e-12
    for v in VARIANTS:
        p = FAN_PARAMETERS[v]
        # E* of B1 for par-14's b.
        lc = math.sqrt(B1["H"] * B1["S"])
        pi = B1["cP"] * B1["dt_ms"] / 1000.0 / B1["S"]
        sig = B1["sigma_c_MPa"] ** 2 / (2 * B1["Y_GPa"] * 1000.0)
        e_star = B1["energy_MJ_m3"] * cooperation_function(pi, p) * lc ** p.lam / sig ** p.beta
        a = [alpha(float(P), p, e_star=e_star) for P in range(3, 101)]
        assert all(y <= x + 1e-12 for x, y in zip(a, a[1:])), v


def test_t4_el_aljibe_2018_par_12_parity():
    x50 = fan_size(50.0, **B1, params=FAN_PARAMETERS["par-12"])
    assert abs(x50 - 0.221) < 0.001
    errs = []
    for B, S, H, E, measured in EL_ALJIBE_2018:
        kw = dict(B1, B=B, S=S, H=H, energy_MJ_m3=E)
        errs.append(abs(math.log(fan_size(50.0, **kw, params=FAN_PARAMETERS["par-12"]) / measured)))
    assert abs(sum(errs) / len(errs) - 0.177) < 0.001


def test_t5_the_curve_strictly_increases_in_p_on_a_grid():
    n = 0
    for v in VARIANTS:
        for H, S, E in itertools.product((10.0, 16.5, 25.0), (2.0, 2.6, 4.0), (0.8, 1.434, 2.5)):
            P, x = fan_curve(**dict(B1, H=H, S=S, energy_MJ_m3=E), params=FAN_PARAMETERS[v])
            assert P == list(range(3, 101))
            assert all(math.isfinite(t) for t in x)
            assert all(b > a for a, b in zip(x, x[1:])), (v, H, S, E)
            n += 1
    assert n == 81


def test_t6_the_arm_abstains_on_every_corpus_blast_naming_the_missing_keys():
    corpus = bf.load_training_corpus()
    arm = FanEnergy2023()
    preds = arm.predict(corpus)
    assert len(preds) == len(corpus) == 97
    for p in preds:
        assert p.abstained
        assert "p_wave_velocity_m_s" in p.abstain_reason and "ucs_MPa" in p.abstain_reason


def test_t7_the_arm_on_b1_inputs():
    arm = FanEnergy2023(variant="par-12")
    p = arm.predict_one(_blast())
    assert not p.abstained and abs(p.x50_m - 0.221) < 0.001
    for key in ("variant", "Pi", "fC", "E_star", "curve"):
        assert key in p.detail
    assert p.detail["variant"] == "par-12"
    assert p.detail["curve"]["P"] == list(range(3, 101)) and len(p.detail["curve"]["x_m"]) == 98
    d = arm.distribution(_blast())
    assert d.x50_m == p.x50_m and d.method == "fan-energy-2023"
    assert list(d.passing)[0] == pytest.approx(0.03) and list(d.passing)[-1] == pytest.approx(1.0)
    # every required key matters
    for key in FAN_ENERGY_INPUTS:
        if key in ("youngs_modulus_GPa",):
            continue
        meta = _meta()
        meta.pop(key, None)
        if key == "energy_factor_above_grade_MJ_m3":
            continue
        r = arm.predict_one(_blast(meta))
        assert r.abstained and key in r.abstain_reason, key
    assert arm.distribution(_blast(_meta(powder_factor_above_grade_kg_m3=None))) is None
    r = arm.predict_one(_blast(_meta(joint_orientation_index=45.0)))
    assert r.abstained and "joint_orientation_index" in r.abstain_reason
    # the energy factor replaces the two energy keys; E_GPa is the fallback for Young's modulus
    meta = _meta(energy_factor_above_grade_MJ_m3=1.434)
    del meta["powder_factor_above_grade_kg_m3"], meta["explosive_energy_MJ_kg"], meta["youngs_modulus_GPa"]
    r = arm.predict_one(_blast(meta, E_GPa=75.0))
    assert abs(r.x50_m - 0.221) < 0.001
    assert arm.predict_one(_blast(meta)).abstained
    # the corpus total powder factor is never used in place of the above-grade one
    assert arm.predict_one(replace(_blast(_meta(powder_factor_above_grade_kg_m3=None)),
        Pf_kg_m3=1.0)).abstained


def test_t8_registered_and_not_in_the_benchmark_default_set():
    assert LADDER["fan-energy-2023"] is FanEnergy2023
    assert FAN_ENERGY_INPUTS == (
        "burden_m", "spacing_m", "bench_height_m", "joint_spacing_m", "joint_orientation_index",
        "powder_factor_above_grade_kg_m3", "explosive_energy_MJ_kg", "p_wave_velocity_m_s", "in_row_delay_ms",
        "ucs_MPa", "youngs_modulus_GPa",
    )
    arms = bf.default_arms()
    assert all(factory().name != "fan-energy-2023" for factory in arms.values())
    prov = FanEnergy2023().provenance()
    assert prov["in_sample_corpus"] is False and "186" in prov["fitted_on"]
    assert FanEnergy2023.tier == "semi-mechanistic" and FanEnergy2023.lane == "live"
    with pytest.raises(ValueError):
        FanEnergy2023(variant="par-99")


def test_t9_par_13_and_par_14_are_finite_on_b1_no_paper_target():
    # The paper prints no x50 for these two on this blast; the values are recorded in the report, not
    # asserted.
    for v in ("par-13", "par-14"):
        p = FanEnergy2023(variant=v).predict_one(_blast())
        assert not p.abstained and math.isfinite(p.x50_m)
        print(v, p.x50_m)
