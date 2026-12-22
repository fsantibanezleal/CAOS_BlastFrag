"""The xP-frag model of Sanchidrian and Ouchterlony 2017, as a published arm.

Parity with the paper (Table 8 P-functions, the delay function of Fig. 7, the sample blast of Table 9),
the monotone curve on a grid, and the abstention where the inputs are missing.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import replace

import pytest

import blastfrag as bf
from blastfrag.models import LADDER, XpFrag2017
from blastfrag.types import Blast
from blastfrag.xpfrag import (
    XP_FRAG_INPUTS,
    XP_FRAG_P_GRID,
    delay_function,
    xp_frag_curve,
    xp_frag_parameters,
    xp_frag_size,
)

# Table 9 sample blast of the paper: energy q e 1.0 MJ/m3, vertical holes.
T9 = dict(H=10.0, S=3.2, B=3.0, sj=0.5, JO=20.0, energy_MJ_m3=1.0, cP=4000.0, dt_ms=0.0, sigma_c_MPa=100.0,
          E_GPa=25.0, theta_deg=0.0)

# El Aljibe 2018 B1 (Segarra et al. 2018 Table 1: geometry, total powder factor 0.51 kg/m3, energy above grade
# 1.434 MJ/m3 from 0.36 kg/m3, so e = 1.434 / 0.36 MJ/kg, holes 9 degrees; Sanchidrian and Ouchterlony
# 2023 Table 2 for the rock and the delay). Measured x50 0.199 m.
E_KG = 1.434 / 0.36
B1 = dict(H=16.5, S=2.6, B=2.6, sj=0.79, JO=28.3, energy_MJ_m3=0.51 * E_KG, cP=5564.0, dt_ms=25.0,
          sigma_c_MPa=171.0, E_GPa=75.0, theta_deg=9.0)


def _meta(**over):
    meta = {
        "burden_m": 2.6, "spacing_m": 2.6, "bench_height_m": 16.5, "joint_spacing_m": 0.79,
        "joint_orientation_index": 28.3, "total_powder_factor_kg_m3": 0.51, "explosive_energy_MJ_kg": E_KG,
        "p_wave_velocity_m_s": 5564.0, "in_row_delay_ms": 25.0, "ucs_MPa": 171.0, "youngs_modulus_GPa": 75.0,
        "hole_inclination_deg": 9.0,
    }
    meta.update(over)
    return meta


def _blast(meta=None, E_GPa=float("nan")):
    return Blast(blast_id="EA18-B1", site="El Aljibe", S_over_B=1.0, H_over_B=6.3, B_over_D=25.0,
                 T_over_B=1.0, Pf_kg_m3=0.5, XB_m=1.0, E_GPa=E_GPa, x50_m=0.199,
                 meta=_meta() if meta is None else meta)


def test_t1_table_8_parameters_at_p_half():
    p = xp_frag_parameters(0.5)
    expected = dict(k=2.0067, a_s=0.7703, a_o=0.4046, kappa=0.5340, h=1.0866, lam=0.8163, d1=0.7462,
                    d2=0.0373, d3=0.0346)
    for key, value in expected.items():
        assert abs(p[key] - value) < 1e-4, (key, p[key], value)


def test_t2_the_delay_function_is_one_at_zero_and_has_its_minimum_near_pi_36():
    assert delay_function(0.0, 0.5) == pytest.approx(1.0, abs=1e-12)
    grid = [i * 0.1 for i in range(0, 2001)]
    vals = [delay_function(x, 0.5) for x in grid]
    low = min(vals)
    assert abs(low - 0.432) < 0.002
    assert 35.0 <= grid[vals.index(low)] <= 36.5


def test_t3_table_9_sample_blast():
    assert abs(xp_frag_size(0.5, **T9) - 0.4183) < 0.0005
    assert abs(xp_frag_size(0.8, **T9) - 0.7705) < 0.0005
    assert abs(xp_frag_size(0.5, **dict(T9, dt_ms=30.0)) - 0.1810) < 0.0005


def test_t4_el_aljibe_2018_b1_out_of_sample():
    x50 = xp_frag_size(0.5, **B1)
    assert -0.149 - 0.002 <= math.log(x50 / 0.199) <= 0.002
    assert abs(math.log(x50 / 0.199) - (-0.149)) < 0.002


def test_t5_the_curve_strictly_increases_in_p_on_a_grid():
    n = 0
    for dt in (0.0, 25.0):
        for H, S, E in itertools.product((6.0, 10.0, 16.0), (2.5, 3.2, 4.0), (0.8, 1.6, 3.2)):
            P, x = xp_frag_curve(**dict(T9, H=H, S=S, energy_MJ_m3=E, dt_ms=dt))
            assert P == list(XP_FRAG_P_GRID) and len(P) == 96
            assert all(math.isfinite(t) for t in x)
            assert all(b > a for a, b in zip(x, x[1:])), (H, S, E, dt)
            n += 1
    assert n == 54


def test_t6_the_arm_abstains_on_every_corpus_blast_naming_the_missing_keys():
    corpus = bf.load_training_corpus()
    preds = XpFrag2017().predict(corpus)
    assert len(preds) == 97
    for p in preds:
        assert p.abstained
        assert "p_wave_velocity_m_s" in p.abstain_reason and "total_powder_factor_kg_m3" in p.abstain_reason


def test_t7_the_arm_on_b1_inputs():
    arm = XpFrag2017()
    p = arm.predict_one(_blast())
    assert not p.abstained and p.x50_m == pytest.approx(xp_frag_size(0.5, **B1), rel=1e-12)
    for key in ("Pi_t", "ft", "curve", "source"):
        assert key in p.detail
    assert p.detail["curve"]["P"][0] == 0.05 and p.detail["curve"]["P"][-1] == 1.0
    d = arm.distribution(_blast())
    assert d.x50_m == p.x50_m and d.method == "xp-frag-2017"
    assert list(d.passing) == p.detail["curve"]["P"]
    for key in XP_FRAG_INPUTS:
        if key in ("in_row_delay_ms", "hole_inclination_deg") or key == "youngs_modulus_GPa":
            continue
        meta = _meta()
        meta.pop(key)
        r = arm.predict_one(_blast(meta))
        assert r.abstained and key in r.abstain_reason, key
    for key in ("in_row_delay_ms", "hole_inclination_deg"):
        meta = _meta()
        meta.pop(key)
        r = arm.predict_one(_blast(meta))
        assert r.abstained and key in r.abstain_reason, key
    assert arm.distribution(_blast(_meta(ucs_MPa=None))) is None
    r = arm.predict_one(_blast(_meta(joint_orientation_index=45.0)))
    assert r.abstained and "joint_orientation_index" in r.abstain_reason
    # a zero delay and a vertical hole are valid; a negative one is not
    z = arm.predict_one(_blast(_meta(in_row_delay_ms=0.0, hole_inclination_deg=0.0)))
    assert not z.abstained and z.detail["ft"] == pytest.approx(1.0) and z.detail["Pi_t"] == 0.0
    assert arm.predict_one(_blast(_meta(in_row_delay_ms=-1.0))).abstained
    assert arm.predict_one(_blast(_meta(hole_inclination_deg=90.0))).abstained
    # the energy factor replaces the two energy keys; E_GPa is the fallback for Young's modulus
    meta = _meta(total_energy_factor_MJ_m3=0.51 * E_KG)
    del meta["total_powder_factor_kg_m3"], meta["explosive_energy_MJ_kg"], meta["youngs_modulus_GPa"]
    assert arm.predict_one(_blast(meta, E_GPa=75.0)).x50_m == pytest.approx(p.x50_m, rel=1e-12)
    assert arm.predict_one(_blast(meta)).abstained
    # neither Pf_kg_m3 nor the above-grade key of the fan model stands in for the total powder factor
    no_q = _meta(powder_factor_above_grade_kg_m3=0.36)
    del no_q["total_powder_factor_kg_m3"]
    assert arm.predict_one(replace(_blast(no_q), Pf_kg_m3=0.51)).abstained


def test_t8_registered_and_not_in_the_benchmark_default_set():
    assert LADDER["xp-frag-2017"] is XpFrag2017
    assert XP_FRAG_INPUTS == (
        "burden_m", "spacing_m", "bench_height_m", "joint_spacing_m", "joint_orientation_index",
        "total_powder_factor_kg_m3", "explosive_energy_MJ_kg", "p_wave_velocity_m_s", "in_row_delay_ms",
        "ucs_MPa", "youngs_modulus_GPa", "hole_inclination_deg",
    )
    assert all(factory().name != "xp-frag-2017" for factory in bf.default_arms().values())
    prov = XpFrag2017().provenance()
    assert prov["in_sample_corpus"] is False and "169" in prov["fitted_on"]
    assert XpFrag2017.tier == "semi-mechanistic" and XpFrag2017.lane == "live"
