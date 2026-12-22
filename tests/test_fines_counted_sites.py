"""The 32 openly licensed blasts of five fines-counted external sites, shipped as package data.

The rows are experimental facts from CC BY articles. The loader must keep every blank blank (the arms then
abstain), name every value it derived, pin the file by digest, and never carry a None in ``meta``.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter

import pytest

import blastfrag as bf
from blastfrag import datasets
from blastfrag.datasets import ContractViolation
from blastfrag.fanmodel import FAN_ENERGY_INPUTS
from blastfrag.xpfrag import XP_FRAG_INPUTS

SITES = ("Barap", "Vandle", "Langasen", "ElAljibe2018", "ElAljibe2022")
COUNTS = {"Barap": 7, "Vandle": 4, "Langasen": 4, "ElAljibe2018": 6, "ElAljibe2022": 11}
PINNED_DIGEST = "25724c00d4f020d0003652b5b65f9a4b54c26a50a355044a31e453714e422b36"


@pytest.fixture(scope="module")
def rows():
    return bf.load_fines_counted_sites()


@pytest.fixture(scope="module")
def by_id(rows):
    return {b.blast_id: b for b in rows}


def test_32_rows_in_five_sites_in_file_order(rows):
    assert len(rows) == 32
    assert dict(Counter(b.site for b in rows)) == COUNTS
    assert tuple(dict.fromkeys(b.site for b in rows)) == SITES
    assert len({b.blast_id for b in rows}) == 32


def test_every_row_has_a_measured_target_and_the_role(rows):
    assert all(b.x50_m is not None and 0.05 < b.x50_m < 1.0 for b in rows)
    assert all(b.meta["role"] == "fines-counted-external" and b.meta["licence"] == "CC BY 4.0" for b in rows)
    assert all(b.group is None for b in rows)


def test_the_digest_is_pinned():
    assert len(bf.FINES_COUNTED_DIGEST) == 64
    assert bf.FINES_COUNTED_DIGEST == PINNED_DIGEST


def _patched(monkeypatch, edit):
    real = datasets._read_rows

    def read(filename):
        out = [dict(r) for r in real(filename)]
        if filename == "fines_counted_sites.csv":
            edit(out)
        return out

    monkeypatch.setattr(datasets, "_read_rows", read)


def test_a_one_character_change_of_a_copy_raises(monkeypatch):
    def edit(out):
        out[0]["x50_m"] = "0.475"  # 0.474 in the file

    _patched(monkeypatch, edit)
    with pytest.raises(ContractViolation, match="digest"):
        bf.load_fines_counted_sites()


def test_a_changed_number_outside_the_seven_ratios_raises(monkeypatch):
    def edit(out):
        row = next(r for r in out if r["blast_id"] == "EA22-B8")
        row["p_wave_velocity_m_s"] = "5765"  # 5764 in the file; no ratio and no x50 moves

    _patched(monkeypatch, edit)
    with pytest.raises(ContractViolation, match="digest"):
        bf.load_fines_counted_sites()


def test_a_changed_blank_raises(monkeypatch):
    def edit(out):
        row = next(r for r in out if r["blast_id"] == "BA1")
        row["hole_inclination_deg"] = "10"  # blank in the file

    _patched(monkeypatch, edit)
    with pytest.raises(ContractViolation, match="digest"):
        bf.load_fines_counted_sites()


def test_a_changed_rule_text_raises(monkeypatch):
    def edit(out):
        out[5]["derived"] = out[5]["derived"] + "x"

    _patched(monkeypatch, edit)
    with pytest.raises(ContractViolation, match="digest"):
        bf.load_fines_counted_sites()


def test_el_aljibe_2018_b1_values(by_id):
    b = by_id["EA18-B1"]
    m = b.meta
    assert (m["burden_m"], m["spacing_m"], m["bench_height_m"]) == (2.6, 2.6, 16.5)
    assert b.Pf_kg_m3 == 0.51 and b.x50_m == 0.199
    assert m["hole_inclination_deg"] == 9
    # the total and the above-grade powder factors are different keys with different numbers
    assert m["total_powder_factor_kg_m3"] == 0.51
    assert m["powder_factor_above_grade_kg_m3"] == 0.36
    assert m["energy_factor_above_grade_MJ_m3"] == 1.434
    assert m["explosive_energy_MJ_kg"] == pytest.approx(1.434 / 0.36, abs=1e-5)
    assert m["in_row_delay_ms"] == 25
    assert m["absolute"]["hole_diameter_mm"] == 89 and m["absolute"]["stemming_m"] == 2.5
    assert b.S_over_B == 1.0 and b.H_over_B == pytest.approx(16.5 / 2.6)
    assert b.B_over_D == pytest.approx(2.6 / 0.089) and b.T_over_B == pytest.approx(2.5 / 2.6)
    assert b.XB_m == 0.79 and b.E_GPa == 75


def test_el_aljibe_2022_b8_values(by_id):
    b = by_id["EA22-B8"]
    m = b.meta
    assert m["burden_m"] == 4.1 and m["p_wave_velocity_m_s"] == 5764 and m["in_row_delay_ms"] == 4
    assert b.x50_m == 0.2826 and b.XB_m == 1.84
    assert m["powder_factor_above_grade_kg_m3"] == 0.42 and m["total_powder_factor_kg_m3"] == 0.50
    assert "energy_factor_above_grade_MJ_m3" not in m
    assert m["explosive_energy_MJ_kg"] == 3.19 and m["hole_inclination_deg"] == 16
    assert by_id["EA22-B1"].XB_m == 2.74 and by_id["EA22-B6"].XB_m == 2.74
    assert "EA22-B3" not in by_id


def test_barap_values_and_blanks(by_id):
    b = by_id["BA1"]
    m = b.meta
    assert b.x50_m == 0.474 and m["joint_spacing_m"] == 4.0 and m["joint_orientation_index"] == 20
    assert m["in_row_delay_ms"] == 25 and m["youngs_modulus_GPa"] == 82.5
    assert m["absolute"]["stemming_m"] == pytest.approx(1.4)
    for key in ("explosive_energy_MJ_kg", "hole_inclination_deg", "powder_factor_above_grade_kg_m3",
                "energy_factor_above_grade_MJ_m3"):
        assert key not in m


def test_vandle_values_and_blanks(by_id):
    b = by_id["VA1-L"]
    m = b.meta
    assert m["explosive_energy_MJ_kg"] == 3.34 and m["in_row_delay_ms"] == 42
    assert m["joint_orientation_index"] == 30 and m["bench_height_m"] == pytest.approx(13.7 - 1.3)
    assert "stemming_m" not in m["absolute"] and m["imputed"] == ["T_over_B"]
    assert "powder_factor_above_grade_kg_m3" not in m


def test_langasen_has_no_in_row_delay(by_id):
    for bid in ("LA1-N", "LA1-H", "LA2-H", "LA2-N"):
        m = by_id[bid].meta
        assert "in_row_delay_ms" not in m
        assert "hole_inclination_deg" not in m
        assert m["joint_spacing_m"] == pytest.approx(math.sqrt(0.75 * 4.5), abs=1e-4)
        assert m["explosive_energy_MJ_kg"] == 3.25 and m["joint_orientation_index"] == 20
    m = by_id["LA1-N"].meta
    assert m["bench_height_m"] == pytest.approx(7682 / (52 * 2.6 * 3.4), abs=1e-3)
    assert m["absolute"]["stemming_m"] == 1.6


DERIVED_FIELDS = {
    "Barap": {"T_m", "XB_m", "joint_orientation_index"},
    "Vandle": {"H_m", "XB_m", "joint_orientation_index", "hole_inclination_deg"},
    "Langasen": {"H_m", "T_m", "XB_m", "joint_spacing_m", "joint_orientation_index"},
    "ElAljibe2018": {"T_m", "XB_m", "explosive_energy_MJ_kg", "in_row_delay_ms", "E_GPa", "ucs_MPa",
                     "p_wave_velocity_m_s", "joint_spacing_m", "joint_orientation_index"},
    "ElAljibe2022": {"joint_spacing_m"},
}


def test_every_derived_value_is_named_with_its_rule(rows):
    for b in rows:
        derived = b.meta["derived"]
        assert set(derived) >= DERIVED_FIELDS[b.site], b.blast_id
        assert all(isinstance(v, str) and len(v) > 12 for v in derived.values()), b.blast_id
    # El Aljibe 2018: the rock values are those of the 2022 blasts, and the derived cell says so
    assert "2022" in by_site(rows, "ElAljibe2018")[0].meta["derived"]["E_GPa"]
    assert "2023" in by_site(rows, "ElAljibe2018")[0].meta["derived"]["joint_spacing_m"]


def by_site(rows, site):
    return [b for b in rows if b.site == site]


def test_stemming_is_imputed_only_where_none_is_printed(rows, by_id):
    corpus = [b for b in bf.load_training_corpus() if b.x50_m is not None]
    median = statistics.median(b.T_over_B for b in corpus)
    for b in rows:
        if b.site in ("Vandle", "ElAljibe2022"):
            assert b.meta["imputed"] == ["T_over_B"] and b.T_over_B == pytest.approx(median)
        else:
            assert b.meta["imputed"] == []
    # the arms never read the imputed value
    assert not any("T_over_B" in k or "stemming" in k for k in FAN_ENERGY_INPUTS + XP_FRAG_INPUTS)


def _walk(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _walk(v)
    else:
        yield value


def test_no_meta_value_is_none_and_every_number_is_finite(rows):
    for b in rows:
        for v in _walk(b.meta):
            assert v is not None, b.blast_id
            if isinstance(v, float):
                assert math.isfinite(v), b.blast_id


def test_in_fit_flags_follow_the_papers(rows):
    for b in rows:
        flags = b.meta["in_fit"]
        assert flags["fan-energy-2023"] is True
        assert flags["xp-frag-2017"] is (b.site not in ("ElAljibe2018", "ElAljibe2022")), b.blast_id


def test_zhenjiang_is_absent(rows):
    assert not any("zhenjiang" in b.site.lower() or b.blast_id.startswith("ZH") for b in rows)
    text = (
        __import__("importlib.resources", fromlist=["files"])
        .files("blastfrag").joinpath("data", "fines_counted_sites.csv").read_text(encoding="utf-8")
    )
    assert "10.11660/slfdxb.20200110" in text and "no licence" in text
    assert "\r" not in text


def test_the_arm_keys_exist_only_for_nonblank_cells(rows):
    keys = set(FAN_ENERGY_INPUTS) | set(XP_FRAG_INPUTS) | {"energy_factor_above_grade_MJ_m3"}
    for b in rows:
        present = keys & set(b.meta)
        assert {"burden_m", "spacing_m", "bench_height_m", "youngs_modulus_GPa", "total_powder_factor_kg_m3",
                "ucs_MPa", "p_wave_velocity_m_s", "joint_orientation_index"} <= present, b.blast_id
