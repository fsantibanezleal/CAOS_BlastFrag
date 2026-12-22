"""The report of the two published sieve-fitted models on the corpus and on the fines-counted external sites.

The first block is the contract test of the document layout (schema ``blastfrag.sieved/v1``), which the
Fragmenta bake reads; the second pins the numbers the arms give and shows the report invents none.
"""

from __future__ import annotations

import json
import math

import pytest

import blastfrag as bf
from blastfrag.fanmodel import FAN_ENERGY_INPUTS
from blastfrag.models import FanEnergy2023, XpFrag2017
from blastfrag.xpfrag import XP_FRAG_INPUTS

ARM_ORDER = [("fan-energy-2023", "par-12"), ("fan-energy-2023", "par-13"), ("fan-energy-2023", "par-14"),
             ("xp-frag-2017", None)]
SITES = ["Barap", "Vandle", "Langasen", "ElAljibe2018", "ElAljibe2022"]


@pytest.fixture(scope="module")
def report():
    return bf.sieved_report()


def arm_block(report, arm, variant):
    return next(a for a in report["arms"] if a["arm"] == arm and a["variant"] == variant)


def site_block(block, site):
    return next(s for s in block["sites"] if s["site"] == site)


def test_top_level_layout(report):
    assert set(report) == {"schema", "engine_version", "sites", "excluded", "arms", "null", "fixtures"}
    assert [e["doi"] for e in report["excluded"]] == ["10.11660/slfdxb.20200110"]
    assert set(report["excluded"][0]) == {"site", "doi", "reason"}
    assert report["schema"] == "blastfrag.sieved/v1"
    assert report["engine_version"] == bf.__version__


def test_site_blocks(report):
    assert [s["site"] for s in report["sites"]] == SITES
    for s in report["sites"]:
        assert set(s) == {"site", "n", "doi", "licence", "measurement", "derived"}
        assert s["licence"] == "CC BY 4.0" and s["n"] > 0 and isinstance(s["derived"], dict)
    assert [s["n"] for s in report["sites"]] == [7, 4, 4, 6, 11]
    assert "T_m" in report["sites"][0]["derived"]


def test_arm_blocks_layout_and_order(report):
    assert [(a["arm"], a["variant"]) for a in report["arms"]] == ARM_ORDER
    for a in report["arms"]:
        assert set(a) == {"arm", "variant", "source", "doi", "licence", "fitted_on", "inputs", "corpus",
                          "sites"}
        assert a["licence"] == "CC BY 4.0"
        assert set(a["corpus"]) == {"n", "predicted", "abstained", "missing_inputs"}
        assert [s["site"] for s in a["sites"]] == SITES
        for s in a["sites"]:
            assert set(s) == {"site", "in_fit", "n", "predicted", "mean_log_error", "mae_log", "blasts"}
            assert len(s["blasts"]) == s["n"]
            for r in s["blasts"]:
                assert set(r) == {"blast_id", "x50_measured_m", "x50_predicted_m", "log_error", "reason"}
    assert arm_block(report, "fan-energy-2023", "par-12")["inputs"] == list(FAN_ENERGY_INPUTS)
    assert arm_block(report, "xp-frag-2017", None)["inputs"] == list(XP_FRAG_INPUTS)


def test_null_and_fixture_layout(report):
    assert set(report["null"]) == {"x50_m", "sites"}
    assert [s["site"] for s in report["null"]["sites"]] == SITES
    for s in report["null"]["sites"]:
        assert set(s) == {"site", "mean_log_error", "mae_log"}
    for f in report["fixtures"]:
        assert set(f) == {"name", "arm", "variant", "meta", "x50_m", "curve"}
        assert set(f["curve"]) == {"P", "x_m"} and len(f["curve"]["P"]) == len(f["curve"]["x_m"])
    assert len({f["name"] for f in report["fixtures"]}) == len(report["fixtures"]) == 10


def _floats(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from _floats(v)
    elif isinstance(value, list):
        for v in value:
            yield from _floats(v)
    elif isinstance(value, float):
        yield value


def test_json_serialises_and_every_float_is_finite(report):
    text = json.dumps(report, allow_nan=False)
    assert json.loads(text) == report
    assert all(math.isfinite(v) for v in _floats(report))


def test_two_calls_give_equal_documents(report):
    assert bf.sieved_report() == report


def test_null_is_the_corpus_mean_of_ln_x50(report):
    corpus = [b for b in bf.load_training_corpus() if b.x50_m is not None]
    mean = sum(math.log(b.x50_m) for b in corpus) / len(corpus)
    assert report["null"]["x50_m"] == pytest.approx(math.exp(mean))
    ba = [b for b in bf.load_fines_counted_sites() if b.site == "Barap"]
    errs = [math.log(report["null"]["x50_m"] / b.x50_m) for b in ba]
    site = next(s for s in report["null"]["sites"] if s["site"] == "Barap")
    assert site["mean_log_error"] == pytest.approx(sum(errs) / len(errs))
    assert site["mae_log"] == pytest.approx(sum(abs(e) for e in errs) / len(errs))


def test_the_corpus_is_not_scored_and_the_arms_abstain_on_all_97(report):
    for a in report["arms"]:
        c = a["corpus"]
        assert (c["n"], c["predicted"], c["abstained"]) == (97, 0, 97)
        # the corpus carries the Young modulus through Blast.E_GPa; it carries none of the others
        assert set(c["missing_inputs"]) == set(a["inputs"]) - {"youngs_modulus_GPa"}
        assert all(v == 97 for v in c["missing_inputs"].values())


def test_xp_frag_on_el_aljibe_2018_b1(report):
    row = next(r for r in site_block(arm_block(report, "xp-frag-2017", None), "ElAljibe2018")["blasts"]
               if r["blast_id"] == "EA18-B1")
    assert row["log_error"] == pytest.approx(-0.149, abs=0.002)
    assert row["reason"] is None


def test_fan_par_12_on_el_aljibe_2018(report):
    block = site_block(arm_block(report, "fan-energy-2023", "par-12"), "ElAljibe2018")
    row = next(r for r in block["blasts"] if r["blast_id"] == "EA18-B1")
    assert row["x50_predicted_m"] == pytest.approx(0.221, abs=0.001)
    assert block["mae_log"] == pytest.approx(0.177, abs=0.002)
    assert block["in_fit"] is True and block["predicted"] == 6


def test_xp_frag_absolute_errors_on_el_aljibe(report):
    block = arm_block(report, "xp-frag-2017", None)
    ea18, ea22 = site_block(block, "ElAljibe2018"), site_block(block, "ElAljibe2022")
    assert ea18["mae_log"] == pytest.approx(0.118, abs=0.002)
    assert ea22["mae_log"] == pytest.approx(0.432, abs=0.003)
    assert ea18["in_fit"] is False and ea22["in_fit"] is False
    assert ea18["predicted"] == 6 and ea22["predicted"] == 11


def test_the_fan_model_abstains_on_every_swedish_blast_naming_the_above_grade_factor(report):
    for variant in ("par-12", "par-13", "par-14"):
        block = arm_block(report, "fan-energy-2023", variant)
        for site in ("Barap", "Vandle", "Langasen"):
            s = site_block(block, site)
            assert s["predicted"] == 0 and s["mean_log_error"] is None and s["mae_log"] is None
            for r in s["blasts"]:
                assert r["x50_predicted_m"] is None and r["log_error"] is None
                assert "powder_factor_above_grade_kg_m3" in r["reason"]
        assert all(site_block(block, s)["in_fit"] is True for s in SITES)


def test_a_site_where_an_arm_predicts_nothing_reports_nulls(report):
    s = site_block(arm_block(report, "xp-frag-2017", None), "Barap")
    assert s["predicted"] == 0 and s["mean_log_error"] is None and s["mae_log"] is None
    assert all("hole_inclination_deg" in r["reason"] for r in s["blasts"])


def test_the_log_error_is_ln_predicted_over_measured(report):
    for a in report["arms"]:
        for s in a["sites"]:
            for r in s["blasts"]:
                if r["x50_predicted_m"] is not None:
                    ratio = r["x50_predicted_m"] / r["x50_measured_m"]
                    assert r["log_error"] == pytest.approx(math.log(ratio))


def test_the_numbers_are_the_arms_own(report):
    ext = {b.blast_id: b for b in bf.load_fines_counted_sites()}
    for a in report["arms"]:
        arm = XpFrag2017() if a["variant"] is None else FanEnergy2023(a["variant"])
        for s in a["sites"]:
            for r in s["blasts"]:
                p = arm.predict_one(ext[r["blast_id"]])
                assert p.x50_m == r["x50_predicted_m"]


def test_table_9_fixtures(report):
    fx = {f["name"]: f for f in report["fixtures"]}
    t0 = next(f for n, f in fx.items() if "table-9" in n and "delay-0" in n)
    t30 = next(f for n, f in fx.items() if "table-9" in n and "delay-30" in n)
    assert t0["arm"] == "xp-frag-2017" and t0["x50_m"] == pytest.approx(0.4183, abs=0.0005)
    assert t30["x50_m"] == pytest.approx(0.1810, abs=0.0005)
    assert t0["meta"]["in_row_delay_ms"] == 0 and t30["meta"]["in_row_delay_ms"] == 30
    assert t0["meta"]["hole_inclination_deg"] == 0
    assert t0["curve"]["x_m"][t0["curve"]["P"].index(0.5)] == t0["x50_m"]


def test_fixtures_cover_every_arm_and_variant_on_two_blasts(report):
    names = [f["name"] for f in report["fixtures"]]
    for arm, variant in ARM_ORDER:
        for bid in ("EA18-B1", "EA22-B8"):
            hits = [f for f in report["fixtures"] if f["arm"] == arm and f["variant"] == variant
                    and f["name"].endswith(bid)]
            assert len(hits) == 1, (arm, variant, bid, names)
    fan = next(f for f in report["fixtures"] if f["arm"] == "fan-energy-2023"
               and f["name"].endswith("EA18-B1"))
    assert fan["meta"]["powder_factor_above_grade_kg_m3"] == 0.36
    xp = next(f for f in report["fixtures"] if f["arm"] == "xp-frag-2017" and f["name"].endswith("EA18-B1"))
    assert xp["meta"]["total_powder_factor_kg_m3"] == 0.51
    assert "powder_factor_above_grade_kg_m3" not in xp["meta"]
    # the fixture re-runs to its own x50 through the arm
    blast = next(b for b in bf.load_fines_counted_sites() if b.blast_id == "EA22-B8")
    f = next(f for f in report["fixtures"] if f["arm"] == "xp-frag-2017" and f["name"].endswith("EA22-B8"))
    assert XpFrag2017().predict_one(blast).x50_m == f["x50_m"]


def test_custom_inputs_are_scored_not_the_defaults():
    ext = [b for b in bf.load_fines_counted_sites() if b.site == "ElAljibe2018"]
    corpus = bf.load_training_corpus()[:10]
    r = bf.sieved_report(corpus=corpus, external=ext)
    assert r["arms"][0]["corpus"]["n"] == 10
    assert [s["site"] for s in r["arms"][0]["sites"]] == ["ElAljibe2018"]
