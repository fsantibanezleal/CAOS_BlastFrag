"""The report of the benchmark arms on the fines-counted external sites (schema ``blastfrag.external/v1``).

The first block is the contract test of the layout, which the Fragmenta bake reads; the rest pins the scores,
the calibration and the invariants. ``include_learned=False`` except in the one slow test of the full set.
"""

from __future__ import annotations

import copy
import json
import math
import random
from math import comb

import pytest

import blastfrag as bf
from blastfrag.anchored import ShrunkAnchorImputed

SITES = ["Barap", "Vandle", "Langasen", "ElAljibe2018", "ElAljibe2022"]
FAST_ARMS = [n for n in bf.default_arms(include_learned=False) if n not in ("null", "oracle")]
ANCHOR = "shrunk-anchor-imputed"
ARM_KEYS = {"arm", "source", "fitted_on", "sites"}
SITE_KEYS = {"site", "n", "predicted", "mean_log_error", "mae_log", "coverage_90", "blasts"}
ROW_KEYS = {"blast_id", "x50_measured_m", "x50_predicted_m", "log_error", "interval_90_m", "reason"}
K_SITE_KEYS = {"site", "choices", "scored", "mae_log", "mean_log_error", "mae_log_revealed_mean",
               "coverage_90", "width_90_ln"}
MEAN_KEYS = {"mae_log", "mae_log_revealed_mean", "coverage_90", "width_90_ln"}


@pytest.fixture(scope="module")
def report():
    return bf.external_report(include_learned=False)


def case(report, diameter):
    return next(c for c in report["cases"] if c["diameter"] == diameter)


def arm_block(report, diameter, arm):
    return next(a for a in case(report, diameter)["arms"] if a["arm"] == arm)


def calibration(report, diameter, arm):
    return next(a for a in case(report, diameter)["calibration"] if a["arm"] == arm)


def _floats(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from _floats(v)
    elif isinstance(value, list):
        for v in value:
            yield from _floats(v)
    elif isinstance(value, float):
        yield value


def check_layout(report):
    assert set(report) == {"schema", "engine_version", "sites", "excluded", "null", "cases"}
    assert report["schema"] == "blastfrag.external/v1"
    assert report["engine_version"] == bf.__version__
    sieved = bf.sieved_report()
    assert report["sites"] == sieved["sites"] and report["excluded"] == sieved["excluded"]
    assert set(report["null"]) == {"x50_m", "sites"}
    assert [s["site"] for s in report["null"]["sites"]] == SITES
    for s in report["null"]["sites"]:
        assert set(s) == {"site", "mean_log_error", "mae_log"}
    assert [c["diameter"] for c in report["cases"]] == ["printed", "withheld"]
    for c in report["cases"]:
        assert set(c) == {"diameter", "arms", "calibration"}
        for a in c["arms"]:
            assert set(a) == ARM_KEYS
            assert [s["site"] for s in a["sites"]] == SITES
            for s in a["sites"]:
                assert set(s) == SITE_KEYS and len(s["blasts"]) == s["n"]
                for r in s["blasts"]:
                    assert set(r) == ROW_KEYS
                    assert r["interval_90_m"] is None or len(r["interval_90_m"]) == 2
        for a in c["calibration"]:
            assert set(a) == {"arm", "by_k"}
            assert [k["k"] for k in a["by_k"]] == [0, 1, 2, 3]
            for k in a["by_k"]:
                assert set(k) == {"k", "sites", "skipped", "mean"}
                assert set(k["mean"]) == MEAN_KEYS
                for s in k["sites"]:
                    assert set(s) == K_SITE_KEYS
    json.dumps(report, allow_nan=False)
    assert all(math.isfinite(v) for v in _floats(report))


def test_the_layout(report):
    check_layout(report)


def test_the_printed_case_lists_every_fast_arm_in_order(report):
    assert [a["arm"] for a in case(report, "printed")["arms"]] == FAST_ARMS


MAE = {
    ("printed", ANCHOR): [0.335, 0.890, 0.819, 0.812, 0.912],
    ("withheld", ANCHOR): [0.166, 1.020, 0.953, 0.946, 1.046],
    ("printed", "pooled-rock-factor"): [0.771, 0.551, 0.435, 0.452, 0.525],
    ("printed", "kuznetsov-transfer"): [0.292, 0.971, 0.837, 0.896, 0.969],
}


@pytest.mark.parametrize(("diameter", "arm"), list(MAE))
def test_the_scores(report, diameter, arm):
    got = [s["mae_log"] for s in arm_block(report, diameter, arm)["sites"]]
    assert got == pytest.approx(MAE[(diameter, arm)], abs=0.001)


@pytest.mark.parametrize("diameter", ["printed", "withheld"])
def test_the_anchor_is_fine_at_barap_and_coarse_at_the_other_four(report, diameter):
    errors = [s["mean_log_error"] for s in arm_block(report, diameter, ANCHOR)["sites"]]
    assert errors[0] < 0 and all(e > 0 for e in errors[1:])


CALIBRATION = {
    "printed": {"mae_log": [0.754, 0.279, 0.236, 0.218], "coverage_90": [0.609, 0.896, 0.908, 0.924]},
    "withheld": {"mae_log": [0.826, 0.291, 0.240, 0.221], "coverage_90": [0.609, 0.901, 0.907, 0.923]},
}


@pytest.mark.parametrize("diameter", ["printed", "withheld"])
@pytest.mark.parametrize("key", ["mae_log", "coverage_90"])
def test_the_calibration_means(report, diameter, key):
    got = [k["mean"][key] for k in calibration(report, diameter, ANCHOR)["by_k"]]
    assert got == pytest.approx(CALIBRATION[diameter][key], abs=0.001)


@pytest.mark.parametrize("diameter", ["printed", "withheld"])
def test_the_revealed_mean(report, diameter):
    by_k = calibration(report, diameter, ANCHOR)["by_k"]
    assert by_k[0]["mean"]["mae_log_revealed_mean"] is None
    assert all(s["mae_log_revealed_mean"] is None for s in by_k[0]["sites"])
    got = [k["mean"]["mae_log_revealed_mean"] for k in by_k[1:]]
    assert got == pytest.approx([0.234, 0.201, 0.192], abs=0.001)


def test_the_calibrated_arms_are_the_ones_that_take_revealed_blasts_and_answer(report):
    # "shrunk-anchor" takes revealed blasts too but has no rock factor for these sites, so it answers none
    printed = [a["arm"] for a in case(report, "printed")["calibration"]]
    assert printed == ["shrunk-anchor-transfer", ANCHOR]
    assert [a["arm"] for a in case(report, "withheld")["calibration"]] == [ANCHOR]


def test_an_abstaining_arm_reports_no_number(report):
    for name in ("shrunk-anchor", "group-discriminant"):
        block = arm_block(report, "printed", name)
        for s in block["sites"]:
            assert s["predicted"] == 0
            assert s["mean_log_error"] is None and s["mae_log"] is None and s["coverage_90"] is None
            for r in s["blasts"]:
                assert r["x50_predicted_m"] is None and r["log_error"] is None
                assert r["interval_90_m"] is None and r["reason"]


def test_an_arm_without_intervals_has_no_coverage(report):
    for s in arm_block(report, "printed", "kuznetsov-transfer")["sites"]:
        assert s["predicted"] == s["n"] and s["coverage_90"] is None


def test_the_row_numbers_are_the_arms_own(report):
    external = bf.load_fines_counted_sites()
    arm = ShrunkAnchorImputed().fit(bf.load_training_corpus())
    for s in arm_block(report, "printed", ANCHOR)["sites"]:
        blasts = [b for b in external if b.site == s["site"]]
        inside = []
        for blast, p, row in zip(blasts, arm.predict(blasts), s["blasts"]):
            assert row["blast_id"] == blast.blast_id and row["x50_predicted_m"] == p.x50_m
            assert row["interval_90_m"] == list(p.interval_90_m) and row["reason"] is None
            assert row["log_error"] == pytest.approx(math.log(p.x50_m / blast.x50_m))
            inside.append(p.interval_90_m[0] <= blast.x50_m <= p.interval_90_m[1])
        assert s["coverage_90"] == pytest.approx(sum(inside) / len(inside))


def test_the_withheld_case_holds_only_the_arms_it_changes():
    external = bf.load_fines_counted_sites()
    before = copy.deepcopy([(b.blast_id, b.meta) for b in external])
    r = bf.external_report(external=external, include_learned=False)
    assert [(b.blast_id, b.meta) for b in external] == before
    printed = {a["arm"]: a for a in case(r, "printed")["arms"]}
    changed = [a["arm"] for a in case(r, "withheld")["arms"]]
    # "shrunk-anchor" answers nothing in either case but its reason changes, so it is listed; the arms that
    # read no diameter are not
    assert {ANCHOR, "kuznetsov-transfer", "shrunk-anchor"} <= set(changed)
    blind = {"group-discriminant", "published-regression", "refitted-regression", "scale-free-anchor"}
    assert not blind & set(changed)
    for a in case(r, "withheld")["arms"]:
        assert [s["blasts"] for s in a["sites"]] != [s["blasts"] for s in printed[a["arm"]]["sites"]]
    for name in ("kuznetsov-transfer", "pooled-rock-factor", "shrunk-anchor-transfer"):
        for s in arm_block(r, "withheld", name)["sites"]:
            assert s["predicted"] == 0
            assert all("publishes no hole diameter" in x["reason"] for x in s["blasts"])


def test_no_revealed_blast_is_scored(report):
    sizes = {s["site"]: s["n"] for s in report["sites"]}
    for c in report["cases"]:
        for a in c["calibration"]:
            for k in a["by_k"]:
                assert k["skipped"] == [] and [s["site"] for s in k["sites"]] == SITES
                for s in k["sites"]:
                    n = sizes[s["site"]]
                    assert s["choices"] == comb(n, k["k"])
                    assert s["scored"] == s["choices"] * (n - k["k"])


def test_a_site_too_small_for_k_is_skipped():
    external = bf.load_fines_counted_sites()
    two = [b for b in external if b.site == "Vandle"][:2]
    rest = [b for b in external if b.site == "ElAljibe2018"]
    r = bf.external_report(external=two + rest, include_learned=False)
    by_k = calibration(r, "printed", ANCHOR)["by_k"]
    assert [k["skipped"] for k in by_k] == [[], [], ["Vandle"], ["Vandle"]]
    assert [[s["site"] for s in k["sites"]] for k in by_k][2:] == [["ElAljibe2018"]] * 2
    assert by_k[2]["mean"]["mae_log"] == pytest.approx(by_k[2]["sites"][0]["mae_log"])


def test_the_calibration_at_zero_is_the_arms_table(report):
    for diameter in ("printed", "withheld"):
        table = arm_block(report, diameter, ANCHOR)["sites"]
        zero = calibration(report, diameter, ANCHOR)["by_k"][0]["sites"]
        for t, z in zip(table, zero):
            assert (z["site"], z["choices"], z["scored"]) == (t["site"], 1, t["predicted"])
            for key in ("mae_log", "mean_log_error", "coverage_90"):
                assert z[key] == t[key]


def _by_blast(report):
    return {(c["diameter"], a["arm"], r["blast_id"]): r
            for c in report["cases"] for a in c["arms"] for s in a["sites"] for r in s["blasts"]}


def _by_site_k(report):
    return {(c["diameter"], a["arm"], k["k"], s["site"]): s
            for c in report["cases"] for a in c["calibration"] for k in a["by_k"] for s in k["sites"]}


def _same(a, b):
    assert a.keys() == b.keys()
    for key, value in a.items():
        other = b[key]
        assert value.keys() == other.keys()
        for name, v in value.items():
            if isinstance(v, (float, list)):
                assert other[name] == pytest.approx(v, abs=1e-9), (key, name)
            else:
                assert other[name] == v, (key, name)


def test_shuffled_and_repeated_calls_agree(report):
    assert bf.external_report(include_learned=False) == report
    external = bf.load_fines_counted_sites()
    random.Random(7).shuffle(external)
    shuffled = bf.external_report(external=external, include_learned=False)
    _same(_by_blast(report), _by_blast(shuffled))
    _same(_by_site_k(report), _by_site_k(shuffled))


def test_the_null_is_the_geometric_mean_of_the_corpus(report):
    logs = [math.log(b.x50_m) for b in bf.load_training_corpus() if b.x50_m is not None]
    assert report["null"]["x50_m"] == pytest.approx(math.exp(sum(logs) / len(logs)))
    assert report["null"]["sites"] == bf.sieved_report()["null"]["sites"]


def test_a_training_site_with_several_diameters_weighs_one():
    corpus = bf.load_training_corpus()
    barap = [b for b in bf.load_fines_counted_sites() if b.site == "Barap"]
    factors = dict(bf.SITE_ROCK_FACTOR, Barap=8.0)
    arm = ShrunkAnchorImputed(factors).fit(corpus + barap)
    diameters = {}
    for b in corpus + barap:
        if bf.has_absolute_geometry(b):
            diameters.setdefault(b.site, []).append(bf.reconstruct_pattern(b).hole_diameter_mm / 1000.0)
    per_site = [sum(math.log(d) for d in v) / len(v) for v in diameters.values()]
    assert len(set(diameters["Barap"])) == 4
    assert arm.half_ln_d == pytest.approx(0.5 * sum(per_site) / len(per_site), abs=1e-12)
    # the order of the blasts within the site does not matter
    again = ShrunkAnchorImputed(factors).fit(corpus + barap[::-1])
    assert again.half_ln_d == pytest.approx(arm.half_ln_d, abs=1e-12)


@pytest.mark.slow
def test_the_full_set_lists_every_arm_in_order():
    r = bf.external_report()
    check_layout(r)
    expected = [n for n in bf.default_arms() if n not in ("null", "oracle")]
    assert [a["arm"] for a in case(r, "printed")["arms"]] == expected
    got = [s["mae_log"] for s in arm_block(r, "printed", "gaussian-process")["sites"]]
    assert got == pytest.approx([0.611, 0.490, 0.414, 0.464, 0.714], abs=0.001)
    withheld = [a["arm"] for a in case(r, "withheld")["arms"]]
    assert "gaussian-process" not in withheld and ANCHOR in withheld
