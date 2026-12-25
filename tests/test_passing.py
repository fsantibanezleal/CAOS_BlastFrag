"""The share of the pile passing one size: parity with the tested code, the line, the answer, the test."""

from __future__ import annotations

import hashlib
import json
import math
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from blastfrag.minehypotheses import MineHypotheses, blast_from_dimensions
from blastfrag.passing import (
    CURVE_SPREAD,
    CURVE_SPREAD_SD,
    READABLE_SHARES,
    load_passing_test,
    passing_from_size,
    predict_passing,
    size_from_passing,
)

PARITY = json.loads((Path(__file__).parent / "data" / "passing_parity.json").read_text("utf-8"))
FACTS = dict(deposit="crystalline", country="Indonesia")


def _blast(q: float = 0.3, x50: float | None = None, burden=3.0, spacing=3.5, bench=6.0):
    return blast_from_dimensions("b", burden_m=burden, spacing_m=spacing, bench_height_m=bench,
                                 powder_factor_kg_m3=q, x50_m=x50)


def _one(shares, q: float = 0.36, size_m: float = 0.6, **facts):
    measured = [(_blast(0.30 + 0.02 * i), p) for i, p in enumerate(shares)]
    return predict_passing([_blast(q)], measured, size_m=size_m, **(facts or FACTS))[0]


# -- the tested method ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", PARITY["cases"], ids=lambda c: f"{c['size_m']} m")
def test_the_share_is_the_one_of_the_tested_code(case):
    assert CURVE_SPREAD == pytest.approx(PARITY["spread"], abs=1e-12)
    blast = lambda row: _blast(row[3], burden=row[0], spacing=row[1], bench=row[2])  # noqa: E731
    measured = [(blast(r), s) for r, s in zip(case["patterns"], case["passing"])]
    p = predict_passing([blast(case["plan"])], measured, size_m=case["size_m"], deposit=case["deposit"],
                        country=case["country"])[0]
    assert p.passing == pytest.approx(case["answer"], abs=1e-9)
    low, high = case["interval_as_tested"]
    assert p.interval_90[0] <= low < p.passing < high <= p.interval_90[1]


def test_the_method_and_the_prior_are_the_tested_files():
    package = resources.files("blastfrag")
    tested = {
        "minehypotheses.py": "843fefdb52dde89089c9624398e03d7e19c3bd169f674a5abb67983c6eb5442c",
        "data/mine_hypotheses_prior.json": "ca8bb5216bd77b6499eed33a0a56247343e28db06ea04c829887b32448976657",
    }
    for name, digest in tested.items():
        content = package.joinpath(name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == digest, name


# -- the line ------------------------------------------------------------------------------------


def test_a_share_becomes_a_size_and_comes_back():
    for p in (0.01, 0.2, 0.5, 0.8, 0.95, 0.99):
        assert passing_from_size(size_from_passing(p, 0.7), 0.7) == pytest.approx(p, abs=1e-12)
    assert size_from_passing(0.5, 0.7) == pytest.approx(0.7)
    # the Rosin-Rammler curve whose uniformity index is the inverse of the spread
    curve = 1 - math.exp(-math.log(2) * (0.7 / 0.4) ** (1 / CURVE_SPREAD))
    assert passing_from_size(0.4, 0.7) == pytest.approx(curve)


def test_a_pile_without_blocks_counts_as_half_a_percent_of_them():
    low, high = READABLE_SHARES
    assert size_from_passing(1.0, 0.7) == size_from_passing(high, 0.7)
    assert size_from_passing(0.0, 0.7) == size_from_passing(low, 0.7)
    p = _one([1.0, 1.0, 1.0])
    assert p.passing == _one([high] * 3).passing
    assert p.chance_of_at_least(1.0) == p.chance_of_at_least(high) > 0


# -- the answer ----------------------------------------------------------------------------------


def test_the_answer_holds_a_share_an_interval_and_a_size():
    p = _one([0.78, 0.84])
    low, high = p.interval_90
    assert 0 < low < p.passing < high < 1
    assert p.passing == pytest.approx(passing_from_size(p.x50_m, p.size_m), abs=1e-12)
    ends = [p.distribution.cdf(math.log(size_from_passing(s, p.size_m))) for s in (low, high)]
    assert ends == pytest.approx([0.95, 0.05], abs=1e-9)
    assert p.detail["n_measured"] == 2 and p.abstain_reason is None


def test_the_spread_of_the_curves_widens_the_interval_and_moves_nothing():
    shot = [(_blast(0.30), 0.78), (_blast(0.32), 0.84)]
    as_sizes = [_blast(0.30, size_from_passing(0.78, 0.6)), _blast(0.32, size_from_passing(0.84, 0.6))]
    p = predict_passing([_blast(0.36)], shot, size_m=0.6, **FACTS)[0]
    q = MineHypotheses().predict([_blast(0.36)], as_sizes, **FACTS)[0]
    assert p.x50_m == pytest.approx(q.x50_m, rel=1e-12)
    added = p.distribution.sds**2 - q.distribution.sds**2
    position = math.log(-math.log(1 - p.passing) / math.log(2))
    variance = sum(s**2 for s in CURVE_SPREAD_SD) * position**2
    assert added == pytest.approx(np.full(len(added), variance), rel=1e-9)
    assert p.interval_90[0] < passing_from_size(q.interval_90_m[1], 0.6)
    assert p.interval_90[1] > passing_from_size(q.interval_90_m[0], 0.6)


def test_a_share_far_from_the_mean_size_says_less_of_it():
    sds = [_one([p] * 3).detail["ln_x50_reading_sd"] for p in (0.55, 0.8, 0.95)]
    assert 0 <= sds[0] < sds[1] < sds[2]


def test_the_chance_of_a_share_agrees_with_the_interval():
    p = _one([0.78, 0.84])
    chances = [p.chance_of_at_least(s) for s in (0.3, 0.6, 0.8, 0.9, 0.97)]
    assert chances == sorted(chances, reverse=True)
    assert p.chance_of_at_least(p.interval_90[0]) == pytest.approx(0.95, abs=1e-9)
    assert p.chance_of_at_least(p.interval_90[1]) == pytest.approx(0.05, abs=1e-9)


def test_more_fine_rock_measured_is_more_predicted():
    predicted = [_one([p, p]).passing for p in (0.4, 0.6, 0.8, 0.95)]
    assert predicted == sorted(predicted) and predicted[0] < predicted[-1]


# -- refusals ------------------------------------------------------------------------------------


def test_what_is_refused_and_what_is_never_read():
    for share in (-0.01, 1.01, 80.0, math.nan):
        with pytest.raises(ValueError, match="between 0 and 1"):
            _one([share])
    for size in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(ValueError, match="size_m"):
            _one([0.8], size_m=size)
    with pytest.raises(ValueError, match="x50_m"):
        passing_from_size(0.0, 0.6)
    plain = _one([0.8]).passing
    carried = predict_passing([_blast(0.36, 9.0)], [(_blast(0.30, 9.0), 0.8)], size_m=0.6, **FACTS)[0]
    assert carried.passing == plain


def test_an_implausible_size_is_an_abstention():
    p = predict_passing([_blast()], [(_blast(), 0.0)] * 3, size_m=8.0, **FACTS)[0]
    assert p.passing is None and p.interval_90 is None and "plausible" in p.abstain_reason
    with pytest.raises(ValueError, match="no answer"):
        p.chance_of_at_least(0.5)


# -- the declared test ---------------------------------------------------------------------------


def test_the_outcomes_are_the_published_ones():
    test = load_passing_test()
    assert test["declared"]["sha256"].startswith("7a991b04") and test["declared"]["test"]["sites"] == 20
    share, predictive = test["questions"]
    assert (share["id"], share["outcome"], share["outcome_by_cluster"]) == ("share", "supported", "supported")
    assert (predictive["id"], predictive["outcome"]) == ("predictive", "refuted")
    assert predictive["coverage"] == 0.735 < predictive["coverage_rule"][0]
    assert test["after_the_test"]["where"]
    test["questions"].clear()
    assert load_passing_test()["questions"], "every call gives a fresh document"


def test_every_comparison_follows_its_rule():
    for q in load_passing_test()["questions"]:
        for c in q["comparisons"]:
            decides = c["interval"][1] if c["rule"] == "interval below zero" else c["difference"]
            assert c["holds"] == (decides < 0)
            assert c["interval"][0] < c["difference"] < c["interval"][1]
        within = "coverage" not in q or q["coverage_rule"][0] <= q["coverage"] <= q["coverage_rule"][1]
        assert (q["outcome"] == "supported") == (all(c["holds"] for c in q["comparisons"]) and within)


def test_the_sites_average_to_the_errors():
    test = load_passing_test()
    sites = test["by_site"]
    assert len(sites) == test["declared"]["test"]["sites"]
    assert sum(s["blasts"] for s in sites) == test["declared"]["test"]["blasts"]
    mean = {m: np.mean([s["error"][m] for s in sites]) for m in sites[0]["error"]}
    assert mean["mine-hypotheses"] == pytest.approx(test["error"], abs=2e-5)
    for c in test["questions"][0]["comparisons"][:2]:
        assert mean["mine-hypotheses"] - mean[c["method"]] == pytest.approx(c["difference"], abs=2e-5)
    coverage = np.mean([s["coverage"] for s in sites])
    assert coverage == pytest.approx(test["questions"][1]["coverage"], abs=1e-3)
