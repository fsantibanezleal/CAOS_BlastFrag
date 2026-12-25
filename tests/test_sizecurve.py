"""The size curve of the next blast and the filled designs: the tested code, the answer, the test."""

from __future__ import annotations

import hashlib
import json
import math
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from blastfrag.minehypotheses import MineHypotheses, blast_from_dimensions, design_term
from blastfrag.partial import USUAL, blasts_from_partial_dimensions
from blastfrag.sizecurve import COARSE, FINE, SHARES, load_curve_test, predict_curve

PARITY = json.loads((Path(__file__).parent / "data" / "sizecurve_parity.json").read_text("utf-8"))
PATTERN = dict(burden_m=5.0, spacing_m=5.8, bench_height_m=10.0)
FACTS = dict(deposit="crystalline", country="Ghana")
CURVES = [
    {0.2: 0.16, 0.5: 0.41, 0.8: 0.82},
    {0.2: 0.13, 0.5: 0.36, 0.8: 0.70},
    {0.2: 0.15, 0.5: 0.38, 0.8: 0.75},
]


def _blast(q: float = 0.8, x50: float | None = None):
    return blast_from_dimensions("b", powder_factor_kg_m3=q, x50_m=x50, **PATTERN)


def _one(curves, q: float = 0.8, **facts):
    measured = [(_blast(0.62 + 0.04 * i), c) for i, c in enumerate(curves)]
    return predict_curve([_blast(q)], measured, **(facts or FACTS))[0]


def _g(p: float) -> float:
    return math.log(-math.log(1 - p) / math.log(2))


def _line(x50: float, coarse: float, fine: float | None = None, shares=(0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9)):
    fine = coarse if fine is None else fine
    return {p: x50 * math.exp((coarse if p > 0.5 else fine) * _g(p)) for p in shares}


# -- the tested method ---------------------------------------------------------------------------


def _designs(case):
    keep = lambda d: {k: v for k, v in d.items() if v is not None}  # noqa: E731
    return blasts_from_partial_dimensions([keep(d) for d in case["designs"]])


@pytest.mark.parametrize("case", PARITY["cases"], ids=lambda c: str(c["deposit"]))
def test_the_answer_is_the_one_of_the_tested_code(case):
    blasts = _designs(case)
    measured = [(b, dict(map(tuple, c))) for b, c in zip(blasts, case["curves"])]
    p = predict_curve([blasts[-1]], measured, deposit=case["deposit"], country=case["country"])[0]
    assert [p.coarse.value, p.fine.value] == pytest.approx(case["spreads"], abs=1e-9)
    assert [row[0] for row in case["answer"]] == pytest.approx(SHARES)
    for share, centre, low, high in case["answer"]:
        assert math.log(p.size_m(share)) == pytest.approx(centre, abs=1e-9)
        assert np.log(p.interval_90_m(share)) == pytest.approx([low, high], abs=1e-9)


@pytest.mark.parametrize("case", PARITY["cases"], ids=lambda c: str(c["deposit"]))
def test_a_filled_design_is_the_one_of_the_tested_code(case):
    for blast, (burden, spacing, bench, filled) in zip(_designs(case), case["filled"]):
        assert blast.meta["absolute"]["burden_m"] == pytest.approx(burden, abs=1e-12)
        assert [blast.S_over_B, blast.H_over_B] == pytest.approx([spacing, bench], abs=1e-12)
        assert sorted(blast.meta.get("imputed", ())) == sorted(filled)


def test_the_learned_numbers_and_the_files_are_the_tested_ones():
    assert np.array([COARSE, FINE]).T == pytest.approx(np.array(PARITY["shape"]), abs=1e-12)
    assert list(USUAL.values()) == pytest.approx([PARITY["usual"][k] for k in "SHDTB"], abs=1e-12)
    package = resources.files("blastfrag")
    tested = {
        "minehypotheses.py": "843fefdb52dde89089c9624398e03d7e19c3bd169f674a5abb67983c6eb5442c",
        "distributions.py": "15974a5a4ed1d271f66a1f166124c2a60f5e7bba819112cbd97ea2b7d736f8e5",
        "data/mine_hypotheses_prior.json": "ca8bb5216bd77b6499eed33a0a56247343e28db06ea04c829887b32448976657",
    }
    for name, digest in tested.items():
        content = package.joinpath(name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == digest, name


# -- the answer ----------------------------------------------------------------------------------


def test_at_half_the_pile_the_answer_is_that_of_the_mine_hypotheses():
    p = _one(CURVES)
    shot = [_blast(0.62 + 0.04 * i, c[0.5]) for i, c in enumerate(CURVES)]
    q = MineHypotheses().predict([_blast()], shot, **FACTS)[0]
    assert p.size_m(0.5) == pytest.approx(q.x50_m, rel=1e-12)
    assert p.interval_90_m(0.5) == pytest.approx(q.interval_90_m, rel=1e-9)


BENT = [[_line(0.4, 1.6, 0.2)] * 3, [_line(0.4, 0.2, 1.6)] * 3]


@pytest.mark.parametrize("curves", [[], CURVES[:1], CURVES, *BENT])
def test_a_larger_share_passes_a_larger_size_at_every_level(curves):
    p = _one(curves)
    shares = np.linspace(0.10, 0.90, 33)
    rows = np.array([(p.interval_90_m(s)[0], p.size_m(s), p.interval_90_m(s)[1]) for s in shares])
    assert (np.diff(rows[:, 1]) > 0).all()
    assert (rows[:, 0] < rows[:, 1]).all() and (rows[:, 1] < rows[:, 2]).all()


def test_the_chance_agrees_with_the_interval_and_grows_with_the_size():
    p = _one(CURVES[:2])
    low, high = p.interval_90_m(0.8)
    assert [p.chance(0.8, low), p.chance(0.8, high)] == pytest.approx([0.05, 0.95], abs=1e-9)
    chances = [p.chance(0.8, s) for s in (0.3, 0.6, 0.9, 1.4)]
    assert chances == sorted(chances) and 0 < chances[0] < chances[-1] < 1
    assert p.chance(0.5, 0.6) > p.chance(0.8, 0.6) > p.chance(0.9, 0.6)


def test_measured_curves_move_the_spreads_part_of_the_way_and_leave_less_unknown():
    before, one, three = _one([]), _one([_line(0.4, 1.2, 0.3)]), _one([_line(0.4, 1.2, 0.3)] * 3)
    assert COARSE.mean == before.coarse.value < one.coarse.value < three.coarse.value < 1.2
    assert FINE.mean == before.fine.value > one.fine.value > three.fine.value > 0.3
    assert before.coarse.variance > one.coarse.variance > three.coarse.variance > COARSE.within
    assert [x.coarse.curves for x in (before, one, three)] == [0, 1, 3]
    assert before.coarse.variance == pytest.approx(COARSE.between + COARSE.within)


def test_a_curve_that_says_nothing_of_one_side_leaves_it_at_the_other_mines():
    p = _one([{0.5: 0.4, 0.8: 0.9}])
    assert (p.fine.value, p.fine.curves) == (FINE.mean, 0)
    assert p.coarse.curves == 1 and p.coarse.value != COARSE.mean


def test_the_size_of_half_the_pile_may_come_with_the_blast():
    points = {0.65: 0.55, 0.8: 0.8, 0.9: 1.0}
    with pytest.raises(ValueError, match="does not enclose half the pile"):
        predict_curve([_blast()], [(_blast(0.62), points)])
    given = predict_curve([_blast()], [(_blast(0.62, 0.4), points)], **FACTS)[0]
    assert given.size_m(0.8) == pytest.approx(_one([{**points, 0.5: 0.4}]).size_m(0.8), rel=1e-12)


def test_what_is_refused_and_what_is_never_read():
    shot = _blast(0.62)
    for curve, text in (({0.5: 0.4}, "two points"), ({0.2: 0.4, 0.8: 0.3}, "larger size"),
                        ({20: 0.1, 80: 0.8}, "between 0 and 1"), ({0.2: 0.0, 0.8: 0.4}, "positive")):
        with pytest.raises(ValueError, match=text):
            predict_curve([_blast()], [(shot, curve)])
    p = _one(CURVES)
    for share in (0.05, 0.95, 80):
        with pytest.raises(ValueError, match="answers from 0.1 to 0.9"):
            p.size_m(share)
    with pytest.raises(ValueError, match="positive number of metres"):
        p.chance(0.8, 0)
    fired = predict_curve([_blast(0.8, 9.0)], [(shot, CURVES[0])], **FACTS)[0]
    assert fired.size_m(0.8) == pytest.approx(_one(CURVES[:1]).size_m(0.8), rel=1e-12)
    far = {**CURVES[0], 0.02: 0.001, 0.995: 9.0}
    assert _one([far]).size_m(0.9) == pytest.approx(_one(CURVES[:1]).size_m(0.9), rel=1e-12)


def test_an_implausible_size_is_an_abstention():
    p = _one([_line(1e-5, 0.7)])
    assert p.x50_distribution is None and "plausible" in p.abstain_reason
    with pytest.raises(ValueError, match="gave no answer"):
        p.size_m(0.5)


# -- a length nobody printed ---------------------------------------------------------------------


def test_a_whole_design_is_left_as_it_is():
    rest = dict(hole_diameter_mm=165, stemming_m=4.0, in_situ_block_m=1.0, E_GPa=50.0, **PATTERN)
    whole = blasts_from_partial_dimensions([dict(powder_factor_kg_m3=0.8, blast_id="b", **rest)])[0]
    assert whole == blast_from_dimensions("b", powder_factor_kg_m3=0.8, **rest)


def test_one_number_is_filled_for_the_mine_and_named():
    a, b = blasts_from_partial_dimensions([
        dict(powder_factor_kg_m3=0.5, spacing_m=5.0), dict(powder_factor_kg_m3=0.6, spacing_m=7.0)])
    burdens = {x.meta["absolute"]["burden_m"] for x in (a, b)}
    assert len(burdens) == 1 and burdens.pop() == pytest.approx(6.0 / USUAL["spacing over burden"])
    assert {"burden", "S_over_B", "H_over_B"} <= set(a.meta["imputed"])
    assert (a.blast_id, b.blast_id) == ("1", "2")
    assert math.isfinite(design_term(a)) and design_term(a) != design_term(b)


def test_a_mine_without_one_length_is_refused():
    with pytest.raises(ValueError, match="needs its burden"):
        blasts_from_partial_dimensions([dict(powder_factor_kg_m3=0.5, stemming_m=3.0)])
    assert blasts_from_partial_dimensions([]) == []


# -- the declared test ---------------------------------------------------------------------------


def test_the_outcomes_are_the_published_ones():
    doc = load_curve_test()
    assert doc["schema"] == "blastfrag.curve-test/v1"
    assert doc["declared"]["sha256"] == "d98e06c5b72f420770285c9882f75455e6437c58360f67c7203f8c32b05c614b"
    assert (doc["declared"]["test"]["sites"], doc["declared"]["test"]["blasts"]) == (19, 125)
    outcomes = {c["id"]: (c["outcome"], c["outcome_by_paper"]) for c in doc["claims"]}
    assert outcomes == {"predictive": ("supported", "supported"), "size": ("partial", "refuted"),
                        "coarse-end": ("supported", "supported")}
    load_curve_test()["claims"].clear()
    assert load_curve_test()["claims"]


def test_every_comparison_follows_its_rule():
    for claim in load_curve_test()["claims"]:
        for c in claim["comparisons"]:
            holds = c["interval"][1] < 0 if c["rule"] == "interval below zero" else c["difference"] < 0
            assert c["holds"] == holds and c["interval"][0] < c["difference"] < c["interval"][1]
        if claim["outcome"] == "supported":
            assert all(c["holds"] for c in claim["comparisons"])
    main = load_curve_test()["claims"][0]
    assert main["coverage_rule"][0] <= main["coverage"] <= main["coverage_rule"][1]


def test_the_sites_average_to_the_scores():
    doc = load_curve_test()
    assert len(doc["by_site"]) == 19
    for score in ("error", "crps"):
        for method in doc["by_site"][0][score]:
            mean = np.mean([s[score][method] for s in doc["by_site"]])
            assert mean == pytest.approx(doc[score][method]["curve"], abs=2e-5), (score, method)
