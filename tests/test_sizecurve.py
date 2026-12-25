"""The size curve of the next blast and the filled designs: the tested code, the answer, the test."""

from __future__ import annotations

import doctest
import hashlib
import json
import math
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from blastfrag import load_fines_counted_sites, partial, sizecurve
from blastfrag.minehypotheses import MineHypotheses, blast_from_dimensions, design_term
from blastfrag.partial import USUAL, blasts_from_partial_dimensions
from blastfrag.sizecurve import COARSE, FINE, SHARES, load_curve_test, predict_curve

PARITY = json.loads((Path(__file__).parent / "data" / "sizecurve_parity.json").read_text("utf-8"))
case_name = lambda c: f"{c['deposit']} {c['country']}"  # noqa: E731
DOCUMENT = "53f465ccd811b003fa6412593b7a8eaee358075a496382a3518b67c8c3b3907f"
PATTERN = dict(burden_m=5.0, spacing_m=5.8, bench_height_m=10.0)
FACTS = dict(deposit="crystalline", country="Ghana")
CURVES = [
    {0.2: 0.16, 0.5: 0.41, 0.8: 0.82},
    {0.2: 0.13, 0.5: 0.36, 0.8: 0.70},
    {0.2: 0.15, 0.5: 0.38, 0.8: 0.75},
]


def _blast(q: float = 0.8, x50: float | None = None, site: str = ""):
    return blast_from_dimensions("b", powder_factor_kg_m3=q, x50_m=x50, site=site, **PATTERN)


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


@pytest.mark.parametrize("case", PARITY["cases"], ids=case_name)
def test_the_answer_is_the_one_of_the_tested_code(case):
    blasts = _designs(case)
    measured = [(b, dict(map(tuple, c))) for b, c in zip(blasts, case["curves"])]
    p = predict_curve([blasts[-1]], measured, deposit=case["deposit"], country=case["country"])[0]
    assert [p.coarse.value, p.fine.value] == pytest.approx(case["spreads"], abs=1e-9)
    assert [row[0] for row in case["answer"]] == pytest.approx(SHARES)
    for share, centre, low, high in case["answer"]:
        assert math.log(p.size_m(share)) == pytest.approx(centre, abs=1e-9)
        assert np.log(p.interval_90_m(share)) == pytest.approx([low, high], abs=1e-9)


@pytest.mark.parametrize("case", PARITY["cases"], ids=case_name)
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
def test_a_larger_share_passes_a_larger_size(curves):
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


def test_a_component_whose_variance_falls_under_the_floor_is_held_at_it():
    p = _one(CURVES)
    base, g = p.x50_distribution, _g(0.65)
    raw = base.sds**2 + g * g * p.coarse.variance + 2 * g * COARSE.covariance
    under = raw < 1e-4
    assert 0.05 < base.weights[under].sum() < 0.20
    sds = p.distribution(0.65).sds
    assert sds[under] == pytest.approx(0.01, rel=1e-12)
    assert sds[~under] == pytest.approx(np.sqrt(raw[~under]), rel=1e-12)


def test_the_model_given_is_the_one_used_and_its_detail_travels():
    class Asked(MineHypotheses):
        calls = 0

        def predict(self, *args, **kwargs):
            Asked.calls += 1
            return super().predict(*args, **kwargs)

    shot = [(_blast(0.62), CURVES[0])]
    p = predict_curve([_blast()], shot, model=Asked(), **FACTS)[0]
    q = MineHypotheses().predict([_blast()], [_blast(0.62, 0.41)], **FACTS)[0]
    assert Asked.calls == 1 and p.detail == q.detail and p.detail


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


def test_a_mean_size_that_contradicts_its_curve_is_refused():
    with pytest.raises(ValueError, match="give the blast one of the two"):
        predict_curve([_blast()], [(_blast(0.62, 0.20), CURVES[0])])
    # a mean size rounded another way is the blast's own, and wins
    rounded = predict_curve([_blast()], [(_blast(0.62, 0.42), CURVES[0])], **FACTS)[0]
    moved = _one([{**CURVES[0], 0.5: 0.42}])
    assert rounded.size_m(0.8) == pytest.approx(moved.size_m(0.8), rel=1e-12)
    assert rounded.size_m(0.8) != pytest.approx(_one(CURVES[:1]).size_m(0.8), rel=1e-6)


def test_points_from_5_to_98_percent_are_read_and_no_others():
    known = _one(CURVES[:1])
    for share, size in ((0.049, 0.01), (0.04, 0.01), (0.981, 3.0), (0.99, 3.0)):
        p = _one([{**CURVES[0], share: size}])
        assert (p.coarse, p.fine) == (known.coarse, known.fine), share
    assert _one([{**CURVES[0], 0.05: 0.01}]).fine.value > known.fine.value + 0.01
    assert _one([{**CURVES[0], 0.98: 3.0}]).coarse.value > known.coarse.value + 0.01


def test_what_is_refused_and_what_is_never_read():
    shot = _blast(0.62)
    for curve, text in (({0.5: 0.4}, "two points"), ({0.2: 0.4, 0.8: 0.3}, "larger size"),
                        ({0.2: 0.3, 0.5: 0.3, 0.8: 0.5}, "larger size"),
                        ({20: 0.1, 80: 0.8}, "between 0 and 1"),
                        ({math.nan: 0.1, 0.8: 0.8}, "between 0 and 1"),
                        ({0.2: 0.0, 0.8: 0.4}, "sizes of a curve"),
                        ({0.2: 0.1, 0.8: math.inf}, "sizes of a curve")):
        with pytest.raises(ValueError, match=text):
            predict_curve([_blast()], [(shot, curve)])
    with pytest.raises(ValueError, match="ONE mine|one mine|one site"):
        predict_curve([_blast(site="A")], [(_blast(0.62, site="B"), CURVES[0])])
    p = _one(CURVES)
    for share in (0.05, 0.099, 0.901, 0.95, 80):
        with pytest.raises(ValueError, match="answers from 0.1 to 0.9"):
            p.size_m(share)
    for size in (0, math.inf, math.nan):
        with pytest.raises(ValueError, match="positive number of metres"):
            p.chance(0.8, size)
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


def test_one_burden_is_filled_for_the_mine_and_named():
    a, b = blasts_from_partial_dimensions([
        dict(powder_factor_kg_m3=0.5, spacing_m=5.0), dict(powder_factor_kg_m3=0.6, spacing_m=7.0)])
    burdens = {x.meta["absolute"]["burden_m"] for x in (a, b)}
    assert len(burdens) == 1 and burdens.pop() == pytest.approx(6.0 / USUAL["spacing over burden"])
    assert {"burden", "S_over_B", "H_over_B"} <= set(a.meta["imputed"])
    assert (a.blast_id, b.blast_id) == ("1", "2")
    assert math.isfinite(design_term(a)) and design_term(a) != design_term(b)
    wide, narrow = blasts_from_partial_dimensions([
        dict(powder_factor_kg_m3=0.5, burden_m=v, bench_height_m=10.0) for v in (6.0, 4.0)])
    assert [x.S_over_B for x in (wide, narrow)] == pytest.approx([USUAL["spacing over burden"]] * 2)
    assert wide.meta["imputed"] == narrow.meta["imputed"] == ("S_over_B",)


def test_a_mine_without_one_length_is_refused():
    with pytest.raises(ValueError, match="needs its burden"):
        blasts_from_partial_dimensions([dict(powder_factor_kg_m3=0.5, stemming_m=3.0)])
    assert blasts_from_partial_dimensions([]) == []


def test_a_length_that_is_not_one_is_refused_and_a_blank_is_filled():
    rest = dict(powder_factor_kg_m3=0.5, spacing_m=5.0, hole_diameter_mm=165.0)
    for wrong in (-5.0, 0, math.inf):
        with pytest.raises(ValueError, match="or None where nobody printed it"):
            blasts_from_partial_dimensions([dict(rest, burden_m=wrong)])
    for diameter in (0.165, 1650.0):
        with pytest.raises(ValueError, match="diameter in millimetres"):
            blasts_from_partial_dimensions([dict(rest, hole_diameter_mm=diameter)])
    absent, none, nan = (blasts_from_partial_dimensions([d])[0]
                         for d in (rest, dict(rest, burden_m=None), dict(rest, burden_m=math.nan)))
    assert absent.meta == none.meta == nan.meta and absent.S_over_B == none.S_over_B == nan.S_over_B


@pytest.mark.parametrize("module", [sizecurve, partial])
def test_the_examples_of_the_docstrings_hold(module):
    assert doctest.testmod(module).failed == 0 < doctest.testmod(module).attempted


# -- the declared test ---------------------------------------------------------------------------


def test_the_outcomes_are_the_published_ones():
    doc = load_curve_test()
    assert doc["schema"] == "blastfrag.curve-test/v1"
    assert doc["declared"]["sha256"] == "d98e06c5b72f420770285c9882f75455e6437c58360f67c7203f8c32b05c614b"
    assert (doc["declared"]["test"]["sites"], doc["declared"]["test"]["blasts"]) == (19, 125)
    outcomes = {c["id"]: (c["outcome"], c["outcome_by_paper"]) for c in doc["claims"]}
    assert outcomes == {"predictive": ("supported", "not supported"),
                        "size": ("partial", "not supported"),
                        "coarse-end": ("supported", "supported")}
    assert doc["first_run"]["outcomes_by_paper"]["predictive"] == "supported"
    assert doc["first_run"]["main_comparison"]["interval_by_paper"][1] == pytest.approx(-1e-5)
    load_curve_test()["claims"].clear()
    assert load_curve_test()["claims"]


def test_every_comparison_follows_its_rule():
    for claim in load_curve_test()["claims"]:
        for c in claim["comparisons"]:
            holds = c["interval"][1] < 0 if c["rule"] == "interval below zero" else c["difference"] < 0
            assert c["holds"] == holds and c["interval"][0] < c["difference"] < c["interval"][1]
        named = [c for c in claim["comparisons"] if c["rule"] == "interval below zero"]
        assert len(named) == 3
        whole = all(c["holds"] for c in claim["comparisons"])
        some = any(c["holds"] for c in named) and all(c["difference"] < 0 for c in claim["comparisons"])
        assert claim["outcome"] == ("supported" if whole else "partial" if some else "refuted")
        by_paper = all(c["interval_by_paper"][1] < 0 for c in named)
        assert claim["outcome_by_paper"] == ("supported" if by_paper else "not supported")
    main = load_curve_test()["claims"][0]
    assert main["coverage_rule"][0] <= main["coverage"] <= main["coverage_rule"][1]


def test_the_bounds_of_the_supported_claims_are_firm_but_for_one():
    rows = {(r["claim"], r["method"]): r for r in load_curve_test()["after_the_test"]["bounds_below_zero"]}
    assert len(rows) == 9
    for claim in load_curve_test()["claims"]:
        for c in claim["comparisons"][:3]:
            row = rows[claim["id"], c["method"]]
            assert (row["below_zero"]["mines"] == row["seeds"]) == c["holds"]
    loose = {k for k, r in rows.items() if 0 < r["below_zero"]["clusters"] < r["seeds"]}
    assert loose == {("predictive", "mean-of-measured-curves"),
                     ("size", "back-solved-rock-factor-measured-index")}


def test_the_fourth_practice_is_level_at_the_test_and_behind_where_the_method_was_chosen():
    fourth = load_curve_test()["after_the_test"]["fourth_practice"]
    for c in fourth["comparisons"]:
        assert c["interval"][0] < 0 < c["interval"][1] and c["interval_by_paper"][1] > 0, c["id"]
    assert fourth["where_the_method_was_chosen"]["interval"][1] < 0


def test_the_fourth_practice_is_ahead_at_the_quarries_that_sieved_their_fines():
    sieved = load_curve_test()["after_the_test"]["fourth_practice"]["at_sieved_quarries"]
    sites = sieved["by_site"]
    assert {s["site"] for s in sites} <= {b.site for b in load_fines_counted_sites()}
    assert len(sites) == sieved["sites"] == 4 and sum(s["blasts"] for s in sites) == sieved["blasts"] == 26
    for method, mean in sieved["crps"].items():
        assert np.mean([s["crps"][method] for s in sites]) == pytest.approx(mean, abs=2e-5), method
    lower = sum(s["crps"]["size-curve"] < s["crps"]["mean-rock-factor"] for s in sites)
    assert lower == sieved["lower_at"] == 1
    order = ("mean-rock-factor", "size-curve", "mean-of-measured-curves")
    assert sorted(sieved["crps"], key=sieved["crps"].get) == list(order)


def test_the_sites_and_the_groups_average_to_the_scores():
    doc = load_curve_test()
    assert len(doc["by_site"]) == 19
    for score in ("error", "crps"):
        for method in doc["by_site"][0][score]:
            mean = np.mean([s[score][method] for s in doc["by_site"]])
            assert mean == pytest.approx(doc[score][method]["curve"], abs=2e-5), (score, method)
    groups = {g["id"]: g for g in doc["after_the_test"]["groups"]}
    for halves in (("not-opened", "one-share-before"), ("design-printed", "design-filled")):
        a, b = (groups[i] for i in halves)
        assert a["sites"] + b["sites"] == 19
        for score in ("error", "crps"):
            for method, value in a[score].items():
                mean = (a["sites"] * value + b["sites"] * b[score][method]) / 19
                assert mean == pytest.approx(doc[score][method]["curve"], abs=2e-5), (halves, score, method)


def test_the_document_is_the_one_the_test_wrote():
    content = resources.files("blastfrag").joinpath("data/curve_test.json").read_bytes()
    assert hashlib.sha256(content.replace(b"\r\n", b"\n")).hexdigest() == DOCUMENT
