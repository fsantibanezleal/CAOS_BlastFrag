"""The mine hypotheses: parity with the research code, the shipped prior, conditioning, inputs, refusals."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import math
from importlib import resources
from pathlib import Path

import numpy as np
import pytest

from blastfrag.datasets import load_fines_counted_sites, load_training_corpus
from blastfrag.minehypotheses import (
    DEPOSITS,
    FACTORS,
    FINES_COUNTED,
    LEVELS,
    LIKE_DESIGNS,
    NOMINAL_DIAMETER_MM,
    PHOTOGRAPHS,
    SCATTERS,
    SHARED,
    STRENGTHS,
    Mine,
    MineHypotheses,
    MinePrior,
    blast_from_dimensions,
    design_term,
    learn_mine_prior,
    load_mine_hypotheses_test,
    load_mine_prior,
    measurement_class,
)
from blastfrag.types import Blast

PARITY = json.loads((Path(__file__).parent / "data" / "mine_hypotheses_parity.json").read_text("utf-8"))
PRIOR_SHA256 = "ca8bb5216bd77b6499eed33a0a56247343e28db06ea04c829887b32448976657"


def _with(blast: Blast, **meta) -> Blast:
    return dataclasses.replace(blast, meta={**blast.meta, **meta})


@pytest.fixture(scope="module")
def mines() -> dict[str, Mine]:
    """The sites the package ships, with what each works and its country."""
    blasts: dict[str, list[Blast]] = {}
    for b in load_training_corpus() + load_fines_counted_sites():
        blasts.setdefault(b.site, []).append(b)
    return {s: Mine(s, tuple(bs), *PARITY["mines"][s]) for s, bs in blasts.items()}


@pytest.fixture(scope="module")
def learned(mines) -> MinePrior:
    return learn_mine_prior([m for m in mines.values() if m.name != PARITY["held_out"]])


@pytest.fixture(scope="module")
def shipped() -> MineHypotheses:
    return MineHypotheses()


def _plan(q: float = 0.5, x50: float | None = None, **more) -> Blast:
    return blast_from_dimensions("plan", burden_m=3.0, spacing_m=3.5, bench_height_m=10.0,
                                 powder_factor_kg_m3=q, hole_diameter_mm=89.0, stemming_m=2.5, x50_m=x50,
                                 **more)


# -- the method is the tested one ----------------------------------------------------------------


def test_the_learner_agrees_with_the_research_code(learned):
    for mine, reference in zip(learned.weights, PARITY["weights"]):
        assert mine == pytest.approx(reference, abs=1e-10)
    assert learned.groups == tuple(map(tuple, PARITY["groups"]))
    assert learned.coefficients == pytest.approx(PARITY["coefficients"], abs=1e-9)
    assert learned.spreads == pytest.approx(PARITY["spreads"], abs=1e-10)


def test_the_predictions_agree_with_the_research_code(learned, mines):
    mine = mines[PARITY["held_out"]]
    for case in PARITY["predictions"]:
        k = case["measured"]
        out = MineHypotheses(learned).predict(mine.blasts[k:], mine.blasts[:k], deposit=mine.deposit,
                                              country=mine.country)
        d = [p.distribution for p in out]
        sd = [math.sqrt(f.weights @ (f.sds**2 + f.means**2) - f.mean() ** 2) for f in d]
        assert [f.mean() for f in d] == pytest.approx(case["mean"], abs=1e-9)
        assert sd == pytest.approx(case["sd"], abs=1e-9)
        assert [p.x50_m for p in out] == pytest.approx(np.exp(case["mean"]), rel=1e-9)


# -- the shipped prior ---------------------------------------------------------------------------


def test_the_shipped_prior_is_the_released_file_and_holds_no_blast():
    path = resources.files("blastfrag") / "data" / "mine_hypotheses_prior.json"
    text = path.read_text(encoding="utf-8")
    assert hashlib.sha256(text.replace("\r\n", "\n").encode()).hexdigest() == PRIOR_SHA256
    doc = json.loads(text)
    assert set(doc) == {"schema", "levels", "strengths", "like_designs", "scatters", "weights", "shared",
                        "groups", "coefficients", "covariance_upper", "spreads", "kz_mean", "ln_mean",
                        "ln_sd", "meta"}
    meta = doc["meta"]
    assert (meta["n_mines"], meta["n_blasts"], meta["n_sources"]) == (139, 1058, 100)
    assert sum(meta["mines_by_deposit"].values()) == sum(meta["mines_by_country"].values()) == 139


def test_the_shipped_prior_is_a_distribution():
    prior = load_mine_prior()
    assert [len(w) for w in prior.weights] == [len(LEVELS), len(STRENGTHS), len(LIKE_DESIGNS), len(SCATTERS)]
    assert all(w.min() > 0 and w.sum() == pytest.approx(1.0, abs=1e-8) for w in prior.weights)
    assert len(prior.coefficients) == len(SHARED) + len(prior.groups)
    assert np.linalg.eigvalsh(prior.covariance).min() > 0


def test_a_prior_survives_its_document(learned):
    back = MinePrior.from_dict(json.loads(json.dumps(learned.to_dict(), allow_nan=False)))
    ours = MineHypotheses(learned).predict([_plan()], [_plan(0.4, 0.3)])[0]
    theirs = MineHypotheses(back).predict([_plan()], [_plan(0.4, 0.3)])[0]
    assert theirs.x50_m == pytest.approx(ours.x50_m, rel=1e-8)
    assert theirs.interval_90_m == pytest.approx(ours.interval_90_m, rel=1e-7)


@pytest.mark.parametrize("change", [{"schema": "another"}, {"levels": [1.0]}, {"shared": ["mean"]}])
def test_a_document_of_other_hypotheses_is_refused(learned, change):
    with pytest.raises(ValueError, match="mine-prior/v1"):
        MinePrior.from_dict({**learned.to_dict(), **change})


# -- the declared test, as data ------------------------------------------------------------------


def test_the_outcomes_of_the_declared_test_are_the_published_ones():
    doc = load_mine_hypotheses_test()
    outcomes = {q["id"]: (q["sites"], q["outcome"], q["outcome_by_paper"]) for q in doc["questions"]}
    assert outcomes == {
        "predictive": (25, "supported", "supported"),
        "none": (37, "supported", "refuted"),
        "few": (25, "refuted", "partial"),
        "many": (14, "refuted", "partial"),
    }
    doc["questions"].clear()
    assert load_mine_hypotheses_test()["questions"]  # a caller cannot change what the next one reads


def test_every_comparison_of_the_test_follows_its_rule():
    for q in load_mine_hypotheses_test()["questions"]:
        for c in q["comparisons"]:
            bound = {"interval below zero": c["interval"][1] < 0, "mean below zero": c["difference"] < 0,
                     "interval below 0.02": c["interval"][1] < 0.02}[c["rule"]]
            assert c["holds"] == bound, (q["id"], c["method"])
            assert c["interval"][0] <= c["difference"] <= c["interval"][1]
        assert (q["outcome"] == "supported") == all(c["holds"] for c in q["comparisons"])


def test_the_sites_of_the_test_average_to_its_errors():
    doc = load_mine_hypotheses_test()
    scored = [s for s in doc["by_site"] if s["size"] == 50]
    assert len(scored) == doc["declared"]["test"]["sites"] == doc["sites"][0] == 37
    assert sum(s["blasts"] for s in scored) == doc["declared"]["test"]["blasts"]
    mean = np.mean([s["nothing_measured"] for s in scored])
    assert mean == pytest.approx(doc["errors"]["mine-hypotheses"][0], abs=1e-3)
    for name in ("mine-hypotheses", "mean-of-measured", "back-solved-rock-factor"):
        after = [s["after_1"][name] for s in scored if "after_1" in s]
        assert np.mean(after) == pytest.approx(doc["errors"][name][1], abs=1e-3)


# -- what measured blasts do ---------------------------------------------------------------------


def test_the_answer_holds_a_point_an_interval_and_a_distribution(shipped):
    p = shipped.predict([_plan()], [_plan(0.4, 0.3)], deposit="carbonate", country="Turkey")[0]
    low, high = p.interval_90_m
    assert low < p.x50_m < high
    assert p.distribution.mean() == pytest.approx(math.log(p.x50_m), abs=1e-12)
    below = [p.distribution.cdf(math.log(v)) for v in (low, high)]
    assert below == pytest.approx([0.05, 0.95], abs=1e-6)
    assert p.detail == {"n_measured": 1, "deposit": "carbonate", "country": "Turkey", "country_seen": True}


def test_measured_blasts_narrow_the_interval_and_move_the_point_to_them(shipped):
    known = [_plan(0.5, x) for x in (0.60, 0.62, 0.58, 0.61, 0.59)]
    width, distance = [], []
    for k in (0, 1, 3, 5):
        p = shipped.predict([_plan()], known[:k], deposit="carbonate", country="Turkey")[0]
        width.append(math.log(p.interval_90_m[1] / p.interval_90_m[0]))
        distance.append(abs(math.log(p.x50_m / 0.60)))
    assert width == sorted(width, reverse=True) and width[-1] < 0.5 * width[0]
    assert distance == sorted(distance, reverse=True) and distance[-1] < 0.05


def test_a_quiet_mine_and_a_scattered_one_get_different_intervals(shipped):
    quiet = [_plan(0.5, x) for x in (0.30, 0.31, 0.29, 0.30)]
    wild = [_plan(0.5, x) for x in (0.15, 0.62, 0.20, 0.48)]
    a, b = (shipped.predict([_plan()], known)[0].interval_90_m for known in (quiet, wild))
    assert math.log(a[1] / a[0]) < 0.6 * math.log(b[1] / b[0])
    small, large = (np.dot(shipped.beliefs(known)["scatter"], SCATTERS) for known in (quiet, wild))
    assert small < np.dot(shipped.beliefs()["scatter"], SCATTERS) < large


def test_a_mine_that_follows_its_design_is_allowed_to(shipped):
    q = (0.3, 0.45, 0.65, 0.95)
    middle = design_term(_plan(0.5))
    follows = [_plan(v, 0.4 * math.exp(1.2 * (design_term(_plan(v)) - middle))) for v in q]
    flat = [_plan(v, x) for v, x in zip(q, (0.40, 0.41, 0.39, 0.40))]

    def fall(known):
        coarse, fine = shipped.predict([_plan(0.3), _plan(0.95)], known)
        return math.log(coarse.x50_m / fine.x50_m)
    assert fall(follows) > 0.7 > 0.2 > fall(flat)


def test_beliefs_are_weights_over_the_four_tables(shipped):
    for known in ((), [_plan(0.5, 0.3)]):
        beliefs = shipped.beliefs(known)
        assert tuple(beliefs) == FACTORS
        assert all(sum(w) == pytest.approx(1.0, abs=1e-9) for w in beliefs.values())
    prior = load_mine_prior()
    assert shipped.beliefs()["level"] == pytest.approx(prior.weights[0], abs=1e-9)


def test_the_order_of_the_measured_blasts_and_the_company_of_a_blast_do_not_matter(shipped):
    known = [_plan(0.4, 0.5), _plan(0.5, 0.35), _plan(0.7, 0.3)]
    a = shipped.predict([_plan(0.6), _plan(0.8)], known, country="Peru")
    b = shipped.predict([_plan(0.8)], known[::-1], country="Peru")[0]
    assert a[1].x50_m == pytest.approx(b.x50_m, rel=1e-10)
    assert a[1].interval_90_m == pytest.approx(b.interval_90_m, rel=1e-8)


def test_no_size_of_a_predicted_blast_is_read(shipped):
    a, b = (shipped.predict([_plan(0.5, x)], [_plan(0.4, 0.3)])[0] for x in (None, 5.0))
    assert a.x50_m == b.x50_m and a.interval_90_m == b.interval_90_m


# -- the two facts -------------------------------------------------------------------------------


def test_the_two_facts_move_the_level_when_nothing_is_measured(shipped):
    peru = shipped.predict([_plan()], deposit="altered", country="Peru")[0]
    spain = shipped.predict([_plan()], deposit="crystalline", country="Spain")[0]
    assert peru.x50_m < 0.6 * spain.x50_m


def test_a_country_nobody_has_seen_adds_its_spread_and_moves_nothing(shipped):
    prior = shipped.prior
    none, unseen = (shipped.predict([_plan()], country=c)[0] for c in (None, "Atlantis"))
    assert none.x50_m == unseen.x50_m and none.interval_90_m == unseen.interval_90_m
    assert not unseen.detail["country_seen"]
    assert prior.unseen_variance(None, "Atlantis") == prior.spreads["country"] ** 2
    assert prior.unseen_variance("iron", "Peru") == 0.0


def test_every_deposit_family_is_in_the_shipped_prior():
    assert {name for kind, name in load_mine_prior().groups if kind == "deposit"} == set(DEPOSITS)


# -- inputs --------------------------------------------------------------------------------------


def _ratios(b_over_d: float) -> Blast:
    return Blast("r", "", S_over_B=1.2, H_over_B=3.0, B_over_D=b_over_d, T_over_B=0.8, Pf_kg_m3=0.5, XB_m=1.0,
                 E_GPa=40.0)


def test_the_design_term_is_kuznetsovs_and_falls_back_to_the_nominal_diameter():
    first = -0.8 * math.log(0.5)
    assert design_term(_plan(0.5)) == pytest.approx(first + math.log(0.5 * 3.0 * 3.5 * 10.0) / 6.0, abs=1e-12)
    burden = 30.0 * NOMINAL_DIAMETER_MM / 1000.0
    expected = first + math.log(0.5 * 1.2 * 3.0 * burden**3) / 6.0
    assert design_term(_ratios(30.0)) == pytest.approx(expected, abs=1e-12)


def test_an_input_the_blast_names_as_imputed_is_unknown(shipped):
    given = _plan(in_situ_block_m=2.5, E_GPa=70.0)
    left_out = _plan()
    named = _with(given, imputed=("XB_m", "E_GPa"))
    a, b, c = shipped.predict([given, left_out, named], [_plan(0.4, 0.3)])
    assert b.x50_m == pytest.approx(c.x50_m, rel=1e-12)
    assert abs(math.log(a.x50_m / b.x50_m)) > 0.01


def test_the_way_of_measuring_moves_the_level(shipped, mines):
    photo, fines = shipped.predict([_plan(), _plan(size_class=FINES_COUNTED)])
    assert fines.x50_m < photo.x50_m
    assert measurement_class(mines["Enusa"].blasts[0]) == PHOTOGRAPHS
    assert measurement_class(mines["Vandle"].blasts[0]) == FINES_COUNTED
    with pytest.raises(ValueError, match="size_class"):
        measurement_class(_plan(size_class="sieve"))


def test_what_is_refused(shipped, mines):
    with pytest.raises(ValueError, match="deposit"):
        shipped.predict([_plan()], deposit="copper")
    with pytest.raises(ValueError, match="measured blast needs its size"):
        shipped.predict([_plan()], [_plan()])
    with pytest.raises(ValueError, match="one mine at a time"):
        shipped.predict([mines["Enusa"].blasts[0], mines["Vandle"].blasts[0]])
    with pytest.raises(ValueError, match="powder_factor_kg_m3"):
        _plan(0.0)
    with pytest.raises(ValueError, match="a burden"):
        shipped.predict([_ratios(math.nan)])
    assert shipped.predict([], [_plan(0.5, 0.3)]) == []


def test_a_size_outside_the_plausible_range_is_an_abstention(shipped):
    known = [_plan(0.5, 60.0), _plan(0.5, 61.0), _plan(0.5, 60.5)]
    p = shipped.predict([_plan()], known)[0]
    assert p.abstained and "plausible" in p.abstain_reason and p.interval_90_m is None


def test_the_learner_refuses_what_it_cannot_learn_from(mines):
    two = list(mines.values())[:2]
    with pytest.raises(ValueError, match="three mines"):
        learn_mine_prior(two)
    with pytest.raises(ValueError, match="name of its own"):
        learn_mine_prior([*two, two[0]])
    with pytest.raises(ValueError, match="deposit"):
        learn_mine_prior([*two, dataclasses.replace(two[0], name="x", deposit="gold")])
