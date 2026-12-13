"""The kill criteria of the two proposed methods, declared as data and pinned by hash before any scored run.

Editing a criterion after seeing a result is the failure these tests guard. A change to the text or to a
threshold changes the digest and fails the hash test, which is the point: the new digest is then a
visible, reviewed edit, not a quiet one.
"""

from __future__ import annotations

import pytest

from blastfrag import criteria
from blastfrag.benchmark import KILL_CRITERION, KILL_MARGIN_OVER_NULL, KILL_ROW_SETS, SUPPORTS

# Pinned on 2026-12-06, before the first scored run of the pooled and residual arms.
POOLED_DIGEST = "7985d3a9ff3a8ab737a8b40147613d0869db408641efef9f5c3465dd3e0d9310"
RESIDUAL_DIGEST = "bd8c58ad1809a3deb118fb0da92e4ade752b55cf3e6dc4373a69807fb7b9fca1"


def test_the_pooled_criterion_has_not_been_edited_since_it_was_declared():
    assert criteria.digest(criteria.POOLED_KILL) == POOLED_DIGEST


def test_the_residual_criterion_has_not_been_edited_since_it_was_declared():
    assert criteria.digest(criteria.RESIDUAL_KILL) == RESIDUAL_DIGEST


def test_the_declared_thresholds_are_those_of_the_dossier():
    p = criteria.POOLED_KILL["data"]
    assert p["k0_score_margin_below_transfer"] == 0.02
    assert p["coverage_floor"] == 0.80 and p["coverage_level"] == 0.90
    assert p["k3_mae_log_improvement"] == 0.05 and p["k"] == 3
    r = criteria.RESIDUAL_KILL["data"]
    assert r["min_margin_over_best_family"] == 0.05
    assert tuple(r["row_sets"]) == ("all", "geometry")


def test_the_digest_depends_on_every_threshold():
    changed = {**criteria.POOLED_KILL, "data": {**criteria.POOLED_KILL["data"], "coverage_floor": 0.79}}
    assert criteria.digest(changed) != criteria.digest(criteria.POOLED_KILL)


def test_the_existing_criterion_is_data_beside_its_sentence():
    assert KILL_MARGIN_OVER_NULL == 0.10
    assert tuple(KILL_ROW_SETS) == tuple(SUPPORTS)
    assert f"{KILL_MARGIN_OVER_NULL:.2f}" in KILL_CRITERION


# -- the pooled verdict --------------------------------------------------------------------------


def _pooled(**kw):
    base = dict(
        k0_score=0.30,
        transfer_score=0.298,
        coverage_90=0.88,
        k3_median_site_mae=0.20,
        transfer_k0_median_site_mae=0.30,
    )
    return criteria.evaluate_pooled(**{**base, **kw})


def test_a_method_that_clears_every_clause_is_supported():
    v = _pooled()
    assert v["verdict"] == "supported" and not v["refuted_by_any_clause"]


def test_a_score_more_than_the_margin_below_the_transfer_arm_refutes():
    assert _pooled(k0_score=0.27)["verdict"] == "refuted"
    assert _pooled(k0_score=0.279)["verdict"] == "supported"  # 0.298 - 0.02 = 0.278 is the floor


def test_a_coverage_below_the_floor_refutes():
    assert _pooled(coverage_90=0.79)["verdict"] == "refuted"


def test_a_pass_at_k_zero_only_is_partial():
    v = _pooled(k3_median_site_mae=0.28)
    assert v["verdict"] == "partial" and v["refuted_by_any_clause"]


def test_the_k_three_clause_needs_the_full_improvement():
    assert _pooled(k3_median_site_mae=0.25)["verdict"] == "supported"
    assert _pooled(k3_median_site_mae=0.2501)["verdict"] == "partial"


# -- the residual verdict ------------------------------------------------------------------------


def _support(diff, interval):
    return {
        "score": 0.4,
        "best_family_score": 0.4 - diff,
        "best_family_arm": "kuznetsov-capped",
        "difference": diff,
        "interval_95": interval,
    }


def test_a_tie_with_the_family_is_refuted_and_named():
    v = criteria.evaluate_residual(
        {"all": _support(0.01, [-0.1, 0.12]), "geometry": _support(0.01, [-0.1, 0.12])}
    )
    assert v["verdict"] == "refuted"
    assert v["finding"] == "the within-site response is not learnable from ten sites"


def test_a_clear_margin_is_not_refuted():
    v = criteria.evaluate_residual(
        {"all": _support(0.09, [0.02, 0.15]), "geometry": _support(0.09, [0.02, 0.15])}
    )
    assert v["verdict"] == "not refuted" and v["finding"] is None


def test_a_verdict_that_differs_by_row_set_says_so():
    v = criteria.evaluate_residual(
        {"all": _support(0.09, [0.02, 0.15]), "geometry": _support(0.01, [-0.1, 0.12])}
    )
    assert v["verdict"] == "depends on the row set"


def test_a_margin_met_with_an_interval_through_zero_is_not_refuted():
    v = criteria.evaluate_residual(
        {"all": _support(0.06, [-0.05, 0.2]), "geometry": _support(0.06, [-0.05, 0.2])}
    )
    assert v["verdict"] == "not refuted"


def test_a_significantly_worse_arm_is_read_as_worse_not_as_a_tie():
    v = criteria.evaluate_residual(
        {"all": _support(-0.2, [-0.3, -0.1]), "geometry": _support(-0.2, [-0.3, -0.1])}
    )
    assert "worse" in v["supports"]["all"]["reading"]


def test_a_missing_row_set_is_reported_not_guessed():
    v = criteria.evaluate_residual({"all": None, "geometry": None})
    assert v["verdict"] == "not evaluated"


def test_the_two_clauses_are_declared_in_words():
    for c in (criteria.POOLED_KILL, criteria.RESIDUAL_KILL):
        assert "refuted" in c["text"] and len(c["text"]) > 200
        assert "classical" not in c["text"].lower()
    assert pytest is not None


# Pinned on 2026-12-08, after the exploration that found the shrunk anchor (the criterion says so).
ANCHOR_DIGEST = "31a760dd39f7ee44f33664e5ed0691ab4bbdb834bde3be6f9f166e3552f01112"


def test_the_anchor_criterion_is_pinned_and_says_it_was_declared_after_the_exploration():
    assert criteria.digest(criteria.ANCHOR_KILL) == ANCHOR_DIGEST
    data = criteria.ANCHOR_KILL["data"]
    assert data["declared_after_exploration"] is True
    assert "after that exploration" in criteria.ANCHOR_KILL["text"]
    assert data["comparators"] == {
        "shrunk-anchor": "kuznetsov-capped",
        "shrunk-anchor-transfer": "kuznetsov-transfer",
    }


def _anchor_row(difference: float, low: float, high: float) -> dict:
    return {
        "arm": "shrunk-anchor",
        "comparator": "kuznetsov-capped",
        "n_blasts_compared": 91,
        "score": 0.3 + difference,
        "comparator_score": 0.3,
        "difference": difference,
        "interval_90": [low, high],
    }


@pytest.mark.parametrize(
    ("difference", "low", "high", "expected"),
    [
        (0.12, 0.02, 0.30, "supported"),
        (0.12, -0.01, 0.30, "partial"),
        (0.05, 0.001, 0.1, "supported"),
        (0.04, 0.01, 0.1, "refuted"),
        (-0.1, -0.3, 0.1, "refuted"),
    ],
)
def test_the_anchor_verdict_follows_its_two_clauses(difference, low, high, expected):
    verdict = criteria.evaluate_anchor(_anchor_row(difference, low, high))
    assert verdict["verdict"] == expected
    assert verdict["criterion_digest"] == ANCHOR_DIGEST
    assert verdict["interval_90"] == [low, high]


CALIBRATION_DIGEST = "eaeed90a6513a71e475a95bcfd07dda81007cb1f0deb6be21088233f2cef9986"


def _curve(anchor: dict, comparator: dict) -> dict:
    return {"median_site_mae_log": {k: {"anchor": anchor[k], "comparator": comparator[k]} for k in anchor}}


def test_the_calibration_criterion_is_pinned_and_follows_its_three_clauses():
    assert criteria.digest(criteria.CALIBRATION_KILL) == CALIBRATION_DIGEST
    assert criteria.CALIBRATION_KILL["data"]["declared_after_exploration"] is True
    comp = {"1": 0.28, "2": 0.24, "3": 0.235, "5": 0.22}
    good = {"1": 0.22, "2": 0.20, "3": 0.19, "5": 0.18}
    assert criteria.evaluate_calibration(_curve(good, comp), 0.23)["verdict"] == "supported"
    assert criteria.evaluate_calibration(_curve(good, comp), 0.18)["verdict"] == "partial"
    assert criteria.evaluate_calibration(_curve(good, comp), None)["verdict"] == "partial"
    small = dict(good, **{"3": 0.21})
    assert criteria.evaluate_calibration(_curve(small, comp), 0.23)["verdict"] == "refuted"
    worse_at_one = dict(good, **{"1": 0.29})
    assert criteria.evaluate_calibration(_curve(worse_at_one, comp), 0.23)["verdict"] == "refuted"


# Pinned on 2026-12-12, after the exploration that found the scale-free anchor (the criterion says so).
SCALE_FREE_DIGEST = "037faf4be7be7d3312e550759edf0c9e72aa8a86caeb57c51801f7e62cfbb0d3"


def test_the_scale_free_criterion_is_pinned_and_says_it_was_declared_after_the_exploration():
    assert criteria.digest(criteria.SCALE_FREE_KILL) == SCALE_FREE_DIGEST
    data = criteria.SCALE_FREE_KILL["data"]
    assert data["declared_after_exploration"] is True
    assert data["row_set"] == "all" and data["score_margin"] == 0.05 and data["interval_level"] == 0.90
    assert "after that exploration" in criteria.SCALE_FREE_KILL["text"]


# Pinned on 2026-12-13, after the second exploration that found the shrunk anchor with an imputed diameter
# (the criterion says so). The digest was computed from the text and data by a snippet that reads the literal
# from criteria.py without importing it and hashes it with hashlib, before the code reproduced it.
IMPUTED_DIGEST = "3dd3d63a8a22c5afcd0df7e7d2c2ea24f93da0f4246f06fa4f070466e499ee4c"


def test_the_imputed_criterion_is_pinned_and_says_it_was_declared_after_the_exploration():
    assert criteria.digest(criteria.IMPUTED_KILL) == IMPUTED_DIGEST
    data = criteria.IMPUTED_KILL["data"]
    assert data["declared_after_exploration"] is True
    assert data["row_set"] == "all" and data["score_margin"] == 0.05 and data["interval_level"] == 0.90
    assert data["reference_arm"] == "scale-free-anchor" and data["runs"] == ["plain", "twin-excluded"]
    assert "after that exploration" in criteria.IMPUTED_KILL["text"]
    assert "an imputed diameter" in criteria.IMPUTED_KILL["text"]
