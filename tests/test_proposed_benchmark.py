"""The benchmark with the proposed methods: schema 3.1, the verdicts, the twin sensitivity and what must not
move.

Runs the sweep once with few draws (the grouped protocol that carries every verdict does not depend on the
draw count) and holds what it returns to the contracts of 0.5.0.
"""

from __future__ import annotations

import json

import pytest

import blastfrag as bf
from blastfrag import criteria
from blastfrag.benchmark import (
    BENCHMARK_SCHEMA,
    KILL_CRITERION_DATA,
    KILL_MARGIN_OVER_NULL,
    KILL_ROW_SETS,
    default_arms,
    run_benchmark,
)
from blastfrag.splits import TWIN_SITES, leave_one_site_out_twin_excluded
from blastfrag.types import SizeDistribution

pytest.importorskip("sklearn")
pytest.importorskip("xgboost")

NEW_ARMS = ("pooled-rock-factor", "site-centred-residual", "gaussian-process", "quantile-boosting")


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


@pytest.fixture(scope="module")
def result(corpus):
    return run_benchmark(corpus, default_arms(), seed=0, n_repeats=3, n_boot=60, k_shot_draws=2)


def test_the_new_arms_are_in_the_default_ladder_after_every_earlier_arm():
    names = list(default_arms())
    for arm in NEW_ARMS:
        assert arm in names
    assert names[-5:] == [
        "site-centred-residual", "shrunk-anchor", "shrunk-anchor-transfer", "scale-free-anchor",
        "shrunk-anchor-imputed",
    ]
    assert names[-6] == "pooled-rock-factor"
    assert names.index("stacking") < names.index("gaussian-process") < names.index("quantile-boosting")


def test_every_protocol_scores_every_new_arm(result):
    for protocol in result.protocols:
        assert set(NEW_ARMS) <= set(protocol.by_arm())


def test_the_schema_moves_additively_and_a_v3_reader_still_reads_it(result):
    document = json.loads(json.dumps(result.to_document(), allow_nan=False))
    assert document["schema"] == BENCHMARK_SCHEMA == "blastfrag.benchmark/v3.1"
    # what a v3 reader reads: the verdict's declared keys, the digest, the repeats, and arm by protocol
    for key in ("dataset_digest", "n_repeats", "verdict", "provenance", "protocols"):
        assert key in document
    assert {"supports", "outcome"} <= set(document["verdict"])
    for support in KILL_ROW_SETS:
        assert "n_blasts" in document["verdict"]["supports"][support]
    grouped = document["protocols"]["leave-one-site-out"]["arms"]["kuznetsov-transfer"]
    assert "score" in grouped and "r2_identity" in grouped["score"]
    assert "supports" in grouped["detail"]
    # the new fields are additions, not replacements
    assert "extensions" in document and "proposed_methods" in document["verdict"]


def test_the_kill_criterion_is_also_data():
    assert KILL_CRITERION_DATA["margin_over_null"] == KILL_MARGIN_OVER_NULL == 0.10
    assert list(KILL_CRITERION_DATA["row_sets"]) == list(KILL_ROW_SETS) == ["all", "geometry"]
    assert "0.10" in bf.KILL_CRITERION


def test_each_proposed_method_gets_a_computed_verdict_with_the_digest_of_its_criterion(result):
    proposed = result.verdict["proposed_methods"]
    pooled, residual = proposed["pooled-rock-factor"], proposed["site-centred-residual"]
    assert pooled["criterion_digest"] == criteria.digest(criteria.POOLED_KILL)
    assert residual["criterion_digest"] == criteria.digest(criteria.RESIDUAL_KILL)
    assert pooled["verdict"] in criteria.POOLED_KILL["data"]["verdicts"]
    assert residual["verdict"] in criteria.RESIDUAL_KILL["data"]["verdicts"]
    assert pooled["statement"] and residual["statement"]


def test_each_shrunk_anchor_arm_is_judged_against_its_declared_comparator(result):
    proposed = result.verdict["proposed_methods"]
    comparison = result.extensions["shrunk_anchor"]["comparison"]
    for arm, comparator in criteria.ANCHOR_KILL["data"]["comparators"].items():
        verdict = proposed[arm]
        assert verdict["criterion_digest"] == criteria.digest(criteria.ANCHOR_KILL)
        assert verdict["comparator"] == comparator
        assert verdict["verdict"] in ("supported", "partial", "refuted")
        assert verdict["n_blasts_compared"] == 91
        low, high = verdict["interval_90"]
        assert low <= verdict["difference"] <= high
        assert verdict["statement"].startswith(bf.benchmark.ANCHOR_NAMES[arm])
        assert comparison[arm]["score"] == verdict["score"]
        assert "w" in result.extensions["shrunk_anchor"]["full_corpus_fit"][arm]
    # The leave-one-site-out scores do not depend on the draw count: the reproduction of the exploration.
    assert abs(proposed["shrunk-anchor"]["score"] - 0.481) < 0.002
    assert abs(proposed["shrunk-anchor"]["comparator_score"] - 0.352) < 0.002
    assert abs(proposed["shrunk-anchor-transfer"]["score"] - 0.361) < 0.002
    assert abs(proposed["shrunk-anchor-transfer"]["comparator_score"] - 0.298) < 0.002


def test_the_calibration_by_revealed_blasts_gets_its_verdict(result):
    verdict = result.verdict["proposed_methods"]["shrunk-anchor-calibration"]
    assert verdict["criterion_digest"] == criteria.digest(criteria.CALIBRATION_KILL)
    assert verdict["verdict"] in ("supported", "partial", "refuted")
    assert verdict["statement"].startswith("The calibration of the shrunk anchor")
    curve = result.extensions["shrunk_anchor"]["k_shot"]["shrunk-anchor-transfer"]
    assert curve["ks"] == [0, 1, 2, 3, 5]


def test_the_outcome_sentence_does_not_use_the_internal_tier_name(result):
    assert "classical" not in result.verdict["outcome"].lower()


def test_the_extensions_carry_the_curve_the_sweep_the_check_and_the_twin_run(result):
    pooled = result.extensions["pooled_rock_factor"]
    assert pooled["k_shot"]["ks"] == [0, 1, 2, 3, 5]
    assert [row["s_tau"] for row in pooled["prior_sensitivity"]] == [0.25, 0.5, 1.0, 2.0]
    sites = {row["site"] for row in pooled["posterior_predictive_check"]}
    assert "Murgul" in sites
    residual = result.extensions["site_centred_residual"]
    assert len(residual["search"]) <= 12
    assert set(residual["partial_dependence"]) == {
        "S_over_B",
        "H_over_B",
        "B_over_D",
        "T_over_B",
        "Pf_kg_m3",
        "XB_m",
    }
    twin = result.extensions["twin_excluded"]
    assert set(twin["arms"]) == {
        "kuznetsov-transfer",
        "pooled-rock-factor",
        "site-centred-residual",
        "shrunk-anchor",
        "shrunk-anchor-transfer",
        "scale-free-anchor",
        "shrunk-anchor-imputed",
    }
    assert twin["twins"] == TWIN_SITES


def test_miami_abstains_in_both_proposed_arms(result):
    detail = result.by_protocol()["leave-one-site-out"].by_arm()
    for arm in ("pooled-rock-factor", "site-centred-residual"):
        per_site = detail[arm].detail["per_site"]
        assert per_site["Miami"]["n_scored"] == 0 and per_site["Miami"]["n_blasts"] > 0
        assert per_site["Miami"]["abstain_reason"]


def test_the_extensions_can_be_switched_off_for_a_fast_run(corpus):
    arms = {
        k: v
        for k, v in default_arms(include_learned=False).items()
        if k in ("kuznetsov", "pooled-rock-factor")
    }
    fast = run_benchmark(corpus, arms, seed=0, n_repeats=2, n_boot=0, extensions=False)
    assert fast.extensions == {}
    assert fast.verdict["proposed_methods"]["pooled-rock-factor"]["verdict"] == "not evaluated"


def test_the_document_is_deterministic(corpus):
    arms = {
        k: v
        for k, v in default_arms(include_learned=False).items()
        if k in ("kuznetsov", "kuznetsov-transfer", "pooled-rock-factor")
    }
    docs = [
        json.dumps(
            run_benchmark(corpus, arms, seed=0, n_repeats=2, n_boot=20, k_shot_draws=1).to_document(),
            sort_keys=True,
            allow_nan=False,
        )
        for _ in range(2)
    ]
    assert docs[0] == docs[1]


# ---------------------------------------------------------------------------------------------
# The twin-excluded sensitivity split
# ---------------------------------------------------------------------------------------------


def test_the_twin_is_removed_from_training_when_either_reocin_is_held_out(corpus):
    folds = {s.detail["held_out_site"]: s for s in leave_one_site_out_twin_excluded(corpus)}
    for held, twin in TWIN_SITES.items():
        assert twin not in {b.site for b in folds[held].train}
        assert {b.site for b in folds[held].test} == {held}
        assert folds[held].protocol == f"leave-out-{held}-twin-excluded"
    assert "Reocin" in {b.site for b in folds["Murgul"].train}


# ---------------------------------------------------------------------------------------------
# percentile_m (BL-056)
# ---------------------------------------------------------------------------------------------


def test_a_fraction_beyond_the_grid_is_flagged_and_strict_mode_refuses_it():
    low = SizeDistribution(method="m", sizes_m=(0.01, 0.1, 1.0), passing=(0.1, 0.4, 0.6), x50_m=0.5)
    assert not low.reaches(0.8)
    assert low.percentile_m(0.8) == 1.0  # the cap, as before
    with pytest.raises(ValueError, match="beyond the grid"):
        low.percentile_m(0.8, strict=True)
    assert low.reaches(0.5) and low.percentile_m(0.5, strict=True) < 1.0


def test_the_published_learned_criterion_never_judges_a_proposed_method(result):
    """The proposed methods have their own criteria; the criterion on the published learned predictors keeps
    its published arm set, so its best arm and its protocol gap are never taken from a method of this
    package."""
    from blastfrag.benchmark import PROPOSED_ARMS

    verdict = result.verdict
    assert verdict["best_learned_arm"] not in PROPOSED_ARMS
    for support in verdict["supports"].values():
        if support is not None:
            assert support["best_learned_arm"] not in PROPOSED_ARMS


def test_the_document_holds_no_non_finite_number(corpus):
    """A constant predictor has no correlation (its Pearson r is undefined); the document writes null there,
    so it dumps as strict JSON, as the product's bake requires."""
    import json

    document = run_benchmark(
        corpus,
        {k: v for k, v in default_arms().items() if k in ("null", "kuznetsov")},
        seed=0,
        n_repeats=2,
        n_boot=20,
        extensions=False,
    ).to_document()
    json.dumps(document, allow_nan=False)
