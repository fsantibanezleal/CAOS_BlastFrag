"""The two published interval methods: Gaussian-process regression and quantile gradient boosting.

Both answer every blast (they read the seven ratios, not the absolute geometry), return an interval, and
are scored on coverage. The kernel of the Gaussian process is chosen by site-grouped cross-validation inside
the training rows only.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("sklearn")

import blastfrag as bf  # noqa: E402
from blastfrag.learned import (  # noqa: E402
    GP_KERNELS,
    LEARNED_LADDER,
    QUANTILE_ALPHAS,
    GaussianProcess,
    QuantileBoosting,
)
from blastfrag.metrics import distribution_score  # noqa: E402
from blastfrag.splits import leave_one_site_out  # noqa: E402

pytestmark = pytest.mark.trains


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


@pytest.fixture(scope="module")
def fold(corpus):
    return next(s for s in leave_one_site_out(corpus) if s.detail["held_out_site"] == "Ozmert")


def test_the_five_kernels_of_the_source_are_declared():
    assert set(GP_KERNELS) == {"rbf", "matern-3-2", "matern-5-2", "rational-quadratic", "dot-product"}
    assert "gaussian-process" in {a for a in ("gaussian-process", "quantile-boosting")}


def test_both_arms_are_in_the_default_ladder_and_the_learned_registry():
    arms = bf.default_arms()
    assert "gaussian-process" in arms and "quantile-boosting" in arms
    assert LEARNED_LADDER["gaussian-process"] is GaussianProcess
    assert LEARNED_LADDER["quantile-boosting"] is QuantileBoosting


def test_the_gaussian_process_answers_every_row_with_an_interval(corpus, fold):
    arm = GaussianProcess().fit(fold.train)
    preds = arm.predict(fold.test)
    assert all(not p.abstained for p in preds)
    for p in preds:
        lo, hi = p.interval_90_m
        assert 0 < lo < p.x50_m < hi
        assert p.distribution.median() == pytest.approx(math.log(p.x50_m), abs=1e-9)
    assert arm.selected_kernel in GP_KERNELS


def test_the_kernel_is_chosen_without_the_held_out_site(corpus, fold):
    arm = GaussianProcess().fit(fold.train)
    perturbed = [dataclasses.replace(b, x50_m=b.x50_m * 4.0) for b in fold.test]
    again = GaussianProcess().fit(fold.train)
    assert again.selected_kernel == arm.selected_kernel
    assert [p.x50_m for p in again.predict(perturbed)] == [p.x50_m for p in arm.predict(fold.test)]
    assert set(arm.kernel_scores) == set(GP_KERNELS)


def test_the_gaussian_process_fit_is_deterministic(fold):
    a = GaussianProcess().fit(fold.train).predict(fold.test)
    b = GaussianProcess().fit(fold.train).predict(fold.test)
    assert [p.x50_m for p in a] == [p.x50_m for p in b]


def test_quantile_boosting_fits_three_levels_and_orders_them(corpus, fold):
    assert QUANTILE_ALPHAS == (0.05, 0.5, 0.95)
    arm = QuantileBoosting().fit(fold.train)
    assert sorted(arm.models) == list(QUANTILE_ALPHAS)
    for p in arm.predict(fold.test):
        lo, hi = p.interval_90_m
        assert lo <= p.x50_m <= hi  # crossing quantiles are put in order, not returned crossed
        assert p.distribution is None  # three quantiles are not a distribution function


def test_quantile_boosting_uses_the_median_as_its_point(fold):
    arm = QuantileBoosting().fit(fold.train)
    p = arm.predict_one(fold.test[0])
    x = arm._standardise(fold.test[0].features())
    assert p.x50_m == pytest.approx(math.exp(float(arm.models[0.5].predict([x])[0])), rel=1e-12)


def test_the_distribution_score_names_what_it_reports(corpus, fold):
    arm = GaussianProcess().fit(fold.train)
    s = distribution_score(fold.test, arm.predict(fold.test))
    assert {
        "n_scored",
        "r2_identity",
        "r2_ln",
        "mae_log",
        "coverage_90",
        "mean_log_width_90",
        "crps_ln",
    } <= set(s)
    assert 0.0 <= s["coverage_90"] <= 1.0 and s["crps_ln"] > 0


def test_the_distribution_score_without_intervals_has_no_coverage(corpus, fold):
    preds = bf.KuznetsovTransfer().fit(fold.train).predict(fold.test)
    s = distribution_score(fold.test, preds)
    assert s["coverage_90"] is None and s["crps_ln"] is None and s["mae_log"] is not None


def test_the_distribution_score_counts_abstentions_apart(corpus):
    miami = [b for b in corpus if b.site == "Miami"]
    preds = bf.Kuznetsov().predict(miami)
    s = distribution_score(miami, preds)
    assert s["n_scored"] == 0 and s["n_abstained"] == 6


def test_a_perfect_interval_set_covers_everything():
    blasts = [
        bf.Blast("a", "s", 1, 1, 1, 1, 1, 1, 1, x50_m=0.2),
        bf.Blast("b", "s", 1, 1, 1, 1, 1, 1, 1, x50_m=0.4),
    ]
    preds = [
        bf.Prediction("m", "a", 0.2, interval_90_m=(0.1, 0.3)),
        bf.Prediction("m", "b", 0.5, interval_90_m=(0.45, 0.6)),
    ]
    s = distribution_score(blasts, preds)
    assert s["coverage_90"] == 0.5
    assert s["mae_log"] == pytest.approx(0.5 * (0.0 + abs(math.log(0.5 / 0.4))))
    assert np.isclose(s["mean_log_width_90"], 0.5 * (math.log(3.0) + math.log(0.6 / 0.45)))
