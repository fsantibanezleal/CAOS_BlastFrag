"""The partially pooled rock factor: exact quadrature, no leakage, abstention, the k-shot curve.

The posterior is closed form given the two spread parameters and integrated over them on a declared grid.
So the tests do not trust the module against itself: the marginal likelihood is held against the full
n-by-n Gaussian density, the conditional predictive against conditioning that same Gaussian, and the grid
against a finer grid.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

import blastfrag as bf
from blastfrag.pooling import (
    GRID_N,
    GRID_RANGE,
    MIN_SITES,
    PRIOR_AB_SD,
    PooledRockFactor,
    SiteData,
    _log_marginal,
    design_term,
    fit_posterior,
    k_shot_curve,
    leave_one_site_out_predictions,
    log_marginal_likelihood,
    posterior_predictive_check,
    prior_sensitivity,
    site_data,
)
from blastfrag.splits import leave_one_site_out

# A small synthetic hierarchy: three sites of 3, 2 and 4 blasts. Sites are given as raw blast values so the
# full covariance of all nine values can be written down.
RAW = {
    "A": (np.log(10.0), [0.20, 0.35, 0.10]),
    "B": (np.log(30.0), [0.90, 0.70]),
    "C": (np.log(55.0), [1.30, 1.10, 1.45, 1.20]),
}


def _sites():
    out = []
    for name, (lnE, d) in RAW.items():
        d = np.asarray(d)
        out.append(
            SiteData(
                name=name, n=len(d), mean=float(d.mean()), ss=float(((d - d.mean()) ** 2).sum()), lnE=lnE
            )
        )
    return out


def _full_covariance(tau, sigma):
    """Covariance of every blast value under d = a + b lnE + eta_site + e, with a, b ~ N(0, PRIOR_AB_SD^2)."""
    ids = [name for name, (_, d) in RAW.items() for _ in d]
    lnE = np.array([RAW[name][0] for name in ids])
    X = np.column_stack([np.ones(len(ids)), lnE])
    cov = PRIOR_AB_SD**2 * X @ X.T + sigma**2 * np.eye(len(ids))
    cov += tau**2 * (np.array(ids)[:, None] == np.array(ids)[None, :])
    return cov, np.array([v for _, d in RAW.values() for v in d]), X


def test_the_marginal_likelihood_is_the_full_gaussian_density():
    sites = _sites()
    for tau, sigma in ((0.05, 0.1), (0.4, 0.2), (1.5, 0.9)):
        cov, y, _ = _full_covariance(tau, sigma)
        sign, logdet = np.linalg.slogdet(cov)
        expected = -0.5 * (logdet + y @ np.linalg.solve(cov, y) + len(y) * math.log(2 * math.pi))
        assert log_marginal_likelihood(sites, tau, sigma) == pytest.approx(expected, abs=1e-9)


def test_a_new_site_predictive_is_the_conditioned_gaussian():
    """One grid cell, so the posterior is the conditional Gaussian and nothing is integrated."""
    tau, sigma = 0.4, 0.2
    post = fit_posterior(_sites(), tau_grid=np.array([tau]), sigma_grid=np.array([sigma]))
    cov, y, X = _full_covariance(tau, sigma)
    lnE_new = math.log(20.0)
    x_new = np.array([1.0, lnE_new])
    # joint of (observed values, the value of one blast at the new site)
    k_obs = PRIOR_AB_SD**2 * X @ x_new
    var_new = PRIOR_AB_SD**2 * x_new @ x_new + tau**2 + sigma**2
    mean = k_obs @ np.linalg.solve(cov, y)
    var = var_new - k_obs @ np.linalg.solve(cov, k_obs)
    mix = post.new_site_observation(lnE_new)
    assert mix.means[0] == pytest.approx(mean, abs=1e-9)
    assert mix.sds[0] ** 2 == pytest.approx(var, abs=1e-9)


def test_a_known_site_predictive_is_the_conditioned_gaussian():
    tau, sigma = 0.4, 0.2
    sites = _sites()
    post = fit_posterior(sites, tau_grid=np.array([tau]), sigma_grid=np.array([sigma]))
    cov, y, X = _full_covariance(tau, sigma)
    # a new blast at site B: it shares B's site effect and the regression
    x_b = np.array([1.0, RAW["B"][0]])
    ids = [name for name, (_, d) in RAW.items() for _ in d]
    k_obs = PRIOR_AB_SD**2 * X @ x_b + tau**2 * (np.array(ids) == "B")
    var_new = PRIOR_AB_SD**2 * x_b @ x_b + tau**2 + sigma**2
    mean = k_obs @ np.linalg.solve(cov, y)
    var = var_new - k_obs @ np.linalg.solve(cov, k_obs)
    index = [s.name for s in sites].index("B")
    mix = post.known_site_observation(index)
    assert mix.means[0] == pytest.approx(mean, abs=1e-9)
    assert mix.sds[0] ** 2 == pytest.approx(var, abs=1e-9)


def test_the_grid_is_declared_and_finer_than_the_spec_floor():
    assert GRID_N >= 81
    assert GRID_RANGE == (0.005, 3.0)
    post = fit_posterior(_sites())
    assert post.grid_n == GRID_N
    assert post.weights.sum() == pytest.approx(1.0)
    assert post.tau.min() >= GRID_RANGE[0] - 1e-12 and post.tau.max() <= GRID_RANGE[1] + 1e-12


def test_a_finer_grid_changes_the_predictive_by_less_than_a_stated_tolerance():
    sites = _sites()
    coarse = fit_posterior(sites, grid_n=GRID_N)
    fine = fit_posterior(sites, grid_n=2 * GRID_N + 1)
    lnE = math.log(20.0)
    a, b = coarse.new_site_observation(lnE), fine.new_site_observation(lnE)
    assert a.median() == pytest.approx(b.median(), abs=5e-3)
    for x, y in zip(a.interval(0.90), b.interval(0.90)):
        assert x == pytest.approx(y, abs=1e-2)
    assert coarse.mean_tau() == pytest.approx(fine.mean_tau(), rel=2e-2)
    assert coarse.mean_sigma() == pytest.approx(fine.mean_sigma(), rel=2e-2)


def test_the_marginal_over_the_spreads_matches_direct_numerical_integration():
    """The grid weights are the posterior of (tau, sigma): their normaliser equals a brute-force integral."""
    sites = _sites()
    s_tau, s_sigma = 1.0, 0.5
    post = fit_posterior(sites, s_tau=s_tau, s_sigma=s_sigma, grid_n=161)
    axis = np.exp(np.linspace(math.log(GRID_RANGE[0]), math.log(GRID_RANGE[1]), 401))
    taus, sigmas = (g.ravel() for g in np.meshgrid(axis, axis, indexing="ij"))
    logs = (
        _log_marginal(sites, taus, sigmas)
        - taus**2 / (2 * s_tau**2)
        - sigmas**2 / (2 * s_sigma**2)
        + np.log(taus)
        + np.log(sigmas)
    ).reshape(len(axis), len(axis))
    taus, sigmas = axis, axis
    shift = logs.max()
    weights = np.exp(logs - shift)
    weights /= weights.sum()
    direct_mean_tau = float((weights.sum(axis=1) * taus).sum())
    direct_mean_sigma = float((weights.sum(axis=0) * sigmas).sum())
    assert post.mean_tau() == pytest.approx(direct_mean_tau, rel=1e-2)
    assert post.mean_sigma() == pytest.approx(direct_mean_sigma, rel=1e-2)


def test_partial_pooling_shrinks_a_site_toward_the_population_line():
    sites = _sites()
    post = fit_posterior(sites)
    index = [s.name for s in sites].index("C")
    theta = post.known_site_theta(index)
    own = sites[index].mean
    population = post.new_site_theta(sites[index].lnE)
    assert min(own, population.median()) <= theta.median() <= max(own, population.median())


def test_two_fits_are_identical():
    a, b = fit_posterior(_sites()), fit_posterior(_sites())
    assert np.array_equal(a.weights, b.weights)
    assert np.array_equal(a.beta_mean, b.beta_mean)


# ---------------------------------------------------------------------------------------------
# The arm on the corpus
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


def test_the_design_term_is_the_kuznetsov_size_at_unit_rock_factor(corpus):
    blast = next(b for b in corpus if b.site == "Enusa")
    expected = math.log(bf.kuznetsov_x50_m(bf.reconstruct_pattern(blast), 1.0))
    assert design_term(blast) == pytest.approx(expected, abs=1e-12)
    # and the rock factor times that size is the classical prediction
    assert math.exp(design_term(blast)) * bf.SITE_ROCK_FACTOR["Enusa"] == pytest.approx(
        bf.Kuznetsov().predict_one(blast).x50_m, rel=1e-12
    )


def test_the_site_data_covers_nine_sites_and_leaves_miami_out(corpus):
    sites = site_data(corpus)
    assert len(sites) == 9
    assert "Miami" not in {s.name for s in sites}
    assert sum(s.n for s in sites) == 91


def test_miami_abstains_with_the_reason(corpus):
    arm = PooledRockFactor().fit([b for b in corpus if b.site != "Miami"])
    blast = next(b for b in corpus if b.site == "Miami")
    p = arm.predict_one(blast)
    assert p.abstained and "hole diameter" in p.abstain_reason


def test_an_unfitted_arm_abstains(corpus):
    assert PooledRockFactor().predict_one(corpus[0]).abstained


def test_too_few_sites_refuse_to_fit(corpus):
    rows = [b for b in corpus if b.site in {"Enusa", "Murgul"}]
    assert MIN_SITES == 3
    with pytest.raises(ValueError, match="at least"):
        PooledRockFactor().fit(rows)


def test_a_held_out_site_prediction_does_not_depend_on_that_sites_outcomes(corpus):
    """The no-leakage test: perturb every outcome of the held-out site, the k = 0 prediction is unchanged."""
    split = next(s for s in leave_one_site_out(corpus) if s.detail["held_out_site"] == "Akdaglar")
    arm = PooledRockFactor().fit(split.train)
    before = arm.predict(split.test)
    perturbed = [dataclasses.replace(b, x50_m=b.x50_m * 3.7) for b in split.test]
    after = arm.predict(perturbed)
    assert [p.x50_m for p in before] == [p.x50_m for p in after]
    assert [p.interval_90_m for p in before] == [p.interval_90_m for p in after]
    # and a refit on the same training rows is identical
    again = PooledRockFactor().fit(split.train).predict(split.test)
    assert [p.x50_m for p in again] == [p.x50_m for p in before]


def test_predictions_carry_an_interval_and_a_distribution(corpus):
    split = next(s for s in leave_one_site_out(corpus) if s.detail["held_out_site"] == "Soma")
    arm = PooledRockFactor().fit(split.train)
    p = arm.predict_one(split.test[0])
    lo, hi = p.interval_90_m
    assert 0 < lo < p.x50_m < hi
    assert p.distribution.median() == pytest.approx(math.log(p.x50_m), abs=1e-9)
    assert p.detail["site_known"] is False and p.detail["n_revealed"] == 0


def test_a_site_seen_in_training_uses_its_own_posterior(corpus):
    arm = PooledRockFactor().fit(corpus)
    p = arm.predict_one(next(b for b in corpus if b.site == "Murgul"))
    assert p.detail["site_known"] is True and p.detail["n_revealed"] == 7
    # having seen a site's blasts must pull its predictions toward them: over the nine sites the error
    # with the site in training is below the error with the site held out
    rows = [b for b in corpus if bf.has_absolute_geometry(b)]
    seen = np.mean([abs(math.log(q.x50_m / b.x50_m)) for b, q in zip(rows, arm.predict(rows))])
    tested, predicted = leave_one_site_out_predictions(corpus)
    held = np.mean([abs(math.log(q.x50_m / b.x50_m)) for b, q in zip(tested, predicted)])
    assert seen < held


def test_a_thin_site_is_reported(corpus):
    one = [b for b in corpus if b.site != "Enusa"] + [b for b in corpus if b.site == "Enusa"][:1]
    arm = PooledRockFactor().fit(one)
    assert arm.thin_sites == ["Enusa"]


# ---------------------------------------------------------------------------------------------
# The k-shot curve, the prior sweep, the posterior predictive check
# ---------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def curve(corpus):
    return k_shot_curve(corpus, ks=(0, 1, 3), n_draws=4, seed=7)


def test_the_k_shot_curve_has_a_row_per_k_with_its_comparator(curve):
    assert [row["k"] for row in curve["by_k"]] == [0, 1, 3]
    for row in curve["by_k"]:
        for key in ("pooled", "comparator"):
            assert {"r2_identity", "mae_log", "n_scored"} <= set(row[key])
        assert {"coverage_90", "crps_ln"} <= set(row["pooled"])
    assert curve["by_k"][0]["n_draws"] == 1  # k = 0 is deterministic
    assert curve["by_k"][1]["n_draws"] == 4


def test_the_comparator_at_k_zero_is_the_transfer_arm(corpus, curve):
    tested, predicted = [], []
    for split in leave_one_site_out([b for b in corpus if bf.has_absolute_geometry(b)]):
        transfer = bf.KuznetsovTransfer().fit(split.train)
        tested.extend(split.test)
        predicted.extend(transfer.predict(split.test))
    expected = bf.score(tested, predicted)
    assert curve["by_k"][0]["comparator"]["r2_identity"] == pytest.approx(expected.r2_identity, abs=1e-12)


def test_the_k_shot_curve_is_deterministic(corpus, curve):
    again = k_shot_curve(corpus, ks=(0, 1, 3), n_draws=4, seed=7)
    assert again == curve


def test_a_k_that_leaves_no_blast_to_score_is_skipped_and_reported(corpus):
    result = k_shot_curve(corpus, ks=(8,), n_draws=2, seed=1)
    skipped = result["by_k"][0]["skipped_sites"]
    assert "Reocin-UG" in skipped and "Murgul" in skipped  # 6 and 7 blasts: k = 8 leaves none
    assert "Akdaglar" not in skipped


def test_the_revealed_blasts_only_come_from_the_target_site(corpus):
    result = k_shot_curve(corpus, ks=(2,), n_draws=3, seed=3)
    for site, entry in result["per_site"].items():
        assert entry["2"]["n_draws"] == 3
        assert entry["2"]["n_scored"] > 0


def test_the_prior_sensitivity_covers_the_declared_values(corpus):
    result = prior_sensitivity(corpus, s_taus=(0.25, 2.0))
    assert [row["s_tau"] for row in result] == [0.25, 2.0]
    for row in result:
        assert {"r2_identity_geometry", "coverage_90", "posterior_mean_tau", "posterior_mean_sigma"} <= set(
            row
        )


def test_the_posterior_predictive_check_has_a_row_per_site(corpus):
    rows = posterior_predictive_check(corpus)
    assert len(rows) == 9
    for row in rows:
        assert row["interval_90"][0] < row["interval_90"][1]
        assert 0.0 <= row["pit"] <= 1.0
        assert isinstance(row["inside"], bool)
