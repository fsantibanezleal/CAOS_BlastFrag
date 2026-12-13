"""The censored predictive of the shrunk anchor: the distribution class, the three anchor arms that return
it, the k-shot scores, the declared criterion, the benchmark extension and the portable interval.

Every point prediction stays what 0.7.0 returned (``tests/data/anchor_points_0_7_0.json``, written by running
the 0.7.0 code on the full corpus before this change). scipy is used here only, as the oracle of the Student-t
distribution; the package does not import it.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
from pathlib import Path

import numpy as np
import pytest

import blastfrag as bf
from blastfrag import criteria, metrics
from blastfrag.anchored import (
    ShrunkAnchor,
    ShrunkAnchorImputed,
    ShrunkAnchorTransfer,
    imputation_variance,
    k_shot_curve,
)
from blastfrag.distributions import CRPS_GRID_N, CensoredStudentT, student_t_cdf, student_t_ppf
from blastfrag.geometry import SITE_GEOMETRY, has_absolute_geometry
from blastfrag.splits import leave_one_site_out
from blastfrag.types import Prediction


@pytest.fixture
def stats():
    """scipy.stats, the reference of the numpy Student-t (the CI is numpy-only, so these skip there)."""
    return pytest.importorskip("scipy.stats")

ARMS = (ShrunkAnchor, ShrunkAnchorTransfer, ShrunkAnchorImputed)
POINTS = json.loads((Path(__file__).parent / "data" / "anchor_points_0_7_0.json").read_text())


def _same_point(value, hexed) -> bool:
    """The 0.7.0 point to a relative 1e-10: the file was written on one platform, and the least-squares
    solves of another BLAS differ in the last bits, which the inner leave-one-site-out and the exponential
    carry forward; a change of the method moves a point by 1e-2 or more, eight orders of magnitude more.
    """
    if value is None or hexed is None:
        return value is None and hexed is None
    expected = float.fromhex(hexed)
    return abs(float(value) - expected) <= 1e-10 * abs(expected)


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


@pytest.fixture(scope="module")
def loso(corpus):
    """name -> list of (fitted arm, test blasts, predictions), one per held-out site, sites in sorted
    order."""
    out = {}
    for cls in ARMS:
        runs = []
        for split in sorted(leave_one_site_out(corpus), key=lambda s: s.test[0].site):
            arm = cls().fit(list(split.train))
            runs.append((arm, list(split.test), arm.predict(list(split.test))))
        out[cls.name] = runs
    return out


# -- D1: the distribution -----------------------------------------------------------------------------


@pytest.mark.parametrize("df", [1.0, 2.0, 2.5, 3.0, 4.7, 8.0, 12.0, 33.3, 100.0, 200.0])
def test_the_t_distribution_function_matches_scipy_for_real_degrees_of_freedom(df, stats):
    x = np.concatenate([np.linspace(-40, 40, 321), [-1e-3, 0.0, 1e-3, 1e3, -1e3]])
    assert np.max(np.abs(student_t_cdf(x, df) - stats.t.cdf(x, df))) < 1e-10


@pytest.mark.parametrize("df", [2.0, 2.5, 3.0, 4.7, 8.0, 12.0, 33.3, 100.0, 200.0])
def test_the_t_quantile_matches_scipy_for_real_degrees_of_freedom(df, stats):
    p = np.concatenate([[1e-4, 2.5e-4, 0.01, 0.05, 0.5, 0.95, 0.99, 0.9999], np.linspace(0.001, 0.999, 77)])
    assert np.max(np.abs(student_t_ppf(p, df) - stats.t.ppf(p, df))) < 1e-8


def test_quantile_and_cdf_round_trip_below_the_atom(stats):
    d = CensoredStudentT(loc=0.3, scale=0.5, df=7.3, upper=1.2)
    assert d.atom == pytest.approx(1.0 - stats.t.cdf((1.2 - 0.3) / 0.5, 7.3), abs=1e-10)
    for p in (0.01, 0.2, 0.5, 0.8, 1.0 - d.atom - 1e-6):
        assert d.cdf(d.quantile(p)) == pytest.approx(p, abs=1e-9)
    # an array in, an array out; a float in, a float out
    assert isinstance(d.cdf(0.1), float) and d.cdf(np.array([0.1, 0.2])).shape == (2,)
    assert d.quantiles([0.1, 0.9]).shape == (2,)


def test_the_median_is_the_centre_or_the_cap_in_closed_form():
    assert CensoredStudentT(0.3, 0.5, 5.0, 1.2).median() == 0.3
    assert CensoredStudentT(0.3, 0.5, 5.0, 0.3).median() == 0.3
    assert CensoredStudentT(0.3, 0.5, 5.0, 0.1).median() == 0.1  # centre above the cap: the cap
    assert CensoredStudentT(0.3, 0.5, 5.0, 0.3).atom == pytest.approx(0.5, abs=1e-12)


def test_the_atom_sits_at_the_cap():
    d = CensoredStudentT(0.0, 1.0, 6.0, 0.5)
    edge = 1.0 - d.atom
    assert d.quantile(edge + 1e-9) == 0.5 and d.quantile(0.999) == 0.5
    assert d.quantile(edge - 1e-6) < 0.5
    assert d.cdf(0.5) == 1.0 and d.cdf(0.5 - 1e-9) == pytest.approx(edge, abs=1e-8) and d.cdf(9.0) == 1.0
    lo, hi = d.interval(0.90)
    assert hi == 0.5 and lo < 0.5


def test_the_interval_is_the_quantiles_at_five_and_ninety_five_percent(stats):
    d = CensoredStudentT(0.0, 0.7, 9.0, 5.0)
    lo, hi = d.interval(0.90)
    assert lo == pytest.approx(0.7 * stats.t.ppf(0.05, 9.0), abs=1e-8)
    assert hi == pytest.approx(0.7 * stats.t.ppf(0.95, 9.0), abs=1e-8)


def test_the_crps_grid_is_the_declared_midpoint_grid():
    assert CRPS_GRID_N == 2000


def _crps_monte_carlo(d, y, n=1_000_000, seed=7):
    rng = np.random.default_rng(seed)
    x = np.minimum(d.loc + d.scale * rng.standard_t(d.df, size=n), d.upper)
    x2 = np.minimum(d.loc + d.scale * rng.standard_t(d.df, size=n), d.upper)
    return float(np.mean(np.abs(x - y)) - 0.5 * np.mean(np.abs(x - x2)))


@pytest.mark.parametrize(
    "loc, scale, df, upper, y",
    [
        (0.0, 0.5, 8.0, 10.0, 0.4),
        (0.2, 0.4, 5.5, 0.35, 0.3),  # a cap inside the bulk: an atom of about a third
        (0.0, 0.45, 8.5, 0.0, -0.2),  # the centre at the cap: an atom of one half
        (0.0, 0.45, 8.5, 0.0, 0.0),
        (0.1, 0.6, 12.0, 0.9, 0.9),
    ],
)
def test_the_crps_agrees_with_monte_carlo_including_the_atom(loc, scale, df, upper, y):
    d = CensoredStudentT(loc, scale, df, upper)
    assert d.crps(y) == pytest.approx(_crps_monte_carlo(d, y), abs=2e-3)


@pytest.mark.parametrize("df", [3.0, 6.5, 40.0])
def test_the_uncensored_crps_matches_the_closed_form_of_the_t_distribution(df, stats):
    loc, scale = 0.2, 0.45
    d = CensoredStudentT(loc, scale, df, upper=loc + 1000.0 * scale)
    for y in (-0.8, 0.0, 0.2, 0.9):
        z = (y - loc) / scale
        beta = math.exp(math.lgamma(0.5) + math.lgamma(df - 0.5) - math.lgamma(df))  # B(1/2, df - 1/2)
        beta2 = math.exp(math.lgamma(0.5) + math.lgamma(df / 2) - math.lgamma(0.5 + df / 2))  # B(1/2, df/2)
        closed = scale * (
            z * (2 * stats.t.cdf(z, df) - 1)
            + 2 * stats.t.pdf(z, df) * (df + z * z) / (df - 1)
            - 2 * math.sqrt(df) * beta / ((df - 1) * beta2**2)
        )
        assert d.crps(y) == pytest.approx(closed, abs=1e-3)


def test_invalid_parameters_are_refused():
    with pytest.raises(ValueError):
        CensoredStudentT(0.0, 0.0, 5.0, 1.0)
    with pytest.raises(ValueError):
        CensoredStudentT(0.0, 1.0, 0.5, 1.0)
    with pytest.raises(ValueError):
        CensoredStudentT(0.0, 1.0, 5.0, 1.0).quantile(1.0)
    with pytest.raises(ValueError):
        CensoredStudentT(0.0, 1.0, 5.0, 1.0).quantiles([0.0, 0.5])


# -- D2: the three arms return the predictive, the points do not move ---------------------------------------


def test_the_loso_points_of_the_three_arms_equal_the_070_values_to_1e_10_relative(loso):
    for name, runs in loso.items():
        expected = POINTS["loso"][name]
        got = {p.blast_id: p for _, _, preds in runs for p in preds}
        assert set(got) == set(expected)
        for blast_id, hexed in expected.items():
            value = got[blast_id].x50_m
            assert _same_point(value, hexed), (name, blast_id, value, hexed)


def test_the_calibrated_points_equal_the_070_values_to_1e_10_relative(corpus):
    for cls in ARMS:
        expected = POINTS["kshot"][cls.name]
        by_site = {}
        for split in sorted(leave_one_site_out(corpus), key=lambda s: s.test[0].site):
            by_site[split.test[0].site] = split
        checked = 0
        for key, entry in expected.items():
            site, k, d = key.split("|")
            split = by_site[site]
            index = sorted(by_site).index(site)
            test = sorted(split.test, key=lambda b: b.blast_id)
            arm = cls().fit(list(split.train))
            rng = random.Random(1_000_003 * index + 10_007 * int(k) + int(d))
            revealed = rng.sample(test, int(k))
            assert sorted(b.blast_id for b in revealed) == entry["revealed"]
            ids = {b.blast_id for b in revealed}
            rem = [b for b in test if b.blast_id not in ids]
            for b, p in zip(rem, arm.predict(rem, revealed=revealed)):
                hexed = entry["points"][b.blast_id]
                assert _same_point(p.x50_m, hexed), (
                    cls.name,
                    key,
                    b.blast_id,
                )
                checked += 1
        assert checked > 100


def test_every_answered_blast_carries_an_interval_and_a_distribution_and_an_abstention_carries_none(loso):
    answered = abstained = 0
    for runs in loso.values():
        for _, test, preds in runs:
            for b, p in zip(test, preds):
                if p.abstained:
                    abstained += 1
                    assert p.interval_90_m is None and p.distribution is None
                else:
                    answered += 1
                    assert isinstance(p.distribution, CensoredStudentT)
                    lo, hi = p.interval_90_m
                    assert 0.0 < lo < hi <= b.XB_m * (1.0 + 1e-12)
    assert answered == 97 + 91 + 91 and abstained == 6 + 6  # the two arms without imputation abstain on Miami


def test_the_median_of_the_predictive_is_the_log_of_the_point_at_every_blast_including_the_capped(loso):
    capped = 0
    for runs in loso.values():
        for _, _, preds in runs:
            for p in preds:
                if p.abstained:
                    continue
                assert p.distribution.median() == pytest.approx(math.log(p.x50_m), abs=1e-9)
                if p.detail["capped"]:
                    capped += 1
                    assert p.distribution.atom == pytest.approx(0.5, abs=1e-9)
                    assert p.interval_90_m[1] == pytest.approx(p.x50_m, rel=1e-12)
    assert capped >= 6


def _site_run(corpus, cls, site):
    split = next(s for s in leave_one_site_out(corpus) if s.test[0].site == site)
    return cls().fit(list(split.train)), sorted(split.test, key=lambda b: b.blast_id)


def test_after_calibration_the_median_is_still_the_log_of_the_point_including_a_capped_blast(corpus):
    # The first revealed blasts of Soma, Murgul and Miami, with their sizes scaled up so that the shift is
    # positive and the calibrated level meets the cap (no revealed set of the corpus itself does).
    seen_capped = seen_open = False
    for site, k, scale in (("Soma", 2, 1.0), ("Soma", 2, 4.0), ("Murgul", 2, 4.0), ("Miami", 2, 4.0)):
        arm, test = _site_run(corpus, ShrunkAnchorImputed, site)
        revealed = [dataclasses.replace(b, x50_m=b.x50_m * scale) for b in test[:k]]
        out = arm.predict(test[k:], revealed=revealed)
        for b, p in zip(test[k:], out):
            assert p.distribution.median() == pytest.approx(math.log(p.x50_m), abs=1e-9)
            assert p.interval_90_m[1] <= b.XB_m * (1 + 1e-12)
            if p.detail["capped"]:
                seen_capped = True
                assert p.distribution.atom > 0.5 and p.interval_90_m[1] == pytest.approx(b.XB_m, rel=1e-12)
            else:
                seen_open = True
    assert seen_capped and seen_open


def test_the_predictive_follows_the_declared_variance_and_degrees_of_freedom(corpus):
    arm, test = _site_run(corpus, ShrunkAnchorImputed, "Soma")
    assert arm.n_sites == 8 and arm.n_rows == 91 - len(test)
    p = arm.predict(test)[0]
    d = p.distribution
    site_part = arm.tau2 + arm.tau2 / arm.n_sites
    scale2 = site_part + arm.sig2
    df = scale2**2 / (site_part**2 / (arm.n_sites - 1) + arm.sig2**2 / (arm.n_rows - arm.n_sites))
    assert d.scale == pytest.approx(math.sqrt(scale2), rel=1e-12)
    assert d.df == pytest.approx(df, rel=1e-12) and d.df != round(d.df)
    assert d.loc == pytest.approx(math.log(p.x50_m), abs=1e-12) and d.upper == pytest.approx(
        math.log(test[0].XB_m)
    )


def test_a_blast_without_a_diameter_adds_the_imputation_variance_to_the_site_part(corpus):
    arm, test = _site_run(corpus, ShrunkAnchorImputed, "Miami")
    assert arm.imp_var > 0.0
    d = arm.predict(test)[0].distribution
    site_part = arm.tau2 + arm.imp_var + arm.tau2 / arm.n_sites
    scale2 = site_part + arm.sig2
    df = scale2**2 / (site_part**2 / (arm.n_sites - 1) + arm.sig2**2 / (arm.n_rows - arm.n_sites))
    assert d.scale == pytest.approx(math.sqrt(scale2), rel=1e-12) and d.df == pytest.approx(df, rel=1e-12)
    soma_arm, soma = _site_run(corpus, ShrunkAnchorImputed, "Soma")
    assert soma_arm.predict(soma)[0].distribution.scale < soma_arm.predict(test)[0].distribution.scale


def test_after_k_revealed_blasts_the_site_variance_is_the_posterior_of_the_site_level(corpus):
    arm, test = _site_run(corpus, ShrunkAnchorImputed, "Soma")
    for k in (1, 3):
        out = arm.predict(test[k:], revealed=test[:k])
        v = 1.0 / (k / arm.sig2 + 1.0 / arm.tau2)
        site_part = v + arm.tau2 / arm.n_sites
        scale2 = site_part + arm.sig2
        df = scale2**2 / (site_part**2 / (arm.n_sites - 1) + arm.sig2**2 / (arm.n_rows - arm.n_sites))
        d = out[0].distribution
        assert d.scale == pytest.approx(math.sqrt(scale2), rel=1e-12) and d.df == pytest.approx(df, rel=1e-12)
        # the site's planned set is the predicted and the revealed blasts together
        plain = arm.predict(test[k:] + test[:k])[0]
        shift = out[0].detail["calibration_shift_ln"]
        assert d.loc == pytest.approx(math.log(plain.x50_m) + shift, abs=1e-12)
    # a site with no revealed blast keeps the zero-blast predictive
    other = arm.predict(test[2:], revealed=[b for b in test[:2]])
    assert other[0].distribution.scale < arm.predict(test[2:])[0].distribution.scale


def test_the_imputation_variance_is_the_variance_of_the_site_values_times_one_plus_one_over_m(corpus):
    for cls in (ShrunkAnchor, ShrunkAnchorTransfer):
        assert cls().fit(corpus).imp_var == 0.0 and cls().imp_var == 0.0
    arm = ShrunkAnchorImputed().fit(corpus)
    h = np.array(
        [
            0.5 * math.log(g.hole_diameter_mm / 1000.0)
            for s, g in SITE_GEOMETRY.items()
            if any(b.site == s and b.x50_m is not None and has_absolute_geometry(b) for b in corpus)
        ]
    )
    assert len(h) == 9
    assert arm.imp_var == pytest.approx(float(np.var(h, ddof=1)) * (1 + 1 / 9), rel=1e-12)
    assert imputation_variance([]) == 0.0 and imputation_variance([0.3]) == 0.0
    assert imputation_variance([0.1, 0.3]) == pytest.approx(0.02 * 1.5, rel=1e-12)


def test_n_rows_counts_the_training_rows_of_the_anchor_fit(corpus):
    arm = ShrunkAnchorImputed().fit(corpus)
    assert arm.n_rows == 91 and arm.n_sites == 9 == arm.fit_summary()["n_sites"]
    assert ShrunkAnchor().n_rows is None


def test_an_unfitted_arm_still_abstains_without_a_distribution(corpus):
    p = ShrunkAnchorImputed().predict(corpus[:1])[0]
    assert p.abstained and p.interval_90_m is None and p.distribution is None


def test_the_degrees_of_freedom_are_at_least_one():
    arm = ShrunkAnchorImputed()
    arm.tau2, arm.sig2, arm.n_sites, arm.n_rows, arm.imp_var = 1e-6, 5.0, 3, 4, 0.0
    blast = bf.load_training_corpus()[0]
    assert arm.predictive(blast, 0.0, 0).df >= 1.0


# -- D3: the k-shot scores ----------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def curves(corpus):
    ks = (0, 1, 3)
    return {
        "geometry": k_shot_curve(corpus, ShrunkAnchorImputed, ks=ks, n_draws=3, seed=0),
        "all": k_shot_curve(corpus, ShrunkAnchorImputed, ks=ks, n_draws=3, seed=0, row_set="all"),
    }


def test_the_k_shot_curve_keeps_its_mae_fields_and_adds_the_distribution_block(curves):
    geo = curves["geometry"]
    assert {"arm", "ks", "n_draws", "seed", "median_site_mae_log", "per_site", "by_k"} <= set(geo)
    assert set(geo["median_site_mae_log"]["3"]) == {"anchor", "comparator", "n_sites", "skipped_sites"}
    row = geo["by_k"][2]
    assert row["k"] == 3 and row["n_draws"] == 3
    assert {"coverage_90", "crps_ln", "mean_log_width_90", "mae_log", "n_scored"} <= set(row["anchor"])
    assert all(row["anchor"][key] is not None for key in ("coverage_90", "crps_ln", "mean_log_width_90"))


def test_the_zero_blast_row_equals_the_pooled_leave_one_site_out_scores(corpus, loso, curves):
    runs = loso["shrunk-anchor-imputed"]
    geo = [(b, p) for _, test, preds in runs for b, p in zip(test, preds) if has_absolute_geometry(b)]
    s = metrics.distribution_score([b for b, _ in geo], [p for _, p in geo])
    row = curves["geometry"]["by_k"][0]["anchor"]
    assert row["crps_ln"] == pytest.approx(s["crps_ln"], abs=1e-12)
    assert row["coverage_90"] == pytest.approx(s["coverage_90"], abs=1e-12)
    assert row["mean_log_width_90"] == pytest.approx(s["mean_log_width_90"], abs=1e-12)
    everything = [(b, p) for _, test, preds in runs for b, p in zip(test, preds)]
    s_all = metrics.distribution_score([b for b, _ in everything], [p for _, p in everything])
    row = curves["all"]["by_k"][0]["anchor"]
    assert row["n_scored"] == 97 and row["crps_ln"] == pytest.approx(s_all["crps_ln"], abs=1e-12)


def test_the_all_blasts_variant_draws_with_the_seed_formula_over_every_site_including_miami(corpus, curves):
    rows = [b for b in corpus if b.x50_m is not None]
    sites = sorted({b.site for b in rows})
    assert (
        len(sites) == 10
        and "Miami" in curves["all"]["per_site"]
        and "Miami" not in curves["geometry"]["per_site"]
    )
    k, n_draws = 1, 3
    pooled = [([], []) for _ in range(n_draws)]
    for index, site in enumerate(sites):
        members = sorted((b for b in rows if b.site == site), key=lambda b: b.blast_id)
        arm = ShrunkAnchorImputed().fit([b for b in rows if b.site != site])
        for d in range(n_draws):
            revealed = random.Random(0 + 1_000_003 * index + 10_007 * k + d).sample(members, k)
            ids = {b.blast_id for b in revealed}
            rem = [b for b in members if b.blast_id not in ids]
            pooled[d][0].extend(rem)
            pooled[d][1].extend(arm.predict(rem, revealed=revealed))
    scores = [metrics.distribution_score(t, p)["crps_ln"] for t, p in pooled]
    assert curves["all"]["by_k"][1]["anchor"]["crps_ln"] == pytest.approx(float(np.median(scores)), abs=1e-12)
    assert curves["all"]["by_k"][1]["anchor"]["n_scored"] == pytest.approx(
        float(np.median([len(t) for t, _ in pooled]))
    )


def test_a_site_without_enough_blasts_is_skipped_in_the_all_blasts_variant(corpus):
    curve = k_shot_curve(corpus, ShrunkAnchorImputed, ks=(5,), n_draws=1, row_set="all")
    assert curve["per_site"]["Miami"]["5"]["skipped"] is False  # six blasts allow five revealed
    with pytest.raises(ValueError):
        k_shot_curve(corpus, ShrunkAnchorImputed, ks=(1,), row_set="nonsense")


# -- D4: the declared criterion, the digest, the verdict, the difference interval ---------------------------

PREDICTIVE_DIGEST = "3f2540239186d96bf1e3bec9d1570790023cf109cb23b2b1032ba34e1563d39c"


def test_the_predictive_criterion_is_pinned_by_its_digest_and_declared_after_the_exploration():
    assert criteria.digest(criteria.PREDICTIVE_KILL) == PREDICTIVE_DIGEST
    k = criteria.PREDICTIVE_KILL
    assert k["id"] == "anchor-predictive" and "PREDICTIVE_KILL" in criteria.__all__
    assert k["text"].startswith("The censored predictive of the shrunk anchor was found on 2026-12-13")
    assert k["text"].endswith("does not decide it.")
    assert "and this criterion was written after that exploration" in k["text"]
    d = k["data"]
    assert (d["row_set"], d["crps_margin"], d["coverage_level"], d["coverage_floor"], d["k"]) == (
        "all",
        0.03,
        0.90,
        0.85,
        3,
    )
    assert d["k3_crps_margin_vs_pooled"] == 0.03 and d["float_tolerance"] == 1e-12
    assert d["verdicts"] == ["supported", "partial", "refuted", "not evaluated"]


def test_the_digest_depends_on_every_threshold_of_the_predictive_criterion():
    base = criteria.digest(criteria.PREDICTIVE_KILL)
    for key, value in (
        ("crps_margin", 0.04),
        ("coverage_floor", 0.84),
        ("k", 2),
        ("k3_crps_margin_vs_pooled", 0.02),
    ):
        changed = json.loads(json.dumps(criteria.PREDICTIVE_KILL))
        changed["data"][key] = value
        assert criteria.digest(changed) != base


def _row(**kw):
    row = {
        "arm": "shrunk-anchor-imputed",
        "comparator": "gaussian-process",
        "n_blasts_compared": 97,
        "score": 0.247,
        "comparator_score": 0.354,
        "difference": -0.107,
        "interval_90": [-0.230, -0.004],
        "twin_difference": -0.116,
        "twin_interval_90": [-0.242, -0.011],
        "coverage_k0": 0.887,
        "coverage_k3": 0.936,
        "k3_geometry_score": 0.135,
        "k3_pooled_score": 0.193,
    }
    row.update(kw)
    return row


def test_all_three_clauses_holding_is_supported():
    v = criteria.evaluate_predictive(_row())
    assert v["verdict"] == "supported" and v["criterion_id"] == "anchor-predictive"
    assert v["criterion_digest"] == criteria.digest(criteria.PREDICTIVE_KILL)
    assert set(v["clauses"]) == {
        "crps_margin_and_interval_both_runs",
        "coverage_floor_k0_and_k3",
        "below_pooled_at_k3",
    }
    assert all(c["passes"] is True for c in v["clauses"].values())


@pytest.mark.parametrize(
    "changes, verdict",
    [
        ({"coverage_k3": 0.84}, "partial"),
        ({"coverage_k0": 0.849}, "partial"),
        ({"k3_pooled_score": 0.160}, "partial"),
        ({"coverage_k3": 0.84, "k3_pooled_score": 0.160}, "refuted"),
        ({"difference": -0.029}, "refuted"),
        ({"interval_90": [-0.23, 0.0]}, "refuted"),
        ({"twin_interval_90": [-0.24, 0.001]}, "refuted"),
        ({"twin_interval_90": None}, "refuted"),
        ({"difference": -0.03}, "supported"),
        ({"coverage_k0": 0.85, "coverage_k3": 0.85}, "supported"),
        ({"k3_geometry_score": 0.163, "k3_pooled_score": 0.193}, "supported"),
        ({"k3_pooled_score": None}, "partial"),
    ],
)
def test_the_verdict_follows_the_text(changes, verdict):
    assert criteria.evaluate_predictive(_row(**changes))["verdict"] == verdict


def _fake_pred(blast_id, distribution):
    return Prediction("m", blast_id, 1.0, distribution=distribution)


class _Fixed:
    def __init__(self, value):
        self.value = value

    def crps(self, y):
        return self.value


def test_the_crps_difference_interval_resamples_sites_as_the_other_difference_interval_does(corpus):
    rows = [b for b in corpus if b.site in ("Soma", "Murgul", "Reocin")]
    rng = random.Random(3)
    ca = {b.blast_id: rng.random() for b in rows}
    cb = {b.blast_id: rng.random() for b in rows}
    pa = [_fake_pred(b.blast_id, _Fixed(ca[b.blast_id])) for b in rows]
    pb = [_fake_pred(b.blast_id, _Fixed(cb[b.blast_id])) for b in rows]
    point, lo, hi = metrics.bootstrap_crps_difference_interval(rows, pa, pb, n_boot=300, level=0.90, seed=5)
    assert point == pytest.approx(np.mean([ca[b.blast_id] - cb[b.blast_id] for b in rows]), abs=1e-12)
    by_site = {}
    for b in rows:
        by_site.setdefault(b.site, []).append(b)
    groups = list(by_site.values())
    r = random.Random(5)
    draws = []
    for _ in range(300):
        sample = []
        for _ in range(len(groups)):
            sample.extend(r.choice(groups))
        draws.append(np.mean([ca[b.blast_id] - cb[b.blast_id] for b in sample]))
    assert lo == pytest.approx(metrics.quantile(draws, 0.05), abs=1e-12)
    assert hi == pytest.approx(metrics.quantile(draws, 0.95), abs=1e-12)


def test_the_crps_difference_uses_only_blasts_both_arms_answer_with_a_distribution(corpus):
    rows = [b for b in corpus if b.site in ("Soma", "Murgul")]
    pa = [_fake_pred(b.blast_id, _Fixed(0.2)) for b in rows]
    pb = [_fake_pred(b.blast_id, _Fixed(0.5) if i % 2 else None) for i, b in enumerate(rows)]
    point, _, _ = metrics.bootstrap_crps_difference_interval(rows, pa, pb, n_boot=50)
    assert point == pytest.approx(-0.3, abs=1e-12)
    with pytest.raises(ValueError):
        metrics.bootstrap_crps_difference_interval(
            rows, pa, [_fake_pred(b.blast_id, None) for b in rows], n_boot=50
        )


def test_the_interval_score_is_the_width_plus_twenty_times_the_miss():
    assert metrics.interval_score_ln(0.0, 1.0, 0.5) == 1.0
    assert metrics.interval_score_ln(0.0, 1.0, -0.25) == pytest.approx(1.0 + 20 * 0.25)
    assert metrics.interval_score_ln(0.0, 1.0, 1.5) == pytest.approx(1.0 + 20 * 0.5)


def test_the_interval_score_difference_interval_is_site_resampled(corpus):
    rows = [b for b in corpus if b.site in ("Soma", "Murgul", "Reocin")]

    def with_interval(width):
        return [
            Prediction("m", b.blast_id, b.x50_m, interval_90_m=(b.x50_m / width, b.x50_m * width))
            for b in rows
        ]

    point, lo, hi = metrics.bootstrap_interval_score_difference_interval(
        rows, with_interval(1.5), with_interval(3.0), n_boot=200, seed=1
    )
    assert point == pytest.approx(2 * math.log(1.5) - 2 * math.log(3.0), abs=1e-12)
    assert lo <= point <= hi


# -- D5: the benchmark
# ----------------------------------------------------------------------------------------


class _Distribution:
    def __init__(self, value):
        self.value = value

    def crps(self, y):
        return self.value


def _kept(blasts, value):
    return (
        list(blasts),
        [
            Prediction("x", b.blast_id, 1.0, distribution=None if value is None else _Distribution(value))
            for b in blasts
        ],
    )


def test_the_comparator_is_chosen_by_the_rule_and_every_candidate_is_recorded(corpus):
    from blastfrag.benchmark import _predictive_comparator
    from blastfrag.models import Arm

    def make(name, **attrs):
        return type(
            name, (Arm,), {"name": name, "tier": "learned", "predict_one": lambda self, b: None, **attrs}
        )

    arms = {
        "own": make("own"),
        "good": make("good"),
        "better-but-in-sample": make("better-but-in-sample", in_sample_corpus=True),
        "better-but-site-constant": make("better-but-site-constant", uses_site_constant=True),
        "better-but-a-control": make("better-but-a-control", tier="control"),
        "better-without-distribution": make("better-without-distribution"),
        "worse": make("worse"),
        "shrunk-anchor": make("shrunk-anchor"),
        "pooled-rock-factor": make("pooled-rock-factor"),
    }
    values = {
        "own": 0.1,
        "good": 0.30,
        "better-but-in-sample": 0.05,
        "better-but-site-constant": 0.05,
        "better-but-a-control": 0.05,
        "better-without-distribution": None,
        "worse": 0.40,
        "shrunk-anchor": 0.01,
        "pooled-rock-factor": 0.01,
    }
    kept = {n: _kept(corpus[:5], v) for n, v in values.items()}
    name, candidates = _predictive_comparator(arms, kept, own="own")
    assert name == "good"
    assert set(candidates) == set(arms) - {"own"}
    assert candidates["good"]["mean_crps"] == pytest.approx(0.30) and candidates["good"]["eligible"] is True
    assert candidates["worse"]["eligible"] is True
    for excluded in (
        "better-but-in-sample",
        "better-but-site-constant",
        "better-but-a-control",
        "better-without-distribution",
        "shrunk-anchor",
        "pooled-rock-factor",
    ):
        assert candidates[excluded]["eligible"] is False and candidates[excluded]["reason"]
    # change the numbers and the comparator moves: it is not named in the code
    kept["worse"] = _kept(corpus[:5], 0.2)
    assert _predictive_comparator(arms, kept, own="own")[0] == "worse"


def test_an_arm_that_abstains_on_one_blast_is_not_a_candidate(corpus):
    from blastfrag.benchmark import _predictive_comparator
    from blastfrag.models import Arm

    arm = type("a", (Arm,), {"name": "a", "tier": "learned", "predict_one": lambda self, b: None})
    tested, preds = _kept(corpus[:4], 0.1)
    preds[2] = Prediction("x", tested[2].blast_id, None, abstain_reason="no")
    own = _kept(corpus[:4], 0.1)
    assert _predictive_comparator({"a": arm}, {"a": (tested, preds), "own": own}, own="own") == (
        None,
        {
            "a": {
                "eligible": False,
                "mean_crps": None,
                "reason": "does not answer every blast with a distribution",
            }
        },
    )


@pytest.fixture(scope="module")
def small_run(corpus):
    pytest.importorskip("sklearn")
    from blastfrag.benchmark import default_arms, run_benchmark

    keep = (
        "kuznetsov-transfer",
        "gaussian-process",
        "quantile-boosting",
        "pooled-rock-factor",
        "shrunk-anchor",
        "shrunk-anchor-transfer",
        "shrunk-anchor-imputed",
    )
    arms = {k: v for k, v in default_arms().items() if k in keep}
    return run_benchmark(corpus, arms, seed=0, n_repeats=2, n_boot=60, k_shot_draws=2)


def test_the_schema_moves_by_a_minor_step():
    from blastfrag.benchmark import BENCHMARK_SCHEMA

    assert BENCHMARK_SCHEMA == "blastfrag.benchmark/v3.2"


def test_the_benchmark_writes_the_extension_and_the_verdict(small_run):
    document = json.loads(json.dumps(small_run.to_document(), allow_nan=False))
    ext = document["extensions"]["anchor_predictive"]
    assert ext["arm"] == "shrunk-anchor-imputed" and ext["comparator"] == "gaussian-process"
    assert ext["candidates"]["quantile-boosting"]["eligible"] is False
    assert ext["candidates"]["gaussian-process"]["eligible"] is True
    for key in (
        "score",
        "comparator_score",
        "difference",
        "interval_90",
        "twin_score",
        "twin_comparator_score",
        "twin_difference",
        "twin_interval_90",
        "coverage_k0",
        "mean_log_width_k0",
        "coverage_k3",
        "mean_log_width_k3",
        "k3_geometry_score",
        "k3_pooled_score",
        "interval_score",
    ):
        assert key in ext, key
    assert ext["interval_score"]["comparator"] == "quantile-boosting"
    assert (
        ext["interval_score"]["difference_interval_90"][0]
        <= ext["interval_score"]["difference"]
        <= ext["interval_score"]["difference_interval_90"][1]
    )
    assert (
        ext["n_blasts_compared"] == 97 and ext["interval_90"][0] <= ext["difference"] <= ext["interval_90"][1]
    )
    pooled = document["extensions"]["pooled_rock_factor"]["k_shot"]["by_k"]
    k3 = next(r for r in pooled if r["k"] == 3)
    assert ext["k3_pooled_score"] == k3["pooled"]["crps_ln"]
    assert ext["k3_geometry_score"] == pytest.approx(
        next(r for r in ext["k_shot"]["geometry"]["by_k"] if r["k"] == 3)["anchor"]["crps_ln"]
    )
    verdict = document["verdict"]["proposed_methods"]["anchor-predictive"]
    assert verdict["criterion_id"] == "anchor-predictive" and verdict["verdict"] in {
        "supported",
        "partial",
        "refuted",
    }
    assert verdict["criterion_digest"] == criteria.digest(criteria.PREDICTIVE_KILL) and verdict["statement"]
    for banned in ("state of the art", "beyond", "SOTA", "classical"):
        assert banned.lower() not in verdict["statement"].lower()


def test_the_anchor_protocol_rows_now_carry_the_distribution_scores(small_run):
    grouped = small_run.by_protocol()["leave-one-site-out"].by_arm()
    for name in ("shrunk-anchor", "shrunk-anchor-transfer", "shrunk-anchor-imputed"):
        dist = grouped[name].detail["supports"]["all"]["distribution"]
        assert dist["crps_ln"] is not None and dist["coverage_90"] is not None


# -- D6: the portable form
# --------------------------------------------------------------------------------------


def _with_level(arm, rows):
    """The site mean of ln k1 as the portable reader needs it: the Kuznetsov size at a rock factor of one."""
    return [
        float(np.mean([r.ln_k1 for r in rows])),
        float(np.mean([r.z[0] for r in rows])),
        float(np.mean([r.z[1] for r in rows])),
    ]


def test_the_portable_document_carries_the_predictive_object(corpus):
    from blastfrag.export import export_arm

    for cls in ARMS:
        arm = cls().fit(corpus)
        doc = json.loads(json.dumps(export_arm(arm)))
        assert set(doc["predictive"]) == {"tau2", "sig2", "n_sites", "n_rows", "imputed_var"}
        assert doc["predictive"]["tau2"] == arm.tau2 and doc["predictive"]["sig2"] == arm.sig2
        assert doc["predictive"]["n_sites"] == arm.n_sites and doc["predictive"]["n_rows"] == arm.n_rows
        assert doc["predictive"]["imputed_var"] == (arm.imp_var if cls is ShrunkAnchorImputed else 0.0)
        assert "df" not in doc["predictive"]
        for key in (
            "kind",
            "transfer",
            "w",
            "gamma",
            "grand_mean_ln_m",
            "inputs",
            "site_mean",
            "output",
            "imputed_half_ln_d",
        ):
            assert key in doc


def test_the_portable_interval_reproduces_the_arms_interval_to_1e_9_in_log_miami_included(corpus):
    from blastfrag.export import export_arm, predict_portable_interval

    checked = capped = imputed = 0
    for cls in ARMS:
        for split in leave_one_site_out(corpus):
            arm = cls().fit(list(split.train))
            doc = json.loads(json.dumps(export_arm(arm)))
            site = split.test[0].site
            test = list(split.test)
            preds = arm.predict(test)
            rows = [arm._resolve(b, training=False)[0] for b in test]
            if any(r is None for r in rows):
                assert all(p.abstained for p in preds)
                continue
            mean = _with_level(arm, rows)
            for b, p in zip(test, preds):
                interval, reason = predict_portable_interval(doc, b, site_mean=mean, site=site)
                assert reason is None
                lo, hi = interval
                assert math.log(lo) == pytest.approx(math.log(p.interval_90_m[0]), abs=1e-9)
                assert math.log(hi) == pytest.approx(math.log(p.interval_90_m[1]), abs=1e-9)
                checked += 1
                capped += bool(p.detail["capped"])
                imputed += site == "Miami"
    assert checked == 97 + 91 + 91 and imputed == 6 and capped >= 6


def test_the_portable_interval_declines_like_the_portable_point(corpus):
    from blastfrag.export import export_arm, predict_portable_interval

    arm = ShrunkAnchorImputed().fit(corpus)
    doc = export_arm(arm)
    value, reason = predict_portable_interval(doc, corpus[0], site_mean=None)
    assert value is None and "site_mean" in reason
    doc_without = {k: v for k, v in doc.items() if k != "predictive"}
    value, reason = predict_portable_interval(doc_without, corpus[0], site_mean=[0.0, 0.0, 0.0])
    assert value is None and "predictive" in reason


# -- the package itself ------------------------------------------------------------


def test_the_package_does_not_import_scipy():
    import re

    root = Path(bf.__file__).parent
    pattern = re.compile(r"^\s*(import scipy|from scipy)", re.M)
    offenders = [p.name for p in root.glob("*.py") if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
