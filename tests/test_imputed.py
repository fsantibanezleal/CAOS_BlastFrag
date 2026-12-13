"""The shrunk anchor with an imputed diameter: reproduces the exploration's leave-one-site-out scores, changes
nothing on a blast with geometry, answers Miami by the training mean of the published diameters, never reads
x50 at predict, and is judged by its declared criterion."""

from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

import blastfrag as bf
from blastfrag import criteria
from blastfrag.anchored import ShrunkAnchor, ShrunkAnchorImputed, ShrunkAnchorTransfer
from blastfrag.benchmark import (
    METHODS_OF_THIS_PACKAGE,
    TWIN_ARMS,
    _imputed_comparison,
    _imputed_statement,
    _scale_free_comparison,
    default_arms,
    run_benchmark,
)
from blastfrag.classical import kuznetsov_x50_m
from blastfrag.export import PortableError, export_arm, predict_portable
from blastfrag.geometry import SITE_GEOMETRY, has_absolute_geometry, reconstruct_pattern
from blastfrag.metrics import score
from blastfrag.models import Arm
from blastfrag.scalefree import scale_free_term
from blastfrag.splits import leave_one_site_out, leave_one_site_out_twin_excluded
from blastfrag.types import Prediction


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


def _loso(cls, corpus, splits=leave_one_site_out):
    blasts, preds, summaries = [], [], {}
    for split in splits(corpus):
        arm = cls().fit(list(split.train))
        blasts += list(split.test)
        preds += arm.predict(list(split.test))
        summaries[split.test[0].site] = arm.fit_summary()
    return blasts, preds, summaries


@pytest.fixture(scope="module")
def run(corpus):
    return _loso(ShrunkAnchorImputed, corpus)


@pytest.fixture(scope="module")
def transfer_run(corpus):
    return _loso(ShrunkAnchorTransfer, corpus)


def _mean_half_ln_d(blasts):
    sites = {}
    for b in blasts:
        if b.x50_m is not None and has_absolute_geometry(b):
            sites[b.site] = SITE_GEOMETRY[b.site].hole_diameter_mm / 1000.0
    return 0.5 * float(np.mean([math.log(d) for d in sites.values()])), len(sites)


# -- reproduction targets ----------------------------------------------------------------------------


def test_leave_one_site_out_reproduces_the_exploration_over_all_97_blasts(run):
    blasts, preds, _ = run
    s = score(blasts, preds)
    assert s.n_scored == 97 and s.n_abstained == 0
    assert s.r2_identity == pytest.approx(0.420, abs=0.0005)


def test_twin_excluded_reproduces_the_exploration(corpus):
    blasts, preds, _ = _loso(ShrunkAnchorImputed, corpus, leave_one_site_out_twin_excluded)
    s = score(blasts, preds)
    assert s.n_abstained == 0 and s.r2_identity == pytest.approx(0.370, abs=0.0005)


def test_every_prediction_on_a_blast_with_geometry_is_the_transfer_arms(run, transfer_run):
    blasts, preds, _ = run
    t_blasts, t_preds, _ = transfer_run
    assert [b.blast_id for b in blasts] == [b.blast_id for b in t_blasts]
    checked = 0
    for b, p, q in zip(blasts, preds, t_preds):
        if has_absolute_geometry(b):
            assert p.x50_m == pytest.approx(q.x50_m, rel=1e-12, abs=0.0), b.blast_id
            checked += 1
        else:
            assert q.x50_m is None and p.x50_m is not None
    assert checked == 91
    geo = [i for i, b in enumerate(blasts) if has_absolute_geometry(b)]
    assert score([blasts[i] for i in geo], [preds[i] for i in geo]).r2_identity == pytest.approx(
        score([blasts[i] for i in geo], [t_preds[i] for i in geo]).r2_identity, abs=1e-12
    )


def test_the_fit_of_every_fold_is_the_transfer_arms_fit(corpus):
    for split in leave_one_site_out(corpus):
        a = ShrunkAnchorImputed().fit(list(split.train))
        t = ShrunkAnchorTransfer().fit(list(split.train))
        assert a.w == t.w and np.array_equal(a.gamma, t.gamma) and a.gm == t.gm and a._line == t._line
        assert (a.tau2, a.sig2) == (t.tau2, t.sig2)


def test_miami_is_answered_by_the_cap_at_the_in_situ_block(run):
    blasts, preds, _ = run
    miami = [(b, p) for b, p in zip(blasts, preds) if b.site == "Miami"]
    assert len(miami) == 6 and not any(has_absolute_geometry(b) for b, _ in miami)
    assert all(p.x50_m == b.XB_m for b, p in miami)
    assert all(p.detail["capped"] is True and p.detail["diameter_imputed"] is True for _, p in miami)
    mae = np.mean([abs(math.log(p.x50_m / b.x50_m)) for b, p in miami])
    assert mae == pytest.approx(0.1607, abs=5e-5)
    assert all(p.detail["diameter_imputed"] is False for b, p in zip(blasts, preds) if b.site != "Miami")


# -- the imputed diameter ----------------------------------------------------------------------------


def test_the_imputed_diameter_is_the_training_mean_of_the_published_ones(corpus):
    arm = ShrunkAnchorImputed().fit(corpus)
    half, n = _mean_half_ln_d(corpus)
    s = arm.fit_summary()
    assert n == 9 and s["n_diameter_sites"] == 9
    assert arm.half_ln_d == pytest.approx(half, abs=1e-15)
    assert s["imputed_half_ln_d"] == arm.half_ln_d
    assert s["imputed_diameter_mm"] == pytest.approx(1000.0 * math.exp(2.0 * half), rel=1e-12)
    # each site weighs one: a site with many blasts does not move it
    per_blast = np.mean([0.5 * math.log(SITE_GEOMETRY[b.site].hole_diameter_mm / 1000.0)
                         for b in corpus if has_absolute_geometry(b)])
    assert abs(per_blast - half) > 1e-3


def test_the_diameter_is_the_mean_over_the_training_sites_of_each_fold(corpus):
    for split in leave_one_site_out(corpus):
        arm = ShrunkAnchorImputed().fit(list(split.train))
        half, n = _mean_half_ln_d(split.train)
        assert arm.half_ln_d == pytest.approx(half, abs=1e-15)
        assert arm.fit_summary()["n_diameter_sites"] == n
    assert ShrunkAnchorImputed().half_ln_d is None


def test_a_blast_without_geometry_takes_the_scale_free_term_plus_the_imputed_half_log(corpus):
    arm = ShrunkAnchorImputed().fit([b for b in corpus if b.site != "Miami"])
    miami = next(b for b in corpus if b.site == "Miami")
    row, reason = arm._resolve(miami, training=False)
    assert reason is None and row.ln_k1 == scale_free_term(miami) + arm.half_ln_d
    # the parent's resolution is untouched for a blast with geometry and for training rows
    soma = next(b for b in corpus if b.site == "Soma")
    assert arm._resolve(soma, training=False)[0].ln_k1 == pytest.approx(
        math.log(kuznetsov_x50_m(reconstruct_pattern(soma), 1.0)), abs=0.0
    )
    row, reason = arm._resolve(miami, training=True)
    assert row is None and "publishes no hole diameter" in reason


def test_training_rows_without_a_size_do_not_count_for_the_diameter(corpus):
    train = [b for b in corpus if b.site != "Soma"]
    soma = [dataclasses.replace(b, x50_m=None) for b in corpus if b.site == "Soma"]
    plain = ShrunkAnchorImputed().fit(train).fit_summary()
    with_unsized = ShrunkAnchorImputed().fit(train + soma).fit_summary()
    assert plain == with_unsized and with_unsized["n_diameter_sites"] == 8


def test_fit_summary_carries_the_parents_keys_and_the_imputation(corpus):
    s = ShrunkAnchorImputed().fit(corpus).fit_summary()
    t = ShrunkAnchorTransfer().fit(corpus).fit_summary()
    assert set(s) == set(t) | {"imputed_half_ln_d", "imputed_diameter_mm", "n_diameter_sites"}
    assert {k: v for k, v in s.items() if k in t} == t
    assert 20.0 < s["imputed_diameter_mm"] < 400.0


# -- invariants --------------------------------------------------------------------------------------


def test_predict_never_reads_the_measured_size(corpus):
    train = [b for b in corpus if b.site != "Miami"]
    test = [b for b in corpus if b.site == "Miami"]
    arm = ShrunkAnchorImputed().fit(train)
    a = [p.x50_m for p in arm.predict(test)]
    b = [p.x50_m for p in arm.predict([dataclasses.replace(t, x50_m=None) for t in test])]
    c = [p.x50_m for p in arm.predict([dataclasses.replace(t, x50_m=9.0) for t in test])]
    assert a == b == c and all(v is not None for v in a)
    soma = [b for b in corpus if b.site == "Soma"]
    arm = ShrunkAnchorImputed().fit([b for b in corpus if b.site != "Soma"])
    a = [p.x50_m for p in arm.predict(soma)]
    c = [p.x50_m for p in arm.predict([dataclasses.replace(t, x50_m=9.0) for t in soma])]
    assert a == c


def test_the_held_out_site_never_enters_a_fit(corpus, monkeypatch):
    seen = []
    original = ShrunkAnchorImputed.fit

    def spy(self, blasts):
        seen.append({b.site for b in blasts})
        return original(self, blasts)

    monkeypatch.setattr(ShrunkAnchorImputed, "fit", spy)
    for split in leave_one_site_out(corpus):
        ShrunkAnchorImputed().fit(list(split.train))
        assert split.test[0].site not in seen[-1]
    assert len(seen) == 10
    split = next(iter(leave_one_site_out(corpus)))
    spoiled = [dataclasses.replace(b, x50_m=9.0) for b in split.test]
    a = ShrunkAnchorImputed().fit(list(split.train)).predict(spoiled)
    b = ShrunkAnchorImputed().fit(list(split.train)).predict(list(split.test))
    assert [p.x50_m for p in a] == [p.x50_m for p in b]


def test_output_order_is_input_order_and_a_single_blast_equals_a_batch_of_one(corpus):
    arm = ShrunkAnchorImputed().fit([b for b in corpus if b.site != "Soma"])
    soma = [b for b in corpus if b.site == "Soma"]
    miami = [b for b in corpus if b.site == "Miami"]
    mixed = [soma[2], miami[1], soma[0], miami[0]]
    out = arm.predict(mixed)
    assert [p.blast_id for p in out] == [b.blast_id for b in mixed]
    for b in miami[:3]:
        assert arm.predict_one(b).x50_m == arm.predict([b])[0].x50_m
    for b in soma[:3]:
        assert arm.predict_one(b).x50_m == arm.predict([b])[0].x50_m
    # a site batch ignores the other sites in the batch
    alone = [p.x50_m for p in arm.predict(soma)]
    assert alone == [p.x50_m for p in arm.predict(soma + miami)][: len(soma)]


def test_a_site_batch_mixing_rows_with_and_without_geometry_uses_the_imputed_level(corpus):
    arm = ShrunkAnchorImputed().fit([b for b in corpus if b.site not in ("Soma", "Miami")])
    soma = [b for b in corpus if b.site == "Soma"][:3]
    miami = next(b for b in corpus if b.site == "Miami")
    rows = [arm._resolve(b, training=False)[0] for b in soma + [miami]]
    for r in rows:
        r.site = "Soma"  # one site group holding a row of each kind
    out = arm._predict_rows(rows, (arm.gamma, arm.gm, arm._line), arm.w)
    a, b_ = arm._line
    ln_k1 = [math.log(kuznetsov_x50_m(reconstruct_pattern(x), 1.0)) for x in soma] + [
        scale_free_term(miami) + arm.half_ln_d
    ]
    level = float(np.mean([a + b_ * r.ln_e + k for r, k in zip(rows, ln_k1)]))
    z = np.array([r.z for r in rows])
    within = (z - z.mean(axis=0)) @ arm.gamma
    for r, term, (x50, anchor_m, got_term, capped) in zip(rows, within, out):
        raw = math.exp((1.0 - arm.w) * (level + term) + arm.w * arm.gm)
        assert x50 == pytest.approx(min(raw, r.xb), rel=1e-12)
        assert anchor_m == pytest.approx(math.exp(level), rel=1e-12) and got_term == pytest.approx(term)


def test_calibrated_prediction_with_revealed_blasts_still_runs_for_a_site_without_geometry(corpus):
    arm = ShrunkAnchorImputed().fit([b for b in corpus if b.site != "Miami"])
    miami = sorted((b for b in corpus if b.site == "Miami"), key=lambda b: b.blast_id)
    out = arm.predict(miami[2:], revealed=miami[:2])
    assert len(out) == 4 and all(p.x50_m is not None for p in out)


def test_unfitted_arm_abstains_and_a_training_set_without_a_diameter_site_raises(corpus):
    arm = ShrunkAnchorImputed()
    for b in (corpus[0], next(x for x in corpus if x.site == "Miami")):
        p = arm.predict_one(b)
        assert p.x50_m is None and p.abstain_reason == "the shrunk anchor has not been fitted"
    with pytest.raises(ValueError, match="publishes a hole diameter"):
        ShrunkAnchorImputed().fit([b for b in corpus if b.site == "Miami"])
    with pytest.raises(ValueError):
        ShrunkAnchorImputed().fit([b for b in corpus if b.site in ("Soma", "Reocin")])
    # a failed refit leaves the earlier fit as it was
    fitted = ShrunkAnchorImputed().fit(corpus)
    before = fitted.half_ln_d
    with pytest.raises(ValueError):
        fitted.fit([b for b in corpus if b.site == "Soma"])
    assert fitted.half_ln_d == before


def test_provenance_and_registration():
    arm = ShrunkAnchorImputed()
    assert arm.name == "shrunk-anchor-imputed" and arm.tier == "statistical" and arm.lane == "live"
    assert arm.provenance()["uses_site_constant"] is False
    assert arm.provenance()["in_sample_corpus"] is False and arm.provenance()["router_in_sample"] is False
    assert "imputed" in arm.source and "training mean" in arm.source and "B^(1/2)" in arm.source
    assert "imputed" in arm.fitted_on
    names = list(default_arms())
    assert names[names.index("scale-free-anchor") + 1] == "shrunk-anchor-imputed"
    assert names[-1] == "shrunk-anchor-imputed"
    assert "shrunk-anchor-imputed" in list(default_arms(include_learned=False))
    assert "shrunk-anchor-imputed" in TWIN_ARMS
    assert bf.ShrunkAnchorImputed is ShrunkAnchorImputed
    assert "ShrunkAnchorImputed" in bf.__all__


def test_methods_of_this_package_are_one_tuple_matching_the_criterion():
    assert tuple(criteria.IMPUTED_KILL["data"]["methods_of_this_package"]) == METHODS_OF_THIS_PACKAGE
    assert set(METHODS_OF_THIS_PACKAGE) <= set(default_arms())


# -- the criterion -----------------------------------------------------------------------------------


def _row(difference=0.37, low=0.19, high=0.8, twin_low=0.3, twin_high=0.9, sf_score=0.24, score_=0.42):
    return {
        "arm": "shrunk-anchor-imputed", "comparator": "quantile-boosting", "score": score_,
        "comparator_score": score_ - difference, "difference": difference, "interval_90": [low, high],
        "twin_difference": 0.5, "twin_interval_90": [twin_low, twin_high],
        "scale_free_score": sf_score, "n_blasts_compared": 97, "candidates": {"quantile-boosting": 0.05},
    }


@pytest.mark.parametrize(
    ("row", "expected", "passes"),
    [
        (_row(), "supported", (True, True, True)),
        (_row(difference=0.05, low=0.001), "supported", (True, True, True)),
        (_row(low=-0.01), "partial", (True, False, True)),
        (_row(twin_low=-0.01), "partial", (True, False, True)),
        (_row(sf_score=0.5), "partial", (True, True, False)),
        (_row(sf_score=0.42), "supported", (True, True, True)),
        (_row(low=-0.01, sf_score=0.5), "refuted", (True, False, False)),
        (_row(difference=0.04), "refuted", (False, True, True)),
        (_row(difference=-0.1, low=-0.3, high=0.1, twin_low=-0.3), "refuted", (False, False, True)),
    ],
)
def test_the_imputed_verdict_table(row, expected, passes):
    verdict = criteria.evaluate_imputed(row)
    assert verdict["verdict"] == expected
    assert verdict["criterion_id"] == "shrunk-anchor-imputed"
    assert verdict["criterion_digest"] == criteria.digest(criteria.IMPUTED_KILL)
    assert verdict["interval_90"] == row["interval_90"]
    assert verdict["twin_interval_90"] == row["twin_interval_90"]
    assert set(verdict["clauses"]) == {
        "score_margin", "interval_above_zero_both_runs", "not_below_scale_free",
    }
    got = tuple(verdict["clauses"][k]["passes"] for k in verdict["clauses"])
    assert got == passes


def test_without_the_scale_free_anchor_the_third_clause_is_not_evaluated_and_the_verdict_is_at_most_partial():
    verdict = criteria.evaluate_imputed(_row(sf_score=None))
    assert verdict["clauses"]["not_below_scale_free"]["passes"] == "not evaluated"
    assert verdict["verdict"] == "partial"
    assert criteria.evaluate_imputed(_row(sf_score=None, low=-0.1))["verdict"] == "partial"
    assert criteria.evaluate_imputed(_row(sf_score=None, difference=0.01))["verdict"] == "refuted"


def test_a_missing_twin_interval_fails_the_second_clause():
    row = _row()
    row["twin_interval_90"] = None
    verdict = criteria.evaluate_imputed(row)
    assert verdict["clauses"]["interval_above_zero_both_runs"]["passes"] is False
    assert verdict["verdict"] == "partial"


# -- the comparator rule -----------------------------------------------------------------------------


class _Fixed(Arm):
    """A stand-in arm: the measured size times a factor, with settable flags."""

    name = "fixed"
    tier = "statistical"
    lane = "live"
    source = "test"
    factor = 1.0

    def predict_one(self, blast):
        return Prediction(method=self.name, blast_id=blast.blast_id, x50_m=blast.x50_m * self.factor)


def _fake(name, factor, **flags):
    return type(name, (_Fixed,), {"name": name, "factor": factor, **flags})


def _kept(arms, corpus, abstain_on=()):
    out = {}
    for name, factory in arms.items():
        preds = []
        for b in corpus:
            if name in abstain_on and b.site == "Miami":
                preds.append(
                    Prediction(method=name, blast_id=b.blast_id, x50_m=None, abstain_reason="no geometry")
                )
            else:
                preds.append(factory().predict_one(b))
        out[name] = (list(corpus), preds)
    return out


def test_the_comparator_rule_excludes_controls_in_sample_site_constant_abstaining_and_this_packages_methods(
    corpus,
):
    arms = {
        "oracle": _fake("oracle", 1.0, tier="control"),
        "null": _fake("null", 1.001, tier="control"),
        "in-sample": _fake("in-sample", 1.002, in_sample_corpus=True),
        "site-constant": _fake("site-constant", 1.003, uses_site_constant=True),
        "router": _fake("router", 1.004, router_in_sample=True),
        "abstainer": _fake("abstainer", 1.005),
        "pooled-rock-factor": _fake("pooled-rock-factor", 1.006),
        "site-centred-residual": _fake("site-centred-residual", 1.007),
        "shrunk-anchor": _fake("shrunk-anchor", 1.008),
        "shrunk-anchor-transfer": _fake("shrunk-anchor-transfer", 1.009),
        "honest-b": _fake("honest-b", 1.8),
        "honest-a": _fake("honest-a", 1.3),
        "scale-free-anchor": _fake("scale-free-anchor", 1.2),
        "shrunk-anchor-imputed": _fake("shrunk-anchor-imputed", 1.01),
    }
    kept = _kept(arms, corpus, abstain_on=("abstainer",))
    row = _imputed_comparison(arms, kept, n_boot=30, boot_seed=0, blasts=corpus)
    assert row["comparator"] == "honest-a"
    assert set(row["candidates"]) == {"honest-a", "honest-b"}
    assert row["arm"] == "shrunk-anchor-imputed" and row["n_blasts_compared"] == 97
    assert row["difference"] > 0 and row["scale_free_score"] is not None
    assert row["score"] > row["scale_free_score"]
    assert row["difference_to_scale_free"] == pytest.approx(row["score"] - row["scale_free_score"])
    low, high = row["interval_90"]
    assert low <= row["difference"] <= high
    # the twin-excluded run: both arms are re-run with the twin of each held-out site removed
    t_low, t_high = row["twin_interval_90"]
    assert t_low <= row["twin_difference"] <= t_high and row["twin_n_blasts_compared"] == 97
    assert row["twin_score"] == pytest.approx(row["score"]) and row["twin_comparator_score"] is not None


def test_ties_keep_the_first_and_a_missing_arm_or_candidate_gives_none(corpus):
    arms = {
        "first": _fake("first", 1.2),
        "second": _fake("second", 1.2),
        "shrunk-anchor-imputed": _fake("shrunk-anchor-imputed", 1.05),
    }
    row = _imputed_comparison(arms, _kept(arms, corpus), n_boot=20, boot_seed=0, blasts=corpus)
    assert row["comparator"] == "first" and row["scale_free_score"] is None
    assert criteria.evaluate_imputed(row)["clauses"]["not_below_scale_free"]["passes"] == "not evaluated"
    lone = {"first": arms["first"]}
    assert _imputed_comparison(lone, _kept(lone, corpus), n_boot=20, boot_seed=0, blasts=corpus) is None
    only = {
        "shrunk-anchor-imputed": arms["shrunk-anchor-imputed"],
        "oracle": _fake("oracle", 1.0, tier="control"),
    }
    assert _imputed_comparison(only, _kept(only, corpus), n_boot=20, boot_seed=0, blasts=corpus) is None


def test_a_twin_prediction_already_run_is_reused(corpus, monkeypatch):
    from blastfrag import benchmark

    arms = {"first": _fake("first", 1.3), "shrunk-anchor-imputed": _fake("shrunk-anchor-imputed", 1.05)}
    kept = _kept(arms, corpus)
    calls = []
    original = benchmark._score_grouped

    def spy(name, *args, **kwargs):
        calls.append(name)
        return original(name, *args, **kwargs)

    monkeypatch.setattr(benchmark, "_score_grouped", spy)
    twin_kept = {"shrunk-anchor-imputed": kept["shrunk-anchor-imputed"], "first": kept["first"]}
    _imputed_comparison(arms, kept, n_boot=10, boot_seed=0, blasts=corpus, twin_kept=twin_kept)
    assert calls == []
    _imputed_comparison(arms, kept, n_boot=10, boot_seed=0, blasts=corpus, twin_kept={})
    assert sorted(calls) == ["first", "shrunk-anchor-imputed"]


def test_the_statement_names_the_comparator_the_numbers_the_needs_and_the_cap(corpus):
    arms = {
        "first": _fake("first", 1.3),
        "scale-free-anchor": _fake("scale-free-anchor", 1.2),
        "shrunk-anchor-imputed": _fake("shrunk-anchor-imputed", 1.05),
    }
    row = _imputed_comparison(arms, _kept(arms, corpus), n_boot=20, boot_seed=0, blasts=corpus)
    verdict = criteria.evaluate_imputed(row)
    text = _imputed_statement(verdict)
    assert text.startswith("The shrunk Kuznetsov anchor with an imputed hole diameter")
    assert verdict["verdict"] in text and "first" in text and "needed 0.05" in text
    assert "twin-excluded" in text and "scale-free anchor" in text and "in-situ block" in text
    assert "\u2014" not in text


# -- the benchmark -----------------------------------------------------------------------------------

REDUCED = (
    "null", "quantile-boosting", "gaussian-process", "shrunk-anchor-transfer", "scale-free-anchor",
    "shrunk-anchor-imputed",
)


@pytest.fixture(scope="module")
def reduced(corpus):
    pytest.importorskip("sklearn")
    arms = default_arms()
    return run_benchmark(
        corpus, {k: arms[k] for k in REDUCED}, seed=0, n_repeats=2, n_boot=200, k_shot_draws=2
    )


def test_the_reduced_benchmark_carries_the_comparison_and_the_verdict(reduced):
    ext = reduced.extensions["shrunk_anchor_imputed"]
    assert ext["full_corpus_fit"]["n_diameter_sites"] == 9
    comparison = ext["comparison"]
    assert comparison["n_blasts_compared"] == 97
    assert comparison["score"] == pytest.approx(0.420, abs=0.0005)
    assert comparison["comparator"] in {"quantile-boosting", "gaussian-process"}
    assert comparison["twin_score"] == pytest.approx(0.370, abs=0.0005)
    assert comparison["twin_difference"] > 0.05 and comparison["twin_interval_90"][0] > 0.0
    assert comparison["scale_free_score"] == pytest.approx(0.2365, abs=0.002)
    v = reduced.verdict["proposed_methods"]["shrunk-anchor-imputed"]
    assert v["verdict"] == "supported"
    assert v["criterion_digest"] == criteria.digest(criteria.IMPUTED_KILL)
    assert v["statement"].startswith("The shrunk Kuznetsov anchor with an imputed hole diameter")
    assert v["comparator"] == comparison["comparator"]
    twin = reduced.extensions["twin_excluded"]["arms"]["shrunk-anchor-imputed"]
    assert twin["supports"]["all"]["score"]["r2_identity"] == pytest.approx(0.370, abs=0.0005)
    json.dumps(reduced.to_document(), allow_nan=False)


def test_a_run_holding_both_arms_gives_the_scale_free_anchor_the_imputed_arm_as_comparator(reduced):
    comparison = reduced.extensions["scale_free_anchor"]["comparison"]
    assert comparison["comparator"] == "shrunk-anchor-imputed"
    assert "shrunk-anchor-imputed" in comparison["candidates"]
    assert reduced.verdict["proposed_methods"]["scale-free-anchor"]["comparator"] == "shrunk-anchor-imputed"
    # the scale-free criterion and its comparison are unchanged: it still names no method of this package
    assert criteria.SCALE_FREE_KILL["data"]["comparator_rule"].endswith("ties keep the first in run order")


def test_the_scale_free_comparison_function_itself_is_unchanged_in_behaviour(corpus):
    arms = {"first": _fake("first", 1.3), "scale-free-anchor": _fake("scale-free-anchor", 1.05),
            "shrunk-anchor-imputed": _fake("shrunk-anchor-imputed", 1.01)}
    row = _scale_free_comparison(arms, _kept(arms, corpus), n_boot=20, boot_seed=0)
    assert row["comparator"] == "shrunk-anchor-imputed"


# -- the portable form -------------------------------------------------------------------------------


def _site_mean(document, batch):
    ln_k1 = [
        scale_free_term(b) + document["imputed_half_ln_d"]
        if not has_absolute_geometry(b)
        else math.log(kuznetsov_x50_m(reconstruct_pattern(b), 1.0))
        for b in batch
    ]
    zs = [(math.log(b.XB_m), math.log(b.H_over_B)) for b in batch]
    n = len(batch)
    return [sum(ln_k1) / n, sum(z[0] for z in zs) / n, sum(z[1] for z in zs) / n]


def test_the_portable_reader_reproduces_the_fitted_arm_on_every_site_batch_miami_included(corpus):
    with pytest.raises(PortableError):
        export_arm(ShrunkAnchorImputed())
    arm = ShrunkAnchorImputed().fit(corpus)
    document = json.loads(json.dumps(export_arm(arm)))
    assert document["kind"] == "shrunk-anchor" and document["transfer"] is True
    assert document["arm"] == "shrunk-anchor-imputed"
    assert document["imputed_half_ln_d"] == arm.half_ln_d
    assert "imputed_half_ln_d" in document["site_mean"] and "scale-free term" in document["site_mean"]
    assert "rock_factor" in document and "rock_factors" not in document
    by_site: dict[str, list] = {}
    for blast in corpus:
        by_site.setdefault(blast.site, []).append(blast)
    checked = 0
    for site, batch in by_site.items():
        site_mean = _site_mean(document, batch)
        for blast, prediction in zip(batch, arm.predict(batch)):
            value, reason = predict_portable(document, blast, site_mean=site_mean, site=site)
            assert reason is None
            assert value == pytest.approx(prediction.x50_m, rel=1e-12), (site, blast.blast_id)
            checked += 1
    assert checked == 97 and len(by_site["Miami"]) == 6
    value, reason = predict_portable(document, corpus[0], site_mean=[0.0, 0.0])
    assert value is None and "imputed_half_ln_d" in reason


@pytest.mark.parametrize("cls", [ShrunkAnchor, ShrunkAnchorTransfer])
def test_the_documents_of_the_two_existing_arms_read_as_before(corpus, cls):
    document = export_arm(cls().fit(corpus))
    assert document["imputed_half_ln_d"] is None
    old_keys = {
        "schema", "arm", "engine_version", "features", "plausible_x50_m", "provenance", "kind", "transfer",
        "w", "gamma", "grand_mean_ln_m", "inputs", "site_mean", "output",
        "rock_factor" if cls.transfer else "rock_factors",
    }
    assert set(document) == old_keys | {"imputed_half_ln_d", "predictive"}
    assert document["site_mean"] == (
        "three means over the blasts of the same site in the batch: ln of the Kuznetsov size at a "
        "rock factor of one (metres), ln XB_m and ln H_over_B; passed to the reader as site_mean"
    )
    assert document["output"] == (
        "ln x50 = (1 - w) (site level + gamma . (ln inputs - their site means)) + w grand mean, "
        "x50 = min(exp(ln x50), XB_m); the site level is ln A plus the site mean of ln k1"
    )
    value, reason = predict_portable(document, corpus[0], site_mean=[0.0, 0.0])
    assert value is None and reason == (
        "the shrunk anchor needs site_mean, the site means of ln k1, ln XB and ln H/B of its blasts"
    )
