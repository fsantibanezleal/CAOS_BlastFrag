"""The scale-free Kuznetsov anchor: reproduces the exploration's leave-one-site-out score on all 97 blasts,
answers Miami without a diameter, never reads x50 at predict, and is judged by its declared criterion."""

from __future__ import annotations

import dataclasses
import math
import re
from pathlib import Path

import numpy as np
import pytest

import blastfrag as bf
from blastfrag import criteria, scalefree
from blastfrag.benchmark import (
    TWIN_ARMS,
    _scale_free_comparison,
    _scale_free_statement,
    default_arms,
    run_benchmark,
)
from blastfrag.classical import kuznetsov_x50_m
from blastfrag.geometry import SITE_GEOMETRY, has_absolute_geometry, reconstruct_pattern
from blastfrag.metrics import score
from blastfrag.models import PLAUSIBLE_X50_M, Arm
from blastfrag.scalefree import (
    MIN_FACTOR_SITES,
    SIMPLEX,
    ScaleFreeAnchor,
    scale_free_term,
    unit_diameter_pattern,
)
from blastfrag.splits import leave_one_site_out, leave_one_site_out_twin_excluded
from blastfrag.types import Prediction


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


def _loso(corpus, splits=leave_one_site_out):
    blasts, preds, summaries = [], [], {}
    for split in splits(corpus):
        arm = ScaleFreeAnchor().fit(list(split.train))
        blasts += list(split.test)
        preds += arm.predict(list(split.test))
        summaries[split.test[0].site] = arm.fit_summary()
    return blasts, preds, summaries


@pytest.fixture(scope="module")
def run(corpus):
    return _loso(corpus)


# -- the scale-free term ---------------------------------------------------------------------------


def test_the_unit_pattern_is_a_device_not_a_reconstruction(corpus):
    b = corpus[0]
    p = unit_diameter_pattern(b)
    assert p.hole_diameter_mm == 1000.0 and p.burden_m == pytest.approx(b.B_over_D)
    assert p.spacing_m == pytest.approx(b.S_over_B * b.B_over_D)
    assert p.bench_height_m == pytest.approx(b.H_over_B * b.B_over_D)
    assert p.stemming_m == pytest.approx(b.T_over_B * b.B_over_D)
    assert p.powder_factor_kg_m3 == b.Pf_kg_m3 and p.subdrill_m == 0.0 and p.drill_deviation_m == 0.0
    assert p.staggered is False and p.explosive.name == "ANFO"
    assert p.provenance == (
        "unit hole diameter: the scale-free term of the Kuznetsov equation, not a reconstruction"
    )


def test_ln_k1_minus_half_ln_d_is_the_scale_free_term_for_every_blast_with_geometry(corpus):
    geo = [b for b in corpus if has_absolute_geometry(b)]
    assert len(geo) == 91
    worst = 0.0
    for b in geo:
        d_m = SITE_GEOMETRY[b.site].hole_diameter_mm / 1000.0
        ln_k1 = math.log(kuznetsov_x50_m(reconstruct_pattern(b), 1.0))
        worst = max(worst, abs(ln_k1 - 0.5 * math.log(d_m) - scale_free_term(b)))
    assert worst < 1e-9


def test_the_simplex_is_the_66_points_in_declared_order():
    assert len(SIMPLEX) == 66 and SIMPLEX[0] == (0.0, 0.0) and SIMPLEX[1] == (0.0, 0.1)
    assert SIMPLEX[-1] == (1.0, 0.0) and (0.8, 0.1) in SIMPLEX and MIN_FACTOR_SITES == 3
    assert all(round(a + b, 9) <= 1.0 for a, b in SIMPLEX)


# -- reproduction targets --------------------------------------------------------------------------


def test_leave_one_site_out_reproduces_the_exploration_over_all_97_blasts(run):
    blasts, preds, summaries = run
    s = score(blasts, preds)
    assert s.n_scored == 97 and s.n_abstained == 0
    assert s.r2_identity == pytest.approx(0.2365, abs=0.002)
    expected = {
        "Akdaglar": (0.4, 0.4), "Dongri-Buzurg": (0.8, 0.2), "Miami": (0.8, 0.1), "Reocin": (0.8, 0.1),
    }
    for site, summary in summaries.items():
        w = summary["weights"]
        assert (w["diameter_free"], w["block"]) == pytest.approx(expected.get(site, (0.8, 0.0))), site


def test_miami_is_answered_without_any_diameter(run):
    blasts, preds, _ = run
    miami = [(b, p) for b, p in zip(blasts, preds) if b.site == "Miami"]
    assert len(miami) == 6 and all(p.x50_m is not None for _, p in miami)
    assert not any(has_absolute_geometry(b) for b, _ in miami)
    mae = np.mean([abs(math.log(p.x50_m / b.x50_m)) for b, p in miami])
    assert mae == pytest.approx(0.1607, abs=0.002)


def test_twin_excluded_reproduces_the_exploration(corpus):
    blasts, preds, _ = _loso(corpus, leave_one_site_out_twin_excluded)
    assert score(blasts, preds).r2_identity == pytest.approx(0.043, abs=0.002)


def test_full_corpus_fit_and_the_field_holdout(corpus):
    arm = ScaleFreeAnchor().fit(corpus)
    summary = arm.fit_summary()
    assert summary["weights"] == pytest.approx({"diameter_free": 0.8, "block": 0.1, "grand_mean": 0.1})
    assert summary["selection"] == "w_d=0.8 w_x=0.1"
    assert summary["calibration"]["tau2"] == pytest.approx(0.2085, abs=0.001)
    assert summary["calibration"]["sig2"] == pytest.approx(0.0496, abs=0.001)
    assert summary["n_sites"] == 10 and summary["n_factor_sites"] == 9
    holdout = bf.load_field_holdout()
    preds = arm.predict(holdout)
    assert len(holdout) == 5 and all(p.x50_m is not None for p in preds)
    mae = np.mean([abs(math.log(p.x50_m / b.x50_m)) for b, p in zip(holdout, preds)])
    assert mae == pytest.approx(0.276, abs=0.002)


def test_fit_summary_carries_every_declared_key(corpus):
    s = ScaleFreeAnchor().fit(corpus).fit_summary()
    assert set(s) >= {
        "weights", "selection", "inner_scores", "selection_metric", "gamma", "rock_factor_line",
        "c_diameter_free", "c_block", "grand_mean_ln_m", "calibration", "n_sites", "n_factor_sites",
    }
    assert set(s["weights"]) == {"diameter_free", "block", "grand_mean"}
    assert len(s["inner_scores"]) == 66 and "0.8,0.1" in s["inner_scores"]
    assert len(s["gamma"]) == 2 and set(s["rock_factor_line"]) == {"intercept", "slope"}
    assert set(s["calibration"]) == {"tau2", "sig2"}
    assert s["inner_scores"]["0.8,0.1"] == pytest.approx(min(s["inner_scores"].values()))


# -- behaviour ---------------------------------------------------------------------------------------


def test_every_answer_is_inside_its_interval_and_at_most_the_block_size(run):
    blasts, preds, _ = run
    for b, p in zip(blasts, preds):
        assert p.x50_m <= b.XB_m + 1e-12
        assert PLAUSIBLE_X50_M[0] <= p.x50_m <= PLAUSIBLE_X50_M[1]
        low, high = p.interval_90_m
        assert low < p.x50_m < high
        assert set(p.detail) >= {
            "level_diameter_free_m", "level_block_m", "weights", "within_term", "capped",
        }


def test_the_interval_is_the_calibrated_lognormal_band(corpus):
    arm = ScaleFreeAnchor().fit(corpus)
    cal = arm.fit_summary()["calibration"]
    p = arm.predict_one(corpus[0])
    half = scalefree.Z90 * math.sqrt(cal["tau2"] + cal["sig2"])
    assert p.interval_90_m == pytest.approx((p.x50_m * math.exp(-half), p.x50_m * math.exp(half)))


def test_output_order_is_input_order_and_a_single_blast_equals_a_batch_of_one(corpus):
    arm = ScaleFreeAnchor().fit([b for b in corpus if b.site != "Soma"])
    soma = [b for b in corpus if b.site == "Soma"]
    mixed = [soma[2], next(b for b in corpus if b.site == "Miami"), soma[0]]
    out = arm.predict(mixed)
    assert [p.blast_id for p in out] == [b.blast_id for b in mixed]
    for b in soma[:3]:
        assert arm.predict_one(b).x50_m == arm.predict([b])[0].x50_m
        assert arm.predict([b])[0].detail["within_term"] == 0.0


def test_a_site_batch_ignores_the_other_sites_in_the_batch(corpus):
    arm = ScaleFreeAnchor().fit([b for b in corpus if b.site not in ("Soma", "Murgul")])
    soma = [b for b in corpus if b.site == "Soma"]
    murgul = [b for b in corpus if b.site == "Murgul"]
    alone = [p.x50_m for p in arm.predict(soma)]
    mixed = [p.x50_m for p in arm.predict(soma + murgul)][: len(soma)]
    assert alone == mixed


def test_predict_never_reads_the_measured_size(corpus):
    train = [b for b in corpus if b.site != "Miami"]
    test = [b for b in corpus if b.site == "Miami"]
    arm = ScaleFreeAnchor().fit(train)
    a = [p.x50_m for p in arm.predict(test)]
    b = [p.x50_m for p in arm.predict([dataclasses.replace(t, x50_m=None) for t in test])]
    c = [p.x50_m for p in arm.predict([dataclasses.replace(t, x50_m=9.0) for t in test])]
    assert a == b == c


def test_the_held_out_site_never_enters_a_fit(corpus, monkeypatch):
    seen = []
    original = ScaleFreeAnchor.fit

    def spy(self, blasts):
        seen.append({b.site for b in blasts})
        return original(self, blasts)

    monkeypatch.setattr(ScaleFreeAnchor, "fit", spy)
    for split in leave_one_site_out(corpus):
        ScaleFreeAnchor().fit(list(split.train))
        assert split.test[0].site not in seen[-1]
    assert len(seen) == 10
    # a measured size of the held-out site cannot move the prediction: only the training rows are fitted
    split = next(iter(leave_one_site_out(corpus)))
    spoiled = [dataclasses.replace(b, x50_m=9.0) for b in split.test]
    a = ScaleFreeAnchor().fit(list(split.train)).predict(spoiled)
    b = ScaleFreeAnchor().fit(list(split.train)).predict(list(split.test))
    assert [p.x50_m for p in a] == [p.x50_m for p in b]


def test_training_rows_without_a_size_are_ignored(corpus):
    train = [b for b in corpus if b.site != "Soma"]
    extra = dataclasses.replace(train[0], blast_id="no-size", x50_m=None)
    assert ScaleFreeAnchor().fit(train).fit_summary() == ScaleFreeAnchor().fit(train + [extra]).fit_summary()


def test_the_module_assumes_no_diameter_and_never_needs_the_geometry_gate():
    source = Path(scalefree.__file__).read_text(encoding="utf-8")
    code = "\n".join(line.split("#")[0] for line in source.splitlines())
    for forbidden in ("SITE_GEOMETRY", "has_absolute_geometry", "reconstruct_pattern", "GeometryUnavailable"):
        assert forbidden not in code
    assert re.findall(r"hole_diameter_mm\s*=\s*([^,)\s]+)", code) == ["1000.0"]


def test_fewer_than_three_factor_sites_raises(corpus):
    # Miami has no published rock factor: Soma, Reocin and Miami are two factor sites
    with pytest.raises(ValueError):
        ScaleFreeAnchor().fit([b for b in corpus if b.site in ("Soma", "Reocin", "Miami")])
    ScaleFreeAnchor().fit([b for b in corpus if b.site in ("Soma", "Reocin", "Murgul")])


def test_unfitted_arm_abstains(corpus):
    p = ScaleFreeAnchor().predict_one(corpus[0])
    assert p.x50_m is None and p.abstain_reason == "the scale-free anchor has not been fitted"


def test_provenance_and_registration():
    arm = ScaleFreeAnchor()
    assert arm.name == "scale-free-anchor" and arm.tier == "statistical" and arm.lane == "live"
    assert arm.provenance()["uses_site_constant"] is False
    assert arm.provenance()["in_sample_corpus"] is False and arm.provenance()["router_in_sample"] is False
    names = list(default_arms())
    assert names[names.index("shrunk-anchor-transfer") + 1] == "scale-free-anchor"
    assert "scale-free-anchor" in list(default_arms(include_learned=False))
    assert "scale-free-anchor" in TWIN_ARMS
    assert bf.ScaleFreeAnchor is ScaleFreeAnchor


# -- the criterion -----------------------------------------------------------------------------------


def _row(difference, low, high, mae=0.16, comparator_mae=0.5, n_no_geometry=6):
    return {
        "arm": "scale-free-anchor", "comparator": "quantile-boosting", "score": 0.24,
        "comparator_score": 0.24 - difference, "difference": difference, "interval_90": [low, high],
        "n_blasts_compared": 97, "no_geometry_mae_log": mae, "comparator_no_geometry_mae_log": comparator_mae,
        "n_no_geometry": n_no_geometry, "candidates": {"quantile-boosting": 0.19},
    }


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (_row(0.12, 0.02, 0.30), "supported"),
        (_row(0.05, 0.001, 0.1), "supported"),
        (_row(0.12, -0.01, 0.30), "partial"),
        (_row(0.12, 0.02, 0.30, mae=0.6), "partial"),
        (_row(0.12, 0.02, 0.30, n_no_geometry=0), "partial"),
        (_row(0.12, -0.01, 0.30, mae=0.6), "refuted"),
        (_row(0.04, 0.01, 0.1), "refuted"),
        (_row(-0.1, -0.3, 0.1), "refuted"),
    ],
)
def test_the_scale_free_verdict_table(row, expected):
    verdict = criteria.evaluate_scale_free(row)
    assert verdict["verdict"] == expected
    assert verdict["criterion_id"] == "scale-free-anchor"
    assert verdict["criterion_digest"] == criteria.digest(criteria.SCALE_FREE_KILL)
    assert verdict["interval_90"] == row["interval_90"]
    assert set(verdict["clauses"]) == {"score_margin", "interval_above_zero", "geometry_free"}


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


def test_the_comparator_rule_excludes_controls_in_sample_site_constant_and_abstaining_arms(corpus):
    arms = {
        "oracle": _fake("oracle", 1.0, tier="control"),
        "null": _fake("null", 1.001, tier="control"),
        "in-sample": _fake("in-sample", 1.002, in_sample_corpus=True),
        "site-constant": _fake("site-constant", 1.003, uses_site_constant=True),
        "router": _fake("router", 1.004, router_in_sample=True),
        "abstainer": _fake("abstainer", 1.005),
        "honest-b": _fake("honest-b", 1.8),
        "honest-a": _fake("honest-a", 1.3),
        "scale-free-anchor": _fake("scale-free-anchor", 1.01),
    }
    kept = _kept(arms, corpus, abstain_on=("abstainer",))
    row = _scale_free_comparison(arms, kept, n_boot=30, boot_seed=0)
    assert row["comparator"] == "honest-a"
    assert set(row["candidates"]) == {"honest-a", "honest-b"}
    assert row["arm"] == "scale-free-anchor" and row["n_blasts_compared"] == 97
    assert row["n_no_geometry"] == 6 and row["difference"] > 0
    assert row["no_geometry_mae_log"] == pytest.approx(math.log(1.01))
    assert row["comparator_no_geometry_mae_log"] == pytest.approx(math.log(1.3))
    low, high = row["interval_90"]
    assert low <= row["difference"] <= high


def test_ties_keep_the_first_in_run_order_and_a_missing_arm_or_candidate_gives_none(corpus):
    arms = {
        "first": _fake("first", 1.2),
        "second": _fake("second", 1.2),
        "scale-free-anchor": _fake("scale-free-anchor", 1.05),
    }
    row = _scale_free_comparison(arms, _kept(arms, corpus), n_boot=20, boot_seed=0)
    assert row["comparator"] == "first"
    lone = {"first": arms["first"]}
    assert _scale_free_comparison(lone, _kept(lone, corpus), n_boot=20, boot_seed=0) is None
    only = {"scale-free-anchor": arms["scale-free-anchor"], "oracle": _fake("oracle", 1.0, tier="control")}
    assert _scale_free_comparison(only, _kept(only, corpus), n_boot=20, boot_seed=0) is None


def test_the_statement_names_the_comparator_the_numbers_and_the_need(corpus):
    arms = {"first": _fake("first", 1.3), "scale-free-anchor": _fake("scale-free-anchor", 1.05)}
    row = _scale_free_comparison(arms, _kept(arms, corpus), n_boot=20, boot_seed=0)
    verdict = criteria.evaluate_scale_free(row)
    text = _scale_free_statement(verdict)
    assert text.startswith("The scale-free Kuznetsov anchor") and verdict["verdict"] in text
    assert "first" in text and "needed 0.05" in text and "6 blasts" in text


# -- the benchmark -----------------------------------------------------------------------------------

REDUCED = (
    "null", "oracle", "published-regression", "kuznetsov-transfer", "shrunk-anchor",
    "quantile-boosting", "gaussian-process", "scale-free-anchor",
)


@pytest.fixture(scope="module")
def reduced(corpus):
    pytest.importorskip("sklearn")
    arms = default_arms()
    return run_benchmark(
        corpus, {k: arms[k] for k in REDUCED}, seed=0, n_repeats=2, n_boot=200, k_shot_draws=2
    )


def test_the_reduced_benchmark_carries_the_comparison_and_the_verdict(reduced):
    ext = reduced.extensions["scale_free_anchor"]
    assert ext["full_corpus_fit"]["selection"] == "w_d=0.8 w_x=0.1"
    comparison = ext["comparison"]
    assert comparison["n_blasts_compared"] == 97 and comparison["n_no_geometry"] == 6
    assert comparison["score"] == pytest.approx(0.2365, abs=0.002)
    assert comparison["comparator"] in {"quantile-boosting", "gaussian-process"}
    v = reduced.verdict["proposed_methods"]["scale-free-anchor"]
    assert v["verdict"] in {"supported", "partial", "refuted"}
    assert v["criterion_digest"] == criteria.digest(criteria.SCALE_FREE_KILL)
    assert v["statement"].startswith("The scale-free Kuznetsov anchor")
    assert v["comparator"] == comparison["comparator"]
    twin = reduced.extensions["twin_excluded"]["arms"]["scale-free-anchor"]
    assert twin["supports"]["all"]["score"]["r2_identity"] == pytest.approx(0.043, abs=0.002)

# -- the portable form -------------------------------------------------------------------------------


def test_the_portable_reader_reproduces_the_fitted_arm_on_every_site_batch(corpus):
    import json

    from blastfrag.export import PortableError, export_arm, predict_portable

    with pytest.raises(PortableError):
        export_arm(ScaleFreeAnchor())
    arm = ScaleFreeAnchor().fit(corpus)
    document = json.loads(json.dumps(export_arm(arm)))
    assert document["kind"] == "scale-free-anchor" and document["inputs"] == ["XB_m", "H_over_B"]
    assert document["weights"] == {"diameter_free": 0.8, "block": 0.1}
    cal = arm.fit_summary()["calibration"]
    assert document["interval_sd_ln"] == pytest.approx(math.sqrt(cal["tau2"] + cal["sig2"]))
    assert document["z90"] == scalefree.Z90
    by_site: dict[str, list] = {}
    for blast in corpus:
        by_site.setdefault(blast.site, []).append(blast)
    checked = 0
    for site, batch in by_site.items():
        rows = [scalefree._Row(b, training=False) for b in batch]
        site_mean = [
            sum(r.s for r in rows) / len(rows),
            sum(r.ln_e for r in rows) / len(rows),
            sum(r.ln_xb for r in rows) / len(rows),
            sum(r.ln_hb for r in rows) / len(rows),
        ]
        for blast, prediction in zip(batch, arm.predict(batch)):
            value, reason = predict_portable(document, blast, site_mean=site_mean)
            assert value == pytest.approx(prediction.x50_m, rel=1e-12), (site, blast.blast_id)
            checked += 1
        value, reason = predict_portable(document, batch[0], site_mean=site_mean[:3])
        assert value is None and "four" in reason
    assert checked == 97
    value, reason = predict_portable(document, corpus[0])
    assert value is None and "scale-free term" in reason
