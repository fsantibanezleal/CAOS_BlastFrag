"""The protocol-sensitivity benchmark: the same arms, the same rows, three ways of splitting.

This is the module the whole package exists to support. The 2025 state of the art on this corpus
reports its headline from a random 80/20 split of 97 rows, 17 of which duplicate another row's
feature vector. Nothing in the literature reports what happens under a split that holds out whole
sites.

Running all three protocols and publishing the gap is the contribution. **Either sign of the gap is
a result**, and the kill criterion is declared before the run: if leave-one-site-out does not put the
best learned arm meaningfully above a constant predictor, that is what gets reported, in those words.

What 0.3.0 changed, and why. An adversarial re-run of 0.2.2 found four ways in which the reported
effects depended on the evaluation design rather than on the models, and each now has a mechanism
here:

1. The random protocols were one draw of about 19 test rows. They are now repeated (100 draws by
   default) and every arm carries its spread; the protocol gap is computed from the median.
2. Under leave-one-site-out the classical arms abstain on the one site with no hole diameter, so they
   were scored on fewer rows than the fitted arms. Every grouped score is now reported on two
   supports: every blast, and the blasts with resolvable geometry. The criterion is evaluated on both,
   and a verdict that differs between them is reported as depending on the row set.
3. No headline figure carried an interval. Grouped scores now carry a site-resampled 95 percent
   interval, because the site, not the blast, is the independent unit.
4. Arms whose coefficients were fitted on the corpus itself were listed among the arms that transfer.
   Every arm now declares what it was fitted on (:meth:`Arm.provenance`) and in-sample arms are
   reported separately.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

from . import criteria
from .geometry import has_absolute_geometry
from .metrics import (
    Score,
    bootstrap_crps_difference_interval,
    bootstrap_difference_interval,
    bootstrap_interval,
    bootstrap_interval_score_difference_interval,
    distribution_score,
    interval_score_ln,
    score,
    summarise_draws,
    training_mean,
)
from .models import Arm, NullModel
from .splits import REPEATED_PROTOCOLS, Split, all_protocols
from .types import Blast, Prediction

__all__ = [
    "ArmResult",
    "ProtocolResult",
    "BenchmarkResult",
    "run_benchmark",
    "run_fixed_holdout",
    "default_arms",
    "KILL_CRITERION",
    "KILL_MARGIN_OVER_NULL",
    "KILL_ROW_SETS",
    "KILL_CRITERION_DATA",
    "BENCHMARK_SCHEMA",
    "SUPPORTS",
    "PUBLISHED_RANDOM_SPLIT_R2",
    "PUBLISHED_NETWORK_WIDTHS",
    "network_width_sweep",
]

KILL_CRITERION = (
    "The learned tier counts as generalising across sites only if the best learned arm's variance "
    "explained under leave-one-site-out is BOTH positive and at least 0.10 above the null model's. "
    "Both halves are required: a margin over a null that is itself deeply negative is not skill, it "
    "is two models failing by different amounts."
)
"""Declared before the run, so the answer counts either way.

The second half of this criterion was added after the first run, and the reason is worth recording
because it is the failure mode the criterion exists to prevent. As first written the rule asked only
for a margin over the null. The run then produced a best learned arm at -0.034 against a null at
-0.216, and the rule declared that the learned tier generalises. It does not: an arm with negative
variance explained is worse than predicting a constant, and it had simply failed less badly than a
constant fitted to a different mix of sites.

The text has not changed since. 0.3.0 changes what is reported BESIDE it (two supports, intervals),
not the rule, because editing a declared criterion after seeing the data is the failure it guards.
"""

SUPPORTS: dict[str, Callable[[Blast], bool]] = {
    "all": lambda blast: True,
    "geometry": has_absolute_geometry,
}
"""The two row sets every grouped score is reported on.

``all`` is every blast. ``geometry`` is the blasts whose pattern geometry is resolvable, which are the
only rows on which the classical arms can answer; on this corpus that removes the six Miami blasts.
Comparing a classical score over 91 rows with a fitted score over 97 is comparing different
denominators, and on this corpus that difference decides the verdict.
"""

KILL_MARGIN_OVER_NULL = 0.10
"""The margin over the null model that the learned tier's best arm must clear, as a number.

It is the ``0.10`` of :data:`KILL_CRITERION`, kept beside the sentence so a reader of the benchmark (the
product's notebooks, its pages) reads the margin from here instead of typing it. The sentence and this value
are held together by a test, and the sentence itself is pinned by a hash."""

KILL_ROW_SETS: tuple[str, ...] = tuple(SUPPORTS)
"""The row sets the criterion is evaluated on: every blast, and the blasts with resolvable geometry."""

KILL_CRITERION_DATA: dict[str, object] = {
    "margin_over_null": KILL_MARGIN_OVER_NULL,
    "best_learned_must_be_positive": True,
    "row_sets": list(KILL_ROW_SETS),
    "protocol": "leave-one-site-out",
    "statistic": "r2_identity",
    "sentence": "KILL_CRITERION",
}
"""The criterion as data, for a reader that checks a verdict against it."""

BENCHMARK_SCHEMA = "blastfrag.benchmark/v3.2"
"""The schema of :meth:`BenchmarkResult.to_document`. Version 3.1 is additive over 3: every field a 3 reader
reads is present and unchanged, and the new fields (the predictive-distribution scores, the selections per
fit, the extensions of the proposed methods) are new keys beside them. Version 3.2 is additive over 3.1: the
three shrunk-anchor arms return a predictive distribution, so their protocol rows carry the distribution
scores, and ``extensions["anchor_predictive"]`` with ``verdict["proposed_methods"]["anchor-predictive"]``
are new keys."""

PUBLISHED_RANDOM_SPLIT_R2: dict[str, float] = {
    "stacking": 0.943,
    "svr-poly": 0.578,
}
"""Test-set figures Sui et al. 2025 (doi:10.3390/app15031254) report from one random 80/20 split of
these 97 blasts, for the two arms whose parameters the source states without ambiguity. Each is
placed within this package's own distribution of draws of the same protocol, so a reader can see
whether it is a typical draw or a favourable one.

The source also reports 0.797 for its random forest and 0.758 for XGBoost, but it prints two
parameter sets for those learners and does not say unambiguously which produced the figures, so
placing them in a distribution of draws made with one of the sets would compare unlike things."""


@dataclass(frozen=True, slots=True)
class ArmResult:
    """One arm's score under one protocol, with the abstentions it declared.

    For a repeated protocol ``score`` is the first draw (the seed the caller passed, which reproduces
    a single published split) and ``detail["repeats"]`` is the spread over every draw. For
    leave-one-site-out ``score`` is the pooled score over every blast and ``detail["supports"]``,
    ``detail["per_site"]`` and ``detail["predictions"]`` carry the rest.
    """

    arm: str
    tier: str
    protocol: str
    score: Score
    n_folds: int = 1
    detail: dict = field(default_factory=dict)

    def headline_r2(self) -> float | None:
        """The figure a reader should quote: the median draw for a repeated protocol, else the score."""
        repeats = self.detail.get("repeats")
        if repeats and repeats.get("n"):
            return float(repeats["median"])
        return self.score.r2_identity


@dataclass(frozen=True, slots=True)
class ProtocolResult:
    """Every arm under one protocol."""

    protocol: str
    n_folds: int
    arms: tuple[ArmResult, ...]
    repeated: bool = False

    def by_arm(self) -> dict[str, ArmResult]:
        return {r.arm: r for r in self.arms}

    def best(self, *, tier: str | None = None) -> ArmResult | None:
        candidates = [
            r
            for r in self.arms
            if r.headline_r2() is not None
            and r.tier not in {"control"}
            and (tier is None or r.tier == tier)
        ]
        return max(candidates, key=lambda r: r.headline_r2()) if candidates else None


@dataclass(frozen=True, slots=True)
class BenchmarkResult:
    """The whole sweep: every arm, every protocol, plus the verdict on the declared criterion."""

    protocols: tuple[ProtocolResult, ...]
    verdict: dict[str, object]
    dataset_digest: str
    provenance: dict[str, dict] = field(default_factory=dict)
    n_repeats: int = 1
    extensions: dict[str, object] = field(default_factory=dict)
    """What the proposed methods add beside the arms: the k-shot curve, the prior sweep, the posterior
    predictive check, the twin-excluded sensitivity, the residual learner's search and partial dependence."""

    def by_protocol(self) -> dict[str, ProtocolResult]:
        return {p.protocol: p for p in self.protocols}

    def table(self) -> list[dict[str, object]]:
        """A flat table, one row per arm per protocol, for export or for a screen."""
        rows: list[dict[str, object]] = []
        for protocol in self.protocols:
            for result in protocol.arms:
                rows.append(
                    {
                        "arm": result.arm,
                        "tier": result.tier,
                        "protocol": result.protocol,
                        "n_folds": result.n_folds,
                        "headline_r2_identity": result.headline_r2(),
                        **result.score.as_dict(),
                    }
                )
        return rows

    def to_document(self) -> dict[str, object]:
        """The whole result as a JSON-safe document, schema ``blastfrag.benchmark/v3.2``.

        Every v3 field keeps its place and meaning: ``verdict``, ``provenance``, ``dataset_digest``,
        ``n_repeats`` and ``protocols`` (arm by name, with its score and detail). v3.1 adds ``extensions``
        and ``verdict["proposed_methods"]``, so a reader written for v3 reads a v3.1 document unchanged;
        v3.2 adds ``extensions["anchor_predictive"]``,
        ``verdict["proposed_methods"]["anchor-predictive"]`` and the distribution scores of the anchor
        arms, again as new keys. The document is deterministic: its keys are strings and dumping it with
        sorted keys is byte-stable. """
        return {
            "schema": BENCHMARK_SCHEMA,
            "dataset_digest": self.dataset_digest,
            "n_repeats": self.n_repeats,
            "verdict": _json_safe(self.verdict),
            "provenance": _json_safe(self.provenance),
            "protocols": {
                p.protocol: {
                    "n_folds": p.n_folds,
                    "repeated": p.repeated,
                    "arms": {
                        a.arm: {
                            "tier": a.tier,
                            "n_folds": a.n_folds,
                            "score": _json_safe(a.score.as_dict()),
                            "detail": _json_safe(a.detail),
                        }
                        for a in p.arms
                    },
                }
                for p in self.protocols
            },
            "extensions": _json_safe(self.extensions),
        }


def _json_safe(value: object) -> object:
    """Plain dicts, lists, strings, numbers and None, whatever numpy or a dataclass put in."""
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items() if k != "_kept_predictions"}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if hasattr(value, "tolist"):
        return _json_safe(value.tolist())
    if hasattr(value, "as_dict"):
        return _json_safe(value.as_dict())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


# ---------------------------------------------------------------------------------------------
# Fitting and predicting one split
# ---------------------------------------------------------------------------------------------

def _fit_predict(
    factory: Callable[[], Arm], split: Split, summaries: list | None = None
) -> tuple[list[Blast], list[Prediction]]:
    """Fit a fresh arm on a split's training rows and predict its test rows.

    An arm that cannot be fitted on the split abstains on every test row with the reason, so a hole
    in a table is always explained.
    """
    arm = factory()
    try:
        arm.fit(split.train)
    except ValueError as exc:
        return list(split.test), [
            Prediction(
                method=arm.name,
                blast_id=blast.blast_id,
                x50_m=None,
                abstain_reason=f"could not fit on the {split.protocol} training rows: {exc}",
            )
            for blast in split.test
        ]
    if summaries is not None:
        summary = arm.fit_summary()
        if summary:
            summaries.append((split, summary))
    return list(split.test), arm.predict(split.test)


def _selection_counts(summaries: Sequence[tuple[Split, dict]]) -> dict[str, int]:
    """How often each setting an arm chose on its training rows was chosen, across folds or draws."""
    counts: dict[str, int] = {}
    for _split, summary in summaries:
        key = summary.get("selection")
        if key is not None:
            counts[str(key)] = counts.get(str(key), 0) + 1
    return dict(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])))


def _has_interval(predictions: Sequence[Prediction]) -> bool:
    return any(p.interval_90_m is not None for p in predictions)


def _score_repeated(
    name: str, factory: Callable[[], Arm], splits: Sequence[Split], protocol: str
) -> ArmResult:
    """Score every draw on its own and report the spread; the first draw is the headline score."""
    tier = factory().tier
    first: Score | None = None
    r2: list[float] = []
    rmse: list[float] = []
    kept: list[tuple[list[Blast], list[Prediction]]] = []
    summaries: list[tuple[Split, dict]] = []
    spread: dict[str, list[float]] = {}
    for split in splits:
        tested, predictions = _fit_predict(factory, split, summaries)
        kept.append((tested, predictions))
        if _has_interval(predictions):
            drawn = distribution_score(tested, predictions)
            for key in ("coverage_90", "crps_ln", "mae_log", "r2_ln", "mean_log_width_90"):
                if drawn[key] is not None:
                    spread.setdefault(key, []).append(drawn[key])  # type: ignore[arg-type]
        result = score(tested, predictions, method=name)
        if first is None:
            first = result
        if result.r2_identity is not None:
            r2.append(result.r2_identity)
        if result.rmse_m is not None:
            rmse.append(result.rmse_m)
    assert first is not None
    detail: dict = {
        "seeds": [s.seed for s in splits],
        "repeats": summarise_draws(r2),
        "rmse_repeats": summarise_draws(rmse),
        "draws_r2_identity": r2,
        _KEPT: kept,
    }
    if spread:
        # an arm that returns an interval: the spread over the draws of its probabilistic scores
        detail["distribution_repeats"] = {key: summarise_draws(values) for key, values in spread.items()}
    if summaries:
        detail["selection_counts"] = _selection_counts(summaries)
    return ArmResult(
        arm=name,
        tier=tier,
        protocol=protocol,
        score=first,
        n_folds=len(splits),
        detail=detail,
    )


def _per_site(tested: Sequence[Blast], predictions: Sequence[Prediction]) -> dict[str, dict]:
    """Error on each held-out site, which is where a transfer failure has a name."""
    by_id = {p.blast_id: p for p in predictions}
    out: dict[str, dict] = {}
    for site in sorted({b.site for b in tested}):
        rows = [b for b in tested if b.site == site and b.x50_m is not None]
        pairs = [
            (b.x50_m, by_id[b.blast_id].x50_m)
            for b in rows
            if by_id[b.blast_id].x50_m is not None
        ]
        entry: dict[str, object] = {
            "n_blasts": len(rows),
            "n_scored": len(pairs),
            "mean_measured_m": sum(b.x50_m for b in rows) / len(rows) if rows else None,
        }
        if pairs:
            errors = [p - m for m, p in pairs]  # type: ignore[operator]
            entry.update(
                {
                    "mean_predicted_m": sum(p for _, p in pairs) / len(pairs),  # type: ignore[misc]
                    "rmse_m": (sum(e * e for e in errors) / len(errors)) ** 0.5,
                    "mae_m": sum(abs(e) for e in errors) / len(errors),
                    "bias_m": sum(errors) / len(errors),
                }
            )
        else:
            entry["abstain_reason"] = next(
                (by_id[b.blast_id].abstain_reason for b in rows if by_id[b.blast_id].abstained),
                None,
            )
        out[site] = entry
    return out


def _score_grouped(
    name: str,
    factory: Callable[[], Arm],
    splits: Sequence[Split],
    protocol: str,
    *,
    n_boot: int,
    boot_seed: int,
) -> ArmResult:
    """Pool the out-of-fold predictions, then score them on each support with a site interval.

    Pooling rather than averaging per-fold scores is deliberate. A leave-one-site-out sweep has folds
    from 6 to 22 rows, and averaging their scores would weight a six-row site the same as a
    twenty-two-row one. Pooling scores every blast exactly once, on the fold where it was held out.
    """
    tier = factory().tier
    tested: list[Blast] = []
    predictions: list[Prediction] = []
    summaries: list[tuple[Split, dict]] = []
    for split in splits:
        t, p = _fit_predict(factory, split, summaries)
        tested.extend(t)
        predictions.extend(p)

    by_id = {p.blast_id: p for p in predictions}
    with_interval = _has_interval(predictions)
    supports: dict[str, dict] = {}
    headline: Score | None = None
    for support, keep in SUPPORTS.items():
        rows = [b for b in tested if keep(b)]
        preds = [by_id[b.blast_id] for b in rows]
        result = score(rows, preds, method=name)
        if support == "all":
            headline = result
        interval: list[float] | None = None
        if n_boot > 0 and result.r2_identity is not None:
            try:
                _point, low, high = bootstrap_interval(
                    rows, preds, unit="site", n_boot=n_boot, seed=boot_seed
                )
                interval = [low, high]
            except ValueError:
                interval = None
        supports[support] = {
            "score": result.as_dict(),
            "interval_95": interval,
            "n_sites": len({b.site for b in rows if not by_id[b.blast_id].abstained}),
        }
        if with_interval:
            supports[support]["distribution"] = distribution_score(rows, preds)
    assert headline is not None
    detail: dict = {
        "supports": supports,
        "per_site": _per_site(tested, predictions),
        "predictions": {
            p.blast_id: p.x50_m for p in predictions
        },
        _KEPT: (tested, predictions),
    }
    if with_interval:
        detail["intervals_90_m"] = {
            p.blast_id: list(p.interval_90_m) for p in predictions if p.interval_90_m is not None
        }
    if summaries:
        detail["fit_summaries"] = {
            s.detail.get("held_out_site", s.protocol): summary for s, summary in summaries
        }
        detail["selection_counts"] = _selection_counts(summaries)
    return ArmResult(
        arm=name,
        tier=tier,
        protocol=protocol,
        score=headline,
        n_folds=len(splits),
        detail=detail,
    )


_KEPT = "_kept_predictions"
"""Where a scorer leaves its predictions for the common-support pass, which removes them."""


def _answered(predictions: Sequence[Prediction]) -> set[str]:
    return {p.blast_id for p in predictions if not p.abstained}


def _on_rows(
    tested: Sequence[Blast], predictions: Sequence[Prediction], keep: set[str]
) -> tuple[list[Blast], list[Prediction]]:
    by_id = {p.blast_id: p for p in predictions}
    rows = [b for b in tested if b.blast_id in keep]
    return rows, [by_id[b.blast_id] for b in rows]


def _add_common_support(
    results: Sequence[ArmResult], *, repeated: bool, n_boot: int, boot_seed: int
) -> None:
    """Score every arm again on the rows that every size-predicting arm answered.

    ``score`` drops each arm's abstentions, so two arms in one table are otherwise scored on different
    rows. The size-predicting arms are the ones that answer at least one row in the protocol; the
    router predicts a group, answers none, and is left out so it cannot empty the intersection. The
    declared ``SUPPORTS`` and the verdict are not touched: this is a row set reported beside them, not
    one the criterion is re-evaluated on after the run.
    """
    if not results:
        return
    if repeated:
        draws = [r.detail[_KEPT] for r in results]
        size_arms = [
            i for i, kept in enumerate(draws) if any(_answered(p) for _t, p in kept)
        ]
        names = sorted(results[i].arm for i in size_arms)
        n_draws = len(draws[0])
        common_ids = [
            set.intersection(*(_answered(draws[i][d][1]) for i in size_arms)) if size_arms else set()
            for d in range(n_draws)
        ]
        for result, kept in zip(results, draws):
            per_draw: list[float | None] = []
            rmse: list[float] = []
            for (tested, predictions), keep in zip(kept, common_ids):
                rows, preds = _on_rows(tested, predictions, keep)
                if len(rows) < 2:
                    per_draw.append(None)
                    continue
                scored = score(rows, preds, method=result.arm)
                per_draw.append(scored.r2_identity)
                if scored.rmse_m is not None:
                    rmse.append(scored.rmse_m)
            result.detail["common"] = {
                "repeats": summarise_draws([v for v in per_draw if v is not None]),
                "rmse_repeats": summarise_draws(rmse),
                "n_rows": summarise_draws([float(len(k)) for k in common_ids]),
                "draws_r2_identity": per_draw,
                "arms": names,
            }
    else:
        pooled = [r.detail[_KEPT] for r in results]
        size_arms = [i for i, (_t, p) in enumerate(pooled) if _answered(p)]
        names = sorted(results[i].arm for i in size_arms)
        keep = set.intersection(*(_answered(pooled[i][1]) for i in size_arms)) if size_arms else set()
        for result, (tested, predictions) in zip(results, pooled):
            rows, preds = _on_rows(tested, predictions, keep)
            scored = score(rows, preds, method=result.arm)
            interval: list[float] | None = None
            if n_boot > 0 and scored.r2_identity is not None:
                try:
                    _point, low, high = bootstrap_interval(
                        rows, preds, unit="site", n_boot=n_boot, seed=boot_seed
                    )
                    interval = [low, high]
                except ValueError:
                    interval = None
            result.detail["common"] = {
                "score": scored.as_dict(),
                "interval_95": interval,
                "n_rows": len(rows),
                "n_sites": len({b.site for b in rows}),
                "arms": names,
            }
    for result in results:
        result.detail.pop(_KEPT, None)


# ---------------------------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------------------------

def run_benchmark(
    blasts: Sequence[Blast],
    arms: dict[str, Callable[[], Arm]],
    *,
    seed: int = 0,
    n_repeats: int = 100,
    n_boot: int = 2000,
    boot_seed: int = 0,
    extensions: bool = True,
    k_shot_draws: int | None = None,
) -> BenchmarkResult:
    """Score every arm under every protocol on the same corpus.

    ``arms`` maps a name to a **factory**, not an instance, because each fold needs a freshly
    initialised model. Reusing one instance across folds would let a fold's fit leak into the next.

    ``n_repeats`` draws of each random protocol are scored one by one, seeds ``seed`` onward;
    ``n_boot`` site resamples give the grouped intervals (0 skips them). With BLAS pinned to one thread
    the default run takes about three minutes on the default device, almost all of it the published
    network's Levenberg-Marquardt training; multi-threaded BLAS on a loaded machine can make it many
    times slower, because the network's matrices are too small to share.

    Every arm also carries ``detail["common"]``: its score on the rows every size-predicting arm
    answered, which is reported beside the declared supports and never decides the verdict.

    When the partially pooled rock factor, the site-centred residual or their comparators are among
    ``arms``, and ``extensions`` is true, the run also computes what those methods add beside the arms
    (``BenchmarkResult.extensions``): the k-shot calibration curve (``k_shot_draws`` seeded draws per site
    and revealed count, ``n_repeats`` by default), the prior sweep, the posterior predictive check, the
    twin-excluded sensitivity, and the residual learner's search and partial dependence; and the verdict
    carries the two declared kill criteria of those methods, evaluated, whatever they say.
    """
    from .datasets import compute_dataset_digest

    protocols = all_protocols(blasts, seed=seed, n_repeats=n_repeats)
    results: list[ProtocolResult] = []
    grouped_kept: dict[str, tuple[list[Blast], list[Prediction]]] = {}
    for protocol_name, splits in protocols.items():
        repeated = protocol_name in REPEATED_PROTOCOLS
        arm_results = [
            _score_repeated(name, factory, splits, protocol_name)
            if repeated
            else _score_grouped(
                name, factory, splits, protocol_name, n_boot=n_boot, boot_seed=boot_seed
            )
            for name, factory in arms.items()
        ]
        if not repeated:
            grouped_kept = {r.arm: r.detail[_KEPT] for r in arm_results}
        _add_common_support(arm_results, repeated=repeated, n_boot=n_boot, boot_seed=boot_seed)
        results.append(
            ProtocolResult(
                protocol=protocol_name,
                n_folds=len(splits),
                arms=tuple(arm_results),
                repeated=repeated,
            )
        )

    provenance: dict[str, dict] = {}
    for name, factory in arms.items():
        arm = factory()
        provenance[name] = {
            "tier": arm.tier,
            "lane": arm.lane,
            "source": arm.source,
            "shares_mean_size_with": arm.shares_mean_size_with,
            **arm.provenance(),
        }

    added = (
        _extensions(
            blasts, arms, results, grouped_kept,
            seed=seed, n_repeats=n_repeats, n_boot=n_boot, boot_seed=boot_seed,
            k_shot_draws=k_shot_draws,
        )
        if extensions
        else {}
    )
    return BenchmarkResult(
        protocols=tuple(results),
        verdict=_verdict(results, provenance, blasts, added),
        dataset_digest=compute_dataset_digest(blasts),
        provenance=provenance,
        n_repeats=n_repeats,
        extensions=added,
    )


# ---------------------------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------------------------

def _criterion_on(grouped: ProtocolResult, support: str) -> dict[str, object] | None:
    """Apply the declared kill criterion to one support of the grouped protocol."""

    def r2(result: ArmResult) -> float | None:
        return result.detail["supports"][support]["score"]["r2_identity"]

    learned = [
        r for r in grouped.arms if r.tier == "learned" and r.arm not in PROPOSED_ARMS and r2(r) is not None
    ]
    null = next((r for r in grouped.arms if r.arm == "null"), None)
    if not learned or null is None or r2(null) is None:
        return None
    best = max(learned, key=lambda r: r2(r))  # type: ignore[arg-type, return-value]
    best_r2 = float(r2(best))  # type: ignore[arg-type]
    null_r2 = float(r2(null))  # type: ignore[arg-type]
    margin = best_r2 - null_r2
    positive = best_r2 > 0.0
    return {
        "n_blasts": best.detail["supports"][support]["score"]["n_scored"]
        + best.detail["supports"][support]["score"]["n_abstained"],
        "best_learned_arm": best.arm,
        "best_learned_r2_identity": best_r2,
        "best_learned_interval_95": best.detail["supports"][support]["interval_95"],
        "null_r2_identity": null_r2,
        "null_pearson_r": null.detail["supports"][support]["score"]["pearson_r"],
        "margin_over_null": margin,
        "best_learned_is_positive": positive,
        "n_learned_arms_positive": sum(1 for r in learned if (r2(r) or 0.0) > 0.0),
        "n_learned_arms": len(learned),
        "generalises_across_sites": positive and margin >= KILL_MARGIN_OVER_NULL,
    }


def _verdict(
    results: Sequence[ProtocolResult],
    provenance: dict[str, dict],
    blasts: Sequence[Blast],
    added: dict[str, object] | None = None,
) -> dict[str, object]:
    """Apply the declared kill criterion on both supports, and measure the protocol gap."""
    by_protocol = {p.protocol: p for p in results}
    grouped = by_protocol.get("leave-one-site-out")
    verdict: dict[str, object] = {"criterion": KILL_CRITERION}
    if grouped is None:
        verdict["outcome"] = "not evaluated: no leave-one-site-out protocol was run"
        return verdict

    # The proposed methods are judged by their own criteria, whatever arms the published criterion found.
    proposed = _proposed_verdicts(grouped, added or {})
    if proposed:
        verdict["proposed_methods"] = proposed

    on = {support: _criterion_on(grouped, support) for support in SUPPORTS}
    if on["all"] is None:
        verdict["outcome"] = "not evaluated: the learned tier or the null model did not score"
        return verdict
    verdict["supports"] = on
    # The top-level fields are the "all" support: that is the row set the criterion was first applied
    # to, and keeping it there keeps the record continuous across releases.
    verdict.update({k: v for k, v in on["all"].items() if k != "n_blasts"})

    depends = on["geometry"] is not None and (
        on["geometry"]["generalises_across_sites"] != on["all"]["generalises_across_sites"]
    )
    verdict["depends_on_support"] = depends
    verdict["sites_outside_geometry_support"] = sorted(
        {b.site for b in blasts if not SUPPORTS["geometry"](b)}
    )

    # Which arms, other than in-sample ones, keep a positive score on an unseen site; which arms are
    # in sample and why; and which arms have an interval that clears zero at all.
    arms = grouped.by_arm()
    in_sample = sorted(n for n, p in provenance.items() if p.get("in_sample_corpus"))
    site_constant = sorted(n for n, p in provenance.items() if p.get("uses_site_constant"))
    verdict["in_sample_arms"] = [
        [name, arms[name].score.r2_identity, provenance[name]["fitted_on"]]
        for name in in_sample
        if name in arms and arms[name].score.r2_identity is not None
    ]
    verdict["site_constant_arms"] = site_constant
    verdict["arms_with_positive_variance_explained_across_sites"] = sorted(
        (
            [r.arm, r.score.r2_identity]
            for r in grouped.arms
            if r.tier != "control"
            and r.arm not in in_sample
            and r.score.r2_identity is not None
            and r.score.r2_identity > 0
        ),
        key=lambda pair: -pair[1],
    )
    intervals = {
        r.arm: {s: r.detail["supports"][s]["interval_95"] for s in SUPPORTS}
        for r in grouped.arms
        if r.tier != "control"
    }
    verdict["intervals_95"] = intervals
    verdict["arms_with_interval_above_zero"] = sorted(
        arm
        for arm, by_support in intervals.items()
        if arm not in in_sample
        and any(iv is not None and iv[0] > 0 for iv in by_support.values())
    )

    # The protocol gap, from the median random draw, so one lucky or unlucky split cannot set it.
    random_draw = by_protocol.get("random-8020")
    dedup_draw = by_protocol.get("dedup-random")
    if random_draw is not None:
        random_arms = random_draw.by_arm()
        gaps = {
            r.arm: random_arms[r.arm].headline_r2() - r.score.r2_identity
            for r in grouped.arms
            if r.arm in random_arms
            and r.score.r2_identity is not None
            and random_arms[r.arm].headline_r2() is not None
        }
        verdict["protocol_gap_random_minus_grouped"] = gaps
        verdict["protocol_gap_basis"] = (
            f"median of {random_draw.n_folds} random 80/20 draws minus the pooled "
            "leave-one-site-out score over every blast"
        )
        learned_gaps = sorted(
            gap for arm, gap in gaps.items() if arms[arm].tier == "learned" and arm not in PROPOSED_ARMS
        )
        if learned_gaps:
            mid = len(learned_gaps) // 2
            verdict["median_protocol_gap"] = (
                learned_gaps[mid]
                if len(learned_gaps) % 2
                else 0.5 * (learned_gaps[mid - 1] + learned_gaps[mid])
            )
            verdict["median_protocol_gap_over"] = "the learned arms"
        if dedup_draw is not None:
            dedup_arms = dedup_draw.by_arm()
            verdict["dedup_minus_random_median"] = {
                arm: dedup_arms[arm].headline_r2() - random_arms[arm].headline_r2()
                for arm in random_arms
                if arm in dedup_arms
                and arms.get(arm) is not None
                and arms[arm].tier != "control"
                and dedup_arms[arm].headline_r2() is not None
                and random_arms[arm].headline_r2() is not None
            }
        published: dict[str, dict] = {}
        for arm, value in PUBLISHED_RANDOM_SPLIT_R2.items():
            draws = random_arms.get(arm)
            values = draws.detail.get("draws_r2_identity") if draws is not None else None
            if values:
                published[arm] = {
                    "published": value,
                    "share_of_draws_below": sum(1 for v in values if v < value) / len(values),
                    "median_draw": draws.headline_r2(),
                }
        verdict["published_random_split_figures"] = published

    verdict["outcome"] = _outcome(on, depends, verdict)
    return verdict


# ---------------------------------------------------------------------------------------------
# The two proposed methods: what they add beside the arms, and their declared kill criteria
# ---------------------------------------------------------------------------------------------

PROPOSED_ARMS: tuple[str, ...] = (
    "pooled-rock-factor",
    "site-centred-residual",
    "shrunk-anchor",
    "shrunk-anchor-transfer",
)
"""The methods of this package. Each is judged by its own declared criterion (:mod:`blastfrag.criteria`),
never
by the criterion on the published learned predictors, whose arm set stays the published one."""

METHODS_OF_THIS_PACKAGE: tuple[str, ...] = (
    "pooled-rock-factor",
    "site-centred-residual",
    "shrunk-anchor",
    "shrunk-anchor-transfer",
    "scale-free-anchor",
    "shrunk-anchor-imputed",
)
"""The arms whose verdicts the benchmark writes under ``verdict["proposed_methods"]`` and their calibration
forms. The comparator rule of :data:`criteria.IMPUTED_KILL` never picks one of them."""

TWIN_ARMS: tuple[str, ...] = (
    "kuznetsov-transfer",
    "pooled-rock-factor",
    "site-centred-residual",
    "shrunk-anchor",
    "shrunk-anchor-transfer",
    "scale-free-anchor",
    "shrunk-anchor-imputed",
)
"""The arms re-scored with the twin of each held-out site removed from training."""

PRIOR_SWEEP_DRAWS = 30
"""Seeded draws per site in the k-shot point of each row of the prior sweep (the curve itself uses more)."""


def _plain(detail: dict) -> dict:
    """An arm's grouped result without the predictions and the working lists, for an extension block."""
    return {k: v for k, v in detail.items() if k not in {_KEPT, "predictions", "per_site"}}


def _residual_comparison(
    kept: dict[str, tuple[list[Blast], list[Prediction]]], *, n_boot: int, boot_seed: int
) -> dict[str, dict | None]:
    """The residual learner against the best Kuznetsov-family arm, on each declared row set.

    The family's best arm is chosen per row set by its own score; the difference and its site-resampled
    interval are then taken on the blasts both answered, so the two arms are compared on the same blasts.
    """
    name = "site-centred-residual"
    family = [a for a in criteria.RESIDUAL_KILL["data"]["family"] if a in kept]  # type: ignore[index]
    if name not in kept or not family:
        return {support: None for support in SUPPORTS}
    out: dict[str, dict | None] = {}
    for support, keep in SUPPORTS.items():
        tested, predictions = kept[name]
        rows = [b for b in tested if keep(b)]
        by_arm = {name: {p.blast_id: p for p in predictions}}
        for arm in family:
            by_arm[arm] = {p.blast_id: p for p in kept[arm][1]}
        standing = {
            arm: score(rows, [by_arm[arm][b.blast_id] for b in rows]).r2_identity for arm in family
        }
        standing = {a: v for a, v in standing.items() if v is not None}
        if not standing or score(rows, [by_arm[name][b.blast_id] for b in rows]).r2_identity is None:
            out[support] = None
            continue
        best = max(standing, key=lambda a: standing[a])
        a_preds = [by_arm[name][b.blast_id] for b in rows]
        b_preds = [by_arm[best][b.blast_id] for b in rows]
        common = [b for b, pa, pb in zip(rows, a_preds, b_preds) if not pa.abstained and not pb.abstained]
        entry: dict[str, object] = {
            "best_family_arm": best,
            "family_scores": standing,
            "n_blasts_compared": len(common),
            "score": score(common, a_preds).r2_identity,
            "best_family_score": score(common, b_preds).r2_identity,
            "difference": None,
            "interval_95": None,
        }
        if n_boot > 0 and len(common) >= 2:
            try:
                point, low, high = bootstrap_difference_interval(
                    rows, a_preds, b_preds, n_boot=n_boot, seed=boot_seed
                )
                entry.update({"difference": point, "interval_95": [low, high]})
            except ValueError:
                pass
        out[support] = entry
    return out


def _anchor_comparison(
    kept: dict[str, tuple[list[Blast], list[Prediction]]], *, n_boot: int, boot_seed: int
) -> dict[str, dict | None]:
    """Each shrunk-anchor arm against its declared comparator, on the blasts with resolvable geometry.

    The difference and its site-resampled interval (the level of :data:`criteria.ANCHOR_KILL`) are taken on
    the blasts both arms answered, so the two arms are compared on the same blasts.
    """
    data = criteria.ANCHOR_KILL["data"]
    assert isinstance(data, dict)
    keep = SUPPORTS[data["row_set"]]
    out: dict[str, dict | None] = {}
    for name, comparator in data["comparators"].items():
        if name not in kept or comparator not in kept:
            continue
        tested, a_all = kept[name]
        by_b = {p.blast_id: p for p in kept[comparator][1]}
        by_a = {p.blast_id: p for p in a_all}
        rows = [b for b in tested if keep(b)]
        a_preds = [by_a[b.blast_id] for b in rows]
        b_preds = [by_b[b.blast_id] for b in rows]
        common = [b for b, pa, pb in zip(rows, a_preds, b_preds) if not pa.abstained and not pb.abstained]
        entry: dict[str, object] = {
            "arm": name,
            "comparator": comparator,
            "row_set": data["row_set"],
            "n_blasts_compared": len(common),
            "score": score(common, a_preds).r2_identity,
            "comparator_score": score(common, b_preds).r2_identity,
            "difference": None,
            "interval_90": None,
            "n_boot": n_boot,
            "boot_seed": boot_seed,
        }
        if n_boot > 0 and len(common) >= 2:
            try:
                point, low, high = bootstrap_difference_interval(
                    rows, a_preds, b_preds, n_boot=n_boot, level=data["interval_level"], seed=boot_seed
                )
                entry.update({"difference": point, "interval_90": [low, high]})
            except ValueError:
                pass
        out[name] = entry
    return out


def _scale_free_comparison(
    arms: dict[str, Callable[[], Arm]],
    kept: dict[str, tuple[list[Blast], list[Prediction]]],
    *,
    n_boot: int,
    boot_seed: int,
) -> dict[str, object] | None:
    """The scale-free anchor against the best arm that answers every blast, on all blasts.

    The comparator follows ``comparator_rule`` of :data:`criteria.SCALE_FREE_KILL`: among the arms that
    answered every blast, whose tier is not control and whose ``in_sample_corpus``, ``uses_site_constant``
    and ``router_in_sample`` are all false (read from a fresh instance of each factory), the highest
    ``r2_identity``; ties keep the first in run order. Returns None when the arm did not run or no
    candidate answered every blast.
    """
    data = criteria.SCALE_FREE_KILL["data"]
    assert isinstance(data, dict)
    name = "scale-free-anchor"
    if name not in kept:
        return None
    tested, a_all = kept[name]
    by_a = {p.blast_id: p for p in a_all}
    candidates: dict[str, float] = {}
    for arm_name, factory in arms.items():
        if arm_name == name or arm_name not in kept:
            continue
        arm = factory()
        if arm.tier == "control" or arm.in_sample_corpus or arm.uses_site_constant or arm.router_in_sample:
            continue
        by_arm = {p.blast_id: p for p in kept[arm_name][1]}
        if any(by_arm[b.blast_id].abstained for b in tested):
            continue
        value = score(tested, [by_arm[b.blast_id] for b in tested]).r2_identity
        if value is not None:
            candidates[arm_name] = value
    if not candidates:
        return None
    best = None
    for arm_name, value in candidates.items():
        if best is None or value > candidates[best]:
            best = arm_name
    assert best is not None
    by_b = {p.blast_id: p for p in kept[best][1]}
    a_preds = [by_a[b.blast_id] for b in tested]
    b_preds = [by_b[b.blast_id] for b in tested]
    common = [b for b, pa, pb in zip(tested, a_preds, b_preds) if not pa.abstained and not pb.abstained]
    no_geometry = [b for b in common if not has_absolute_geometry(b) and b.x50_m is not None]

    def mae_log(preds: dict[str, Prediction]) -> float | None:
        if not no_geometry:
            return None
        errors = [abs(math.log(preds[b.blast_id].x50_m / b.x50_m)) for b in no_geometry]
        return float(sum(errors) / len(errors))

    entry: dict[str, object] = {
        "arm": name,
        "comparator": best,
        "row_set": data["row_set"],
        "candidates": candidates,
        "n_blasts_compared": len(common),
        "score": score(common, a_preds).r2_identity,
        "comparator_score": score(common, b_preds).r2_identity,
        "difference": None,
        "interval_90": None,
        "n_no_geometry": len(no_geometry),
        "no_geometry_mae_log": mae_log(by_a),
        "comparator_no_geometry_mae_log": mae_log(by_b),
        "n_boot": n_boot,
        "boot_seed": boot_seed,
    }
    if n_boot > 0 and len(common) >= 2:
        try:
            point, low, high = bootstrap_difference_interval(
                tested, a_preds, b_preds, n_boot=n_boot, level=data["interval_level"], seed=boot_seed
            )
            entry.update({"difference": point, "interval_90": [low, high]})
        except ValueError:
            pass
    return entry


def _imputed_comparison(
    arms: dict[str, Callable[[], Arm]],
    kept: dict[str, tuple[list[Blast], list[Prediction]]],
    *,
    n_boot: int,
    boot_seed: int,
    blasts: Sequence[Blast],
    twin_kept: dict[str, tuple[list[Blast], list[Prediction]]] | None = None,
) -> dict[str, object] | None:
    """The shrunk anchor with an imputed diameter against the best arm that answers every blast.

    The comparator follows ``comparator_rule`` of :data:`criteria.IMPUTED_KILL`: among the arms that answered
    every blast, whose tier is not control and whose ``in_sample_corpus``, ``uses_site_constant`` and
    ``router_in_sample`` are all false, excluding the arm itself and :data:`METHODS_OF_THIS_PACKAGE`, the
    highest ``r2_identity``; ties keep the first in run order. The same difference is taken in the
    twin-excluded run: both arms' leave-one-site-out predictions with the twin of each held-out site removed
    from training, taken from ``twin_kept`` where the twin extension already ran the arm and run here
    (``blasts`` is the corpus) where it did not, which is the case of a comparator outside :data:`TWIN_ARMS`.
    The score against the scale-free anchor is taken on the blasts both answered and is None when that arm
    did not run or did not answer every blast the arm and its comparator answered. Returns None when the arm
    did not run or no candidate answered every blast.
    """
    from .splits import leave_one_site_out_twin_excluded

    data = criteria.IMPUTED_KILL["data"]
    assert isinstance(data, dict)
    name = "shrunk-anchor-imputed"
    if name not in kept:
        return None
    tested, a_all = kept[name]
    by_a = {p.blast_id: p for p in a_all}
    candidates: dict[str, float] = {}
    for arm_name, factory in arms.items():
        if arm_name == name or arm_name in METHODS_OF_THIS_PACKAGE or arm_name not in kept:
            continue
        arm = factory()
        if arm.tier == "control" or arm.in_sample_corpus or arm.uses_site_constant or arm.router_in_sample:
            continue
        by_arm = {p.blast_id: p for p in kept[arm_name][1]}
        if any(by_arm[b.blast_id].abstained for b in tested):
            continue
        value = score(tested, [by_arm[b.blast_id] for b in tested]).r2_identity
        if value is not None:
            candidates[arm_name] = value
    if not candidates:
        return None
    best = None
    for arm_name, value in candidates.items():
        if best is None or value > candidates[best]:
            best = arm_name
    assert best is not None
    by_b = {p.blast_id: p for p in kept[best][1]}
    a_preds = [by_a[b.blast_id] for b in tested]
    b_preds = [by_b[b.blast_id] for b in tested]
    common = [b for b, pa, pb in zip(tested, a_preds, b_preds) if not pa.abstained and not pb.abstained]
    no_geometry = [b for b in common if not has_absolute_geometry(b) and b.x50_m is not None]
    entry: dict[str, object] = {
        "arm": name,
        "comparator": best,
        "row_set": data["row_set"],
        "candidates": candidates,
        "n_blasts_compared": len(common),
        "score": score(common, a_preds).r2_identity,
        "comparator_score": score(common, b_preds).r2_identity,
        "difference": None,
        "interval_90": None,
        "n_no_geometry": len(no_geometry),
        "n_no_geometry_capped": sum(1 for b in no_geometry if (by_a[b.blast_id].detail or {}).get("capped")),
        "no_geometry_mae_log": (
            float(
                sum(abs(math.log(by_a[b.blast_id].x50_m / b.x50_m)) for b in no_geometry) / len(no_geometry)
            )
            if no_geometry
            else None
        ),
        "twin_n_blasts_compared": None,
        "twin_score": None,
        "twin_comparator_score": None,
        "twin_difference": None,
        "twin_interval_90": None,
        "scale_free_score": None,
        "difference_to_scale_free": None,
        "difference_to_scale_free_interval_90": None,
        "n_boot": n_boot,
        "boot_seed": boot_seed,
    }
    level = data["interval_level"]
    if n_boot > 0 and len(common) >= 2:
        try:
            point, low, high = bootstrap_difference_interval(
                tested, a_preds, b_preds, n_boot=n_boot, level=level, seed=boot_seed
            )
            entry.update({"difference": point, "interval_90": [low, high]})
        except ValueError:
            pass

    reference = data["reference_arm"]
    if reference in kept:
        by_ref = {p.blast_id: p for p in kept[reference][1]}
        ref_preds = [by_ref[b.blast_id] for b in tested]
        if not any(by_ref[b.blast_id].abstained for b in common):
            entry["scale_free_score"] = score(common, ref_preds).r2_identity
            if n_boot > 0 and len(common) >= 2:
                try:
                    point, low, high = bootstrap_difference_interval(
                        tested, a_preds, ref_preds, n_boot=n_boot, level=level, seed=boot_seed
                    )
                    entry["difference_to_scale_free"] = point
                    entry["difference_to_scale_free_interval_90"] = [low, high]
                except ValueError:
                    pass
            if entry["difference_to_scale_free"] is None and entry["scale_free_score"] is not None:
                entry["difference_to_scale_free"] = entry["score"] - entry["scale_free_score"]  # type: ignore[operator]

    held = twin_kept if twin_kept is not None else {}  # shared: a comparator run here is reused by the caller
    splits: list | None = None

    def twin_of(arm_name: str) -> tuple[list[Blast], list[Prediction]]:
        nonlocal splits
        if arm_name not in held:
            if splits is None:
                splits = list(leave_one_site_out_twin_excluded(blasts))
            run = _score_grouped(
                arm_name, arms[arm_name], splits, "leave-one-site-out-twin-excluded",
                n_boot=0, boot_seed=boot_seed,
            )
            held[arm_name] = run.detail[_KEPT]
        return held[arm_name]

    t_tested, t_a_all = twin_of(name)
    t_by_a = {p.blast_id: p for p in t_a_all}
    t_by_b = {p.blast_id: p for p in twin_of(best)[1]}
    t_a = [t_by_a[b.blast_id] for b in t_tested]
    t_b = [t_by_b[b.blast_id] for b in t_tested]
    t_common = [b for b, pa, pb in zip(t_tested, t_a, t_b) if not pa.abstained and not pb.abstained]
    entry.update(
        {
            "twin_n_blasts_compared": len(t_common),
            "twin_score": score(t_common, t_a).r2_identity,
            "twin_comparator_score": score(t_common, t_b).r2_identity,
        }
    )
    if n_boot > 0 and len(t_common) >= 2:
        try:
            point, low, high = bootstrap_difference_interval(
                t_tested, t_a, t_b, n_boot=n_boot, level=level, seed=boot_seed
            )
            entry.update({"twin_difference": point, "twin_interval_90": [low, high]})
        except ValueError:
            pass
    return entry


def _predictive_comparator(
    arms: dict[str, Callable[[], Arm]],
    kept: dict[str, tuple[list[Blast], list[Prediction]]],
    *,
    own: str,
) -> tuple[str | None, dict[str, dict[str, object]]]:
    """The comparator of :data:`criteria.PREDICTIVE_KILL`, chosen by its rule, and every candidate considered.

    Among the arms of the run other than ``own``: not a method of this package, tier not control, and
    ``in_sample_corpus``, ``uses_site_constant`` and ``router_in_sample`` all false, that answered every
    blast of ``own``'s run with a predictive distribution, the lowest mean CRPS of ln x50 wins; ties keep the
    first in run order. Returns the name (None when no arm qualifies) and, per arm, ``eligible``,
    ``mean_crps`` and the ``reason`` it is not eligible.
    """
    tested = kept[own][0]
    candidates: dict[str, dict[str, object]] = {}
    for arm_name, factory in arms.items():
        if arm_name == own or arm_name not in kept:
            continue
        arm = factory()
        entry: dict[str, object] = {"eligible": False, "mean_crps": None, "reason": None}
        candidates[arm_name] = entry
        if arm_name in METHODS_OF_THIS_PACKAGE:
            entry["reason"] = "a method of this package"
            continue
        if arm.tier == "control" or arm.in_sample_corpus or arm.uses_site_constant or arm.router_in_sample:
            entry["reason"] = "not fitted on the training rows only, or a control"
            continue
        by_arm = {p.blast_id: p for p in kept[arm_name][1]}
        rows = [by_arm.get(b.blast_id) for b in tested]
        if any(p is None or p.abstained or p.distribution is None for p in rows):
            entry["reason"] = "does not answer every blast with a distribution"
            continue
        values = [p.distribution.crps(math.log(b.x50_m)) for b, p in zip(tested, rows)]  # type: ignore[union-attr,arg-type]
        entry.update({"eligible": True, "mean_crps": float(sum(values) / len(values))})
    best = None
    for arm_name, entry in candidates.items():
        if entry["eligible"] and (best is None or entry["mean_crps"] < candidates[best]["mean_crps"]):  # type: ignore[operator]
            best = arm_name
    return best, candidates


def _mean_crps(blasts: Sequence[Blast], preds: Sequence[Prediction]) -> float | None:
    values = [
        p.distribution.crps(math.log(b.x50_m))  # type: ignore[union-attr,arg-type]
        for b, p in zip(blasts, preds)
        if not p.abstained and p.distribution is not None and b.x50_m is not None
    ]
    return float(sum(values) / len(values)) if values else None


def _mean_interval_score(blasts: Sequence[Blast], preds: Sequence[Prediction]) -> float | None:
    values = [
        interval_score_ln(math.log(p.interval_90_m[0]), math.log(p.interval_90_m[1]), math.log(b.x50_m))
        for b, p in zip(blasts, preds)
        if not p.abstained and p.interval_90_m is not None and b.x50_m is not None
    ]
    return float(sum(values) / len(values)) if values else None


def _by_k(curve: dict[str, object], k: int) -> dict[str, object]:
    return next((r["anchor"] for r in curve["by_k"] if r["k"] == k), {})  # type: ignore[index,union-attr]


def _predictive_comparison(
    arms: dict[str, Callable[[], Arm]],
    kept: dict[str, tuple[list[Blast], list[Prediction]]],
    *,
    blasts: Sequence[Blast],
    n_boot: int,
    boot_seed: int,
    draws: int,
    seed: int,
    pooled_shot: dict[str, object] | None,
    twin_kept: dict[str, tuple[list[Blast], list[Prediction]]],
) -> dict[str, object]:
    """The censored predictive of the imputed shrunk anchor against the comparator of
    :data:`criteria.PREDICTIVE_KILL`, with everything the criterion reads (see
    :func:`criteria.evaluate_predictive`) and what is reported beside it.

    The mean CRPS of ln x50 over all blasts and the difference with its site-resampled interval, in the plain
    and the twin-excluded run; the coverage and width of the 90 percent intervals at zero blasts (the
    plain run) and at three revealed blasts (the k-shot curve over all blasts); the CRPS at three
    revealed blasts on the blasts with resolvable geometry beside the pooled rock factor's from its own
    k-shot curve; and the interval score against quantile boosting, reported and never deciding.
    """
    from .anchored import k_shot_curve
    from .splits import leave_one_site_out_twin_excluded

    data = criteria.PREDICTIVE_KILL["data"]
    assert isinstance(data, dict)
    name = str(data["arm"])
    tested, a_all = kept[name]
    comparator, candidates = _predictive_comparator(arms, kept, own=name)
    by_a = {p.blast_id: p for p in a_all}
    a_preds = [by_a[b.blast_id] for b in tested]
    k = int(data["k"])
    curves = {
        "geometry": k_shot_curve(blasts, type(arms[name]()), n_draws=draws, seed=seed),
        "all": k_shot_curve(blasts, type(arms[name]()), n_draws=draws, seed=seed, row_set="all"),
    }
    zero = distribution_score(tested, a_preds)
    three = _by_k(curves["all"], k)
    pooled_k3 = None
    if pooled_shot is not None:
        pooled_k3 = next((r["pooled"]["crps_ln"] for r in pooled_shot["by_k"] if r["k"] == k), None)  # type: ignore[index]
    entry: dict[str, object] = {
        "arm": name,
        "comparator": comparator,
        "row_set": data["row_set"],
        "criterion_id": criteria.PREDICTIVE_KILL["id"],
        "comparator_rule": data["comparator_rule"],
        "candidates": candidates,
        "n_blasts_compared": None,
        "score": _mean_crps(tested, a_preds),
        "comparator_score": None,
        "difference": None,
        "interval_90": None,
        "twin_n_blasts_compared": None,
        "twin_score": None,
        "twin_comparator_score": None,
        "twin_difference": None,
        "twin_interval_90": None,
        "coverage_k0": zero["coverage_90"],
        "mean_log_width_k0": zero["mean_log_width_90"],
        "n_scored_k0": zero["n_scored"],
        "coverage_k3": three.get("coverage_90"),
        "mean_log_width_k3": three.get("mean_log_width_90"),
        "crps_k3": three.get("crps_ln"),
        "k3_geometry_score": _by_k(curves["geometry"], k).get("crps_ln"),
        "k3_pooled_score": pooled_k3,
        "interval_score": None,
        "k_shot": curves,
        "n_boot": n_boot,
        "boot_seed": boot_seed,
    }
    if comparator is None:
        return entry
    level = data["interval_level"]
    by_b = {p.blast_id: p for p in kept[comparator][1]}
    b_preds = [by_b[b.blast_id] for b in tested]
    entry["comparator_score"] = _mean_crps(tested, b_preds)
    entry["n_blasts_compared"] = sum(
        1 for pa, pb in zip(a_preds, b_preds) if not pa.abstained and not pb.abstained
    )
    if n_boot > 0:
        try:
            point, low, high = bootstrap_crps_difference_interval(
                tested, a_preds, b_preds, n_boot=n_boot, level=level, seed=boot_seed
            )
            entry.update({"difference": point, "interval_90": [low, high]})
        except ValueError:
            pass

    held = twin_kept
    for arm_name in (name, comparator):
        if arm_name not in held:
            run = _score_grouped(
                arm_name, arms[arm_name], list(leave_one_site_out_twin_excluded(blasts)),
                "leave-one-site-out-twin-excluded", n_boot=0, boot_seed=boot_seed,
            )
            held[arm_name] = run.detail[_KEPT]
    t_tested, t_a_all = held[name]
    t_by_a = {p.blast_id: p for p in t_a_all}
    t_by_b = {p.blast_id: p for p in held[comparator][1]}
    t_a = [t_by_a[b.blast_id] for b in t_tested]
    t_b = [t_by_b[b.blast_id] for b in t_tested]
    entry.update(
        {
            "twin_n_blasts_compared": sum(
                1 for pa, pb in zip(t_a, t_b) if not pa.abstained and not pb.abstained
            ),
            "twin_score": _mean_crps(t_tested, t_a),
            "twin_comparator_score": _mean_crps(t_tested, t_b),
        }
    )
    if n_boot > 0:
        try:
            point, low, high = bootstrap_crps_difference_interval(
                t_tested, t_a, t_b, n_boot=n_boot, level=level, seed=boot_seed
            )
            entry.update({"twin_difference": point, "twin_interval_90": [low, high]})
        except ValueError:
            pass

    interval_only = "quantile-boosting"
    if interval_only in kept:
        by_q = {p.blast_id: p for p in kept[interval_only][1]}
        q_preds = [by_q[b.blast_id] for b in tested]
        both = [(b, pa, pq) for b, pa, pq in zip(tested, a_preds, q_preds)
                if pa.interval_90_m is not None and pq.interval_90_m is not None]
        if both:
            rows, pa_rows, pq_rows = (list(x) for x in zip(*both))
            block: dict[str, object] = {
                "comparator": interval_only,
                "n_blasts_compared": len(rows),
                "score": _mean_interval_score(rows, pa_rows),
                "comparator_score": _mean_interval_score(rows, pq_rows),
                "difference": None,
                "difference_interval_90": None,
                "alpha": 0.10,
                "deciding": False,
            }
            if n_boot > 0:
                try:
                    point, low, high = bootstrap_interval_score_difference_interval(
                        tested, a_preds, q_preds, n_boot=n_boot, level=level, seed=boot_seed
                    )
                    block.update({"difference": point, "difference_interval_90": [low, high]})
                except ValueError:
                    pass
            entry["interval_score"] = block
    return entry


def _extensions(
    blasts: Sequence[Blast],
    arms: dict[str, Callable[[], Arm]],
    results: Sequence[ProtocolResult],
    kept: dict[str, tuple[list[Blast], list[Prediction]]],
    *,
    seed: int,
    n_repeats: int,
    n_boot: int,
    boot_seed: int,
    k_shot_draws: int | None,
) -> dict[str, object]:
    """Everything the proposed methods add beside the arms (see :func:`run_benchmark`)."""
    from .pooling import k_shot_curve, posterior_predictive_check, prior_sensitivity
    from .splits import TWIN_SITES, leave_one_site_out_twin_excluded

    out: dict[str, object] = {}
    grouped = next((p for p in results if p.protocol == "leave-one-site-out"), None)
    draws = n_repeats if k_shot_draws is None else k_shot_draws

    if "pooled-rock-factor" in arms:
        out["pooled_rock_factor"] = {
            "k_shot": k_shot_curve(blasts, n_draws=draws, seed=seed),
            "prior_sensitivity": prior_sensitivity(
                blasts, k_shot_draws=min(draws, PRIOR_SWEEP_DRAWS), seed=seed
            ),
            "posterior_predictive_check": posterior_predictive_check(blasts),
            "full_corpus_fit": arms["pooled-rock-factor"]().fit(blasts).fit_summary(),
        }

    if "site-centred-residual" in arms:
        residual = arms["site-centred-residual"]().fit(blasts)
        out["site_centred_residual"] = {
            "full_corpus_fit": residual.fit_summary(),
            "search": residual.search,
            "partial_dependence": residual.partial_dependence(),  # type: ignore[attr-defined]
            "comparison": _residual_comparison(kept, n_boot=n_boot, boot_seed=boot_seed),
        }

    anchor_names = [n for n in criteria.ANCHOR_KILL["data"]["comparators"] if n in arms]  # type: ignore[index]
    if anchor_names:
        from .anchored import k_shot_curve as anchor_k_shot

        out["shrunk_anchor"] = {
            "full_corpus_fit": {n: arms[n]().fit(blasts).fit_summary() for n in anchor_names},
            "comparison": _anchor_comparison(kept, n_boot=n_boot, boot_seed=boot_seed),
            "k_shot": {
                n: anchor_k_shot(blasts, type(arms[n]()), n_draws=draws, seed=seed) for n in anchor_names
            },
        }

    if "scale-free-anchor" in arms:
        out["scale_free_anchor"] = {
            "full_corpus_fit": arms["scale-free-anchor"]().fit(blasts).fit_summary(),
            "comparison": _scale_free_comparison(arms, kept, n_boot=n_boot, boot_seed=boot_seed),
        }

    twin_kept: dict[str, tuple[list[Blast], list[Prediction]]] = {}
    twin_names = [name for name in TWIN_ARMS if name in arms]
    if twin_names and grouped is not None:
        splits = list(leave_one_site_out_twin_excluded(blasts))
        twin: dict[str, object] = {"twins": dict(TWIN_SITES), "n_folds": len(splits), "arms": {}}
        plain = grouped.by_arm()
        for name in twin_names:
            run = _score_grouped(
                name,
                arms[name],
                splits,
                "leave-one-site-out-twin-excluded",
                n_boot=n_boot,
                boot_seed=boot_seed,
            )
            twin_kept[name] = run.detail[_KEPT]
            twin["arms"][name] = {  # type: ignore[index]
                **_plain(run.detail),
                "per_site": run.detail["per_site"],
                "plain_supports": plain[name].detail["supports"] if name in plain else None,
            }
        out["twin_excluded"] = twin

    if "shrunk-anchor-imputed" in arms:
        out["shrunk_anchor_imputed"] = {
            "full_corpus_fit": arms["shrunk-anchor-imputed"]().fit(blasts).fit_summary(),
            "comparison": _imputed_comparison(
                arms, kept, n_boot=n_boot, boot_seed=boot_seed, blasts=blasts, twin_kept=twin_kept
            ),
        }
        out["anchor_predictive"] = _predictive_comparison(
            arms, kept, blasts=blasts, n_boot=n_boot, boot_seed=boot_seed, draws=draws, seed=seed,
            pooled_shot=(out.get("pooled_rock_factor") or {}).get("k_shot"),  # type: ignore[union-attr]
            twin_kept=twin_kept,
        )
    return out


def _proposed_verdicts(grouped: ProtocolResult, added: dict[str, object]) -> dict[str, object]:
    """Apply the declared kill criteria to the measured numbers, and say what the result is."""
    arms = grouped.by_arm()
    out: dict[str, object] = {}

    pooled = arms.get("pooled-rock-factor")
    transfer = arms.get("kuznetsov-transfer")
    shot = (added.get("pooled_rock_factor") or {}).get("k_shot")  # type: ignore[union-attr]
    if pooled is not None:
        try:
            if transfer is None or shot is None:
                raise KeyError("the transfer arm or the k-shot curve was not run")
            geo = pooled.detail["supports"]["geometry"]
            evaluated = criteria.evaluate_pooled(
                k0_score=geo["score"]["r2_identity"],
                transfer_score=transfer.detail["supports"]["geometry"]["score"]["r2_identity"],
                coverage_90=geo["distribution"]["coverage_90"],
                k3_median_site_mae=shot["median_site_mae_log"]["3"]["pooled"],
                transfer_k0_median_site_mae=shot["median_site_mae_log"]["0"]["comparator"],
            )
            evaluated["statement"] = _pooled_statement(evaluated)
        except (KeyError, TypeError) as exc:
            evaluated = {
                "criterion_id": criteria.POOLED_KILL["id"],
                "criterion_digest": criteria.digest(criteria.POOLED_KILL),
                "verdict": "not evaluated",
                "reason": f"{type(exc).__name__}: {exc}",
            }
        out["pooled-rock-factor"] = evaluated

    if "site-centred-residual" in arms:
        comparison = (added.get("site_centred_residual") or {}).get("comparison")  # type: ignore[union-attr]
        if comparison is None:
            evaluated = {
                "criterion_id": criteria.RESIDUAL_KILL["id"],
                "criterion_digest": criteria.digest(criteria.RESIDUAL_KILL),
                "verdict": "not evaluated",
                "reason": "the extensions were not run",
            }
        else:
            evaluated = criteria.evaluate_residual(comparison)
            evaluated["statement"] = _residual_statement(evaluated)
        out["site-centred-residual"] = evaluated

    comparison = (added.get("shrunk_anchor") or {}).get("comparison") or {}  # type: ignore[union-attr]
    for name in criteria.ANCHOR_KILL["data"]["comparators"]:  # type: ignore[index]
        if name not in arms:
            continue
        row = comparison.get(name)
        if row is None or row.get("interval_90") is None:
            out[name] = {
                "criterion_id": criteria.ANCHOR_KILL["id"],
                "criterion_digest": criteria.digest(criteria.ANCHOR_KILL),
                "arm": name,
                "verdict": "not evaluated",
                "reason": (
                    "the extensions were not run" if row is None else "the comparison could not be scored"
                ),
            }
            continue
        evaluated = criteria.evaluate_anchor(row)
        evaluated["statement"] = _anchor_statement(evaluated)
        out[name] = evaluated

    if "scale-free-anchor" in arms:
        row = (added.get("scale_free_anchor") or {}).get("comparison")  # type: ignore[union-attr]
        if row is None or row.get("interval_90") is None:
            out["scale-free-anchor"] = {
                "criterion_id": criteria.SCALE_FREE_KILL["id"],
                "criterion_digest": criteria.digest(criteria.SCALE_FREE_KILL),
                "arm": "scale-free-anchor",
                "verdict": "not evaluated",
                "reason": (
                    "the extensions were not run, or no arm answered every blast"
                    if row is None
                    else "the comparison could not be scored"
                ),
            }
        else:
            evaluated = criteria.evaluate_scale_free(row)
            evaluated["statement"] = _scale_free_statement(evaluated)
            out["scale-free-anchor"] = evaluated

    if "shrunk-anchor-imputed" in arms:
        row = (added.get("shrunk_anchor_imputed") or {}).get("comparison")  # type: ignore[union-attr]
        if row is None or row.get("interval_90") is None:
            out["shrunk-anchor-imputed"] = {
                "criterion_id": criteria.IMPUTED_KILL["id"],
                "criterion_digest": criteria.digest(criteria.IMPUTED_KILL),
                "arm": "shrunk-anchor-imputed",
                "verdict": "not evaluated",
                "reason": (
                    "the extensions were not run, or no arm answered every blast"
                    if row is None
                    else "the comparison could not be scored"
                ),
            }
        else:
            evaluated = criteria.evaluate_imputed(row)
            evaluated["statement"] = _imputed_statement(evaluated)
            out["shrunk-anchor-imputed"] = evaluated

    if "shrunk-anchor-imputed" in arms:
        row = added.get("anchor_predictive")
        if row is None or row.get("interval_90") is None or row.get("twin_interval_90") is None:  # type: ignore[union-attr]
            out["anchor-predictive"] = {
                "criterion_id": criteria.PREDICTIVE_KILL["id"],
                "criterion_digest": criteria.digest(criteria.PREDICTIVE_KILL),
                "arm": "shrunk-anchor-imputed",
                "verdict": "not evaluated",
                "reason": (
                    "the extensions were not run" if row is None else
                    "no arm qualified as the comparator, or a difference interval could not be scored"
                ),
            }
        else:
            evaluated = criteria.evaluate_predictive(row)  # type: ignore[arg-type]
            evaluated["statement"] = _predictive_statement(evaluated)
            out["anchor-predictive"] = evaluated

    calibrated = criteria.CALIBRATION_KILL["data"]["arm"]  # type: ignore[index]
    if calibrated in arms:
        curve = ((added.get("shrunk_anchor") or {}).get("k_shot") or {}).get(calibrated)  # type: ignore[union-attr]
        pooled_shot = (added.get("pooled_rock_factor") or {}).get("k_shot")  # type: ignore[union-attr]
        if curve is None:
            out["shrunk-anchor-calibration"] = {
                "criterion_id": criteria.CALIBRATION_KILL["id"],
                "criterion_digest": criteria.digest(criteria.CALIBRATION_KILL),
                "arm": calibrated,
                "verdict": "not evaluated",
                "reason": "the extensions were not run",
            }
        else:
            pooled_k3 = None
            if pooled_shot is not None:
                pooled_k3 = pooled_shot["median_site_mae_log"].get("3", {}).get("pooled")
            evaluated = criteria.evaluate_calibration(curve, pooled_k3)
            evaluated["statement"] = _calibration_statement(evaluated)
            out["shrunk-anchor-calibration"] = evaluated
    return out


def _pooled_statement(v: dict) -> str:
    c = v["clauses"]
    parts = [
        f"The partially pooled rock factor is {v['verdict']} by its declared criterion. At zero revealed "
        f"blasts it scores {c['k0_score']['value']:.3f} against a floor of {c['k0_score']['floor']:.3f}, "
        f"and its 90 percent intervals cover {c['coverage_90']['value']:.3f} of the held-out blasts "
        f"(floor {c['coverage_90']['floor']:.2f}). At three revealed blasts the median site's absolute log "
        f"error is {c['k3_gain']['k3_median_site_mae_log']:.3f} against "
        f"{c['k3_gain']['transfer_k0_median_site_mae_log']:.3f} for the transfer arm with none, a gain of "
        f"{c['k3_gain']['value']:.3f} (needed {c['k3_gain']['floor']:.2f})."
    ]
    if v["verdict"] == "partial":
        parts.append(
            "The intervals are calibrated and the point score holds, "
            "but three blasts did not measurably help."
        )
    return " ".join(parts)


def _residual_statement(v: dict) -> str:
    parts = [f"The site-centred residual learner is {v['verdict']} by its declared criterion."]
    for name, row in v["supports"].items():
        if row.get("evaluated"):
            low, high = row["interval_95"]
            parts.append(
                f"On the {name} row set it scores {row['score']:.3f} against {row['best_family_score']:.3f} "
                f"for {row['best_family_arm']}, a difference of {row['difference']:.3f} "
                f"(95 percent interval {low:.3f} to {high:.3f}): {row['reading']}."
            )
    if v["finding"]:
        parts.append(f"Finding: {v['finding']}.")
    return " ".join(parts)


ANCHOR_NAMES: dict[str, str] = {
    "shrunk-anchor": "The shrunk Kuznetsov anchor with the site's published rock factor",
    "shrunk-anchor-transfer": (
        "The shrunk Kuznetsov anchor with the rock factor predicted from Young's modulus"
    ),
}


def _anchor_statement(v: dict) -> str:
    low, high = v["interval_90"]
    return (
        f"{ANCHOR_NAMES[v['arm']]} is {v['verdict']} by its criterion, declared after the exploration that "
        f"found it. On the blasts with resolvable geometry it scores {v['score']:.3f} against "
        f"{v['comparator_score']:.3f} for {v['comparator']}, a difference of "
        f"{v['difference']:.3f} (90 percent "
        f"site-resampled interval {low:.3f} to {high:.3f}; needed 0.05 and an interval above zero)."
    )


def _scale_free_statement(v: dict) -> str:
    low, high = v["interval_90"]

    def mae(value: float | None) -> str:
        return "not scored" if value is None else f"{value:.3f}"

    n = v["n_no_geometry"]
    return (
        f"The scale-free Kuznetsov anchor is {v['verdict']} by its criterion, declared after the exploration "
        f"that found it. Over all {v['n_blasts_compared']} blasts it scores {v['score']:.3f} against "
        f"{v['comparator_score']:.3f} for {v['comparator']}, the best arm that answers every blast, a "
        f"difference of {v['difference']:.3f} (90 percent site-resampled interval {low:.3f} to {high:.3f}; "
        f"needed 0.05 and an interval above zero). On the {n} blasts without absolute geometry its mean "
        f"absolute log error is {mae(v['no_geometry_mae_log'])} against "
        f"{mae(v['comparator_no_geometry_mae_log'])} for {v['comparator']} (needed lower)."
    )


def _imputed_statement(v: dict) -> str:
    low, high = v["interval_90"]
    twin = v.get("twin_interval_90")
    sf = v.get("scale_free_score")
    n = v.get("n_no_geometry") or 0
    capped = v.get("n_no_geometry_capped") or 0
    parts = [
        f"The shrunk Kuznetsov anchor with an imputed hole diameter is {v['verdict']} by its criterion, "
        f"declared after the exploration that found it. Over all {v['n_blasts_compared']} blasts it scores "
        f"{v['score']:.3f} against {v['comparator_score']:.3f} for {v['comparator']}, the best arm that "
        f"answers every blast and is not a method of this package, a difference of {v['difference']:.3f} "
        f"(90 percent site-resampled interval {low:.3f} to {high:.3f}; needed 0.05 and an interval "
        "above zero)."
    ]
    if twin is None:
        parts.append("The twin-excluded run could not be scored.")
    else:
        parts.append(
            f"In the twin-excluded run, with the twin of each held-out site removed from training, the "
            f"difference is {v['twin_difference']:.3f} (interval {twin[0]:.3f} to {twin[1]:.3f}; needed "
            "above zero)."
        )
    if sf is None:
        parts.append("The scale-free anchor did not answer the same blasts, so that clause is not evaluated.")
    else:
        parts.append(
            f"The scale-free anchor scores {sf:.3f} on the same blasts; this arm needs a score not below it."
        )
    if n:
        tail = (
            ", so for them the prediction is the in-situ block size and not a fitted level"
            if capped == n
            else ""
        )
        parts.append(
            f"The {n} blasts without absolute geometry take the imputed diameter, and {capped} of them are "
            f"answered by the cap at the in-situ block size{tail}."
        )
    return " ".join(parts)


def _predictive_statement(v: dict) -> str:
    low, high = v["interval_90"]
    twin = v["twin_interval_90"]
    c = v["clauses"]

    def at(value: float | None) -> str:
        return "not scored" if value is None else f"{value:.3f}"

    parts = [
        f"The censored predictive of the shrunk anchor with an imputed hole diameter is {v['verdict']} by "
        f"its criterion, declared after the exploration that found it. Over all {v['n_blasts_compared']} "
        f"blasts its mean continuous ranked probability score of ln x50 is {v['score']:.3f} against "
        f"{v['comparator_score']:.3f} for {v['comparator']}, the arm with the lowest such score among those "
        f"that answer every blast with a distribution and are not methods of this package: a difference of "
        f"{v['difference']:.3f} (90 percent site-resampled interval {low:.3f} to {high:.3f}; needed "
        f"{c['crps_margin_and_interval_both_runs']['floor']:.2f} lower and an interval below zero). In the "
        f"twin-excluded run the difference is {v['twin_difference']:.3f} (interval {twin[0]:.3f} to "
        f"{twin[1]:.3f}).",
        f"Its 90 percent intervals cover {at(v['coverage_k0'])} of the blasts at zero revealed blasts and "
        f"{at(v['coverage_k3'])} at three (needed {c['coverage_floor_k0_and_k3']['floor']:.2f} at both).",
        f"On the blasts with resolvable geometry at three revealed blasts its score is "
        f"{at(v['k3_geometry_score'])} against {at(v['k3_pooled_score'])} for the pooled rock factor under "
        f"the same draws (needed "
        f"{c['below_pooled_at_k3']['floor']:.2f} lower).",
    ]
    return " ".join(parts)


def _calibration_statement(v: dict) -> str:
    def at3(value: float | None) -> str:
        return "not scored" if value is None else f"{value:.3f}"

    gains = ", ".join(f"{g:.3f} at {k}" for k, g in v["gains_over_comparator"].items()) or "none scored"
    return (
        f"The calibration of the shrunk anchor by a new mine's first blasts is {v['verdict']} by "
        "its criterion, "
        f"declared after the exploration that found it. With three blasts revealed, the median site's mean "
        f"absolute log error is {at3(v['k3_anchor_median_site_mae_log'])}, against "
        f"{at3(v['k3_comparator_median_site_mae_log'])} for the rock factor back-solved from those blasts "
        f"(needed 0.03 lower) and {at3(v['k3_pooled_median_site_mae_log'])} for the pooled rock factor. Gain "
        f"over the back-solved factor by revealed count: {gains}."
    )


def _outcome(on: dict, depends: bool, verdict: dict) -> str:
    """One canonical English sentence group, composed from the structured fields."""
    all_ = on["all"]
    geo = on["geometry"]
    parts: list[str] = []
    if depends and geo is not None:
        parts.append(
            "THE VERDICT DEPENDS ON THE ROW SET. "
            f"Over all {all_['n_blasts']} blasts the best learned arm under leave-one-site-out, "
            f"{all_['best_learned_arm']}, scores {all_['best_learned_r2_identity']:.3f} and the "
            "learned tier "
            + ("meets" if all_["generalises_across_sites"] else "does not meet")
            + f" the criterion. Over the {geo['n_blasts']} blasts whose pattern geometry is "
            "resolvable, the rows on which the Kuznetsov-equation arms are also scored, "
            f"{geo['best_learned_arm']} scores {geo['best_learned_r2_identity']:.3f}, "
            f"{geo['margin_over_null']:.3f} above the null, and the tier "
            + ("meets" if geo["generalises_across_sites"] else "does not meet")
            + " it. The blasts that separate the two row sets come from "
            + ", ".join(verdict["sites_outside_geometry_support"])
            + "."
        )
    elif all_["generalises_across_sites"]:
        parts.append(
            f"The learned tier generalises across sites: {all_['best_learned_arm']} explains "
            f"{all_['best_learned_r2_identity']:.3f} of the variance and exceeds a constant "
            f"predictor by {all_['margin_over_null']:.3f}."
        )
    elif not all_["best_learned_is_positive"]:
        parts.append(
            "THE LEARNED TIER DOES NOT GENERALISE ACROSS SITES. Every learned arm has NEGATIVE "
            f"variance explained under leave-one-site-out; the best of them, "
            f"{all_['best_learned_arm']}, scores {all_['best_learned_r2_identity']:.3f}, which is "
            f"worse than predicting a constant. Its {all_['margin_over_null']:.3f} margin over the "
            "null is two models failing by different amounts, not skill."
        )
    else:
        parts.append(
            "THE LEARNED TIER DOES NOT GENERALISE ACROSS SITES: the best learned arm, "
            f"{all_['best_learned_arm']}, exceeds a constant predictor by only "
            f"{all_['margin_over_null']:.3f} in variance explained under leave-one-site-out."
        )

    if not verdict.get("arms_with_interval_above_zero"):
        parts.append(
            "Apart from arms whose source fitted them on this corpus, no arm has a site-resampled 95 "
            "percent interval above zero: with ten sites, none of them is distinguishable from "
            "predicting the corpus mean."
        )
    if all_.get("null_pearson_r") is not None and all_["null_pearson_r"] < 0:
        parts.append(
            f"The null's held-out predictions correlate with the measurements at "
            f"{all_['null_pearson_r']:.2f}: holding out a coarse site lowers the training mean, so "
            "any margin over the null under this protocol is larger than the skill it measures."
        )
    return " ".join(parts)


# ---------------------------------------------------------------------------------------------
# Fixed published hold-outs
# ---------------------------------------------------------------------------------------------

def run_fixed_holdout(
    train: Sequence[Blast],
    holdout: Sequence[Blast],
    arms: dict[str, Callable[[], Arm]],
) -> list[ArmResult]:
    """Score every arm on a fixed published hold-out, which is a reproduction rather than a split.

    Used for the two published validation sets. The null model is fitted on the training rows, as it
    must be: a null fitted on the hold-out would be using the answer.

    Two cautions travel with the result. The published regression and the router were fitted by
    their source on ``train`` when ``train`` is the 97-blast corpus, so on these hold-outs they are
    genuinely out of sample. The classical arm's rock factors were back-solved from the published
    classical predictions for these same hold-out blasts, so its agreement with that published
    column is circular here; only the within-site constancy of the factors is evidence.
    """
    results: list[ArmResult] = []
    for name, factory in arms.items():
        arm = factory()
        try:
            arm.fit(train)
        except ValueError as exc:
            results.append(
                ArmResult(
                    arm=name,
                    tier=arm.tier,
                    protocol="fixed-holdout",
                    score=score(
                        holdout,
                        [
                            Prediction(
                                method=name,
                                blast_id=b.blast_id,
                                x50_m=None,
                                abstain_reason=str(exc),
                            )
                            for b in holdout
                        ],
                        method=name,
                    ),
                )
            )
            continue
        results.append(
            ArmResult(
                arm=name,
                tier=arm.tier,
                protocol="fixed-holdout",
                score=score(holdout, arm.predict(holdout), method=name),
                detail={"training_mean_m": training_mean(train)},
            )
        )
    return results


PUBLISHED_NETWORK_WIDTHS: dict[int, int] = {1: 9, 2: 7}
"""The hidden widths Kulatilake, Hudaverdi and Wu 2012 chose per rock-stiffness group on their hold-out."""


def network_width_sweep(
    corpus: Sequence[Blast],
    holdout: Sequence[Blast],
    *,
    widths: Sequence[int] = tuple(range(6, 16)),
    n_simulations: int = 8,
    seed: int = 0,
) -> dict[str, object]:
    """The published network's hidden width, swept under the source's protocol and held out by site.

    The source swept the width over 6 to 15, with eight simulations per width, and chose 9 for the
    high-modulus group and 7 for the low on its own hold-out, by RMSE and correlation. Two questions
    follow and this answers both:

    - ``published_protocol``: does the same procedure, reproduced here (train on the corpus, choose
      per group on the 2012 hold-out), land on the published widths? It is
      :meth:`PublishedNeuralNetwork.sweep_hidden_width`.
    - ``leave_one_site_out``: how much does the width matter at a mine the network has not seen? Each
      width (the same in both groups) is scored on the pooled out-of-fold predictions on both
      ``SUPPORTS``, beside the published pair, which is the network as the benchmark runs it.

    About two minutes for the default sweep with BLAS pinned to one thread; offline only.
    """
    from .learned import PublishedNeuralNetwork
    from .splits import leave_one_site_out

    widths = tuple(int(w) for w in widths)
    published_protocol = PublishedNeuralNetwork(
        n_simulations=n_simulations, seed=seed, sweep=widths
    ).sweep_hidden_width(corpus, holdout)

    splits = list(leave_one_site_out(corpus))
    configs: list[tuple[bool, dict[int, int]]] = [(True, dict(PUBLISHED_NETWORK_WIDTHS))]
    configs += [(False, {1: w, 2: w}) for w in widths]
    table: list[dict[str, object]] = []
    for published, hidden in configs:
        tested: list[Blast] = []
        predictions: list[Prediction] = []
        for split in splits:
            arm = PublishedNeuralNetwork(hidden=hidden, n_simulations=n_simulations, seed=seed)
            arm.fit(split.train)
            tested.extend(split.test)
            predictions.extend(arm.predict(split.test))
        by_id = {p.blast_id: p for p in predictions}
        supports: dict[str, dict] = {}
        for support, keep in SUPPORTS.items():
            rows = [b for b in tested if keep(b)]
            supports[support] = score(
                rows, [by_id[b.blast_id] for b in rows], method="published-neural-net"
            ).as_dict()
        table.append({"hidden": hidden, "published": published, "supports": supports})

    return {
        "widths": list(widths),
        "n_simulations": n_simulations,
        "seed": seed,
        "published_widths": dict(PUBLISHED_NETWORK_WIDTHS),
        "published_protocol": published_protocol,
        "leave_one_site_out": table,
    }


def default_arms(*, include_learned: bool = True) -> dict[str, Callable[[], Arm]]:
    """The ladder as the benchmark runs it, controls first.

    One predictor per distinct mean size: Kuz-Ram, Swebrec and the crush-zone composition return the
    classical mean size and differ only in curve shape, so they are not benchmarked separately. The
    in-situ cap does change the mean size where the classical prediction exceeds the block, so its arm
    on the classical equation is benchmarked, as a declared choice rather than a published relation.
    """
    from .anchored import ShrunkAnchor, ShrunkAnchorImputed, ShrunkAnchorTransfer
    from .models import (
        GroupDiscriminant,
        InSituCap,
        Kuznetsov,
        KuznetsovTransfer,
        Oracle,
        PublishedRegression,
        RefittedRegression,
    )
    from .pooling import PooledRockFactor
    from .scalefree import ScaleFreeAnchor

    arms: dict[str, Callable[[], Arm]] = {
        "null": NullModel,
        "oracle": Oracle,
        "kuznetsov": Kuznetsov,
        "kuznetsov-transfer": KuznetsovTransfer,
        "kuznetsov-capped": lambda: InSituCap(Kuznetsov()),
        "group-discriminant": GroupDiscriminant,
        "published-regression": PublishedRegression,
        "refitted-regression": RefittedRegression,
    }
    if include_learned:
        from .learned import (
            GaussianProcess,
            GradientBoosting,
            PublishedNeuralNetwork,
            QuantileBoosting,
            RandomForest,
            StackingEnsemble,
            SupportVectorRegression,
        )
        from .residual import SiteCentredResidual

        arms.update(
            {
                "published-neural-net": PublishedNeuralNetwork,
                "svr-rbf": lambda: SupportVectorRegression(variant="rbf-amoako"),
                "svr-poly": lambda: SupportVectorRegression(variant="poly-sui"),
                "random-forest": RandomForest,
                "xgboost": GradientBoosting,
                "stacking": StackingEnsemble,
                "gaussian-process": GaussianProcess,
                "quantile-boosting": QuantileBoosting,
            }
        )
    # The proposed methods come last so that every earlier arm keeps its place in a table. The pooled
    # rock factor is numpy only; the residual learner needs scikit-learn.
    arms["pooled-rock-factor"] = PooledRockFactor
    if include_learned:
        arms["site-centred-residual"] = SiteCentredResidual
    arms["shrunk-anchor"] = ShrunkAnchor
    arms["shrunk-anchor-transfer"] = ShrunkAnchorTransfer
    arms["scale-free-anchor"] = ScaleFreeAnchor
    arms["shrunk-anchor-imputed"] = ShrunkAnchorImputed
    return arms
