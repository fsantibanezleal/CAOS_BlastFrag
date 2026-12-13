"""The kill criteria of the proposed methods, declared as data and pinned by hash.

Each criterion is a sentence and the numbers it rests on, written here before the first scored run of the
method it judges. The tests pin the SHA-256 of the canonical serialisation, so a threshold edited after a
result is seen changes the digest and fails a test: the edit is then visible and has to be argued, never
quiet. The same discipline as ``blastfrag.benchmark.KILL_CRITERION``, which is a sentence only.

A criterion that fails is a result. The verdicts below are computed from the measured numbers and written
to the benchmark whatever they are; a method that fails is reported as a negative result and is never
dropped or retuned after the run.

:data:`ANCHOR_KILL` is the one exception to "written before the first scored run": the shrunk anchor was
found by an exploration of candidate structures on this corpus, and its criterion says so in its own text
and in ``declared_after_exploration``. Its guard is the protocol instead: the method's only tuned quantity is
chosen by a leave-one-site-out inside the training sites of each fold.
"""

from __future__ import annotations

import hashlib
import json
from typing import Mapping

__all__ = [
    "POOLED_KILL",
    "RESIDUAL_KILL",
    "ANCHOR_KILL",
    "SCALE_FREE_KILL",
    "IMPUTED_KILL",
    "PREDICTIVE_KILL",
    "CALIBRATION_KILL",
    "digest",
    "evaluate_anchor",
    "evaluate_calibration",
    "evaluate_pooled",
    "evaluate_residual",
    "evaluate_imputed",
    "evaluate_predictive",
    "evaluate_scale_free",
    "TIE_FINDING",
]

TIE_FINDING = "the within-site response is not learnable from ten sites"

POOLED_KILL: dict[str, object] = {
    "id": "pooled-rock-factor",
    "text": (
        "The partially pooled rock factor is refuted as a method if, under leave-one-site-out over the "
        "blasts with resolvable geometry, any of three clauses holds. First, at zero revealed blasts its "
        "score (variance explained about the identity line, metres) is below the score of the transfer "
        "arm of the same run minus 0.02. Second, the pooled coverage of its 90 percent predictive "
        "intervals over those held-out blasts is below 0.80. Third, at three revealed blasts the median "
        "over held-out sites of the site's mean absolute log error is not below the transfer arm's "
        "median at zero revealed blasts by at least 0.05. A pass of the first two clauses with a failure "
        "of the third is reported as partial: calibrated intervals and an equal point score, with no "
        "measured gain from three blasts."
    ),
    "data": {
        "row_set": "geometry",
        "comparator": "kuznetsov-transfer",
        "k0_score_margin_below_transfer": 0.02,
        "coverage_level": 0.90,
        "coverage_floor": 0.80,
        "k": 3,
        "k3_mae_log_improvement": 0.05,
        "float_tolerance": 1e-12,
        "verdicts": ["supported", "partial", "refuted"],
    },
}

RESIDUAL_KILL: dict[str, object] = {
    "id": "site-centred-residual",
    "text": (
        "The site-centred residual learner is refuted as a method if, over held-out sites, its score is "
        "not at least 0.05 above the best Kuznetsov-family arm scored on the same blasts AND the "
        "site-resampled 95 percent interval of the difference includes zero, on both row sets: all 97 "
        "blasts and the 91 blasts with resolvable geometry. Where the two row sets disagree the verdict "
        "says it depends on the row set. A refutation with an interval through zero is reported as the "
        "finding that the within-site response is not learnable from ten sites."
    ),
    "data": {
        "min_margin_over_best_family": 0.05,
        "float_tolerance": 1e-12,
        "family": ["kuznetsov", "kuznetsov-transfer", "kuznetsov-capped"],
        "row_sets": ["all", "geometry"],
        "interval": "site-resampled bootstrap, 95 percent, of the score difference on the same blasts",
        "finding_on_a_tie": TIE_FINDING,
        "verdicts": ["not refuted", "refuted", "depends on the row set", "not evaluated"],
    },
}


ANCHOR_KILL: dict[str, object] = {
    "id": "shrunk-anchor",
    "text": (
        "The shrunk Kuznetsov anchor with a within-site response was found on 2026-12-08 by an exploration "
        "of candidate structures on this corpus, and this criterion was written after that exploration, "
        "not before it. The guard against choosing on the test sites is the protocol: the method's only "
        "tuned quantity, the shrinkage weight, is chosen by a leave-one-site-out inside the training sites "
        "of each fold, so a held-out site never informs its own prediction. Under leave-one-site-out over "
        "the blasts with resolvable geometry, the method is supported if its score (variance explained "
        "about the identity line, metres) exceeds the comparator's on the same blasts by at least 0.05 AND "
        "the site-resampled 90 percent interval of that difference lies above zero; partial if the score "
        "margin holds and the interval includes zero; refuted otherwise. The comparator is kuznetsov-capped "
        "for the arm that reads the site's published rock factor, and kuznetsov-transfer for the arm that "
        "predicts the rock factor from Young's modulus over the other sites."
    ),
    "data": {
        "row_set": "geometry",
        "comparators": {"shrunk-anchor": "kuznetsov-capped", "shrunk-anchor-transfer": "kuznetsov-transfer"},
        "score_margin": 0.05,
        "interval_level": 0.90,
        "interval": "site-resampled bootstrap of the score difference on the blasts both arms answered",
        "float_tolerance": 1e-12,
        "verdicts": ["supported", "partial", "refuted", "not evaluated"],
        "declared_after_exploration": True,
    },
}


SCALE_FREE_KILL: dict[str, object] = {
    "id": "scale-free-anchor",
    "text": (
        "The scale-free anchor was found on 2026-12-12 by an exploration of site-level structures on this "
        "corpus, and this criterion was written after that exploration. Under leave-one-site-out over all "
        "blasts, it is supported if (1) its score (variance explained about the identity line, metres) "
        "exceeds by at least 0.05 the score of the comparator, the best-scoring arm that answers every blast "
        "among the arms fitted on the training rows only, (2) the site-resampled 90 percent interval of that "
        "difference lies above zero, and (3) on the blasts of the sites without absolute geometry its mean "
        "absolute log error is below the comparator's. It is partial if (1) holds and one of (2) and (3) "
        "fails, and refuted otherwise."
    ),
    "data": {
        "row_set": "all",
        "comparator_rule": (
            "the highest r2_identity under leave-one-site-out among arms that answered every blast, whose "
            "tier is not control and whose in_sample_corpus, uses_site_constant and router_in_sample are all "
            "false, excluding the arm itself; ties keep the first in run order"
        ),
        "score_margin": 0.05,
        "interval_level": 0.90,
        "interval": "site-resampled bootstrap of the score difference on the blasts both arms answered",
        "no_geometry_rows": "blasts without absolute geometry",
        "float_tolerance": 1e-12,
        "verdicts": ["supported", "partial", "refuted", "not evaluated"],
        "declared_after_exploration": True,
    },
}


IMPUTED_KILL: dict[str, object] = {
    "id": "shrunk-anchor-imputed",
    "text": (
        "The shrunk anchor with an imputed diameter was found on 2026-12-13 by a second exploration of "
        "site-level structures on this corpus, after the scale-free anchor, and this criterion was written "
        "after that exploration. Under leave-one-site-out over all blasts, it is supported if (1) its score "
        "(variance explained about the identity line, metres) exceeds by at least 0.05 the score of the "
        "comparator, the best-scoring arm that answers every blast among the arms fitted on the training "
        "rows only that are not methods of this package, (2) the site-resampled 90 percent interval of that "
        "difference lies above zero both in the plain run and in the twin-excluded run, and (3) its score is "
        "not below that of the scale-free anchor. It is partial if (1) holds and one of (2) and (3) fails, "
        "and refuted otherwise."
    ),
    "data": {
        "row_set": "all",
        "comparator_rule": (
            "the highest r2_identity under leave-one-site-out among arms that answered every blast, whose "
            "tier is not control and whose in_sample_corpus, uses_site_constant and router_in_sample are all "
            "false, excluding the arm itself and the methods of this package; ties keep the first in run "
            "order"
        ),
        "methods_of_this_package": [
            "pooled-rock-factor", "site-centred-residual", "shrunk-anchor", "shrunk-anchor-transfer",
            "scale-free-anchor", "shrunk-anchor-imputed",
        ],
        "reference_arm": "scale-free-anchor",
        "runs": ["plain", "twin-excluded"],
        "score_margin": 0.05,
        "interval_level": 0.90,
        "interval": "site-resampled bootstrap of the score difference on the blasts both arms answered",
        "float_tolerance": 1e-12,
        "verdicts": ["supported", "partial", "refuted", "not evaluated"],
        "declared_after_exploration": True,
    },
}


PREDICTIVE_KILL: dict[str, object] = {
    "id": "anchor-predictive",
    "text": (
        "The censored predictive of the shrunk anchor was found on 2026-12-13 by an exploration of predictive"
        " forms for the imputed shrunk anchor on this corpus, and this criterion was written after that "
        "exploration. Under leave-one-site-out over all blasts, the predictive of the imputed shrunk anchor "
        "is supported if (1) its mean continuous ranked probability score of ln x50 is below, by at least "
        "0.03, that of the comparator, the arm with the lowest such score among the arms that answer every "
        "blast with a predictive distribution, are fitted on the training rows only and are not methods of "
        "this package, and the site-resampled 90 percent interval of the difference lies below zero both in "
        "the plain run and in the twin-excluded run; (2) the pooled coverage of its 90 percent intervals is "
        "at least 0.85 at zero revealed blasts and at three revealed blasts; and (3) on the blasts with "
        "resolvable geometry, at three revealed blasts, its mean score is below that of the pooled rock "
        "factor under the same draws by at least 0.03. It is partial if (1) holds and one of (2) and (3) "
        "fails, and refuted otherwise. The interval score against quantile boosting is reported beside it and"
        " does not decide it."
    ),
    "data": {
        "row_set": "all",
        "arm": "shrunk-anchor-imputed",
        "comparator_rule": (
            "the lowest mean continuous ranked probability score of ln x50 under leave-one-site-out among "
            "arms that answered every blast with a predictive distribution, whose tier is not control and "
            "whose in_sample_corpus, uses_site_constant and router_in_sample are all false, excluding the "
            "arm itself and the methods of this package; ties keep the first in run order"
        ),
        "methods_of_this_package": [
            "pooled-rock-factor", "site-centred-residual", "shrunk-anchor", "shrunk-anchor-transfer",
            "scale-free-anchor", "shrunk-anchor-imputed",
        ],
        "runs": ["plain", "twin-excluded"],
        "crps_margin": 0.03,
        "interval_level": 0.90,
        "interval": (
            "site-resampled bootstrap of the mean per-blast CRPS difference on the blasts both arms answer"
        ),
        "coverage_level": 0.90,
        "coverage_floor": 0.85,
        "k": 3,
        "k3_crps_margin_vs_pooled": 0.03,
        "k3_pooled_row_set": "geometry",
        "float_tolerance": 1e-12,
        "verdicts": ["supported", "partial", "refuted", "not evaluated"],
        "declared_after_exploration": True,
    },
}


CALIBRATION_KILL: dict[str, object] = {
    "id": "shrunk-anchor-calibration",
    "text": (
        "The calibration of the shrunk anchor by the first measured blasts of a new mine was found on "
        "2026-12-08 by an exploration on this corpus, and this criterion was written after that exploration. "
        "It judges the transfer form, which reads nothing of the new mine but its inputs and the k revealed "
        "blasts. On the k-shot protocol of the pooled rock factor (the same seeded draws, the "
        "same statistic: "
        "the median over held-out sites of the site's mean absolute log error on the blasts not revealed), "
        "the calibration is supported if at three revealed blasts it is below the comparator (the Kuznetsov "
        "equation with the rock factor back-solved from the revealed blasts alone) by at least "
        "0.03, AND it is "
        "below the comparator at every revealed count from one to five, AND at three revealed blasts it is "
        "below the pooled rock factor's; partial if the first two hold and the third does not; refuted "
        "otherwise."
    ),
    "data": {
        "arm": "shrunk-anchor-transfer",
        "k": 3,
        "k3_gain_over_comparator": 0.03,
        "every_k": [1, 2, 3, 5],
        "against_pooled_at_k": 3,
        "float_tolerance": 1e-12,
        "verdicts": ["supported", "partial", "refuted", "not evaluated"],
        "declared_after_exploration": True,
    },
}


def digest(criterion: Mapping[str, object]) -> str:
    """SHA-256 of the canonical serialisation (sorted keys, no spaces) of a criterion."""
    canonical = json.dumps(criterion, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def evaluate_pooled(
    *,
    k0_score: float,
    transfer_score: float,
    coverage_90: float,
    k3_median_site_mae: float,
    transfer_k0_median_site_mae: float,
) -> dict[str, object]:
    """Apply :data:`POOLED_KILL` to the measured numbers."""
    d = POOLED_KILL["data"]
    assert isinstance(d, dict)
    tol = d["float_tolerance"]
    score_floor = transfer_score - d["k0_score_margin_below_transfer"]
    clauses = {
        "k0_score": {
            "value": k0_score,
            "floor": score_floor,
            "passes": k0_score >= score_floor - tol,
        },
        "coverage_90": {
            "value": coverage_90,
            "floor": d["coverage_floor"],
            "passes": coverage_90 >= d["coverage_floor"] - tol,
        },
        "k3_gain": {
            "value": transfer_k0_median_site_mae - k3_median_site_mae,
            "floor": d["k3_mae_log_improvement"],
            "k3_median_site_mae_log": k3_median_site_mae,
            "transfer_k0_median_site_mae_log": transfer_k0_median_site_mae,
            "passes": transfer_k0_median_site_mae - k3_median_site_mae >= d["k3_mae_log_improvement"] - tol,
        },
    }
    at_zero = clauses["k0_score"]["passes"] and clauses["coverage_90"]["passes"]
    if not at_zero:
        verdict = "refuted"
    elif clauses["k3_gain"]["passes"]:
        verdict = "supported"
    else:
        verdict = "partial"
    return {
        "criterion_id": POOLED_KILL["id"],
        "criterion_digest": digest(POOLED_KILL),
        "verdict": verdict,
        "refuted_by_any_clause": not all(c["passes"] for c in clauses.values()),
        "clauses": clauses,
    }


def evaluate_residual(supports: Mapping[str, Mapping[str, object] | None]) -> dict[str, object]:
    """Apply :data:`RESIDUAL_KILL` to the difference measured on each row set.

    ``supports`` maps a row set to ``{"score", "best_family_score", "best_family_arm", "difference",
    "interval_95"}``, or to ``None`` where the arm or the family did not score.
    """
    d = RESIDUAL_KILL["data"]
    assert isinstance(d, dict)
    margin = d["min_margin_over_best_family"]
    per: dict[str, dict[str, object]] = {}
    refuted: list[bool] = []
    for name in d["row_sets"]:
        row = supports.get(name)
        if row is None or row.get("interval_95") is None or row.get("difference") is None:
            per[name] = {"evaluated": False}
            continue
        diff = float(row["difference"])  # type: ignore[arg-type]
        low, high = row["interval_95"]  # type: ignore[misc]
        margin_met = diff >= margin - d["float_tolerance"]
        through_zero = low <= 0.0 <= high
        is_refuted = (not margin_met) and through_zero
        if is_refuted:
            reading = f"{TIE_FINDING}: the interval of the difference includes zero"
        elif margin_met:
            reading = "the margin over the best Kuznetsov-family arm is met"
        elif high < 0.0:
            reading = "worse than the best Kuznetsov-family arm, the interval of the difference is below zero"
        else:
            reading = "better than the best Kuznetsov-family arm by less than the margin, interval above zero"
        per[name] = {
            "evaluated": True,
            **{
                k: row[k]
                for k in ("score", "best_family_score", "best_family_arm", "difference", "interval_95")
            },
            "margin_met": margin_met,
            "interval_includes_zero": through_zero,
            "refuted": is_refuted,
            "reading": reading,
        }
        refuted.append(is_refuted)
    if len(refuted) < len(d["row_sets"]):
        verdict = "not evaluated"
    elif all(refuted):
        verdict = "refuted"
    elif not any(refuted):
        verdict = "not refuted"
    else:
        verdict = "depends on the row set"
    return {
        "criterion_id": RESIDUAL_KILL["id"],
        "criterion_digest": digest(RESIDUAL_KILL),
        "verdict": verdict,
        "finding": TIE_FINDING if verdict == "refuted" else None,
        "supports": per,
    }


def evaluate_anchor(row: Mapping[str, object]) -> dict[str, object]:
    """Apply :data:`ANCHOR_KILL` to one arm's comparison row.

    ``row`` carries ``arm``, ``comparator``, ``score``, ``comparator_score``, ``difference`` and
    ``interval_90`` (low, high), all on the blasts both arms answered.
    """
    d = ANCHOR_KILL["data"]
    assert isinstance(d, dict)
    tol = d["float_tolerance"]
    point = float(row["difference"])  # type: ignore[arg-type]
    low, high = (float(x) for x in row["interval_90"])  # type: ignore[union-attr]
    margin_holds = point >= d["score_margin"] - tol
    interval_above = low > 0.0
    if margin_holds and interval_above:
        verdict = "supported"
    elif margin_holds:
        verdict = "partial"
    else:
        verdict = "refuted"
    return {
        "criterion_id": ANCHOR_KILL["id"],
        "criterion_digest": digest(ANCHOR_KILL),
        "arm": row["arm"],
        "comparator": row["comparator"],
        "n_blasts_compared": row.get("n_blasts_compared"),
        "score": row["score"],
        "comparator_score": row["comparator_score"],
        "difference": point,
        "interval_90": [low, high],
        "clauses": {
            "score_margin": {"floor": d["score_margin"], "value": point, "passes": margin_holds},
            "interval_above_zero": {"low": low, "passes": interval_above},
        },
        "verdict": verdict,
    }


def evaluate_scale_free(row: Mapping[str, object]) -> dict[str, object]:
    """Apply :data:`SCALE_FREE_KILL` to the comparison row of the scale-free anchor.

    ``row`` carries ``arm``, ``comparator``, ``score``, ``comparator_score``, ``difference``,
    ``interval_90`` (low, high), ``n_blasts_compared``, ``no_geometry_mae_log``,
    ``comparator_no_geometry_mae_log``, ``n_no_geometry`` and ``candidates``.
    """
    d = SCALE_FREE_KILL["data"]
    assert isinstance(d, dict)
    tol = d["float_tolerance"]
    point = float(row["difference"])  # type: ignore[arg-type]
    low, high = (float(x) for x in row["interval_90"])  # type: ignore[union-attr]
    n_no_geometry = int(row["n_no_geometry"])  # type: ignore[arg-type]
    mae = row["no_geometry_mae_log"]
    comparator_mae = row["comparator_no_geometry_mae_log"]
    margin = point >= d["score_margin"] - tol
    interval_above = low > 0.0
    scored = n_no_geometry > 0 and mae is not None and comparator_mae is not None
    geometry_free = bool(scored and float(mae) < float(comparator_mae))  # type: ignore[arg-type]
    others = [interval_above, geometry_free]
    if margin and all(others):
        verdict = "supported"
    elif margin and sum(others) == 1:
        verdict = "partial"
    else:
        verdict = "refuted"
    return {
        "criterion_id": SCALE_FREE_KILL["id"],
        "criterion_digest": digest(SCALE_FREE_KILL),
        "arm": row["arm"],
        "comparator": row["comparator"],
        "n_blasts_compared": row.get("n_blasts_compared"),
        "score": row["score"],
        "comparator_score": row["comparator_score"],
        "difference": point,
        "interval_90": [low, high],
        "no_geometry_mae_log": mae,
        "comparator_no_geometry_mae_log": comparator_mae,
        "n_no_geometry": n_no_geometry,
        "candidates": row.get("candidates"),
        "clauses": {
            "score_margin": {"floor": d["score_margin"], "value": point, "passes": margin},
            "interval_above_zero": {"low": low, "passes": interval_above},
            "geometry_free": {
                "value": mae,
                "comparator_value": comparator_mae,
                "n_blasts": n_no_geometry,
                "passes": geometry_free,
            },
        },
        "verdict": verdict,
    }


def evaluate_imputed(row: Mapping[str, object]) -> dict[str, object]:
    """Apply :data:`IMPUTED_KILL` to the comparison row of the shrunk anchor with an imputed diameter.

    ``row`` carries ``arm``, ``comparator``, ``score``, ``comparator_score``, ``difference``,
    ``interval_90`` (low, high) of the plain run, ``twin_difference``, ``twin_interval_90`` of the
    twin-excluded run (None where it could not be scored), ``scale_free_score`` (None where the scale-free
    anchor did not run), ``n_blasts_compared`` and ``candidates``. Clause 3 is "not evaluated" without the
    scale-free anchor, and the verdict is then at most partial.
    """
    d = IMPUTED_KILL["data"]
    assert isinstance(d, dict)
    tol = d["float_tolerance"]
    point = float(row["difference"])  # type: ignore[arg-type]
    low, high = (float(x) for x in row["interval_90"])  # type: ignore[union-attr]
    twin = row.get("twin_interval_90")
    twin_low = None if twin is None else float(twin[0])  # type: ignore[index]
    margin = point >= d["score_margin"] - tol
    interval_both = low > 0.0 and twin_low is not None and twin_low > 0.0
    reference = row.get("scale_free_score")
    score = float(row["score"])  # type: ignore[arg-type]
    if reference is None:
        not_below: bool | str = "not evaluated"
        gap = None
    else:
        gap = score - float(reference)  # type: ignore[arg-type]
        not_below = gap >= -tol
    failed = (0 if interval_both else 1) + (1 if not_below is False else 0)
    if not margin or failed == 2:
        verdict = "refuted"
    elif failed == 0 and not_below is True:
        verdict = "supported"
    else:
        verdict = "partial"
    return {
        "criterion_id": IMPUTED_KILL["id"],
        "criterion_digest": digest(IMPUTED_KILL),
        "arm": row["arm"],
        "comparator": row["comparator"],
        "n_blasts_compared": row.get("n_blasts_compared"),
        "score": score,
        "comparator_score": row["comparator_score"],
        "difference": point,
        "interval_90": [low, high],
        "twin_difference": row.get("twin_difference"),
        "twin_interval_90": None if twin is None else [float(x) for x in twin],  # type: ignore[union-attr]
        "scale_free_score": reference,
        "difference_to_scale_free": gap,
        "candidates": row.get("candidates"),
        "n_no_geometry": row.get("n_no_geometry"),
        "n_no_geometry_capped": row.get("n_no_geometry_capped"),
        "no_geometry_mae_log": row.get("no_geometry_mae_log"),
        "clauses": {
            "score_margin": {"floor": d["score_margin"], "value": point, "passes": margin},
            "interval_above_zero_both_runs": {
                "low": low, "twin_low": twin_low, "passes": interval_both,
            },
            "not_below_scale_free": {
                "value": gap, "scale_free_score": reference, "passes": not_below,
            },
        },
        "verdict": verdict,
    }


def evaluate_predictive(row: Mapping[str, object]) -> dict[str, object]:
    """Apply :data:`PREDICTIVE_KILL` to the comparison row of the predictive of the imputed shrunk anchor.

    ``row`` carries ``arm``, ``comparator``, ``n_blasts_compared``, ``score`` and ``comparator_score``
    (mean CRPS of ln x50 over all blasts), ``difference`` (arm minus comparator, negative favours the
    arm) with ``interval_90`` (low, high) of the plain run, ``twin_difference`` and ``twin_interval_90``
    of the twin-excluded run (None where it could not be scored), ``coverage_k0`` and ``coverage_k3`` (pooled
    coverage of the 90 percent intervals at zero and at three revealed blasts, all blasts), and
    ``k3_geometry_score`` and ``k3_pooled_score`` (mean CRPS at three revealed blasts on the blasts with
    resolvable geometry, of the arm and of the pooled rock factor under the same draws; None where not
    scored). A clause whose figure is missing does not pass. """
    d = PREDICTIVE_KILL["data"]
    assert isinstance(d, dict)
    tol = d["float_tolerance"]
    point = float(row["difference"])  # type: ignore[arg-type]
    low, high = (float(x) for x in row["interval_90"])  # type: ignore[union-attr]
    twin = row.get("twin_interval_90")
    twin_high = None if twin is None else float(twin[1])  # type: ignore[index]
    margin = point <= -d["crps_margin"] + tol
    below_both = high < 0.0 and twin_high is not None and twin_high < 0.0
    first = margin and below_both
    c0, c3 = row.get("coverage_k0"), row.get("coverage_k3")
    floor = d["coverage_floor"]
    second = c0 is not None and c3 is not None and float(c0) >= floor - tol and float(c3) >= floor - tol  # type: ignore[arg-type]
    arm_k3, pooled_k3 = row.get("k3_geometry_score"), row.get("k3_pooled_score")
    gap = None if arm_k3 is None or pooled_k3 is None else float(pooled_k3) - float(arm_k3)  # type: ignore[arg-type]
    third = gap is not None and gap >= d["k3_crps_margin_vs_pooled"] - tol
    if not first:
        verdict = "refuted"
    elif second and third:
        verdict = "supported"
    elif second or third:
        verdict = "partial"
    else:
        verdict = "refuted"
    return {
        "criterion_id": PREDICTIVE_KILL["id"],
        "criterion_digest": digest(PREDICTIVE_KILL),
        "arm": row["arm"],
        "comparator": row["comparator"],
        "n_blasts_compared": row.get("n_blasts_compared"),
        "score": row["score"],
        "comparator_score": row["comparator_score"],
        "difference": point,
        "interval_90": [low, high],
        "twin_difference": row.get("twin_difference"),
        "twin_interval_90": None if twin is None else [float(x) for x in twin],  # type: ignore[union-attr]
        "coverage_k0": c0,
        "coverage_k3": c3,
        "k3_geometry_score": arm_k3,
        "k3_pooled_score": pooled_k3,
        "clauses": {
            "crps_margin_and_interval_both_runs": {
                "floor": d["crps_margin"], "value": -point, "high": high, "twin_high": twin_high,
                "margin_passes": margin, "passes": first,
            },
            "coverage_floor_k0_and_k3": {"floor": floor, "k0": c0, "k3": c3, "passes": second},
            "below_pooled_at_k3": {
                "floor": d["k3_crps_margin_vs_pooled"], "value": gap, "passes": third,
            },
        },
        "verdict": verdict,
    }


def evaluate_calibration(curve: Mapping[str, object], pooled_k3: float | None) -> dict[str, object]:
    """Apply :data:`CALIBRATION_KILL` to the anchor's k-shot curve and the pooled arm's value at three."""
    d = CALIBRATION_KILL["data"]
    assert isinstance(d, dict)
    tol = d["float_tolerance"]
    med = curve["median_site_mae_log"]  # type: ignore[index]
    k = str(d["k"])
    gains = {
        str(j): (med[str(j)]["comparator"] - med[str(j)]["anchor"])  # type: ignore[index]
        for j in d["every_k"]
        if med.get(str(j)) and med[str(j)]["anchor"] is not None and med[str(j)]["comparator"] is not None  # type: ignore[union-attr,index]
    }
    k3_gain = gains.get(k)
    margin = k3_gain is not None and k3_gain >= d["k3_gain_over_comparator"] - tol
    every = len(gains) == len(d["every_k"]) and all(g > 0.0 for g in gains.values())
    anchor_k3 = med[k]["anchor"] if med.get(k) else None  # type: ignore[index,union-attr]
    beats_pooled = pooled_k3 is not None and anchor_k3 is not None and anchor_k3 < pooled_k3
    verdict = (
        "supported" if (margin and every and beats_pooled) else "partial" if (margin and every) else "refuted"
    )
    return {
        "criterion_id": CALIBRATION_KILL["id"],
        "criterion_digest": digest(CALIBRATION_KILL),
        "arm": d["arm"],
        "verdict": verdict,
        "k3_anchor_median_site_mae_log": anchor_k3,
        "k3_comparator_median_site_mae_log": med[k]["comparator"] if med.get(k) else None,  # type: ignore[index,union-attr]
        "k3_pooled_median_site_mae_log": pooled_k3,
        "gains_over_comparator": gains,
        "clauses": {
            "k3_gain": {"floor": d["k3_gain_over_comparator"], "value": k3_gain, "passes": margin},
            "every_k": {"passes": every},
            "below_pooled_at_k3": {"passes": beats_pooled},
        },
    }
