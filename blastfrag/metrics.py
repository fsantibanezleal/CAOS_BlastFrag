"""Scoring predictions, with the name of every statistic attached to it.

Two different quantities are called ``R2`` in the blast-fragmentation literature, and on the
published twelve-blast hold-out they differ by a factor of two and a half for the same arm. That is
not a subtlety, it is the difference between "this model is usable" and "this model is barely better
than a constant", and the sources report the flattering one.

So this module never returns a bare ``R2``. It returns a :class:`Score` whose fields are named for
what they are, and it always computes the null model alongside, because "better than nothing" is a
claim that should be visible rather than assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from .types import Blast, Prediction

__all__ = [
    "Score",
    "score",
    "null_model_score",
    "bootstrap_interval",
    "bootstrap_difference_interval",
    "bootstrap_crps_difference_interval",
    "bootstrap_interval_score_difference_interval",
    "bootstrap_paired_mean_interval",
    "interval_score_ln",
    "distribution_score",
    "worst_rows",
    "quantile",
    "summarise_draws",
]


@dataclass(frozen=True, slots=True)
class Score:
    """Every headline number for one arm on one set of blasts, each named for what it is."""

    method: str
    n_scored: int
    n_abstained: int
    n_extrapolated: int

    pearson_r: float | None
    """Correlation between predicted and measured. Says how well the arm RANKS blasts."""

    pearson_r2: float | None
    """The square of that correlation. This is the figure the source papers report as ``R2``."""

    r2_identity: float | None
    """Variance explained about the 1:1 line. This is what a reader assumes ``R2`` means."""

    r2_parity_fit: float | None
    """Fit quality of a free straight line through the parity scatter, the sources' figure panels."""

    parity_slope: float | None
    parity_intercept: float | None

    rmse_m: float | None
    mae_m: float | None
    mape_pct: float | None
    bias_m: float | None
    """Signed mean error. A near-zero bias with a large error is exactly the case where the two
    variance statistics diverge, which is what the classical arm does on this corpus."""

    detail: dict = field(default_factory=dict)

    def as_dict(self) -> dict[str, object]:
        """The named figures as a plain mapping, for an artifact. ``detail`` is left out."""
        return {
            "n_scored": self.n_scored,
            "n_abstained": self.n_abstained,
            "n_extrapolated": self.n_extrapolated,
            "pearson_r": self.pearson_r,
            "pearson_r2": self.pearson_r2,
            "r2_identity": self.r2_identity,
            "rmse_m": self.rmse_m,
            "mae_m": self.mae_m,
            "mape_pct": self.mape_pct,
            "bias_m": self.bias_m,
        }

    def summary(self) -> str:
        """A one-line reading that cannot be mistaken for a bare ``R2``."""
        if self.n_scored == 0:
            return f"{self.method}: nothing scored, {self.n_abstained} abstained"
        return (
            f"{self.method}: variance explained about identity {self.r2_identity:.3f}, "
            f"squared correlation {self.pearson_r2:.3f}, RMSE {self.rmse_m:.4f} m, "
            f"MAPE {self.mape_pct:.1f} percent, n = {self.n_scored}"
            + (f", {self.n_abstained} abstained" if self.n_abstained else "")
        )


def _paired(
    blasts: Sequence[Blast], predictions: Sequence[Prediction]
) -> tuple[list[float], list[float], list[Prediction], list[Prediction]]:
    """Line up measurements with predictions, separating out the abstentions."""
    by_id = {p.blast_id: p for p in predictions}
    measured: list[float] = []
    predicted: list[float] = []
    abstained: list[Prediction] = []
    scored: list[Prediction] = []
    for blast in blasts:
        prediction = by_id.get(blast.blast_id)
        if prediction is None:
            raise KeyError(
                f"no prediction for {blast.blast_id}. A missing cell is not the same as an "
                "abstention: return a Prediction with an abstain_reason instead of omitting it."
            )
        if blast.x50_m is None:
            continue
        if prediction.abstained:
            abstained.append(prediction)
            continue
        assert prediction.x50_m is not None
        measured.append(blast.x50_m)
        predicted.append(prediction.x50_m)
        scored.append(prediction)
    return measured, predicted, scored, abstained


def score(
    blasts: Sequence[Blast],
    predictions: Sequence[Prediction],
    *,
    method: str | None = None,
) -> Score:
    """Score one arm against measured sizes.

    Abstentions are counted and excluded from the statistics rather than being treated as errors or
    silently dropped. An arm that abstains on half the rows and scores well on the rest has not
    beaten an arm that answered everything, and the counts are on the result so that is visible.
    """
    measured, predicted, scored, abstained = _paired(blasts, predictions)
    name = method or (predictions[0].method if predictions else "unnamed")
    n_extrapolated = sum(1 for p in scored if p.extrapolated)

    if len(measured) < 2:
        return Score(
            method=name,
            n_scored=len(measured),
            n_abstained=len(abstained),
            n_extrapolated=n_extrapolated,
            pearson_r=None,
            pearson_r2=None,
            r2_identity=None,
            r2_parity_fit=None,
            parity_slope=None,
            parity_intercept=None,
            rmse_m=None,
            mae_m=None,
            mape_pct=None,
            bias_m=None,
            detail={"reason": "fewer than two scoreable rows"},
        )

    n = len(measured)
    mean_measured = sum(measured) / n
    mean_predicted = sum(predicted) / n

    cov = sum((m - mean_measured) * (p - mean_predicted) for m, p in zip(measured, predicted))
    var_m = sum((m - mean_measured) ** 2 for m in measured)
    var_p = sum((p - mean_predicted) ** 2 for p in predicted)
    r = cov / math.sqrt(var_m * var_p) if var_m > 0 and var_p > 0 else float("nan")

    ss_res = sum((m - p) ** 2 for m, p in zip(measured, predicted))
    r2_identity = 1.0 - ss_res / var_m if var_m > 0 else float("nan")

    # The parity-line fit the source figures show: regress predicted ON measured, then report how
    # much of the predicted variance that line explains.
    slope = cov / var_m if var_m > 0 else float("nan")
    intercept = mean_predicted - slope * mean_measured
    fitted = [slope * m + intercept for m in measured]
    ss_fit = sum((p - f) ** 2 for p, f in zip(predicted, fitted))
    r2_parity = 1.0 - ss_fit / var_p if var_p > 0 else float("nan")

    return Score(
        method=name,
        n_scored=n,
        n_abstained=len(abstained),
        n_extrapolated=n_extrapolated,
        pearson_r=r,
        pearson_r2=r * r,
        r2_identity=r2_identity,
        r2_parity_fit=r2_parity,
        parity_slope=slope,
        parity_intercept=intercept,
        rmse_m=math.sqrt(ss_res / n),
        mae_m=sum(abs(m - p) for m, p in zip(measured, predicted)) / n,
        mape_pct=100.0 * sum(abs((m - p) / m) for m, p in zip(measured, predicted)) / n,
        bias_m=sum(p - m for m, p in zip(measured, predicted)) / n,
        detail={
            "abstain_reasons": sorted({p.abstain_reason or "" for p in abstained}),
            "mean_measured_m": mean_measured,
        },
    )


def null_model_score(blasts: Sequence[Blast], *, training_mean_m: float) -> Score:
    """Score the arm that predicts the training mean for every blast.

    This runs on every case in this package, because "the model works" is a comparative claim and
    the comparison has to be drawn somewhere. On the published hold-out the classical arm beats this
    by 13 percent on root-mean-square error, which is the single most useful number about it.
    """
    import dataclasses

    predictions = [
        Prediction(method="null", blast_id=b.blast_id, x50_m=training_mean_m) for b in blasts
    ]
    result = score(blasts, predictions, method=f"null (predict {training_mean_m:.3f} m)")
    return dataclasses.replace(
        result, detail=result.detail | {"training_mean_m": training_mean_m}
    )


def bootstrap_interval(
    blasts: Sequence[Blast],
    predictions: Sequence[Prediction],
    statistic: str = "r2_identity",
    *,
    n_boot: int = 2000,
    level: float = 0.95,
    unit: str = "blast",
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and a bootstrap interval, resampling the right unit.

    ``unit`` is ``"blast"`` or ``"site"``. **The choice matters and the default is not always right.**
    This corpus is heavily clustered: one quarry supplies 22 of its 97 rows, so rows are not
    independent draws and resampling them understates the uncertainty. Under a leave-one-site-out
    protocol the resampling unit must be the site, and passing ``unit="site"`` is how that is said.

    Returns ``(point, low, high)``.
    """
    import random

    if unit not in {"blast", "site"}:
        raise ValueError(f"unit must be 'blast' or 'site', got {unit!r}")

    by_id = {p.blast_id: p for p in predictions}
    point_score = score(blasts, predictions)
    point = getattr(point_score, statistic)
    if point is None:
        raise ValueError(f"the point estimate of {statistic} is undefined on these rows")

    if unit == "blast":
        groups: list[list[Blast]] = [[b] for b in blasts]
    else:
        by_site: dict[str, list[Blast]] = {}
        for blast in blasts:
            by_site.setdefault(blast.site, []).append(blast)
        groups = list(by_site.values())

    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        sample: list[Blast] = []
        for _ in range(len(groups)):
            sample.extend(rng.choice(groups))
        try:
            value = getattr(score(sample, [by_id[b.blast_id] for b in sample]), statistic)
        except (KeyError, ZeroDivisionError):
            continue
        if value is not None and not math.isnan(value):
            draws.append(value)

    if len(draws) < n_boot // 10:
        raise ValueError(f"only {len(draws)} of {n_boot} bootstrap draws were scoreable")

    tail = (1.0 - level) / 2.0
    return point, quantile(draws, tail), quantile(draws, 1.0 - tail)


def distribution_score(
    blasts: Sequence[Blast], predictions: Sequence[Prediction], *, level: float = 0.90
) -> dict[str, object]:
    """The scores of an arm that returns an interval or a distribution, beside variance explained.

    Every figure is named for what it is. ``r2_identity`` is the product's metric (variance explained about
    the identity line, metres); ``r2_ln`` is the same on ``ln x50``; ``mae_log`` the mean absolute error of
    ``ln x50``. ``coverage_90`` is the share of scored blasts whose measured size lies inside the
    prediction's 90 percent interval, ``mean_log_width_90`` the mean of ``ln(hi / lo)``, and ``crps_ln``
    the mean continuous ranked probability score of the predictive distribution of ``ln x50`` at the
    measurement. Each of the last three is ``None`` where no scored prediction carries what it needs, and
    the count of those that do is ``n_with_interval`` and ``n_with_distribution``. ``level`` only labels the
    interval the predictions already carry.
    """
    measured, predicted, scored, abstained = _paired(blasts, predictions)
    by_id = {p.blast_id: p for p in predictions}
    n = len(measured)
    base = score(blasts, predictions)
    out: dict[str, object] = {
        "level": level,
        "n_scored": n,
        "n_abstained": len(abstained),
        "r2_identity": base.r2_identity,
        "r2_ln": None,
        "mae_log": None,
        "coverage_90": None,
        "mean_log_width_90": None,
        "crps_ln": None,
        "n_with_interval": 0,
        "n_with_distribution": 0,
    }
    if n == 0:
        return out
    log_m = [math.log(m) for m in measured]
    log_p = [math.log(p) for p in predicted]
    out["mae_log"] = sum(abs(a - b) for a, b in zip(log_m, log_p)) / n
    if n >= 2:
        mean = sum(log_m) / n
        var = sum((a - mean) ** 2 for a in log_m)
        out["r2_ln"] = 1.0 - sum((a - b) ** 2 for a, b in zip(log_m, log_p)) / var if var > 0 else None
    inside: list[bool] = []
    widths: list[float] = []
    crps: list[float] = []
    for blast in blasts:
        prediction = by_id.get(blast.blast_id)
        if prediction is None or prediction.abstained or blast.x50_m is None:
            continue
        if prediction.interval_90_m is not None:
            lo, hi = prediction.interval_90_m
            inside.append(lo <= blast.x50_m <= hi)
            widths.append(math.log(hi / lo))
        if prediction.distribution is not None:
            crps.append(prediction.distribution.crps(math.log(blast.x50_m)))  # type: ignore[attr-defined]
    if inside:
        out["coverage_90"] = sum(inside) / len(inside)
        out["mean_log_width_90"] = sum(widths) / len(widths)
        out["n_with_interval"] = len(inside)
    if crps:
        out["crps_ln"] = sum(crps) / len(crps)
        out["n_with_distribution"] = len(crps)
    return out


def bootstrap_difference_interval(
    blasts: Sequence[Blast],
    predictions_a: Sequence[Prediction],
    predictions_b: Sequence[Prediction],
    statistic: str = "r2_identity",
    *,
    n_boot: int = 2000,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point difference ``a - b`` of a statistic on the blasts both arms answered, with a site interval.

    The sites are resampled with replacement, as in :func:`bootstrap_interval`, and both arms are
    re-scored on each resample, so the interval is for the DIFFERENCE and keeps the correlation between the
    two arms' errors on the same blasts. Returns ``(point, low, high)``.
    """
    import random

    by_a = {p.blast_id: p for p in predictions_a}
    by_b = {p.blast_id: p for p in predictions_b}
    rows = [
        b
        for b in blasts
        if b.x50_m is not None and not by_a[b.blast_id].abstained and not by_b[b.blast_id].abstained
    ]
    if len(rows) < 2:
        raise ValueError("fewer than two blasts answered by both arms")
    point = getattr(score(rows, predictions_a), statistic) - getattr(score(rows, predictions_b), statistic)
    by_site: dict[str, list[Blast]] = {}
    for blast in rows:
        by_site.setdefault(blast.site, []).append(blast)
    groups = list(by_site.values())
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        sample: list[Blast] = []
        for _ in range(len(groups)):
            sample.extend(rng.choice(groups))
        va = getattr(score(sample, predictions_a), statistic)
        vb = getattr(score(sample, predictions_b), statistic)
        if va is not None and vb is not None and not math.isnan(va) and not math.isnan(vb):
            draws.append(va - vb)
    if len(draws) < n_boot // 10:
        raise ValueError(f"only {len(draws)} of {n_boot} bootstrap draws were scoreable")
    tail = (1.0 - level) / 2.0
    return point, quantile(draws, tail), quantile(draws, 1.0 - tail)


def interval_score_ln(lo: float, hi: float, y: float, alpha: float = 0.10) -> float:
    """The interval score (Gneiting and Raftery 2007) of the central ``1 - alpha`` interval ``(lo, hi)``
    at ``y``, all three on the log scale: ``(hi - lo) + (2 / alpha) max(lo - y, 0) + (2 / alpha) max(y -
    hi, 0)``. It scores an interval that has no distribution behind it."""
    return (hi - lo) + (2.0 / alpha) * max(lo - y, 0.0) + (2.0 / alpha) * max(y - hi, 0.0)


def bootstrap_paired_mean_interval(
    sites: Sequence[str],
    differences: Sequence[float],
    *,
    n_boot: int = 2000,
    level: float = 0.90,
    seed: int = 0,
) -> tuple[float, float, float]:
    """The mean of per-blast differences with a site-resampled interval.

    The resampling is that of :func:`bootstrap_difference_interval`: the sites, in order of first
    appearance, are drawn with replacement by ``random.Random(seed).choice``, and a resample keeps every
    blast of a drawn site, so the mean is over blasts and a site weighs its blast count. Returns
    ``(point, low, high)``. """
    import random

    if len(differences) < 2:
        raise ValueError("fewer than two blasts answered by both arms")
    groups: dict[str, list[float]] = {}
    for site, value in zip(sites, differences):
        groups.setdefault(site, []).append(value)
    sums = [(sum(v), len(v)) for v in groups.values()]
    point = sum(differences) / len(differences)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        total, count = 0.0, 0
        for _ in range(len(sums)):
            s, n = rng.choice(sums)
            total += s
            count += n
        draws.append(total / count)
    tail = (1.0 - level) / 2.0
    return point, quantile(draws, tail), quantile(draws, 1.0 - tail)


def bootstrap_crps_difference_interval(
    blasts: Sequence[Blast],
    predictions_a: Sequence[Prediction],
    predictions_b: Sequence[Prediction],
    *,
    n_boot: int = 2000,
    level: float = 0.90,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Mean per-blast CRPS of ``ln x50`` of arm ``a`` minus that of arm ``b``, with a site-resampled
    interval, over the blasts both arms answer with a predictive distribution (a negative difference
    favours ``a``).

    The sites are resampled as in :func:`bootstrap_difference_interval` (see
    :func:`bootstrap_paired_mean_interval`). Returns ``(point, low, high)``.
    """
    by_a = {p.blast_id: p for p in predictions_a}
    by_b = {p.blast_id: p for p in predictions_b}
    sites: list[str] = []
    diffs: list[float] = []
    for blast in blasts:
        pa, pb = by_a.get(blast.blast_id), by_b.get(blast.blast_id)
        if blast.x50_m is None or pa is None or pb is None:
            continue
        if pa.abstained or pb.abstained or pa.distribution is None or pb.distribution is None:
            continue
        y = math.log(blast.x50_m)
        sites.append(blast.site)
        diffs.append(pa.distribution.crps(y) - pb.distribution.crps(y))  # type: ignore[attr-defined]
    return bootstrap_paired_mean_interval(sites, diffs, n_boot=n_boot, level=level, seed=seed)


def bootstrap_interval_score_difference_interval(
    blasts: Sequence[Blast],
    predictions_a: Sequence[Prediction],
    predictions_b: Sequence[Prediction],
    *,
    n_boot: int = 2000,
    level: float = 0.90,
    seed: int = 0,
) -> tuple[float, float, float]:
    """The same for the mean log-scale interval score (alpha 0.1) of the 90 percent intervals, over the
    blasts both arms answer with an interval: it needs no distribution, so it compares an interval-only
    arm."""
    by_a = {p.blast_id: p for p in predictions_a}
    by_b = {p.blast_id: p for p in predictions_b}
    sites: list[str] = []
    diffs: list[float] = []
    for blast in blasts:
        pa, pb = by_a.get(blast.blast_id), by_b.get(blast.blast_id)
        if blast.x50_m is None or pa is None or pb is None:
            continue
        if pa.interval_90_m is None or pb.interval_90_m is None:
            continue
        y = math.log(blast.x50_m)
        sa = interval_score_ln(math.log(pa.interval_90_m[0]), math.log(pa.interval_90_m[1]), y)
        sb = interval_score_ln(math.log(pb.interval_90_m[0]), math.log(pb.interval_90_m[1]), y)
        sites.append(blast.site)
        diffs.append(sa - sb)
    return bootstrap_paired_mean_interval(sites, diffs, n_boot=n_boot, level=level, seed=seed)


def worst_rows(
    blasts: Sequence[Blast], predictions: Sequence[Prediction], *, n: int = 3
) -> list[dict[str, object]]:
    """The rows an arm gets most wrong, which is the part an engineer can act on.

    A summary statistic says a model is imperfect. This says where, by how much and in which
    direction, which is what turns a benchmark into a case note.
    """
    by_id = {p.blast_id: p for p in predictions}
    rows: list[dict[str, object]] = []
    for blast in blasts:
        prediction = by_id.get(blast.blast_id)
        if prediction is None or prediction.abstained or blast.x50_m is None:
            continue
        assert prediction.x50_m is not None
        error = prediction.x50_m - blast.x50_m
        rows.append(
            {
                "blast_id": blast.blast_id,
                "site": blast.site,
                "measured_m": blast.x50_m,
                "predicted_m": prediction.x50_m,
                "error_m": error,
                "error_pct": 100.0 * error / blast.x50_m,
            }
        )
    rows.sort(key=lambda r: -abs(float(r["error_m"])))
    return rows[:n]


def quantile(values: Sequence[float], fraction: float) -> float:
    """Linear-interpolation quantile of a non-empty sequence, numpy's default definition."""
    if not values:
        raise ValueError("a quantile of nothing is undefined")
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"fraction must lie in [0, 1], got {fraction}")
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def summarise_draws(values: Sequence[float]) -> dict[str, float | int]:
    """Spread of a statistic over repeated draws: count, 5th, 25th, 50th, 75th and 95th percentiles.

    The median is the figure a repeated protocol reports; the 5th to 95th range is how far a single
    draw can land from it.
    """
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p05": quantile(values, 0.05),
        "p25": quantile(values, 0.25),
        "median": quantile(values, 0.50),
        "p75": quantile(values, 0.75),
        "p95": quantile(values, 0.95),
        "mean": sum(values) / len(values),
    }


def training_mean(blasts: Iterable[Blast]) -> float:
    """The mean measured size, which is what the null model predicts."""
    values = [b.x50_m for b in blasts if b.x50_m is not None]
    if not values:
        raise ValueError("no measured sizes to average")
    return sum(values) / len(values)
