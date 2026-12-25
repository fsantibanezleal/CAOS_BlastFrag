"""The whole size curve of the next blast of a mine, as a distribution, from the curves it has measured.

A crusher, a loader and a leach pad each care for another part of the pile. For a share ``p`` of it between 10
and 90 percent, the size it passes is::

    ln x_p = ln x50 + v g(p),    g(p) = ln(-ln(1 - p) / ln 2),    v = the coarse or the fine spread

``ln x50`` is the answer of :class:`~blastfrag.minehypotheses.MineHypotheses`, unchanged. A Rosin-Rammler
curve has one spread; a photographed pile has two, one above its mean size and one under it, because no
single line follows both its blocks and its fines. Each spread of a mine is drawn around the mean of the other
mines (61 above the mean size, 55 under it), so the ``k`` curves a mine measured move it by
``k b2 / (k b2 + w2)`` of what they show, with ``b2`` the variance of the spread between mines and ``w2``
between the blasts of one. What they leave unknown stays in the answer, never under 1e-4::

    var ln x_p = var ln x50 + g^2 (w2 + b2 w2 / (k b2 + w2)) + 2 g c

A test declared before scoring, on 19 mines neither the prior nor the spreads had seen
(:func:`load_curve_test`), supports this distribution against three usual practices, narrowly over the whole
curve and clearly at the 80 and 90 percent sizes, after one to three measured curves. With papers resampled in
place of mines the whole curve is not supported. Nor is it supported that the size itself is closer. A fourth
practice, the rock factor solved from the measured blasts with the mean shape of their curves, scored as a
distribution after the test, is level with the method at those mines, and its sizes came closer at four
quarries that sieved their fines.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import resources
from typing import Mapping, NamedTuple, Sequence

import numpy as np

from .distributions import GaussianMixture
from .minehypotheses import MineHypotheses
from .types import Blast

__all__ = [
    "COARSE", "FINE", "CurvePrediction", "SHARES", "SideSpread", "Spread", "load_curve_test", "predict_curve",
]


class Spread(NamedTuple):
    """How one side of the curve spreads over the mines: four moments of 61 of them, 55 on the fine side."""

    mean: float
    between: float
    """Its variance between mines."""
    within: float
    """Its variance between the blasts of one mine."""
    covariance: float
    """Its covariance, inside a mine, with what the design leaves unexplained of ``ln x50``."""


COARSE = Spread(0.7197348275263072, 0.0383991021854464, 0.029379028561007013, -0.02164393188536357)
"""The side above the mean size."""

FINE = Spread(0.7197723643438291, 0.08234220675074395, 0.0297589902814487, 0.002667645373667309)
"""The side under the mean size."""

SHARES: tuple[float, ...] = (0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90)
"""The shares at which a measured curve is read and at which the method was tested. The answer covers what
lies between the first and the last."""

_READ = (0.05, 0.98)
_LN2 = math.log(2.0)
_FLOOR = 1e-4
#: How far, in ln x, the ``x50_m`` of a blast may lie from the size its own curve gives at half the pile.
_SAME = 0.05


def _position(share: float) -> float:
    """``g(p)``: where a share sits on the line, 0 at half the pile."""
    return math.log(-math.log1p(-share) / _LN2)


@dataclass(frozen=True)
class SideSpread:
    """One spread of this mine after its measured curves."""

    value: float
    variance: float
    """Of the next blast's spread around ``value``."""
    curves: int
    """How many measured curves say something of this side."""


@dataclass(frozen=True)
class CurvePrediction:
    """The size curve one blast will give, each size with its uncertainty."""

    blast_id: str
    x50_distribution: GaussianMixture | None = None
    """The distribution of ``ln x50``; ``None`` when the method abstains."""
    coarse: SideSpread | None = None
    fine: SideSpread | None = None
    abstain_reason: str | None = None
    detail: dict[str, object] = field(default_factory=dict)

    def distribution(self, passing: float) -> GaussianMixture:
        """The distribution of the logarithm of the size, in metres, that a share ``passing`` of the pile
        passes."""
        if self.x50_distribution is None:
            raise ValueError(f"{self.blast_id}: the method gave no answer: {self.abstain_reason}")
        if not SHARES[0] - 1e-12 <= passing <= SHARES[-1] + 1e-12:
            raise ValueError(f"the method answers from {SHARES[0]} to {SHARES[-1]}, got {passing!r}")
        base, g = self.x50_distribution, _position(passing)
        side, spread = (COARSE, self.coarse) if g > 0 else (FINE, self.fine)
        variance = base.sds**2 + g * g * spread.variance + 2 * g * side.covariance
        sds = np.sqrt(np.maximum(variance, _FLOOR))
        return GaussianMixture(base.weights, base.means + spread.value * g, sds)

    def size_m(self, passing: float) -> float:
        """The size, in metres, that a share ``passing`` (0.1 to 0.9) of the pile is predicted to pass."""
        return math.exp(self.distribution(passing).mean())

    def interval_90_m(self, passing: float) -> tuple[float, float]:
        """The sizes that leave 5 percent of the chance on each side."""
        low, high = self.distribution(passing).interval(0.90)
        return math.exp(low), math.exp(high)

    def chance(self, passing: float, size_m: float) -> float:
        """The chance that a share ``passing`` of the pile, or more, passes ``size_m``."""
        if not (math.isfinite(size_m) and size_m > 0):
            raise ValueError(f"size_m must be a positive number of metres, got {size_m!r}")
        return self.distribution(passing).cdf(math.log(size_m))


def _points(blast: Blast, curve: Mapping[float, float]) -> tuple[np.ndarray, np.ndarray, float]:
    """The positions and the logarithms of the sizes of one measured curve, and its ``ln x50``."""
    if any(not 0.0 <= p <= 1.0 for p in curve):
        raise ValueError(f"{blast.blast_id}: the keys of a curve are shares passing, between 0 and 1")
    if any(not (math.isfinite(x) and x > 0) for x in curve.values()):
        raise ValueError(f"{blast.blast_id}: the sizes of a curve are positive numbers of metres")
    points = {p: x for p, x in curve.items() if _READ[0] <= p <= _READ[1]}
    if blast.x50_m is not None:
        if abs(math.log(points.get(0.5, blast.x50_m) / blast.x50_m)) > _SAME:
            raise ValueError(
                f"{blast.blast_id}: x50_m is {blast.x50_m:g} m and its curve gives {points[0.5]:g} m at half "
                "the pile; give the blast one of the two"
            )
        points[0.5] = blast.x50_m
    if len(points) < 2:
        low, high = _READ
        raise ValueError(f"{blast.blast_id}: a curve needs two points between {low} and {high} passing")
    shares = sorted(points)
    if any(points[a] >= points[b] for a, b in zip(shares, shares[1:])):
        raise ValueError(f"{blast.blast_id}: a larger share must pass a larger size")
    if not shares[0] <= 0.5 <= shares[-1]:
        raise ValueError(f"{blast.blast_id}: the curve does not enclose half the pile; give it its x50_m")
    g = np.array([_position(p) for p in shares])
    ln = np.log([points[p] for p in shares])
    return g, ln, float(np.interp(0.0, g, ln))


def _slopes(g: np.ndarray, ln: np.ndarray, ln_x50: float) -> tuple[float | None, float | None]:
    """The least-squares slope through the median of each side, read at :data:`SHARES`; coarse, then fine."""
    at = np.array([_position(p) for p in SHARES if p != 0.5])
    at = at[(at >= g[0] - 1e-6) & (at <= g[-1] + 1e-6)]
    rise = np.interp(at, g, ln) - ln_x50
    sides = (at > 0, at < 0)
    return tuple(float((at[i] @ rise[i]) / (at[i] @ at[i])) if i.any() else None for i in sides)


def _learned(prior: Spread, slopes: Sequence[float | None]) -> SideSpread:
    seen = [s for s in slopes if s is not None]
    k = len(seen)
    if not k:
        return SideSpread(prior.mean, prior.between + prior.within, 0)
    known = k * prior.between + prior.within
    value = prior.mean + (sum(seen) / k - prior.mean) * k * prior.between / known
    return SideSpread(value, prior.within + prior.between * prior.within / known, k)


def predict_curve(
    blasts: Sequence[Blast],
    measured: Sequence[tuple[Blast, Mapping[float, float]]] = (),
    *,
    deposit: str | None = None,
    country: str | None = None,
    model: MineHypotheses | None = None,
) -> list[CurvePrediction]:
    """Predict the size curve of the next blasts of one mine.

    ``measured`` holds the blasts of the same mine whose curve is known, each as ``(blast, {share: size})``
    with the share passing between 0 and 1 and the size in metres. Points under 5 and over 98 percent are
    left out; a curve needs two others and has to enclose half the pile, unless the blast carries its
    ``x50_m``. Where it carries one, that is its mean size, and a curve that says another at half the pile is
    refused. All the blasts are of one mine; name it in ``site`` and a blast of another is refused too.
    ``deposit``, ``country`` and ``model`` are those of :class:`~blastfrag.minehypotheses.MineHypotheses`. For
    a design with a length nobody printed see :func:`~blastfrag.partial.blasts_from_partial_dimensions`.

    >>> from blastfrag import blast_from_dimensions, predict_curve
    >>> pattern = dict(burden_m=5, spacing_m=5.8, bench_height_m=10)
    >>> shot = [blast_from_dimensions(str(q), powder_factor_kg_m3=q, **pattern) for q in (0.62, 0.70)]
    >>> curves = [{0.2: 0.16, 0.5: 0.41, 0.8: 0.82}, {0.2: 0.13, 0.5: 0.36, 0.8: 0.70}]
    >>> plan = blast_from_dimensions("next", powder_factor_kg_m3=0.80, **pattern)
    >>> p = predict_curve([plan], list(zip(shot, curves)), deposit="crystalline")[0]
    >>> low, high = p.interval_90_m(0.8)
    >>> low < p.size_m(0.8) < high
    True
    """
    known, slopes = [], []
    for blast, curve in measured:
        g, ln, ln_x50 = _points(blast, curve)
        known.append(replace(blast, x50_m=math.exp(ln_x50)))
        slopes.append(_slopes(g, ln, ln_x50))
    coarse = _learned(COARSE, [s[0] for s in slopes])
    fine = _learned(FINE, [s[1] for s in slopes])
    asked = [replace(b, x50_m=None) for b in blasts]
    model = MineHypotheses() if model is None else model
    out = []
    for p in model.predict(asked, known, deposit=deposit, country=country):
        if p.x50_m is None:
            out.append(CurvePrediction(p.blast_id, abstain_reason=p.abstain_reason, detail=p.detail))
        else:
            out.append(CurvePrediction(p.blast_id, p.distribution, coarse, fine, detail=p.detail))
    return out


@lru_cache(maxsize=1)
def _test_text() -> str:
    return (resources.files("blastfrag") / "data" / "curve_test.json").read_text(encoding="utf-8")


def load_curve_test() -> dict[str, object]:
    """What the declared test of 2026-12-25 found on 19 unseen mines, as data: a fresh dict on every call.

    ``claims`` holds the three claims, each with its outcome, its outcome with papers resampled (the two
    papers of one author are one cluster, 17 in all) and every comparison with its interval; ``error`` holds
    eight methods by share, ``crps`` and ``coverage`` the four that state a distribution; ``by_site`` has
    every mine. ``first_run`` keeps what the first run gave, where the mean size of six blasts was not read as
    the declaration says. ``after_the_test`` holds what was asked once the outcomes were known, the fourth
    practice among it, which is level with the method there and gave closer sizes at four quarries that sieved
    their fines (``at_sieved_quarries``, where the width of each practice is the scatter of its errors inside
    the other three quarries). Errors and scores are of the natural logarithm of the size.
    """
    return json.loads(_test_text())
