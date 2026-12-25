"""The share of the pile that passes one size, at a mine that measures only that.

Many mines report one number per blast: the percent of the pile over the size their crusher or their loader
takes. A Rosin-Rammler curve is a line in the right coordinates::

    ln x_p = ln x50 + v g(p),    g(p) = ln(-ln(1 - p) / ln 2)

so with one spread ``v`` (:data:`CURVE_SPREAD`, the mean of 61 mines whose curves are printed) a share ``p``
measured at a size ``s`` is a mean size, ``ln x50 = ln s - v g(p)``. The measured shares enter
:class:`~blastfrag.minehypotheses.MineHypotheses` that way, and its answer goes back to a share at ``s``.

What that reading leaves out is that no two curves are equally steep. The error it makes in ``ln x50`` is the
difference of the spread times ``g(p)``: nothing at 50 percent passing, much at 95. The answer's variance
grows by it, with the spread's standard deviation between mines and between blasts of a mine
(:data:`CURVE_SPREAD_SD`), and the point does not move.

A test declared before scoring, on 20 mines the prior had not seen (:func:`load_passing_test`), supports the
predicted share after one to three measured blasts. It refuted the interval without the added variance; the
interval of this module was measured after the test, on the same mines and on 61 others, and no declared test
covers it.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from functools import lru_cache
from importlib import resources
from typing import Sequence

import numpy as np

from .distributions import GaussianMixture
from .minehypotheses import MineHypotheses
from .types import Blast

__all__ = [
    "CURVE_SPREAD", "CURVE_SPREAD_SD", "READABLE_SHARES", "PassingPrediction", "load_passing_test",
    "passing_from_size", "predict_passing", "size_from_passing",
]

CURVE_SPREAD = 0.7233530274881239
"""The spread ``v`` of the line: the mean over 61 mines of the mean slope of their printed curves. Its inverse
is the uniformity index of a Rosin-Rammler curve, 1.38."""

CURVE_SPREAD_SD: tuple[float, float] = (0.21, 0.17)
"""The standard deviation of that slope between the 61 mines, and between the blasts of one of them."""

READABLE_SHARES: tuple[float, float] = (0.005, 0.995)
"""A share outside is read as these ends: a pile without blocks counts as one with half a percent of them. So
an interval that reaches 99.5 percent holds the piles without blocks too."""

_LN2 = math.log(2.0)


def _position(passing: float) -> float:
    """``g(p)``: where a share sits on the line, 0 at half the pile."""
    low, high = READABLE_SHARES
    return math.log(-math.log1p(-min(max(passing, low), high)) / _LN2)


def _checked_size(size_m: float) -> float:
    if not (math.isfinite(size_m) and size_m > 0):
        raise ValueError(f"size_m must be a positive number of metres, got {size_m!r}")
    return float(size_m)


def size_from_passing(passing: float, size_m: float) -> float:
    """The mean size, in metres, of a pile whose share ``passing`` (0 to 1) passes ``size_m``."""
    if not 0.0 <= passing <= 1.0:
        raise ValueError(f"a share passing is between 0 and 1, got {passing!r}")
    return _checked_size(size_m) * math.exp(-CURVE_SPREAD * _position(passing))


def passing_from_size(x50_m: float, size_m: float) -> float:
    """The share (0 to 1) of a pile of mean size ``x50_m`` that passes ``size_m``."""
    if not (math.isfinite(x50_m) and x50_m > 0):
        raise ValueError(f"x50_m must be a positive number of metres, got {x50_m!r}")
    return _passing(math.log(x50_m), math.log(_checked_size(size_m)))


def _passing(ln_x50: float, ln_size: float) -> float:
    return -math.expm1(-_LN2 * math.exp((ln_size - ln_x50) / CURVE_SPREAD))


@dataclass(frozen=True)
class PassingPrediction:
    """The share of one blast's pile that will pass ``size_m``, with its uncertainty."""

    blast_id: str
    size_m: float
    passing: float | None
    """The predicted share, 0 to 1; ``None`` when the method abstains."""
    interval_90: tuple[float, float] | None = None
    """The shares that leave 5 percent of the chance on each side."""
    x50_m: float | None = None
    """The mean size the predicted share implies on the line."""
    distribution: GaussianMixture | None = None
    """The distribution of ``ln x50`` as a measured share would read it."""
    abstain_reason: str | None = None
    detail: dict[str, object] = field(default_factory=dict)

    def chance_of_at_least(self, passing: float) -> float:
        """The chance that a share of ``passing`` (0 to 1) or more of the pile passes ``size_m``."""
        if self.distribution is None:
            raise ValueError(f"{self.blast_id}: the method gave no answer: {self.abstain_reason}")
        return self.distribution.cdf(math.log(size_from_passing(passing, self.size_m)))


def predict_passing(
    blasts: Sequence[Blast],
    measured: Sequence[tuple[Blast, float]] = (),
    *,
    size_m: float,
    deposit: str | None = None,
    country: str | None = None,
    model: MineHypotheses | None = None,
) -> list[PassingPrediction]:
    """Predict the share passing ``size_m`` of the next blasts of one mine.

    ``measured`` holds the blasts of the same mine whose share passing **the same size** is known, each as
    ``(blast, share)`` with the share between 0 and 1. A mean size a blast carries is never read. ``deposit``,
    ``country`` and ``model`` are those of :class:`~blastfrag.minehypotheses.MineHypotheses`.

    >>> from blastfrag import blast_from_dimensions, predict_passing
    >>> pattern = dict(burden_m=6, spacing_m=7, bench_height_m=8)
    >>> shot = [blast_from_dimensions(str(q), powder_factor_kg_m3=q, **pattern) for q in (0.22, 0.25)]
    >>> plan = blast_from_dimensions("next", powder_factor_kg_m3=0.30, **pattern)
    >>> p = predict_passing([plan], list(zip(shot, [0.78, 0.84])), size_m=0.60, deposit="clastic")[0]
    >>> p.interval_90[0] < p.passing < p.interval_90[1]
    True
    """
    ln_size = math.log(_checked_size(size_m))
    known = [replace(b, x50_m=size_from_passing(share, size_m)) for b, share in measured]
    asked = [replace(b, x50_m=None) for b in blasts]
    model = MineHypotheses() if model is None else model
    sd2 = sum(sd * sd for sd in CURVE_SPREAD_SD)
    out = []
    for p in model.predict(asked, known, deposit=deposit, country=country):
        detail = {**p.detail, "ln_x50_reading_sd": None}
        if p.x50_m is None:
            reason = p.abstain_reason
            out.append(PassingPrediction(p.blast_id, size_m, None, abstain_reason=reason, detail=detail))
            continue
        mixture = p.distribution
        passing = _passing(mixture.mean(), ln_size)
        extra = sd2 * _position(passing) ** 2
        wide = GaussianMixture(mixture.weights, mixture.means, np.sqrt(mixture.sds**2 + extra))
        fine, coarse = wide.interval(0.90)
        detail["ln_x50_reading_sd"] = math.sqrt(extra)
        out.append(PassingPrediction(
            blast_id=p.blast_id, size_m=size_m, passing=passing,
            interval_90=(_passing(coarse, ln_size), _passing(fine, ln_size)),
            x50_m=p.x50_m, distribution=wide, detail=detail,
        ))
    return out


@lru_cache(maxsize=1)
def _test_text() -> str:
    return (resources.files("blastfrag") / "data" / "passing_test.json").read_text(encoding="utf-8")


def load_passing_test() -> dict[str, object]:
    """What the declared test of 2026-12-25 found on 20 unseen mines, as data: a fresh dict on every call.

    ``questions`` holds the two questions, each with its outcome, its outcome with clusters of mines resampled
    and every comparison with its interval; ``errors``, ``crps`` and ``coverage`` run over ``measured``, in
    shares (0 to 1); ``by_site`` has every mine. ``after_the_test`` is not the test: it is what the interval
    of this module held on the same mines and on others.
    """
    return json.loads(_test_text())
