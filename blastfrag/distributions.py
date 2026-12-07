"""A predictive distribution as a finite mixture of Gaussians, on the logarithm of the mean size.

The partially pooled rock factor (:mod:`blastfrag.pooling`) integrates its two spread parameters on a
declared grid, so its predictive distribution for a blast is exactly a weighted sum of Gaussians, one per
grid cell. The Gaussian-process arm is the one-component case. This module holds what both need and
nothing else: the distribution function, its inverse by bisection, the interval, and the continuous ranked
probability score in closed form.

Numpy only, so it lives in the core. The normal distribution function is built on :func:`math.erf`, which
is exact to the last digit, rather than on an approximation.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

__all__ = ["GaussianMixture", "ndtr", "BISECTION_STEPS"]

BISECTION_STEPS = 56
"""Bisection halvings of the bracket of a mixture quantile: the bracket is tens of units wide at most, so 56
steps resolve a quantile to about 1e-15."""

_SQRT2 = math.sqrt(2.0)
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)

# erf is read from a table on a power-of-two spacing and interpolated by a cubic Hermite polynomial that
# uses the exact derivative 2 exp(-x^2) / sqrt(pi) at the nodes, stored as the four coefficients of the
# polynomial in the position inside its cell. The interpolation error is below 1e-12 over the whole line
# (checked against math.erf in the tests) and the evaluation is one gather and three multiply-adds, an order
# of magnitude faster than calling math.erf per element, which is what a 400-component mixture needs.
_H = 1.0 / 512.0
_LIMIT = 6.0
_NODES = np.arange(0.0, _LIMIT + 1.5 * _H, _H)
_F = np.array([math.erf(x) for x in _NODES])
_D = (2.0 / math.sqrt(math.pi)) * np.exp(-_NODES * _NODES) * _H
_COEF = np.stack(
    [
        _F[:-1],
        _D[:-1],
        -3.0 * _F[:-1] - 2.0 * _D[:-1] + 3.0 * _F[1:] - _D[1:],
        2.0 * _F[:-1] + _D[:-1] - 2.0 * _F[1:] + _D[1:],
    ],
    axis=1,
)


def _erf(x: np.ndarray) -> np.ndarray:
    """The error function, elementwise, to 1e-12 (it is 1 to 1e-17 beyond |x| = 6, where it is clamped)."""
    x = np.asarray(x, dtype=float)
    position = np.minimum(np.abs(x), _LIMIT) / _H
    i = position.astype(np.int64)
    t = position - i
    c = _COEF[i]
    return (
        np.copysign(((c[:, 3] * t + c[:, 2]) * t + c[:, 1]) * t + c[:, 0], x)
        if x.ndim == 1
        else (np.copysign(((c[..., 3] * t + c[..., 2]) * t + c[..., 1]) * t + c[..., 0], x))
    )


def ndtr(x) -> np.ndarray:
    """The standard normal distribution function, elementwise."""
    z = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + _erf(z / _SQRT2))


def _expected_abs(mean: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """E|X| for X ~ N(mean, sd^2): mean (2 Phi(mean / sd) - 1) + 2 sd phi(mean / sd)."""
    z = mean / sd
    return mean * (2.0 * ndtr(z) - 1.0) + 2.0 * sd * _INV_SQRT_2PI * np.exp(-0.5 * z * z)


class GaussianMixture:
    """Weights, means and standard deviations of a one-dimensional Gaussian mixture."""

    __slots__ = ("weights", "means", "sds", "_pair")

    def __init__(self, weights: Sequence[float], means: Sequence[float], sds: Sequence[float]) -> None:
        w = np.asarray(weights, dtype=float)
        m = np.asarray(means, dtype=float)
        s = np.asarray(sds, dtype=float)
        if not (w.ndim == m.ndim == s.ndim == 1 and len(w) == len(m) == len(s) and len(w) > 0):
            raise ValueError("a mixture needs equal-length, non-empty weights, means and sds")
        if np.any(w < 0) or not np.all(np.isfinite(w)) or w.sum() <= 0:
            raise ValueError("mixture weights must be non-negative, finite and not all zero")
        if np.any(s <= 0) or not np.all(np.isfinite(s)) or not np.all(np.isfinite(m)):
            raise ValueError("mixture sds must be positive and every parameter finite")
        self.weights = w / w.sum()
        self.means = m
        self.sds = s
        self._pair: list[float | None] = [None]  # shared with the shifted copies of this mixture

    def cdf(self, x):
        """The distribution function at ``x`` (a float or an array)."""
        scalar = np.ndim(x) == 0
        xs = np.atleast_1d(np.asarray(x, dtype=float))
        z = (xs[:, None] - self.means[None, :]) / self.sds[None, :]
        out = ndtr(z) @ self.weights
        return float(out[0]) if scalar else out

    def quantile(self, p: float) -> float:
        """The ``p`` quantile, by bisection on the distribution function."""
        return float(self.quantiles([p])[0])

    def quantiles(self, ps: Sequence[float]) -> np.ndarray:
        """Several quantiles at once, each by bisection on the same bracket."""
        ps_arr = np.asarray(ps, dtype=float)
        if np.any(ps_arr <= 0.0) or np.any(ps_arr >= 1.0):
            raise ValueError("a mixture quantile needs a probability strictly inside (0, 1)")
        span = 10.0 * float(self.sds.max())
        lo = np.full(len(ps_arr), float((self.means - span).min()))
        hi = np.full(len(ps_arr), float((self.means + span).max()))
        for _ in range(BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid) < ps_arr
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        return 0.5 * (lo + hi)

    def median(self) -> float:
        return self.quantile(0.5)

    def interval(self, level: float = 0.90) -> tuple[float, float]:
        """The central interval that holds ``level`` of the probability."""
        tail = 0.5 * (1.0 - level)
        lo, hi = self.quantiles([tail, 1.0 - tail])
        return float(lo), float(hi)

    def mean(self) -> float:
        return float(self.weights @ self.means)

    def crps(self, y: float) -> float:
        """The continuous ranked probability score of this distribution at the observation ``y``.

        ``CRPS = E|X - y| - 0.5 E|X - X'|`` with ``X`` and ``X'`` independent draws, which for a
        Gaussian mixture is a double sum of closed forms.
        """
        first = float(self.weights @ _expected_abs(self.means - y, self.sds))
        return first - 0.5 * self._pair_term()

    def _pair_term(self) -> float:
        """E|X - X'|, which does not depend on the observation and is kept once computed."""
        if self._pair[0] is None:
            # E|X - X'| is even in the difference of means, so the strict upper triangle counts twice
            i, j = np.triu_indices(len(self.weights), k=1)
            cross = _expected_abs(self.means[i] - self.means[j], np.sqrt(self.sds[i] ** 2 + self.sds[j] ** 2))
            diagonal = _expected_abs(np.zeros(len(self.weights)), np.sqrt(2.0) * self.sds)
            self._pair[0] = float(
                2.0 * np.sum(self.weights[i] * self.weights[j] * cross) + self.weights**2 @ diagonal
            )
        return self._pair[0]

    def shifted(self, delta: float) -> "GaussianMixture":
        """The same distribution moved by ``delta``."""
        moved = GaussianMixture(self.weights, self.means + delta, self.sds)
        moved._pair = self._pair  # a shift leaves every pairwise difference unchanged
        return moved
