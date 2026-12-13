"""Predictive distributions of the logarithm of the mean size: a finite mixture of Gaussians and a censored
Student-t.

The partially pooled rock factor (:mod:`blastfrag.pooling`) integrates its two spread parameters on a
declared grid, so its predictive distribution for a blast is exactly a weighted sum of Gaussians, one per
grid cell. The Gaussian-process arm is the one-component case. This module holds what both need and
nothing else: the distribution function, its inverse by bisection, the interval, and the continuous ranked
probability score in closed form.

The shrunk anchors (:mod:`blastfrag.anchored`) return the second: a Student-t with a real number of degrees of
freedom, censored above at the logarithm of the in-situ block size, so its mass beyond the cap is an atom
at the cap. Its distribution function is the regularized incomplete beta function (the continued fraction of
Numerical Recipes, ``betacf``) and its quantile is found by bisection on that function, in numpy and the
standard library only: scipy is not a dependency of the package and is used in the tests as the oracle.

Numpy only, so it lives in the core. The normal distribution function is built on :func:`math.erf`, which
is exact to the last digit, rather than on an approximation.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Sequence

import numpy as np

__all__ = [
    "GaussianMixture", "CensoredStudentT", "ndtr", "student_t_cdf", "student_t_ppf", "BISECTION_STEPS",
    "CRPS_GRID_N",
]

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


# ---------------------------------------------------------------------------------------------
# The Student-t distribution function and its inverse
# ---------------------------------------------------------------------------------------------

CRPS_GRID_N = 2000
"""Cells of the midpoint grid of probabilities, ``p_i = (i + 1/2) / CRPS_GRID_N``, on which the CRPS of a
censored Student-t is integrated. The integrand is weighted by ``p`` and by the quantile, so the tail
cells beyond the grid carry a weight below 1e-7."""

T_BISECTION_STEPS = 200
"""The most iterations of the quantile search (it converges in under ten; the bracket is 1e8 wide, so
bisection alone would resolve it to 1e-16 in under 80)."""

_T_BRACKET = 1.0e8
_BETACF_ITERATIONS = 400
_BETACF_EPSILON = 1.0e-16
_TINY = 1.0e-300


def _betacf(a: float, b: float, x: np.ndarray) -> np.ndarray:
    """The continued fraction of the incomplete beta function (modified Lentz), elementwise on ``x`` in
    (0, 1)."""
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = np.ones_like(x)
    d = 1.0 - qab * x / qap
    d = np.where(np.abs(d) < _TINY, _TINY, d)
    d = 1.0 / d
    h = d.copy()
    for m in range(1, _BETACF_ITERATIONS + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < _TINY, _TINY, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < _TINY, _TINY, c)
        d = 1.0 / d
        h = h * d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = np.where(np.abs(d) < _TINY, _TINY, d)
        c = 1.0 + aa / c
        c = np.where(np.abs(c) < _TINY, _TINY, c)
        d = 1.0 / d
        delta = d * c
        h = h * delta
        if np.max(np.abs(delta - 1.0)) < _BETACF_EPSILON:
            break
    return h


def _betainc(a: float, b: float, x: np.ndarray, one_minus_x: np.ndarray) -> np.ndarray:
    """The regularized incomplete beta function ``I_x(a, b)``; ``one_minus_x`` is passed so that it keeps its
    precision where ``x`` is close to one."""
    out = np.empty_like(x)
    inside = (x > 0.0) & (one_minus_x > 0.0)
    out[x <= 0.0] = 0.0
    out[one_minus_x <= 0.0] = 1.0
    if not inside.any():
        return out
    xi, yi = x[inside], one_minus_x[inside]
    log_front = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * np.log(xi) + b * np.log(yi)
    front = np.exp(log_front)
    direct = xi < (a + 1.0) / (a + b + 2.0)
    value = np.empty_like(xi)
    if direct.any():
        value[direct] = front[direct] * _betacf(a, b, xi[direct]) / a
    if (~direct).any():
        value[~direct] = 1.0 - front[~direct] * _betacf(b, a, yi[~direct]) / b
    out[inside] = value
    return out


def student_t_cdf(x, df: float) -> np.ndarray:
    """The Student-t distribution function with ``df`` degrees of freedom (a real number, at least 1),
    elementwise.

    ``F(t) = 1 - I_z(df / 2, 1/2) / 2`` for ``t > 0``, with ``z = df / (df + t^2)``, and the mirror image
    below zero. """
    t = np.atleast_1d(np.asarray(x, dtype=float))
    t2 = t * t
    z = df / (df + t2)
    tail = 0.5 * _betainc(0.5 * df, 0.5, z, t2 / (df + t2))  # P(T > |t|)
    out = np.where(t > 0.0, 1.0 - tail, tail)
    out = np.where(np.isposinf(t), 1.0, np.where(np.isneginf(t), 0.0, out))
    return out


def _normal_ppf_lower(p: np.ndarray) -> np.ndarray:
    """The standard normal quantile for ``p`` in (0, 1/2], to about 1e-9 (Acklam's rational
    approximation), as a starting point for the Student-t quantile."""
    a = (-3.969683028665376e01, 2.209460984245205e02, -2.759285104469687e02, 1.383577518672690e02,
         -3.066479806614716e01, 2.506628277459239e00)
    b = (-5.447609879822406e01, 1.615858368580409e02, -1.556989798598866e02, 6.680131188771972e01,
         -1.328068155288572e01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e00, -2.549732539343734e00,
         4.374664141464968e00, 2.938163982698783e00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e00, 3.754408661907416e00)
    out = np.empty_like(p)
    tail = p < 0.02425
    q = np.sqrt(-2.0 * np.log(p[tail]))
    out[tail] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
        (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p[~tail] - 0.5
    r = q * q
    out[~tail] = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (
        ((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)
    return out


def _student_t_pdf(x: np.ndarray, df: float) -> np.ndarray:
    log_norm = math.lgamma(0.5 * (df + 1.0)) - math.lgamma(0.5 * df) - 0.5 * math.log(df * math.pi)
    return np.exp(log_norm - 0.5 * (df + 1.0) * np.log1p(x * x / df))


def student_t_ppf(p, df: float) -> np.ndarray:
    """The Student-t quantile, elementwise: a bisection on :func:`student_t_cdf` whose steps are replaced by
    Newton steps while those stay inside the bracket (the safeguarded form, so the result is the
    bisection's root to about 1e-12 in at most a handful of cdf evaluations). The upper half is the
    mirror image of the lower."""
    ps = np.atleast_1d(np.asarray(p, dtype=float))
    if np.any(ps <= 0.0) or np.any(ps >= 1.0):
        raise ValueError("a quantile needs a probability strictly inside (0, 1)")
    lower = np.minimum(ps, 1.0 - ps)  # the lower-tail probability of the mirrored quantile, at most one half
    x = _normal_ppf_lower(lower)
    # the first Cornish-Fisher correction, the pull toward the tail
    x = x * (1.0 + (1.0 + x * x) / (4.0 * df))
    lo = np.full(len(ps), -_T_BRACKET)
    hi = np.zeros(len(ps))
    x = np.clip(x, lo, hi)
    for _ in range(T_BISECTION_STEPS):
        f = student_t_cdf(x, df) - lower
        done = np.abs(f) < 1e-17
        lo = np.where(f < 0.0, x, lo)
        hi = np.where(f < 0.0, hi, x)
        newton = x - f / np.maximum(_student_t_pdf(x, df), _TINY)
        nxt = np.where((newton >= lo) & (newton <= hi), newton, 0.5 * (lo + hi))
        step = np.abs(nxt - x)
        x = np.where(done, x, nxt)
        if np.all(done | (step <= 1e-12 * (1.0 + np.abs(x)))):
            break
    x = np.where(lower == 0.5, 0.0, x)
    return np.where(ps > 0.5, -x, x)


@lru_cache(maxsize=65536)
def _standard_quantile(p: float, df: float) -> float:
    return float(student_t_ppf([p], df)[0])


@lru_cache(maxsize=4096)
def _standard_grid(df: float) -> np.ndarray:
    """The standard Student-t quantiles at the midpoint grid of probabilities, kept per degrees of freedom."""
    half = (np.arange(CRPS_GRID_N // 2) + 0.5) / CRPS_GRID_N  # the lower half; the upper is its mirror image
    low = student_t_ppf(half, df)
    out = np.concatenate([low, -low[::-1]])
    out.setflags(write=False)
    return out


class CensoredStudentT:
    """``Y = min(loc + scale T, upper)`` with ``T`` a standard Student-t of ``df`` degrees of freedom.

    The predictive of ``ln x50`` of the shrunk anchors: the size cannot exceed the in-situ block size, whose
    logarithm is ``upper``, so the probability above it is an atom at ``upper`` of mass :attr:`atom`. The
    median is ``min(loc, upper)`` in closed form. There is no ``mean``: it is not needed by any score of the
    package, and the censored mean has no closed form worth carrying.
    """

    __slots__ = ("loc", "scale", "df", "upper", "_atom")

    def __init__(self, loc: float, scale: float, df: float, upper: float) -> None:
        if not (math.isfinite(loc) and math.isfinite(scale) and math.isfinite(df) and math.isfinite(upper)):
            raise ValueError("every parameter of a censored Student-t must be finite")
        if scale <= 0.0:
            raise ValueError(f"the scale must be positive, got {scale}")
        if df < 1.0:
            raise ValueError(f"the degrees of freedom must be at least 1, got {df}")
        self.loc = float(loc)
        self.scale = float(scale)
        self.df = float(df)
        self.upper = float(upper)
        self._atom: float | None = None

    @property
    def atom(self) -> float:
        """The probability mass at ``upper``: ``1 - F((upper - loc) / scale)``."""
        if self._atom is None:
            self._atom = float(1.0 - student_t_cdf((self.upper - self.loc) / self.scale, self.df)[0])
        return self._atom

    def cdf(self, x):
        """The distribution function at ``x`` (a float or an array); one from ``upper`` on."""
        scalar = np.ndim(x) == 0
        xs = np.atleast_1d(np.asarray(x, dtype=float))
        z = (np.minimum(xs, self.upper) - self.loc) / self.scale
        out = np.where(xs >= self.upper, 1.0, student_t_cdf(z, self.df))
        return float(out[0]) if scalar else out

    def quantile(self, p: float) -> float:
        return float(self.quantiles([p])[0])

    def quantiles(self, ps: Sequence[float]) -> np.ndarray:
        """Several quantiles at once: ``min(loc + scale * ppf(p), upper)``."""
        ps_arr = np.asarray(ps, dtype=float)
        if np.any(ps_arr <= 0.0) or np.any(ps_arr >= 1.0):
            raise ValueError("a quantile needs a probability strictly inside (0, 1)")
        t = np.array([_standard_quantile(float(p), self.df) for p in ps_arr.ravel()]).reshape(ps_arr.shape)
        return np.minimum(self.loc + self.scale * t, self.upper)

    def median(self) -> float:
        return min(self.loc, self.upper)

    def interval(self, level: float = 0.90) -> tuple[float, float]:
        """The central interval that holds ``level`` of the probability; its upper end is at most
        ``upper``."""
        tail = 0.5 * (1.0 - level)
        lo, hi = self.quantiles([tail, 1.0 - tail])
        return float(lo), float(hi)

    def crps(self, y: float) -> float:
        """The continuous ranked probability score at ``y``: ``2 int_0^1 (1{y < q(p)} - p)(q(p) - y) dp``,
        ``q`` the quantile function, on the midpoint grid of :data:`CRPS_GRID_N` cells."""
        p = (np.arange(CRPS_GRID_N) + 0.5) / CRPS_GRID_N
        q = np.minimum(self.loc + self.scale * _standard_grid(self.df), self.upper)
        return float(2.0 * np.mean(((y < q).astype(float) - p) * (q - y)))
