"""A mixture of Gaussians on ln x50: the predictive distribution of the arms that return one.

Every claim is held against a closed form or a direct numerical integral, never against the module's own
output.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from blastfrag.distributions import GaussianMixture, ndtr


def test_ndtr_matches_the_error_function():
    x = np.linspace(-9.0, 9.0, 4001)
    expected = np.array([0.5 * (1.0 + math.erf(v / math.sqrt(2.0))) for v in x])
    assert np.max(np.abs(ndtr(x) - expected)) < 1e-12


def test_weights_are_normalised_and_validated():
    m = GaussianMixture([2.0, 2.0], [0.0, 1.0], [1.0, 1.0])
    assert m.weights.sum() == pytest.approx(1.0)
    with pytest.raises(ValueError):
        GaussianMixture([1.0], [0.0, 1.0], [1.0])
    with pytest.raises(ValueError):
        GaussianMixture([1.0], [0.0], [0.0])
    with pytest.raises(ValueError):
        GaussianMixture([-1.0, 2.0], [0.0, 1.0], [1.0, 1.0])


def test_the_quantile_inverts_the_cdf():
    m = GaussianMixture([0.3, 0.7], [-1.0, 2.0], [0.5, 1.5])
    for p in (0.01, 0.05, 0.5, 0.95, 0.99):
        assert float(m.cdf(m.quantile(p))) == pytest.approx(p, abs=1e-9)


def test_a_single_component_is_the_gaussian():
    m = GaussianMixture([1.0], [3.0], [2.0])
    assert m.median() == pytest.approx(3.0, abs=1e-9)
    lo, hi = m.interval(0.90)
    assert lo == pytest.approx(3.0 - 1.6448536269514722 * 2.0, abs=1e-8)
    assert hi == pytest.approx(3.0 + 1.6448536269514722 * 2.0, abs=1e-8)


def test_crps_of_a_gaussian_matches_its_closed_form():
    # CRPS(N(mu, s^2), y) = s * (z (2 Phi(z) - 1) + 2 phi(z) - 1/sqrt(pi)), z = (y - mu) / s
    mu, s, y = 0.4, 0.7, 1.3
    z = (y - mu) / s
    phi = math.exp(-0.5 * z * z) / math.sqrt(2 * math.pi)
    expected = s * (z * (2 * float(ndtr(z)) - 1) + 2 * phi - 1 / math.sqrt(math.pi))
    assert GaussianMixture([1.0], [mu], [s]).crps(y) == pytest.approx(expected, abs=1e-12)


def test_crps_of_a_mixture_matches_direct_integration():
    m = GaussianMixture([0.25, 0.75], [-0.5, 1.0], [0.4, 0.9])
    y = 0.2

    def trapezoid(xs, values):
        return float(np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(xs)))

    # The score is the integral of (F(x) - 1{x >= y})^2; the jump at y splits it in two smooth parts.
    left = np.linspace(-12.0, y, 200001)
    right = np.linspace(y, 12.0, 200001)
    direct = trapezoid(left, m.cdf(left) ** 2) + trapezoid(right, (1.0 - m.cdf(right)) ** 2)
    assert m.crps(y) == pytest.approx(direct, abs=1e-8)


def test_shift_moves_every_component():
    m = GaussianMixture([0.5, 0.5], [0.0, 1.0], [1.0, 1.0])
    s = m.shifted(2.5)
    assert s.median() == pytest.approx(m.median() + 2.5, abs=1e-9)
    assert np.allclose(s.sds, m.sds)
