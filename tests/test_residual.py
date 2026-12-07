"""The site-centred residual learner: a monotone boosted correction on a pooled anchor.

The learner sees only what varies inside a site. These tests hold that: the inputs it reads are centred on
their own site, the modulus is not among them, the monotone signs follow from the equation by a finite
difference, and nothing about a held-out site's outcomes reaches its prediction.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

pytest.importorskip("sklearn")

import blastfrag as bf  # noqa: E402
from blastfrag.pooling import design_term  # noqa: E402
from blastfrag.residual import (  # noqa: E402
    HYPERPARAMETER_GRID,
    MONOTONE_SIGNS,
    Z_NAMES,
    SiteCentredResidual,
)
from blastfrag.splits import leave_one_site_out  # noqa: E402

pytestmark = pytest.mark.trains


@pytest.fixture(scope="module")
def corpus():
    return bf.load_training_corpus()


@pytest.fixture(scope="module")
def fold(corpus):
    split = next(s for s in leave_one_site_out(corpus) if s.detail["held_out_site"] == "Soma")
    return split, SiteCentredResidual().fit(split.train)


def test_the_inputs_are_the_six_ratios_without_the_modulus():
    assert Z_NAMES == ("S_over_B", "H_over_B", "B_over_D", "T_over_B", "Pf_kg_m3", "XB_m")
    assert "E_GPa" not in Z_NAMES and len(Z_NAMES) == 6


def test_the_hyperparameter_grid_is_declared_and_at_most_twelve_points():
    assert 1 < len(HYPERPARAMETER_GRID) <= 12
    assert len({tuple(sorted(g.items())) for g in HYPERPARAMETER_GRID}) == len(HYPERPARAMETER_GRID)


def test_every_monotone_sign_follows_from_the_equation_by_a_finite_difference(corpus):
    """ln x50 of the equation is monotone in each ratio with the diameter held; 0 means no dependence."""
    blast = next(b for b in corpus if b.site == "Enusa")
    base = design_term(blast)
    for name, sign in zip(Z_NAMES, MONOTONE_SIGNS):
        bumped = dataclasses.replace(blast, **{name: getattr(blast, name) * 1.01})
        change = design_term(bumped) - base
        if sign == 0:
            assert abs(change) < 1e-12, f"{name} has no term in the equation"
        else:
            assert change * sign > 0, f"{name}: the equation moves {change:+.5f}, the declared sign is {sign}"


def test_the_signs_are_the_exponents_of_the_equation():
    # x50 ~ Pf^(-19/30) (B/D)^(1/2) (S/B)^(1/6) (H/B)^(1/6) at a fixed hole diameter
    assert MONOTONE_SIGNS == (1, 1, 1, 0, -1, 0)


def test_the_fit_is_centred_so_a_site_identifier_cannot_be_rebuilt(fold):
    split, arm = fold
    for site, mean in arm.site_means.items():
        rows = [b for b in split.train if b.site == site and bf.has_absolute_geometry(b)]
        centred = np.array([arm.centre(b, mean) for b in rows])
        assert np.allclose(centred.mean(axis=0), 0.0, atol=1e-9)
    assert arm.n_features_ == 6


def test_the_selected_hyperparameters_come_from_the_grid_and_the_search_is_reported(fold):
    _, arm = fold
    assert arm.selected in HYPERPARAMETER_GRID
    assert len(arm.search) == len(HYPERPARAMETER_GRID)
    assert all("inner_mse" in row for row in arm.search)


def test_miami_abstains(corpus, fold):
    _, arm = fold
    p = arm.predict_one(next(b for b in corpus if b.site == "Miami"))
    assert p.abstained and "hole diameter" in p.abstain_reason


def test_an_unfitted_arm_abstains(corpus):
    assert SiteCentredResidual().predict_one(corpus[0]).abstained


def test_a_held_out_sites_outcomes_do_not_reach_its_prediction(fold):
    split, arm = fold
    before = arm.predict(split.test)
    after = arm.predict([dataclasses.replace(b, x50_m=b.x50_m * 2.9) for b in split.test])
    assert [p.x50_m for p in before] == [p.x50_m for p in after]
    again = SiteCentredResidual().fit(split.train)
    assert again.selected == arm.selected
    assert [p.x50_m for p in again.predict(split.test)] == [p.x50_m for p in before]


def test_the_prediction_is_anchor_plus_design_plus_correction(fold):
    split, arm = fold
    preds = arm.predict(split.test)
    p = next(p for p in preds if not p.abstained)
    d = p.detail
    assert d["site_known"] is False
    assert p.x50_m == pytest.approx(math.exp(d["anchor"] + d["design_term"] + d["correction"]), rel=1e-12)
    assert p.distribution.median() == pytest.approx(math.log(p.x50_m), abs=1e-9)
    lo, hi = p.interval_90_m
    assert lo < p.x50_m < hi


def test_the_correction_is_monotone_in_the_signed_inputs(fold):
    _, arm = fold
    grid = arm.partial_dependence(n_points=15)
    for name, sign in zip(Z_NAMES, MONOTONE_SIGNS):
        g = np.array(grid[name]["g"])
        assert len(g) == 15
        if sign > 0:
            assert np.all(np.diff(g) >= -1e-12), name
        elif sign < 0:
            assert np.all(np.diff(g) <= 1e-12), name
        # a sign of 0 leaves that input unconstrained: the equation gives it no sign to keep


def test_the_modulus_enters_only_through_the_anchor(corpus, fold):
    split, arm = fold
    blast = split.test[0]
    other = dataclasses.replace(blast, E_GPa=blast.E_GPa * 1.5)
    a = arm.predict([blast])[0]
    b = arm.predict([other])[0]
    assert a.detail["correction"] == pytest.approx(b.detail["correction"], abs=1e-12)
    assert a.detail["anchor"] != b.detail["anchor"]


def test_the_staged_search_equals_separate_fits(fold):
    """One fit per family of settings and its staged predictions give what a fit per grid point would."""
    from blastfrag.residual import HYPERPARAMETER_GRID, _grid_predictions, _hgb

    from blastfrag.pooling import PooledRockFactor

    split, _ = fold
    rows = [b for b in split.train if b.x50_m is not None and bf.has_absolute_geometry(b)]
    pooled = PooledRockFactor().fit(rows)
    Z, r = SiteCentredResidual._training_table(pooled, rows)
    Zt = Z[:20]
    seen = 0
    for indices, predictions in _grid_predictions(HYPERPARAMETER_GRID, Z, r, Zt):
        for i, g in zip(indices, predictions):
            assert (g == _hgb(HYPERPARAMETER_GRID[i]).fit(Z, r).predict(Zt)).all()
            seen += 1
    assert seen == len(HYPERPARAMETER_GRID)
