"""A site-centred residual learner on a pooled anchor.

Learned arms lose their score at a new mine because the Young modulus takes one value per site: a tree that
splits on it holds a site label, not a rock law. This arm removes that route. The site level is supplied by
the partially pooled rock factor (:mod:`blastfrag.pooling`) and the learner is trained only on what varies
inside a site::

    ln x50 = anchor_j + k(design) + g(z)

``anchor_j`` is the pooled posterior median of the site's ``ln A`` for a training site, and its leave-site-out
``k = 0`` predictive median for a held-out one; ``k(design)`` is the Kuznetsov design term; ``g`` is a
monotone histogram gradient-boosted correction of the six inputs other than the modulus, each centred on its
own site's mean design. The held-out site's design means are known before it is blasted, so the centring uses
nothing about its outcomes, and a centred input carries no site identifier.

Monotone signs. At a fixed hole diameter, which is constant inside a site, the Kuznetsov equation reads::

    x50  proportional to  Pf^(-19/30) (B/D)^(1/2) (S/B)^(1/6) (H/B)^(1/6)

so ``ln x50`` rises with ``B/D``, ``S/B`` and ``H/B``, falls with the powder factor ``Pf``, and has no term
in the stemming ratio ``T/B`` or the in-situ block size ``XB``. The correction ``g`` is constrained to the
same sign for the first four, so the total response ``k + g`` never reverses the equation's direction; an
input with no sign is left unconstrained. The derivation is checked by a finite difference in the tests.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .geometry import GeometryUnavailable, has_absolute_geometry
from .models import Arm
from .pooling import MIN_SITES, PooledRockFactor, design_term
from .types import Blast, Prediction

__all__ = ["Z_NAMES", "MONOTONE_SIGNS", "HYPERPARAMETER_GRID", "SiteCentredResidual"]

Z_NAMES: tuple[str, ...] = ("S_over_B", "H_over_B", "B_over_D", "T_over_B", "Pf_kg_m3", "XB_m")
"""The six inputs the correction reads: the seven of the corpus without the Young modulus."""

MONOTONE_SIGNS: tuple[int, ...] = (1, 1, 1, 0, -1, 0)
"""The sign of the Kuznetsov equation's partial derivative of ``ln x50`` in each input of :data:`Z_NAMES`;
0 where the equation gives none."""

HYPERPARAMETER_GRID: tuple[dict, ...] = tuple(
    {"max_depth": depth, "l2_regularization": l2, "learning_rate": lr, "max_iter": iters}
    for depth in (2, 3)
    for l2 in (1.0, 10.0, 100.0)
    for lr, iters in ((0.1, 30), (0.1, 90))
)
"""Twelve declared settings of the histogram boosting, chosen among by nested leave-one-site-out inside the
training sites. Small depth, strong l2 and few iterations are in the grid on purpose: with ten sites the
honest outcome may be a correction that stays near zero."""


def _hgb(params: dict):
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(
        loss="squared_error",
        monotonic_cst=list(MONOTONE_SIGNS),
        min_samples_leaf=8,
        early_stopping=False,
        random_state=0,
        **params,
    )


def _grid_predictions(grid: Sequence[dict], Z: np.ndarray, r: np.ndarray, Zt: np.ndarray):
    """Predictions of every grid point on ``Zt``, fitting each family of settings once.

    Settings that differ only in the number of iterations grow the same trees in the same order (the boosting
    is deterministic: no subsampling, no early stopping), so the model with fewer iterations is the first
    stages of the model with more. One fit with the largest count and its staged predictions give exactly what
    separate fits would, and ``tests/test_residual.py`` checks that equality.
    """
    families: dict[tuple, list[int]] = {}
    for i, params in enumerate(grid):
        key = tuple(sorted((k, v) for k, v in params.items() if k != "max_iter"))
        families.setdefault(key, []).append(i)
    for indices in families.values():
        longest = max(indices, key=lambda i: grid[i]["max_iter"])
        wanted = {grid[i]["max_iter"] for i in indices}
        staged = {}
        for stage, g in enumerate(_hgb(grid[longest]).fit(Z, r).staged_predict(Zt), start=1):
            if stage in wanted:
                staged[stage] = g
        yield indices, [staged[grid[i]["max_iter"]] for i in indices]


def _z(blast: Blast) -> np.ndarray:
    return np.array([getattr(blast, name) for name in Z_NAMES], dtype=float)


class SiteCentredResidual(Arm):
    """The pooled anchor plus a monotone correction learned from within-site variation only."""

    name = "site-centred-residual"
    tier = "learned"
    lane = "offline-train-live-infer"
    source = (
        "the partially pooled rock factor as the site anchor plus a monotone histogram gradient-boosted "
        "correction of the six non-modulus inputs centred on their own site, hyperparameters chosen by "
        "nested leave-one-site-out; a method of this package"
    )
    fitted_on = (
        "the training rows of each split: the pooled anchor of every training site, and the correction on "
        "what is left once the anchor and the design term are removed and the inputs are centred by site"
    )

    n_features_ = len(Z_NAMES)

    def __init__(self, *, grid: Sequence[dict] = HYPERPARAMETER_GRID) -> None:
        self.grid = tuple(grid)
        self.pooled: PooledRockFactor | None = None
        self.model = None
        self.site_means: dict[str, tuple[float, ...]] = {}
        self.selected: dict | None = None
        self.search: list[dict] = []
        self.baseline_inner_mse: float | None = None
        self._train_z: np.ndarray | None = None

    # -- the centring rule ---------------------------------------------------------------------
    @staticmethod
    def centre(blast: Blast, site_mean: Sequence[float]) -> list[float]:
        """The six inputs of ``blast`` minus its site's mean design."""
        return [float(v) for v in _z(blast) - np.asarray(site_mean, dtype=float)]

    @staticmethod
    def _site_means(blasts: Sequence[Blast]) -> dict[str, tuple[float, ...]]:
        by_site: dict[str, list[np.ndarray]] = {}
        for b in blasts:
            by_site.setdefault(b.site, []).append(_z(b))
        return {site: tuple(float(v) for v in np.mean(rows, axis=0)) for site, rows in by_site.items()}

    # -- training ------------------------------------------------------------------------------
    @staticmethod
    def _training_table(pooled: PooledRockFactor, rows: Sequence[Blast]):
        """Centred inputs and residuals of the training rows, with each site's anchor from ``pooled``."""
        assert pooled.posterior is not None
        means = SiteCentredResidual._site_means(rows)
        anchors = {
            s.name: pooled.posterior.known_site_theta(i).median()
            for i, s in enumerate(pooled.posterior.sites)
        }
        Z = np.array([SiteCentredResidual.centre(b, means[b.site]) for b in rows])
        r = np.array([math.log(b.x50_m) - design_term(b) - anchors[b.site] for b in rows])  # type: ignore[arg-type]
        return Z, r

    def _select(self, rows: Sequence[Blast]) -> tuple[dict, list[dict], float | None]:
        """Choose the grid point by nested leave-one-site-out over the training sites only.

        For each training site, the pooled model and the correction are refitted on the other training
        sites, and the site is predicted exactly as a held-out one would be: its anchor from the model
        without it, its inputs centred on its own mean design.
        """
        sites = sorted({b.site for b in rows})
        if len(sites) <= MIN_SITES:
            return self.grid[0], [{"params": dict(g), "inner_mse": None} for g in self.grid], None
        sse = np.zeros(len(self.grid))
        sse_zero = 0.0
        count = 0
        for held in sites:
            inner = [b for b in rows if b.site != held]
            target = [b for b in rows if b.site == held]
            pooled = PooledRockFactor().fit(inner)
            Z, r = self._training_table(pooled, inner)
            mean = self._site_means(target)[held]
            Zt = np.array([self.centre(b, mean) for b in target])
            anchor = pooled.anchor_median(target[0])
            truth = np.array([math.log(b.x50_m) - design_term(b) - anchor for b in target])  # type: ignore[arg-type]
            sse_zero += float(np.sum(truth**2))
            count += len(target)
            for indices, predictions in _grid_predictions(self.grid, Z, r, Zt):
                for i, g in zip(indices, predictions):
                    sse[i] += float(np.sum((truth - g) ** 2))
        mse = sse / count
        chosen = int(np.argmin(mse))  # ties go to the earlier grid point
        search = [{"params": dict(g), "inner_mse": float(m)} for g, m in zip(self.grid, mse)]
        return self.grid[chosen], search, sse_zero / count

    def fit(self, blasts: Sequence[Blast]) -> "SiteCentredResidual":
        rows = [b for b in blasts if b.x50_m is not None and has_absolute_geometry(b)]
        self.pooled = PooledRockFactor().fit(rows)  # raises ValueError with too few sites
        self.site_means = self._site_means(rows)
        self.selected, self.search, self.baseline_inner_mse = self._select(rows)
        Z, r = self._training_table(self.pooled, rows)
        self.model = _hgb(self.selected).fit(Z, r)
        self._train_z = Z
        return self

    # -- prediction ----------------------------------------------------------------------------
    def predict(self, blasts: Sequence[Blast]) -> list[Prediction]:
        """Predict a set of blasts, centring each unseen site on the mean design of its own blasts here.

        A site seen in training keeps its training mean design. A site not seen is centred on the mean of
        its blasts in ``blasts``, which is its planned design and known before it is blasted; a single
        blast of an unseen site is therefore centred on itself, and its correction is ``g(0)``.
        """
        unseen: dict[str, list[Blast]] = {}
        if self.pooled is not None:
            for b in blasts:
                if b.site not in self.site_means and has_absolute_geometry(b):
                    unseen.setdefault(b.site, []).append(b)
        means = {site: self._site_means(rows)[site] for site, rows in unseen.items()}
        return [self._predict(b, means) for b in blasts]

    def predict_one(self, blast: Blast) -> Prediction:
        return self.predict([blast])[0]

    def _predict(self, blast: Blast, unseen_means: dict[str, tuple[float, ...]]) -> Prediction:
        if self.model is None or self.pooled is None:
            return self._abstain(blast, "the site-centred residual has not been fitted")
        if not has_absolute_geometry(blast):
            return self._abstain(
                blast,
                f"{blast.site} publishes no hole diameter, so rock volume and charge mass cannot be "
                "resolved; this equation needs both",
            )
        try:
            k = design_term(blast)
        except GeometryUnavailable as exc:
            return self._abstain(blast, str(exc))
        known = blast.site in self.site_means
        mean = self.site_means[blast.site] if known else unseen_means[blast.site]
        z = np.array([self.centre(blast, mean)])
        correction = float(self.model.predict(z)[0])
        anchor = self.pooled.anchor_median(blast)
        _known, _n, mixture, q = self.pooled._distribution(blast)
        # the pooled distribution of the blast signal, moved so that its median is this arm's point
        shift = k + correction + anchor - float(q[1])
        lo, hi = float(q[0]) + shift, float(q[2]) + shift
        return self._guarded(
            blast,
            math.exp(anchor + k + correction),
            interval_90_m=(math.exp(lo), math.exp(hi)),
            distribution=mixture.shifted(shift),
            detail={
                "site_known": known,
                "anchor": anchor,
                "design_term": k,
                "correction": correction,
                "centred_inputs": dict(zip(Z_NAMES, (float(v) for v in z[0]))),
                "selected": dict(self.selected or {}),
            },
        )

    # -- what was learned ----------------------------------------------------------------------
    def partial_dependence(self, n_points: int = 25) -> dict[str, dict[str, list[float]]]:
        """``g`` along each input over its range in the training rows, the others at their site mean.

        The inputs are centred, so zero is a blast at its site's mean design; each grid runs from the
        smallest to the largest centred value seen in training.
        """
        if self.model is None or self._train_z is None:
            raise ValueError("the site-centred residual has not been fitted")
        out: dict[str, dict[str, list[float]]] = {}
        for i, name in enumerate(Z_NAMES):
            grid = np.linspace(self._train_z[:, i].min(), self._train_z[:, i].max(), n_points)
            probe = np.zeros((n_points, len(Z_NAMES)))
            probe[:, i] = grid
            out[name] = {
                "sign": int(MONOTONE_SIGNS[i]),
                "grid": [float(v) for v in grid],
                "g": [float(v) for v in self.model.predict(probe)],
            }
        return out

    def fit_summary(self) -> dict[str, object]:
        if self.selected is None:
            return {}
        return {
            "selected": dict(self.selected),
            "selection": ", ".join(f"{k}={v}" for k, v in self.selected.items()),
            "inner_mse": [row["inner_mse"] for row in self.search],
            "inner_mse_without_correction": self.baseline_inner_mse,
        }

    def provenance(self) -> dict[str, object]:
        return super().provenance() | {
            "hyperparameter_grid_points": len(self.grid),
            "monotone_signs": dict(zip(Z_NAMES, MONOTONE_SIGNS)),
        }
