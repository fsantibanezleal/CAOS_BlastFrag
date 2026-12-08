"""A shrunk Kuznetsov anchor, at the site level, with a within-site fixed-effect response.

The Kuznetsov mean-size equation carries one site-dependent term, the rock factor ``A``. Here it enters
**at the site level only**: the anchor of a site is the mean over its blasts of
``ln x50_Kuznetsov(design, A) = ln A + ln k(design)``, so the design term moves the site's level and
nothing else. What happens inside a site is a response to the burden spacing and the bench height, fitted
where no site-level confounding can reach it: ordinary least squares, no intercept, of
``t = ln x50 - site_anchor`` on ``ln XB`` and ``ln H/B``, both centred by their own site's mean (a
within-site fixed effect). The prediction centres the same inputs on the mean of the blasts of the site
being predicted in the batch, so it reads **inputs only**, never a measured size of the target site::

    ln x50_hat = (1 - w) (site_anchor + gamma . (z - zbar_site)) + w gm,       x50_hat = min(exp(.), XB)

``gm`` is the mean over training sites of each site's mean ``ln x50`` (each site weighs one) and ``w`` is
the one tuned quantity, shrinkage toward it. ``w`` is chosen from :data:`GRID` by an inner
leave-one-site-out over the training sites, scored by the mean absolute log error of the pooled held-out
predictions (lowest wins), so the held-out site of an outer split never touches the choice. The log error
weighs a coarse site and a fine one alike; scored in metres instead, the choice followed the coarsest sites
and, with the Reocin twin removed from training, chose a heavy shrinkage that cost the gain (0.06.000
development, 2026-12-08). The result is capped at the in-situ block size, as the ``kuznetsov-capped`` arm is.

Two arms share this implementation and differ only in where the rock factor comes from:

``shrunk-anchor``
    the site's published (back-solved) rock factor, a site constant, so it carries knowledge of the target
    site that the fitted arms never get (``uses_site_constant``).
``shrunk-anchor-transfer``
    the rock factor of the log-linear line ``ln A = a + b ln E`` fitted over the training sites, as
    :class:`~blastfrag.models.KuznetsovTransfer` fits it, so nothing is read of the target site beyond
    its inputs. For a training site the anchor comes from the line fitted on the OTHER training sites,
    so the within-site fit sees the anchor error a new site would carry.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .classical import kuznetsov_x50_m
from .geometry import GeometryUnavailable, has_absolute_geometry, reconstruct_pattern
from .models import Arm
from .rockfactor import SITE_ROCK_FACTOR
from .types import Blast, Prediction

__all__ = ["GRID", "MIN_SITES", "ShrunkAnchor", "ShrunkAnchorTransfer"]

GRID: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
"""Candidate shrinkage weights toward the grand mean; ties in the inner score keep the first."""

MIN_SITES = 3
"""Fewer training sites than this and the inner leave-one-site-out has nothing to select on."""


class _Row:
    """The inputs of one usable blast, resolved once."""

    __slots__ = ("blast", "site", "ln_k1", "ln_a", "ln_e", "z", "xb", "ln_x50")

    def __init__(self, blast: Blast, ln_k1: float, ln_a: float | None) -> None:
        self.blast = blast
        self.site = blast.site
        self.ln_k1 = ln_k1
        self.ln_a = ln_a
        self.ln_e = float(np.log(blast.E_GPa))
        self.z = (float(np.log(blast.XB_m)), float(np.log(blast.H_over_B)))
        self.xb = blast.XB_m
        self.ln_x50 = float(np.log(blast.x50_m)) if blast.x50_m is not None else None


def _by_site(rows: Sequence[_Row]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        out.setdefault(r.site, []).append(i)
    return out


def _line(rows: Sequence[_Row]) -> tuple[float, float]:
    """``ln A = a + b ln E`` with one point per site, as KuznetsovTransfer fits it. Returns (a, b)."""
    sites = _by_site(rows)
    x = [np.mean([rows[i].ln_e for i in idx]) for idx in sites.values()]
    y = [rows[idx[0]].ln_a for idx in sites.values()]
    slope, intercept = np.polyfit(x, y, 1)
    return float(intercept), float(slope)


class ShrunkAnchor(Arm):
    """Published-rock-factor Kuznetsov anchor at the site level, within-site response, shrunk."""

    name = "shrunk-anchor"
    tier = "statistical"
    lane = "live"
    transfer = False
    source = (
        "Kuznetsov 1973 with Cunningham's correction (Hudaverdi et al. 2010 Eq. 1) at the site's "
        "published rock factor, entering at the site level, plus a within-site fixed-effect response "
        "to ln XB and ln H/B, shrunk toward the grand mean of the site means by a weight chosen by an "
        "inner leave-one-site-out; a calibration of this package"
    )
    fitted_on = (
        "the training rows of each split: the within-site slopes and the grand mean, and the "
        "shrinkage weight by an inner leave-one-site-out over the training sites. The anchor reads "
        "the per-site rock factor back-solved from published predictions, a site constant"
    )
    uses_site_constant = True

    def __init__(self, rock_factors: dict[str, float] | None = None) -> None:
        self.rock_factors = dict(rock_factors if rock_factors is not None else SITE_ROCK_FACTOR)
        self.w: float | None = None
        self.gamma: np.ndarray | None = None
        self.gm: float | None = None
        self._line: tuple[float, float] | None = None
        self._summary: dict[str, object] = {}

    # -- resolution ----------------------------------------------------------------------------

    def _resolve(self, blast: Blast, *, training: bool) -> tuple[_Row | None, str | None]:
        """The resolved row, or the reason there is none."""
        if not has_absolute_geometry(blast):
            return None, (
                f"{blast.site} publishes no hole diameter, so rock volume and charge mass cannot "
                "be resolved; this equation needs both"
            )
        factor = self.rock_factors.get(blast.site)
        if factor is None and (training or not self.transfer):
            return None, f"no rock factor is available for {blast.site}"
        try:
            pattern = reconstruct_pattern(blast)
        except GeometryUnavailable as exc:
            return None, str(exc)
        ln_k1 = float(np.log(kuznetsov_x50_m(pattern, 1.0)))
        return _Row(blast, ln_k1, None if factor is None else float(np.log(factor))), None

    # -- the fitted quantities -----------------------------------------------------------------

    def _train_anchors(self, rows: Sequence[_Row]) -> np.ndarray:
        """The site-level anchor of every training row."""
        sites = _by_site(rows)
        out = np.empty(len(rows))
        for s, idx in sites.items():
            if self.transfer:
                others = [r for r in rows if r.site != s]
                a, b = _line(others)
                level = np.mean([a + b * rows[i].ln_e + rows[i].ln_k1 for i in idx])
            else:
                level = np.mean([rows[i].ln_a + rows[i].ln_k1 for i in idx])
            out[idx] = level
        return out

    def _fit_state(self, rows: Sequence[_Row]) -> tuple[np.ndarray, float, tuple[float, float] | None]:
        """Within-site OLS slopes of the site-centred t on the site-centred inputs, the grand mean, the line."""
        anchors = self._train_anchors(rows)
        zs, ts, site_means = [], [], []
        for idx in _by_site(rows).values():
            z = np.array([rows[i].z for i in idx])
            t = np.array([rows[i].ln_x50 - anchors[i] for i in idx])
            zs.append(z - z.mean(axis=0))
            ts.append(t - t.mean())
            site_means.append(np.mean([rows[i].ln_x50 for i in idx]))
        gamma = np.linalg.lstsq(np.vstack(zs), np.concatenate(ts), rcond=None)[0]
        return gamma, float(np.mean(site_means)), (_line(rows) if self.transfer else None)

    def _predict_rows(
        self,
        rows: Sequence[_Row],
        state: tuple[np.ndarray, float, tuple[float, float] | None],
        w: float,
    ) -> list[tuple[float, float, float, bool]]:
        """(x50, anchor, within term, capped) per row, each site's rows centred on their own batch mean."""
        gamma, gm, line = state
        out: list[tuple[float, float, float, bool] | None] = [None] * len(rows)
        for idx in _by_site(rows).values():
            z = np.array([rows[i].z for i in idx])
            within = (z - z.mean(axis=0)) @ gamma
            if self.transfer:
                a, b = line
                level = float(np.mean([a + b * rows[i].ln_e + rows[i].ln_k1 for i in idx]))
            else:
                level = float(np.mean([rows[i].ln_a + rows[i].ln_k1 for i in idx]))
            for i, term in zip(idx, within):
                raw = float(np.exp((1.0 - w) * (level + term) + w * gm))
                out[i] = (min(raw, rows[i].xb), float(np.exp(level)), float(term), raw > rows[i].xb)
        return out  # type: ignore[return-value]

    @staticmethod
    def _mae_log(y: np.ndarray, p: np.ndarray) -> float:
        return float(np.mean(np.abs(np.log(p) - np.log(y))))

    def fit(self, blasts: Sequence[Blast]) -> "ShrunkAnchor":
        rows = []
        for b in blasts:
            if b.x50_m is None:
                continue
            row, _ = self._resolve(b, training=True)
            if row is not None:
                rows.append(row)
        by_site = _by_site(rows)
        sites = sorted(by_site)
        if len(sites) < MIN_SITES:
            raise ValueError(
                f"the shrunk anchor needs at least {MIN_SITES} training sites with resolvable "
                f"geometry and a rock factor, got {len(sites)}"
            )
        y = np.array([r.blast.x50_m for r in rows])
        site_of = np.array([r.site for r in rows])
        # Inner leave-one-site-out: the state of each fold is fitted without the inner held-out site.
        states = {s: self._fit_state([r for r in rows if r.site != s]) for s in sites}
        scores: dict[float, float] = {}
        for w in GRID:
            pred = np.full(len(rows), np.nan)
            for s in sites:
                held = [rows[i] for i in by_site[s]]
                pred[site_of == s] = [v[0] for v in self._predict_rows(held, states[s], w)]
            scores[w] = self._mae_log(y, pred)
        best = min(GRID, key=lambda w: (scores[w], GRID.index(w)))
        self.w = best
        self.gamma, self.gm, self._line = self._fit_state(rows)
        self._summary = {
            "w": best,
            "gamma": [float(g) for g in self.gamma],
            "grand_mean_ln_m": self.gm,
            "inner_scores": {f"{w:g}": float(scores[w]) for w in GRID},
            "selection_metric": "mean absolute log error of the pooled inner held-out predictions, lowest wins",
            "selection": f"w={best:g}",
            "n_sites": len(sites),
        }
        if self._line is not None:
            self._summary["rock_factor_line"] = {"intercept": self._line[0], "slope": self._line[1]}
        return self

    def fit_summary(self) -> dict[str, object]:
        return dict(self._summary)

    # -- prediction ----------------------------------------------------------------------------

    def predict_one(self, blast: Blast) -> Prediction:
        return self.predict([blast])[0]

    def predict(self, blasts: Sequence[Blast]) -> list[Prediction]:
        """One prediction per blast, in order. Never reads a measured size: only the inputs."""
        if self.w is None or self.gamma is None or self.gm is None:
            return [self._abstain(b, "the shrunk anchor has not been fitted") for b in blasts]
        out: list[Prediction | None] = [None] * len(blasts)
        rows: list[_Row] = []
        pos: list[int] = []
        for i, b in enumerate(blasts):
            row, reason = self._resolve(b, training=False)
            if row is None:
                out[i] = self._abstain(b, reason or "no anchor")
            else:
                rows.append(row)
                pos.append(i)
        state = (self.gamma, self.gm, self._line)
        for i, r, (x50, anchor_m, term, capped) in zip(
            pos, rows, self._predict_rows(rows, state, self.w)
        ):
            out[i] = self._guarded(
                r.blast,
                x50,
                detail={
                    "anchor_m": anchor_m,
                    "w": self.w,
                    "gamma": [float(g) for g in self.gamma],
                    "within_term": term,
                    "capped": capped,
                },
            )
        return out  # type: ignore[return-value]


class ShrunkAnchorTransfer(ShrunkAnchor):
    """The same arm with the rock factor of the Young-modulus line, nothing read of the target site."""

    name = "shrunk-anchor-transfer"
    transfer = True
    source = (
        "Kuznetsov 1973 with Cunningham's correction (Hudaverdi et al. 2010 Eq. 1) at a rock factor "
        "predicted from Young's modulus by a log-linear line over the training sites, entering at the "
        "site level, plus a within-site fixed-effect response to ln XB and ln H/B, shrunk toward the "
        "grand mean of the site means by a weight chosen by an inner leave-one-site-out; a "
        "calibration of this package"
    )
    fitted_on = (
        "the training rows of each split: the rock-factor line (one point per site), the within-site "
        "slopes, the grand mean, and the shrinkage weight by an inner leave-one-site-out. A training "
        "site's anchor comes from the line fitted on the other training sites"
    )
    uses_site_constant = False
