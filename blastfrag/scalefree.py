"""A scale-free Kuznetsov anchor: the hole diameter is a site constant, so it is learned, never assumed.

With the pattern ratios fixed, the Kuznetsov mean size depends on the burden as ``x50 ~ B^(1/2)`` (rock volume
and charge mass both scale with ``B^3`` at a fixed powder factor, and the equation is
``A (V/Q)^0.8 Q^(1/6)``), and the burden is ``B = (B/D) D``. The hole diameter therefore enters only as
``0.5 ln D``, a constant of the
site: ``ln k1 - 0.5 ln D`` is a function of the ratios and the powder factor alone, where ``k1`` is the
Kuznetsov size at a rock factor of one. That function is :func:`scale_free_term`. It is computed on a pattern
with a hole diameter of exactly one metre (:func:`unit_diameter_pattern`), which is a device to evaluate the
ratio-only term with the engine's own equation and not a reconstruction of any real pattern: no site's
diameter is ever looked up, so Miami, which publishes none, is answered like every other site and its
diameter is never assumed.

The unknown diameter is replaced by a constant learned across the training sites, and the in-situ block size
is added as a second length scale. Per site group ``g`` of the batch, with the rock-factor line ``a + b ln E``
fitted over the training sites that have a published rock factor::

    L_d = mean_g (a + b ln E + s) + c_d          the diameter-free Kuznetsov level
    L_x = mean_g ln XB + c_x                     the block-size level
    lp  = w_d L_d + w_x L_x + (1 - w_d - w_x) gm + (w_d + w_x) gamma . (z - zbar_g)
    x50 = min(exp(lp), XB)

``c_d`` and ``c_x`` are the mean over training sites of the site mean of the residual of each level, ``gm`` is
the grand mean of the site means of ``ln x50`` and ``gamma`` is the within-site fixed-effect response to
``z = (ln XB, ln H/B)``. The weights ``(w_d, w_x)`` are chosen on a 66-point simplex by an inner
leave-one-site-out over the training sites, scored by the mean absolute log error of the pooled held-out
predictions.

Two arms are compared with it: ``shrunk-anchor-transfer`` (:mod:`blastfrag.anchored`), which has the same
within-site response and the same rock-factor line but needs the real diameter and so abstains on Miami, and
the learned arms, which answer every blast but miss Miami by a large factor.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from .classical import kuznetsov_x50_m
from .models import Arm
from .rockfactor import SITE_ROCK_FACTOR
from .types import ANFO, Blast, Pattern, Prediction

__all__ = [
    "MIN_FACTOR_SITES",
    "SIMPLEX",
    "ScaleFreeAnchor",
    "Z90",
    "scale_free_term",
    "unit_diameter_pattern",
]

SIMPLEX: tuple[tuple[float, float], ...] = tuple(
    (i / 10, j / 10) for i in range(11) for j in range(11) if i + j <= 10
)
"""Candidate weights ``(w_d, w_x)``; the grand mean takes the rest. Ties in the inner score keep the first."""

MIN_FACTOR_SITES = 3
"""Fewer training sites with a published rock factor and the inner leave-one-site-out has no line to fit."""

Z90 = 1.6448536269514722
"""The normal quantile of a central 90 percent interval."""

_TIE = 1e-12


def unit_diameter_pattern(blast: Blast) -> Pattern:
    """The pattern of a blast at a hole diameter of one metre: a device for the ratio-only term."""
    burden = blast.B_over_D * 1.0
    return Pattern(
        burden_m=burden,
        spacing_m=blast.S_over_B * burden,
        bench_height_m=blast.H_over_B * burden,
        hole_diameter_mm=1000.0,
        stemming_m=blast.T_over_B * burden,
        powder_factor_kg_m3=blast.Pf_kg_m3,
        subdrill_m=0.0,
        explosive=ANFO,
        drill_deviation_m=0.0,
        staggered=False,
        provenance="unit hole diameter: the scale-free term of the Kuznetsov equation, not a reconstruction",
    )


def scale_free_term(blast: Blast) -> float:
    """``ln`` of the Kuznetsov size at a rock factor of one and a unit hole diameter."""
    return float(np.log(kuznetsov_x50_m(unit_diameter_pattern(blast), 1.0)))


class _Row:
    """The inputs of one blast, resolved once."""

    __slots__ = ("blast", "site", "ln_e", "ln_xb", "ln_hb", "s", "ln_x50")

    def __init__(self, blast: Blast, *, training: bool) -> None:
        self.blast = blast
        self.site = blast.site
        self.ln_e = float(np.log(blast.E_GPa))
        self.ln_xb = float(np.log(blast.XB_m))
        self.ln_hb = float(np.log(blast.H_over_B))
        self.s = scale_free_term(blast)
        self.ln_x50 = float(np.log(blast.x50_m)) if training and blast.x50_m is not None else None


def _by_site(rows: Sequence[_Row]) -> dict[str, list[int]]:
    out: dict[str, list[int]] = {}
    for i, r in enumerate(rows):
        out.setdefault(r.site, []).append(i)
    return out


class _State:
    """What a fit on a set of rows holds."""

    __slots__ = ("a", "b", "c_d", "c_x", "gm", "gamma")

    def __init__(self, a: float, b: float, c_d: float, c_x: float, gm: float, gamma: np.ndarray) -> None:
        self.a, self.b, self.c_d, self.c_x, self.gm, self.gamma = a, b, c_d, c_x, gm, gamma


class ScaleFreeAnchor(Arm):
    """The diameter-free Kuznetsov level and the block-size level, shrunk toward the grand mean."""

    name = "scale-free-anchor"
    tier = "statistical"
    lane = "live"
    source = (
        "Kuznetsov 1973 with Cunningham's correction (Hudaverdi et al. 2010 Eq. 1) evaluated at a unit hole "
        "diameter, where the diameter is a site constant that a constant learned over the training sites "
        "replaces, with the in-situ block size as a second length scale and a within-site fixed-effect "
        "response, shrunk toward the grand mean by weights chosen by an inner leave-one-site-out; a "
        "method of this package"
    )
    fitted_on = (
        "the training rows of each split: the rock-factor line over the sites with a published rock factor, "
        "the two level constants, the grand mean, the within-site slopes and the weights by an inner "
        "leave-one-site-out. Nothing of the target site is read beyond its inputs"
    )
    uses_site_constant = False
    in_sample_corpus = False

    def __init__(self, rock_factors: dict[str, float] | None = None) -> None:
        self.rock_factors = dict(rock_factors if rock_factors is not None else SITE_ROCK_FACTOR)
        self.weights: tuple[float, float] | None = None
        self.state: _State | None = None
        self.tau2: float | None = None
        self.sig2: float | None = None
        self._summary: dict[str, object] = {}

    # -- the fitted quantities -----------------------------------------------------------------

    def _fit_state(self, rows: Sequence[_Row]) -> _State:
        sites = _by_site(rows)
        factor_sites = {s: idx for s, idx in sites.items() if s in self.rock_factors}
        x = [np.mean([rows[i].ln_e for i in idx]) for idx in factor_sites.values()]
        y = [np.log(self.rock_factors[s]) for s in factor_sites]
        slope, intercept = np.polyfit(x, y, 1)
        a, b = float(intercept), float(slope)
        c_d = float(np.mean([
            np.mean([rows[i].ln_x50 - (a + b * rows[i].ln_e + rows[i].s) for i in idx])
            for idx in factor_sites.values()
        ]))
        c_x = float(
            np.mean([np.mean([rows[i].ln_x50 - rows[i].ln_xb for i in idx]) for idx in sites.values()])
        )
        gm = float(np.mean([np.mean([rows[i].ln_x50 for i in idx]) for idx in sites.values()]))
        zs, ts = [], []
        for idx in sites.values():
            z = np.array([[rows[i].ln_xb, rows[i].ln_hb] for i in idx])
            t = np.array([rows[i].ln_x50 for i in idx])
            zs.append(z - z.mean(axis=0))
            ts.append(t - t.mean())
        gamma = np.linalg.lstsq(np.vstack(zs), np.concatenate(ts), rcond=None)[0]
        return _State(a, b, c_d, c_x, gm, gamma)

    @staticmethod
    def _site_terms(rows: Sequence[_Row], idx: list[int], st: _State) -> tuple[float, float, np.ndarray]:
        """(L_d, L_x, within term per row) of one site group."""
        l_d = float(np.mean([st.a + st.b * rows[i].ln_e + rows[i].s for i in idx])) + st.c_d
        l_x = float(np.mean([rows[i].ln_xb for i in idx])) + st.c_x
        z = np.array([[rows[i].ln_xb, rows[i].ln_hb] for i in idx])
        return l_d, l_x, (z - z.mean(axis=0)) @ st.gamma

    @staticmethod
    def _combine(l_d: float, l_x: float, within: np.ndarray, gm: float, w: tuple[float, float]) -> np.ndarray:
        w_d, w_x = w
        return w_d * l_d + w_x * l_x + (1.0 - w_d - w_x) * gm + (w_d + w_x) * within

    def fit(self, blasts: Sequence[Blast]) -> "ScaleFreeAnchor":
        rows = [_Row(b, training=True) for b in blasts if b.x50_m is not None]
        by_site = _by_site(rows)
        sites = sorted(by_site)
        n_factor = sum(1 for s in sites if s in self.rock_factors)
        if n_factor < MIN_FACTOR_SITES:
            raise ValueError(
                f"the scale-free anchor needs at least {MIN_FACTOR_SITES} training sites with a published "
                f"rock factor, got {n_factor}"
            )
        # Inner leave-one-site-out: the state of each fold is fitted without the inner held-out site; the
        # held-out site's terms are computed once and combined with every simplex point.
        held: dict[str, tuple[float, float, np.ndarray, np.ndarray, np.ndarray]] = {}
        for s in sites:
            st = self._fit_state([r for r in rows if r.site != s])
            idx = by_site[s]
            l_d, l_x, within = self._site_terms(rows, idx, st)
            ln_xb = np.array([rows[i].ln_xb for i in idx])
            ln_y = np.array([rows[i].ln_x50 for i in idx])
            held[s] = (l_d, l_x, within, ln_xb, ln_y) + (st.gm,)  # type: ignore[assignment]

        def errors(w: tuple[float, float]) -> dict[str, np.ndarray]:
            out = {}
            for s, (l_d, l_x, within, ln_xb, ln_y, gm) in held.items():  # type: ignore[misc]
                lp = np.minimum(self._combine(l_d, l_x, within, gm, w), ln_xb)
                out[s] = ln_y - lp
            return out

        scores: dict[tuple[float, float], float] = {}
        best, best_score = SIMPLEX[0], np.inf
        for w in SIMPLEX:
            err = np.concatenate(list(errors(w).values()))
            scores[w] = float(np.mean(np.abs(err)))
            if scores[w] < best_score - _TIE:
                best, best_score = w, scores[w]
        err = errors(best)
        site_err = {s: float(e.mean()) for s, e in err.items()}
        n_rows = sum(len(e) for e in err.values())
        self.tau2 = max(float(np.var(list(site_err.values()), ddof=1)), 1e-6)
        self.sig2 = max(
            float(sum(((e - site_err[s]) ** 2).sum() for s, e in err.items()) / (n_rows - len(sites))), 1e-6
        )
        self.weights = best
        self.state = self._fit_state(rows)
        st = self.state
        self._summary = {
            "weights": {"diameter_free": best[0], "block": best[1], "grand_mean": 1.0 - best[0] - best[1]},
            "selection": f"w_d={best[0]:g} w_x={best[1]:g}",
            "inner_scores": {f"{w[0]:g},{w[1]:g}": scores[w] for w in SIMPLEX},
            "selection_metric": (
                "mean absolute log error of the pooled inner held-out predictions, lowest wins"
            ),
            "gamma": [float(g) for g in st.gamma],
            "rock_factor_line": {"intercept": st.a, "slope": st.b},
            "c_diameter_free": st.c_d,
            "c_block": st.c_x,
            "grand_mean_ln_m": st.gm,
            "calibration": {"tau2": self.tau2, "sig2": self.sig2},
            "n_sites": len(sites),
            "n_factor_sites": n_factor,
        }
        return self

    def fit_summary(self) -> dict[str, object]:
        return dict(self._summary)

    # -- prediction ----------------------------------------------------------------------------

    def predict_one(self, blast: Blast) -> Prediction:
        return self.predict([blast])[0]

    def predict(self, blasts: Sequence[Blast]) -> list[Prediction]:
        """One prediction per blast, in order, from the inputs only: no measured size is read."""
        if self.weights is None or self.state is None or self.tau2 is None or self.sig2 is None:
            return [self._abstain(b, "the scale-free anchor has not been fitted") for b in blasts]
        rows = [_Row(b, training=False) for b in blasts]
        st, w = self.state, self.weights
        half = Z90 * float(np.sqrt(self.tau2 + self.sig2))
        out: list[Prediction | None] = [None] * len(rows)
        for idx in _by_site(rows).values():
            l_d, l_x, within = self._site_terms(rows, idx, st)
            lp = self._combine(l_d, l_x, within, st.gm, w)
            for i, term, value in zip(idx, within, lp):
                raw = float(np.exp(value))
                x = min(raw, rows[i].blast.XB_m)
                out[i] = self._guarded(
                    rows[i].blast,
                    x,
                    detail={
                        "level_diameter_free_m": float(np.exp(l_d)),
                        "level_block_m": float(np.exp(l_x)),
                        "weights": {
                            "diameter_free": w[0], "block": w[1], "grand_mean": 1.0 - w[0] - w[1],
                        },
                        "within_term": float(term),
                        "capped": raw > rows[i].blast.XB_m,
                    },
                    interval_90_m=(x * float(np.exp(-half)), x * float(np.exp(half))),
                )
        return out  # type: ignore[return-value]
