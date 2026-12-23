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

Each arm also returns the censored predictive of ``ln x50``
(:class:`~blastfrag.distributions.CensoredStudentT`), at zero and at k revealed blasts, with the point
unchanged as its median. Its centre is the log of the point (plus the calibration shift once blasts are
revealed) and its spread comes from the variance components of the inner leave-one-site-out that the fit
already holds::

    v_k      = tau2_site                            (k = 0)
               1 / (k / sig2 + 1 / tau2_site)       (k >= 1, the posterior variance of the site's level)
    tau2_site = tau2 (+ the imputation variance where the diameter is imputed)
    site_part = v_k + tau2 / S,    scale^2 = site_part + sig2
    df       = scale^4 / (site_part^2 / (S - 1) + sig2^2 / (N - S))      (Welch-Satterthwaite)

``S`` is the number of training sites and ``N`` the number of training rows (the denominator of ``sig2`` is
``N - S``). The prediction is capped at the in-situ block size, so the distribution is censored there.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

import numpy as np

from .classical import kuznetsov_x50_m
from .distributions import CensoredStudentT
from .geometry import GeometryUnavailable, has_absolute_geometry, reconstruct_pattern
from .models import Arm
from .rockfactor import SITE_ROCK_FACTOR
from .scalefree import scale_free_term
from .types import Blast, Prediction

__all__ = [
    "GRID", "MIN_SITES", "ShrunkAnchor", "ShrunkAnchorImputed", "ShrunkAnchorTransfer", "imputation_variance",
    "k_shot_curve",
]

GRID: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6)
"""Candidate shrinkage weights toward the grand mean; ties in the inner score keep the first."""

MIN_SITES = 3
"""Fewer training sites than this and the inner leave-one-site-out has nothing to select on."""


def imputation_variance(half_ln_d: Sequence[float]) -> float:
    """The variance of the imputed ``0.5 ln D`` of a site, from the values of the training sites that
    publish a diameter (one per site, ``D`` in metres): ``var(h, ddof=1) (1 + 1 / m)``, the predictive
    variance of one more site's value; 0.0 below two sites."""
    m = len(half_ln_d)
    if m < 2:
        return 0.0
    return float(np.var(np.asarray(half_ln_d, dtype=float), ddof=1)) * (1.0 + 1.0 / m)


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
        self.tau2: float | None = None
        self.sig2: float | None = None
        self.n_sites: int | None = None
        self.n_rows: int | None = None
        self.imp_var = 0.0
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
        """Within-site OLS slopes of the site-centred t on the site-centred inputs, the grand mean and
        the line."""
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
        preds: dict[float, np.ndarray] = {}
        for w in GRID:
            pred = np.full(len(rows), np.nan)
            for s in sites:
                held = [rows[i] for i in by_site[s]]
                pred[site_of == s] = [v[0] for v in self._predict_rows(held, states[s], w)]
            scores[w] = self._mae_log(y, pred)
            preds[w] = pred
        best = min(GRID, key=lambda w: (scores[w], GRID.index(w)))
        self.w = best
        # The variance components of the calibration, from the inner held-out errors at the chosen weight:
        # tau2 between the sites' mean errors (how far a new site's level can sit from the prediction), sig2
        # of a blast around its site's mean error.
        err = np.log(y) - np.log(preds[best])
        site_err = {s: float(err[site_of == s].mean()) for s in sites}
        self.tau2 = max(float(np.var(list(site_err.values()), ddof=1)), 1e-6)
        within = np.array([e - site_err[s] for e, s in zip(err, site_of)])
        self.sig2 = max(float((within ** 2).sum() / (len(rows) - len(sites))), 1e-6)
        self.n_sites = len(sites)
        self.n_rows = len(rows)
        self.gamma, self.gm, self._line = self._fit_state(rows)
        self._summary = {
            "w": best,
            "gamma": [float(g) for g in self.gamma],
            "grand_mean_ln_m": self.gm,
            "inner_scores": {f"{w:g}": float(scores[w]) for w in GRID},
            "selection_metric": (
                "mean absolute log error of the pooled inner held-out predictions, lowest wins"
            ),
            "selection": f"w={best:g}",
            "n_sites": len(sites),
            "calibration": {"tau2": self.tau2, "sig2": self.sig2},
        }
        if self._line is not None:
            self._summary["rock_factor_line"] = {"intercept": self._line[0], "slope": self._line[1]}
        return self

    def fit_summary(self) -> dict[str, object]:
        return dict(self._summary)

    # -- prediction ----------------------------------------------------------------------------

    def predict_one(self, blast: Blast) -> Prediction:
        return self.predict([blast])[0]

    def calibration_shift(self, observed_ln_error: Sequence[float]) -> float:
        """The empirical-Bayes shift of a site's level from the log errors of its k revealed blasts.

        ``mean(error) * (k / sig2) / (k / sig2 + 1 / tau2)``: the revealed blasts' mean error, believed in
        proportion to how much k blasts say against how far a site's level can sit from the prediction.
        """
        k = len(observed_ln_error)
        if k == 0 or self.tau2 is None or self.sig2 is None:
            return 0.0
        precision = k / self.sig2
        return float(np.mean(observed_ln_error)) * precision / (precision + 1.0 / self.tau2)

    def predictive(self, blast: Blast, centre: float, k: int = 0) -> CensoredStudentT:
        """The censored predictive of ``ln x50`` for ``blast``, centred at ``centre`` (a log size), after
        ``k`` revealed blasts of its site. See the module docstring for the variance and the degrees of
        freedom."""
        assert self.tau2 is not None and self.sig2 is not None and self.n_sites and self.n_rows
        tau2_site = self.tau2 + (0.0 if has_absolute_geometry(blast) else self.imp_var)
        v = tau2_site if k == 0 else 1.0 / (k / self.sig2 + 1.0 / tau2_site)
        site_part = v + self.tau2 / self.n_sites
        scale2 = site_part + self.sig2
        df = scale2**2 / (
            site_part**2 / (self.n_sites - 1) + self.sig2**2 / (self.n_rows - self.n_sites)
        )
        return CensoredStudentT(centre, math.sqrt(scale2), max(df, 1.0), math.log(blast.XB_m))

    def _with_predictive(self, prediction: Prediction, blast: Blast, centre: float, k: int) -> Prediction:
        """The prediction with its interval and distribution; an abstention is returned as it is."""
        if prediction.abstained:
            return prediction
        distribution = self.predictive(blast, centre, k)
        lo, hi = distribution.interval(0.90)
        return dataclasses.replace(
            prediction, interval_90_m=(math.exp(lo), math.exp(hi)), distribution=distribution
        )

    def predict(self, blasts: Sequence[Blast], revealed: Sequence[Blast] | None = None) -> list[Prediction]:
        """One prediction per blast, in order. Reads a measured size only of the ``revealed`` blasts.

        Without ``revealed`` the prediction uses the inputs only. With it (blasts of the same sites whose size
        was measured, not among ``blasts``), each site's level is moved by :meth:`calibration_shift` of the
        revealed blasts' log errors, the site mean of the design being taken over the predicted and the
        revealed blasts together (the site's planned set).

        Every answered blast carries ``interval_90_m`` and ``distribution``, the censored predictive (see
        :meth:`predictive`), whose median is the log of the point; an abstention carries neither.
        """
        if self.w is None or self.gamma is None or self.gm is None:
            return [self._abstain(b, "the shrunk anchor has not been fitted") for b in blasts]
        if revealed:
            return self._predict_calibrated(blasts, revealed)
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
            out[i] = self._with_predictive(
                self._guarded(
                    r.blast,
                    x50,
                    detail={
                        "anchor_m": anchor_m,
                        "w": self.w,
                        "gamma": [float(g) for g in self.gamma],
                        "within_term": term,
                        "capped": capped,
                    },
                ),
                r.blast,
                math.log(x50),
                0,
            )
        return out  # type: ignore[return-value]


    def _predict_calibrated(self, blasts: Sequence[Blast], revealed: Sequence[Blast]) -> list[Prediction]:
        known = [
            b for b in revealed if b.x50_m is not None and self._resolve(b, training=False)[0] is not None
        ]
        base = self.predict(list(blasts) + known)
        plain, own = base[: len(blasts)], base[len(blasts):]
        errors: dict[str, list[float]] = {}
        for b, pred in zip(known, own):
            if pred.x50_m is not None:
                errors.setdefault(b.site, []).append(float(np.log(b.x50_m) - np.log(pred.x50_m)))
        shifts = {site: self.calibration_shift(e) for site, e in errors.items()}
        out: list[Prediction] = []
        for b, pred in zip(blasts, plain):
            if pred.x50_m is None or b.site not in shifts:
                out.append(pred)
                continue
            raw = float(pred.x50_m * np.exp(shifts[b.site]))
            detail = dict(pred.detail or {}) | {
                "calibration_shift_ln": shifts[b.site],
                "n_revealed": len(errors[b.site]),
                "capped": raw > b.XB_m,
            }
            out.append(
                self._with_predictive(
                    self._guarded(b, min(raw, b.XB_m), detail=detail),
                    b,
                    float(np.log(pred.x50_m)) + shifts[b.site],
                    len(errors[b.site]),
                )
            )
        return out


def k_shot_curve(
    blasts: Sequence[Blast],
    arm_class: type[ShrunkAnchor],
    *,
    ks: Sequence[int] = (0, 1, 2, 3, 5),
    n_draws: int = 100,
    seed: int = 0,
    row_set: str = "geometry",
) -> dict[str, object]:
    """How many measured blasts calibrate a new mine, for a shrunk anchor: the same draws as
    :func:`blastfrag.pooling.k_shot_curve` (seeded by site index, ``k`` and draw), the same comparator (the
    Kuznetsov equation with the rock factor back-solved from the ``k`` blasts alone; at ``k = 0`` the
    transfer arm), and the same statistic (per site the mean over draws of the mean absolute log error of
    the blasts not revealed; then the median over sites).

    The arm is fitted once per held-out site on the other sites; the revealed blasts never enter the fit,
    only :meth:`ShrunkAnchor.calibration_shift`.

    ``by_k`` adds, per revealed count, the scores of the predictive distribution with exactly the
    aggregation of :func:`blastfrag.pooling.k_shot_curve`: for each draw the blasts not revealed of every
    site are pooled and scored (:func:`blastfrag.metrics.distribution_score`), and the median over draws
    is reported.

    ``row_set`` is ``"geometry"`` (the blasts with resolvable geometry, as the pooled rock factor is
    scored) or ``"all"`` (every blast with a measured size, the sites sorted over all of them; the
    comparator needs absolute geometry, so it is not computed and its fields are None).
    """
    import random

    from .metrics import distribution_score
    from .models import KuznetsovTransfer
    from .pooling import _comparator_predictions, _resolvable, _summary

    if row_set not in ("geometry", "all"):
        raise ValueError(f"row_set must be 'geometry' or 'all', got {row_set!r}")
    rows = _resolvable(blasts) if row_set == "geometry" else [b for b in blasts if b.x50_m is not None]
    with_comparator = row_set == "geometry"
    by_site: dict[str, list[Blast]] = {}
    for blast in rows:
        by_site.setdefault(blast.site, []).append(blast)
    sites = sorted(by_site)
    arms = {}
    for site in sites:
        try:
            arms[site] = arm_class().fit([b for b in rows if b.site != site])
        except ValueError:
            arms[site] = None
    per_site: dict[str, dict[str, dict]] = {site: {} for site in sites}
    median: dict[str, dict[str, object]] = {}
    by_k: list[dict[str, object]] = []
    for k in ks:
        skipped: list[str] = []
        draws = 1 if k == 0 else n_draws
        tested: list[list[Blast]] = [[] for _ in range(draws)]
        pooled: list[list[Prediction]] = [[] for _ in range(draws)]
        for index, site in enumerate(sites):
            members = sorted(by_site[site], key=lambda b: b.blast_id)
            arm = arms[site]
            if k > len(members) - 1 or arm is None:
                skipped.append(site)
                per_site[site][str(k)] = {"skipped": True, "n_draws": 0}
                continue
            a_mae, c_mae = [], []
            if k == 0:
                a_pred = arm.predict(members)
                tested[0].extend(members)
                pooled[0].extend(a_pred)
                a_mae.append(distribution_score(members, a_pred)["mae_log"])
                if with_comparator:
                    c_pred = KuznetsovTransfer().fit([b for b in rows if b.site != site]).predict(members)
                    c_mae.append(distribution_score(members, c_pred)["mae_log"])
            else:
                for d in range(n_draws):
                    rng = random.Random(seed + 1_000_003 * index + 10_007 * k + d)
                    revealed = rng.sample(members, k)
                    ids = {b.blast_id for b in revealed}
                    remaining = [b for b in members if b.blast_id not in ids]
                    calibrated = arm.predict(remaining, revealed=revealed)
                    tested[d].extend(remaining)
                    pooled[d].extend(calibrated)
                    a_mae.append(distribution_score(remaining, calibrated)["mae_log"])
                    if with_comparator:
                        baseline = _comparator_predictions(remaining, revealed)
                        c_mae.append(distribution_score(remaining, baseline)["mae_log"])
            a_vals = [v for v in a_mae if v is not None]
            c_vals = [v for v in c_mae if v is not None]
            per_site[site][str(k)] = {
                "skipped": False,
                "n_draws": len(a_mae),
                "anchor_mae_log": float(np.mean(a_vals)) if a_vals else None,
                "comparator_mae_log": float(np.mean(c_vals)) if c_vals else None,
            }
        kept = [per_site[s][str(k)] for s in sites if not per_site[s][str(k)]["skipped"]]
        a = [v["anchor_mae_log"] for v in kept if v["anchor_mae_log"] is not None]
        c = [v["comparator_mae_log"] for v in kept if v["comparator_mae_log"] is not None]
        median[str(k)] = {
            "anchor": float(np.median(a)) if a else None,
            "comparator": float(np.median(c)) if c else None,
            "n_sites": len(kept),
            "skipped_sites": skipped,
        }
        scored = [distribution_score(t, p) for t, p in zip(tested, pooled) if t]
        by_k.append(
            {
                "k": k,
                "n_draws": len(scored),
                "skipped_sites": skipped,
                "anchor": {
                    "mae_log": _summary([b["mae_log"] for b in scored]),
                    "coverage_90": _summary([b["coverage_90"] for b in scored]),
                    "crps_ln": _summary([b["crps_ln"] for b in scored]),
                    "mean_log_width_90": _summary([b["mean_log_width_90"] for b in scored]),
                    "n_scored": _summary([float(b["n_scored"]) for b in scored]),
                },
            }
        )
    return {
        "arm": arm_class.name,
        "row_set": row_set,
        "ks": [int(k) for k in ks],
        "n_draws": n_draws,
        "seed": seed,
        "median_site_mae_log": median,
        "per_site": per_site,
        "by_k": by_k,
    }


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


class ShrunkAnchorImputed(ShrunkAnchorTransfer):
    """The transfer arm, with the missing hole diameter of a blast without absolute geometry imputed.

    With the pattern ratios fixed the Kuznetsov size scales as ``B^(1/2)`` and ``B = (B/D) D``, so
    ``ln k1 = scale_free_term(blast) + 0.5 ln D`` (``D`` in metres, :mod:`blastfrag.scalefree`): a record
    without a diameter lacks exactly one number per site. The diameter is replaced by the mean over the
    training sites that publish one of ``ln D``, each site weighing one, and the blast then joins the
    prediction like any other. A blast with geometry is resolved by the parent, unchanged; a blast without
    geometry never enters a fit (the parent excludes it), so the fit is the transfer arm's and only the
    prediction of such a blast differs.
    """

    name = "shrunk-anchor-imputed"
    source = (
        "Kuznetsov 1973 with Cunningham's correction (Hudaverdi et al. 2010 Eq. 1) at a rock factor "
        "predicted from Young's modulus by a log-linear line over the training sites, entering at the "
        "site level, plus a within-site fixed-effect response to ln XB and ln H/B, shrunk toward the "
        "grand mean of the site means by a weight chosen by an inner leave-one-site-out; where a site "
        "publishes no hole diameter the diameter is imputed by the training mean of the published ones, "
        "which is one number per site because the size scales as B^(1/2) at fixed pattern ratios; a "
        "calibration of this package"
    )
    fitted_on = (
        "the training rows of each split: the rock-factor line (one point per site), the within-site "
        "slopes, the grand mean, the shrinkage weight by an inner leave-one-site-out, and the mean of "
        "the log hole diameter over the training sites that publish one, by which a missing diameter is "
        "imputed (one number per site, because the size scales as B^(1/2) at fixed pattern ratios). A "
        "training site's anchor comes from the line fitted on the other training sites"
    )

    def __init__(self, rock_factors: dict[str, float] | None = None) -> None:
        super().__init__(rock_factors)
        self.half_ln_d: float | None = None

    def _resolve(self, blast: Blast, *, training: bool) -> tuple[_Row | None, str | None]:
        if not training and self.half_ln_d is not None and not has_absolute_geometry(blast):
            return _Row(blast, scale_free_term(blast) + self.half_ln_d, None), None
        return super()._resolve(blast, training=training)

    def fit(self, blasts: Sequence[Blast]) -> "ShrunkAnchorImputed":
        by_blast: dict[str, list[float]] = {}
        for b in blasts:
            if b.x50_m is not None and has_absolute_geometry(b):
                by_blast.setdefault(b.site, []).append(reconstruct_pattern(b).hole_diameter_mm / 1000.0)
        # one value per site: the site's one diameter as it is, the geometric mean where its blasts differ
        diameters_m = {
            site: d[0] if len(set(d)) == 1 else float(np.exp(np.mean(np.log(d))))
            for site, d in by_blast.items()
        }
        if not diameters_m:
            raise ValueError(
                "the imputed shrunk anchor needs at least one training site that publishes a hole "
                "diameter, got none"
            )
        previous, previous_var = self.half_ln_d, self.imp_var
        half_ln_d = [0.5 * float(np.log(d)) for d in diameters_m.values()]
        self.half_ln_d = 0.5 * float(np.mean([np.log(d) for d in diameters_m.values()]))
        self.imp_var = imputation_variance(half_ln_d)
        try:
            super().fit(blasts)
        except ValueError:
            self.half_ln_d, self.imp_var = previous, previous_var
            raise
        self._summary |= {
            "imputed_half_ln_d": self.half_ln_d,
            "imputed_diameter_mm": float(1000.0 * np.exp(2.0 * self.half_ln_d)),
            "n_diameter_sites": len(diameters_m),
        }
        return self

    def predict(self, blasts: Sequence[Blast], revealed: Sequence[Blast] | None = None) -> list[Prediction]:
        out = super().predict(blasts, revealed)
        for b, p in zip(blasts, out):
            if p.detail is not None:
                p.detail["diameter_imputed"] = not has_absolute_geometry(b)
        return out
