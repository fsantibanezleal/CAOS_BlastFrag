"""A partially pooled rock factor: the one number a new mine brings, inferred with its spread.

The Kuznetsov mean-size equation has one site-dependent term, the rock factor ``A``. On this corpus 83.8
percent of the variance of ``ln x50`` lies between sites, and the Young modulus takes one value per site,
so what a prediction at an unseen mine is worth is decided by how well ``A`` is inferred for that mine.
This module infers it as a hierarchy::

    d_ij = ln x50_ij - k(design_ij)          the observed log rock-factor signal of blast i at site j
    d_ij = theta_j + e_ij,    e_ij ~ N(0, sigma^2)
    theta_j = ln A_j ~ N(a + b ln E_j, tau^2)
    a, b ~ N(0, 10^2),   tau ~ HalfNormal(s_tau),   sigma ~ HalfNormal(s_sigma)

where ``k(design) = ln x50_Kuznetsov(design, A = 1)`` is the equation's design term
(:func:`design_term`), computed by :func:`blastfrag.classical.kuznetsov_x50_m` and never re-derived here.

**The inference is exact up to a declared grid, not sampled.** Conditional on ``(tau, sigma)`` the model is
linear and Gaussian in ``(a, b, theta)``, so the marginal likelihood of the data and the conditional
posterior of every parameter are closed form: ``theta_j`` is integrated through its sufficient statistics
(the site mean ``dbar_j`` and the within-site sum of squares ``SS_j``) and ``(a, b)`` through their Gaussian
prior. The posterior of ``(tau, sigma)`` is then evaluated on a log-spaced grid (:data:`GRID_N` by
:data:`GRID_N` points over :data:`GRID_RANGE`), with the half-normal priors and the Jacobian of the
logarithmic spacing, and every prediction is the grid-weighted mixture of Gaussians. Two variance
parameters and nine sites make a two-dimensional quadrature exact to the grid, deterministic across
machines, fast, numpy-only and portable to a browser; a Markov chain would add a heavy dependency and a
Monte Carlo error, and would break the cross-environment parity of a consumer's numbers.

A site the arm has not seen is predicted from the population line alone (``k = 0``). A site with ``k``
revealed blasts is simply a site of ``k`` blasts in the same model, so its rock factor is updated by what
those blasts and ``tau`` justify, and nothing else about it is used.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .classical import kuznetsov_x50_m
from .distributions import GaussianMixture
from .geometry import GeometryUnavailable, has_absolute_geometry, reconstruct_pattern
from .models import Arm
from .types import Blast, Prediction

__all__ = [
    "GRID_N",
    "GRID_RANGE",
    "S_TAU",
    "S_SIGMA",
    "PRIOR_AB_SD",
    "MIN_SITES",
    "K_VALUES",
    "N_DRAWS",
    "S_TAU_SWEEP",
    "SiteData",
    "PooledPosterior",
    "PooledRockFactor",
    "design_term",
    "site_data",
    "fit_posterior",
    "log_marginal_likelihood",
    "k_shot_curve",
    "prior_sensitivity",
    "posterior_predictive_check",
]

GRID_N = 81
"""Points per axis of the (tau, sigma) quadrature grid, log-spaced."""

GRID_RANGE = (0.005, 3.0)
"""The range of both spread parameters, in log units of the rock factor."""

S_TAU = 1.0
S_SIGMA = 0.5
"""Scales of the half-normal priors on the between-site and the within-site spread, in log units."""

PRIOR_AB_SD = 10.0
"""Standard deviation of the independent normal priors on the intercept and the slope of the line."""

MIN_SITES = 3
"""Fewer sites than this and a line through them is an interpolation, as for the transfer arm."""

K_VALUES = (0, 1, 2, 3, 5)
N_DRAWS = 100
S_TAU_SWEEP = (0.25, 0.5, 1.0, 2.0)
PRUNE_MASS = 1e-8
"""The lightest grid cells whose weights sum to at most this are dropped (and the rest renormalised), so a
predictive mixture carries a few hundred components rather than 6561. The probability lost is 1e-8."""

_NO_GEOMETRY = (
    "{site} publishes no hole diameter, so rock volume and charge mass cannot be resolved; this "
    "equation needs both"
)


def design_term(blast: Blast) -> float:
    """``k(design) = ln x50`` of the Kuznetsov equation at a rock factor of one, in metres.

    Raises :class:`blastfrag.geometry.GeometryUnavailable` where the blast has no absolute geometry.
    """
    return math.log(kuznetsov_x50_m(reconstruct_pattern(blast), 1.0))


@dataclass(frozen=True, slots=True)
class SiteData:
    """The sufficient statistics of one site: its blasts' log rock-factor signals."""

    name: str
    n: int
    mean: float
    ss: float
    lnE: float


def site_data(blasts: Sequence[Blast]) -> list[SiteData]:
    """One :class:`SiteData` per site, from the blasts with a measured size and resolvable geometry."""
    by_site: dict[str, list[Blast]] = {}
    for blast in blasts:
        if blast.x50_m is not None and has_absolute_geometry(blast):
            by_site.setdefault(blast.site, []).append(blast)
    out = []
    for name in sorted(by_site):
        rows = by_site[name]
        d = np.array([math.log(b.x50_m) - design_term(b) for b in rows])  # type: ignore[arg-type]
        out.append(
            SiteData(
                name=name,
                n=len(rows),
                mean=float(d.mean()),
                ss=float(((d - d.mean()) ** 2).sum()),
                lnE=float(np.mean([math.log(b.E_GPa) for b in rows])),
            )
        )
    return out


# ---------------------------------------------------------------------------------------------
# The closed forms, batched over the cells of the grid
# ---------------------------------------------------------------------------------------------


def _design_matrix(sites: Sequence[SiteData]) -> np.ndarray:
    return np.array([[1.0, s.lnE] for s in sites])


def _log_marginal(sites: Sequence[SiteData], tau: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """``log p(d | tau, sigma)`` for every cell, with ``theta`` and ``(a, b)`` integrated out.

    Per site the within-site part is ``(2 pi sigma^2)^-(n-1)/2 n^-1/2 exp(-SS / 2 sigma^2)`` times the
    density of the site mean, ``N(dbar; a + b lnE, tau^2 + sigma^2 / n)``; the means are then jointly
    Gaussian once ``(a, b)`` are integrated, with covariance ``diag(v) + PRIOR_AB_SD^2 X X'``.
    """
    n = np.array([s.n for s in sites], dtype=float)
    y = np.array([s.mean for s in sites])
    ss = np.array([s.ss for s in sites])
    X = _design_matrix(sites)
    J = len(sites)
    v = tau[:, None] ** 2 + sigma[:, None] ** 2 / n[None, :]
    # The covariance of the site means is diag(v) + PRIOR_AB_SD^2 X X'. Its determinant and quadratic form
    # follow from the matrix determinant lemma and the Woodbury identity on the 2 by 2 matrix
    # M = I + PRIOR_AB_SD^2 X' diag(1/v) X, so nothing larger than 2 by 2 is factorised per cell.
    a = np.einsum("gj,ja,jb->gab", 1.0 / v, X, X)
    b = np.einsum("gj,ja->ga", y[None, :] / v, X)
    M = np.eye(2)[None] + PRIOR_AB_SD**2 * a
    det_M = M[:, 0, 0] * M[:, 1, 1] - M[:, 0, 1] * M[:, 1, 0]
    inv_b = (
        np.stack(
            [M[:, 1, 1] * b[:, 0] - M[:, 0, 1] * b[:, 1], -M[:, 1, 0] * b[:, 0] + M[:, 0, 0] * b[:, 1]],
            axis=1,
        )
        / det_M[:, None]
    )
    logdet = np.log(v).sum(axis=1) + np.log(det_M)
    quad = (y[None, :] ** 2 / v).sum(axis=1) - PRIOR_AB_SD**2 * (b * inv_b).sum(axis=1)
    within = (
        -0.5 * (n - 1.0)[None, :] * np.log(2.0 * math.pi * sigma[:, None] ** 2)
        - 0.5 * np.log(n)[None, :]
        - ss[None, :] / (2.0 * sigma[:, None] ** 2)
    ).sum(axis=1)
    return within - 0.5 * logdet - 0.5 * quad - 0.5 * J * math.log(2.0 * math.pi)


def log_marginal_likelihood(sites: Sequence[SiteData], tau: float, sigma: float) -> float:
    """The log marginal likelihood of the data at one ``(tau, sigma)``: the full Gaussian density."""
    return float(_log_marginal(sites, np.array([tau]), np.array([sigma]))[0])


class PooledPosterior:
    """The posterior over ``(tau, sigma)`` on the grid, with each cell's conditional Gaussians.

    ``weights`` sum to one over the retained cells. For a cell, ``beta_mean`` and ``beta_cov`` are the
    conditional posterior of the line ``(a, b)``, and ``theta_mean`` and ``theta_var`` the conditional
    posterior of each training site's rock factor with the line integrated out.
    """

    def __init__(
        self,
        sites: Sequence[SiteData],
        *,
        s_tau: float = S_TAU,
        s_sigma: float = S_SIGMA,
        grid_n: int = GRID_N,
        tau_grid: np.ndarray | None = None,
        sigma_grid: np.ndarray | None = None,
    ) -> None:
        if not sites:
            raise ValueError("the pooled posterior needs at least one site")
        self.sites = list(sites)
        self.s_tau, self.s_sigma = s_tau, s_sigma
        lo, hi = GRID_RANGE
        taus = (
            np.exp(np.linspace(math.log(lo), math.log(hi), grid_n))
            if tau_grid is None
            else np.asarray(tau_grid, float)
        )
        sigmas = (
            np.exp(np.linspace(math.log(lo), math.log(hi), grid_n))
            if sigma_grid is None
            else np.asarray(sigma_grid, float)
        )
        self.grid_n = len(taus)
        tau, sigma = (a.ravel() for a in np.meshgrid(taus, sigmas, indexing="ij"))

        # log weight = log likelihood + log half-normal prior + log of the Jacobian of the log spacing
        log_w = (
            _log_marginal(self.sites, tau, sigma)
            - tau**2 / (2.0 * s_tau**2)
            + np.log(tau)
            - sigma**2 / (2.0 * s_sigma**2)
            + np.log(sigma)
        )
        log_w -= log_w.max()
        w = np.exp(log_w)
        w /= w.sum()
        order = np.argsort(w, kind="stable")
        dropped = order[np.cumsum(w[order]) <= PRUNE_MASS]
        keep = np.ones(len(w), dtype=bool)
        keep[dropped] = False
        self.tau, self.sigma = tau[keep], sigma[keep]
        self.weights = w[keep] / w[keep].sum()
        self._conditionals()

    def _conditionals(self) -> None:
        sites = self.sites
        n = np.array([s.n for s in sites], dtype=float)
        y = np.array([s.mean for s in sites])
        X = _design_matrix(sites)
        J = len(sites)
        tau, sigma = self.tau, self.sigma
        v = tau[:, None] ** 2 + sigma[:, None] ** 2 / n[None, :]
        # the line: precision I / 10^2 + sum_j X_j X_j' / v_j, mean S sum_j X_j dbar_j / v_j
        precision = np.eye(2)[None] / PRIOR_AB_SD**2 + np.einsum("gj,ja,jb->gab", 1.0 / v, X, X)
        self.beta_cov = np.linalg.inv(precision)
        self.beta_mean = np.einsum("gab,gb->ga", self.beta_cov, np.einsum("gj,ja->ga", y[None, :] / v, X))
        # the site effects with the line integrated out: prior Pi = tau^2 I + 10^2 X X',
        # posterior covariance (I + Pi D)^-1 Pi with D = diag(n / sigma^2), mean covariance * D y
        prior = tau[:, None, None] ** 2 * np.eye(J)[None] + PRIOR_AB_SD**2 * (X @ X.T)[None]
        D = n[None, :] / sigma[:, None] ** 2
        cov = np.linalg.solve(np.eye(J)[None] + prior * D[:, None, :], prior)
        cov = 0.5 * (cov + np.swapaxes(cov, 1, 2))
        self.theta_mean = np.einsum("gij,gj->gi", cov, D * y[None, :])
        self.theta_var = np.diagonal(cov, axis1=1, axis2=2).copy()

    # -- summaries -----------------------------------------------------------------------------
    def mean_tau(self) -> float:
        return float(self.weights @ self.tau)

    def mean_sigma(self) -> float:
        return float(self.weights @ self.sigma)

    # -- predictive distributions of ln A (theta) and of the blast signal d = theta + e -----------
    def _new_site(self, lnE: float) -> tuple[np.ndarray, np.ndarray]:
        x = np.array([1.0, lnE])
        mean = self.beta_mean @ x
        var = np.einsum("a,gab,b->g", x, self.beta_cov, x) + self.tau**2
        return mean, var

    def new_site_theta(self, lnE: float) -> GaussianMixture:
        """``ln A`` of a site with no data and modulus ``exp(lnE)``."""
        mean, var = self._new_site(lnE)
        return GaussianMixture(self.weights, mean, np.sqrt(var))

    def new_site_observation(self, lnE: float) -> GaussianMixture:
        """``d`` of one blast at a site with no data."""
        mean, var = self._new_site(lnE)
        return GaussianMixture(self.weights, mean, np.sqrt(var + self.sigma**2))

    def new_site_mean_of(self, lnE: float, n: int) -> GaussianMixture:
        """The mean of ``n`` blasts' ``d`` at a site with no data, which is what a site check compares."""
        mean, var = self._new_site(lnE)
        return GaussianMixture(self.weights, mean, np.sqrt(var + self.sigma**2 / n))

    def known_site_theta(self, index: int) -> GaussianMixture:
        return GaussianMixture(self.weights, self.theta_mean[:, index], np.sqrt(self.theta_var[:, index]))

    def known_site_observation(self, index: int) -> GaussianMixture:
        return GaussianMixture(
            self.weights, self.theta_mean[:, index], np.sqrt(self.theta_var[:, index] + self.sigma**2)
        )


def fit_posterior(sites: Sequence[SiteData], **kwargs) -> PooledPosterior:
    """The grid posterior of a set of sites. Keyword arguments are those of :class:`PooledPosterior`."""
    return PooledPosterior(sites, **kwargs)


# ---------------------------------------------------------------------------------------------
# The arm
# ---------------------------------------------------------------------------------------------


class PooledRockFactor(Arm):
    """The Kuznetsov equation with a partially pooled rock factor, and a predictive distribution.

    For a blast at a site the arm has not been fitted on, the rock factor is the population line at the
    site's Young modulus with the between-site spread; for a blast at a fitted site it is that site's
    partially pooled posterior. The prediction is the median of the mixture, its 90 percent interval the
    5th and 95th percentiles, and the full distribution rides on the prediction for scoring.

    Nothing about a held-out site is used by a prediction other than its modulus and its design.
    """

    name = "pooled-rock-factor"
    tier = "statistical"
    lane = "offline-train-live-infer"
    source = (
        "Kuznetsov 1973 with Cunningham's explosive-strength correction (Hudaverdi et al. 2010 Eq. 1); "
        "the rock factor of each site partially pooled toward a line in ln E, the spreads integrated "
        "on a declared grid; a method of this package"
    )
    fitted_on = (
        "the training rows of each split: the log rock-factor signal of every training blast with "
        "resolvable geometry, grouped by site"
    )

    def __init__(self, *, s_tau: float = S_TAU, s_sigma: float = S_SIGMA, grid_n: int = GRID_N) -> None:
        self.s_tau, self.s_sigma, self.grid_n = s_tau, s_sigma, grid_n
        self.posterior: PooledPosterior | None = None
        self.thin_sites: list[str] = []
        self._index: dict[str, int] = {}
        self._cache: dict[tuple, tuple] = {}
        self._anchors: dict[tuple, float] = {}

    def fit(self, blasts: Sequence[Blast]) -> "PooledRockFactor":
        sites = site_data(blasts)
        if len(sites) < MIN_SITES:
            raise ValueError(
                f"the pooled rock factor needs at least {MIN_SITES} training sites with resolvable "
                f"geometry, got {len(sites)}"
            )
        self.posterior = fit_posterior(sites, s_tau=self.s_tau, s_sigma=self.s_sigma, grid_n=self.grid_n)
        self._index = {s.name: i for i, s in enumerate(sites)}
        self.thin_sites = [s.name for s in sites if s.n < 2]
        self._cache = {}
        self._anchors = {}
        return self

    def fit_summary(self) -> dict[str, object]:
        if self.posterior is None:
            return {}
        return {
            "n_sites": len(self.posterior.sites),
            "thin_sites": list(self.thin_sites),
            "posterior_mean_tau": self.posterior.mean_tau(),
            "posterior_mean_sigma": self.posterior.mean_sigma(),
            "n_grid_cells_kept": int(len(self.posterior.weights)),
        }

    def anchor_median(self, blast: Blast) -> float:
        """The median of ``ln A`` for the blast's site: its posterior if fitted, else the k = 0 prediction.

        This is the anchor the residual learner adds to the design term. It excludes the within-site
        scatter ``sigma``, which belongs to a blast and not to the site.
        """
        assert self.posterior is not None
        known = blast.site in self._index
        key = (blast.site,) if known else (blast.site, blast.E_GPa)
        if key not in self._anchors:
            mixture = (
                self.posterior.known_site_theta(self._index[blast.site])
                if known
                else self.posterior.new_site_theta(math.log(blast.E_GPa))
            )
            self._anchors[key] = mixture.median()
        return self._anchors[key]

    def _distribution(self, blast: Blast) -> tuple[bool, int, GaussianMixture, np.ndarray]:
        """The mixture of ``d`` for the blast's site, and its 5th, 50th and 95th percentiles."""
        assert self.posterior is not None
        known = blast.site in self._index
        key = (blast.site, blast.E_GPa) if not known else (blast.site,)
        if key not in self._cache:
            if known:
                i = self._index[blast.site]
                mixture = self.posterior.known_site_observation(i)
                n = self.posterior.sites[i].n
            else:
                mixture = self.posterior.new_site_observation(math.log(blast.E_GPa))
                n = 0
            self._cache[key] = (known, n, mixture, mixture.quantiles([0.05, 0.5, 0.95]))
        return self._cache[key]

    def predict_one(self, blast: Blast) -> Prediction:
        if self.posterior is None:
            return self._abstain(blast, "the pooled rock factor has not been fitted")
        if not has_absolute_geometry(blast):
            return self._abstain(blast, _NO_GEOMETRY.format(site=blast.site))
        try:
            k = design_term(blast)
        except GeometryUnavailable as exc:
            return self._abstain(blast, str(exc))
        known, n, mixture, q = self._distribution(blast)
        lo, median, hi = (float(v) for v in q)
        return self._guarded(
            blast,
            math.exp(k + median),
            interval_90_m=(math.exp(k + lo), math.exp(k + hi)),
            distribution=mixture.shifted(k),
            detail={
                "site_known": known,
                "n_revealed": n,
                "design_term": k,
                "rock_factor_median": math.exp(median),
                "rock_factor_interval_90": [math.exp(lo), math.exp(hi)],
                "posterior_mean_tau": self.posterior.mean_tau(),
                "posterior_mean_sigma": self.posterior.mean_sigma(),
            },
        )


# ---------------------------------------------------------------------------------------------
# The k-shot calibration curve, the prior sweep and the posterior predictive check
# ---------------------------------------------------------------------------------------------


def _resolvable(blasts: Sequence[Blast]) -> list[Blast]:
    return [b for b in blasts if b.x50_m is not None and has_absolute_geometry(b)]


def _summary(values: Sequence[float | None]) -> float | None:
    from .metrics import quantile

    kept = [v for v in values if v is not None and not math.isnan(v)]
    return quantile(kept, 0.5) if kept else None


def _comparator_predictions(remaining: Sequence[Blast], revealed: Sequence[Blast]) -> list[Prediction]:
    """The same equation with the rock factor back-solved from the revealed blasts alone, no pooling."""
    log_a = float(np.mean([math.log(b.x50_m) - design_term(b) for b in revealed]))  # type: ignore[arg-type]
    return [
        Prediction(method="back-solved-from-k", blast_id=b.blast_id, x50_m=math.exp(design_term(b) + log_a))
        for b in remaining
    ]


def k_shot_curve(
    blasts: Sequence[Blast],
    *,
    ks: Sequence[int] = K_VALUES,
    n_draws: int = N_DRAWS,
    seed: int = 0,
    s_tau: float = S_TAU,
    s_sigma: float = S_SIGMA,
    grid_n: int = GRID_N,
) -> dict[str, object]:
    """How many measured blasts calibrate a new mine: the held-out score against the revealed count.

    For each held-out site and each ``k``, ``k`` of its blasts are revealed (``n_draws`` seeded random
    draws; ``k = 0`` is deterministic and needs none) and the rest are scored. The revealed blasts join the
    training sites as one more site of ``k`` blasts, so the pooled model updates that site's rock factor
    by what they and the between-site spread justify. The comparator is the same equation with the rock
    factor back-solved from the ``k`` blasts alone, with no pooling; at ``k = 0`` it is the transfer arm,
    the line fitted without the site. A site with ``k`` larger than its blast count minus one has nothing
    left to score and is skipped for that ``k`` and listed.
    """
    from .metrics import distribution_score
    from .models import KuznetsovTransfer

    rows = _resolvable(blasts)
    by_site: dict[str, list[Blast]] = {}
    for blast in rows:
        by_site.setdefault(blast.site, []).append(blast)
    sites = sorted(by_site)

    by_k: list[dict[str, object]] = []
    per_site: dict[str, dict[str, dict]] = {site: {} for site in sites}
    median_site_mae: dict[str, dict[str, float | None]] = {}

    for k in ks:
        draws = 1 if k == 0 else n_draws
        tested: list[list[Blast]] = [[] for _ in range(draws)]
        pooled: list[list[Prediction]] = [[] for _ in range(draws)]
        comparator: list[list[Prediction]] = [[] for _ in range(draws)]
        skipped: list[str] = []
        site_stats: dict[str, dict[str, list[float | None]]] = {}
        for index, site in enumerate(sites):
            members = sorted(by_site[site], key=lambda b: b.blast_id)
            if k > len(members) - 1:
                skipped.append(site)
                per_site[site][str(k)] = {"skipped": True, "n_draws": 0, "n_scored": 0}
                continue
            train = [b for b in rows if b.site != site]
            stats = site_stats.setdefault(
                site, {"pooled_mae": [], "comparator_mae": [], "coverage": [], "n": []}
            )
            if k == 0:
                arm = PooledRockFactor(s_tau=s_tau, s_sigma=s_sigma, grid_n=grid_n).fit(train)
                p_pred = arm.predict(members)
                c_pred = KuznetsovTransfer().fit(train).predict(members)
                remaining = members
                plans = [(remaining, p_pred, c_pred)]
            else:
                plans = []
                for d in range(n_draws):
                    rng = random.Random(seed + 1_000_003 * index + 10_007 * k + d)
                    revealed = rng.sample(members, k)
                    ids = {b.blast_id for b in revealed}
                    remaining = [b for b in members if b.blast_id not in ids]
                    arm = PooledRockFactor(s_tau=s_tau, s_sigma=s_sigma, grid_n=grid_n).fit(train + revealed)
                    plans.append(
                        (remaining, arm.predict(remaining), _comparator_predictions(remaining, revealed))
                    )
            for d, (remaining, p_pred, c_pred) in enumerate(plans):
                tested[d].extend(remaining)
                pooled[d].extend(p_pred)
                comparator[d].extend(c_pred)
                ps = distribution_score(remaining, p_pred)
                cs = distribution_score(remaining, c_pred)
                stats["pooled_mae"].append(ps["mae_log"])
                stats["comparator_mae"].append(cs["mae_log"])
                stats["coverage"].append(ps["coverage_90"])
                stats["n"].append(float(ps["n_scored"]))
        for site, stats in site_stats.items():
            per_site[site][str(k)] = {
                "skipped": False,
                "n_draws": len(stats["pooled_mae"]),
                "n_scored": int(stats["n"][0]) if stats["n"] else 0,
                "pooled_mae_log": _mean(stats["pooled_mae"]),
                "comparator_mae_log": _mean(stats["comparator_mae"]),
                "pooled_coverage_90": _mean(stats["coverage"]),
            }

        scored = [
            (distribution_score(t, p), distribution_score(t, c))
            for t, p, c in zip(tested, pooled, comparator)
            if t
        ]
        row: dict[str, object] = {"k": k, "n_draws": len(scored), "skipped_sites": skipped}
        for label, position in (("pooled", 0), ("comparator", 1)):
            block = [pair[position] for pair in scored]
            r2 = [b["r2_identity"] for b in block]
            row[label] = {
                "r2_identity": _summary(r2),
                "r2_identity_p05": _quantile([v for v in r2 if v is not None], 0.05),
                "r2_identity_p95": _quantile([v for v in r2 if v is not None], 0.95),
                "mae_log": _summary([b["mae_log"] for b in block]),
                "coverage_90": _summary([b["coverage_90"] for b in block]),
                "crps_ln": _summary([b["crps_ln"] for b in block]),
                "mean_log_width_90": _summary([b["mean_log_width_90"] for b in block]),
                "n_scored": _summary([float(b["n_scored"]) for b in block]),
            }
        by_k.append(row)
        median_site_mae[str(k)] = {
            "pooled": _summary(
                [v["pooled_mae_log"] for s in sites if (v := per_site[s].get(str(k))) and not v["skipped"]]
            ),
            "comparator": _summary(
                [
                    v["comparator_mae_log"]
                    for s in sites
                    if (v := per_site[s].get(str(k))) and not v["skipped"]
                ]
            ),
            "n_sites": len(sites) - len(skipped),
        }
    return {
        "ks": [int(k) for k in ks],
        "n_draws": n_draws,
        "seed": seed,
        "s_tau": s_tau,
        "s_sigma": s_sigma,
        "by_k": by_k,
        "per_site": per_site,
        "median_site_mae_log": median_site_mae,
    }


def _mean(values: Sequence[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def _quantile(values: Sequence[float], fraction: float) -> float | None:
    from .metrics import quantile

    return quantile(values, fraction) if values else None


def leave_one_site_out_predictions(
    blasts: Sequence[Blast], **arm_kwargs
) -> tuple[list[Blast], list[Prediction]]:
    """Out-of-site predictions of the pooled arm over the resolvable blasts, one fold per site."""
    from .splits import leave_one_site_out

    tested: list[Blast] = []
    predicted: list[Prediction] = []
    for split in leave_one_site_out(_resolvable(blasts)):
        arm = PooledRockFactor(**arm_kwargs).fit(split.train)
        tested.extend(split.test)
        predicted.extend(arm.predict(split.test))
    return tested, predicted


def prior_sensitivity(
    blasts: Sequence[Blast],
    s_taus: Sequence[float] = S_TAU_SWEEP,
    *,
    s_sigma: float = S_SIGMA,
    k_shot_draws: int = 0,
    k: int = 3,
    seed: int = 0,
) -> list[dict[str, object]]:
    """How much the answer leans on the prior of the between-site spread.

    With nine sites ``tau`` is weakly identified, so the posterior leans on its prior and a sweep of the
    prior's scale is part of the result. Each row reports the leave-one-site-out score on the resolvable
    blasts, the pooled coverage of the 90 percent interval, the posterior means of ``tau`` and ``sigma``
    on every site, and, when ``k_shot_draws`` is positive, the median per-site absolute log error at ``k``
    revealed blasts.
    """
    from .metrics import distribution_score

    rows = _resolvable(blasts)
    out = []
    for s_tau in s_taus:
        tested, predicted = leave_one_site_out_predictions(rows, s_tau=s_tau, s_sigma=s_sigma)
        scored = distribution_score(tested, predicted)
        full = fit_posterior(site_data(rows), s_tau=s_tau, s_sigma=s_sigma)
        entry: dict[str, object] = {
            "s_tau": float(s_tau),
            "r2_identity_geometry": scored["r2_identity"],
            "mae_log": scored["mae_log"],
            "coverage_90": scored["coverage_90"],
            "crps_ln": scored["crps_ln"],
            "posterior_mean_tau": full.mean_tau(),
            "posterior_mean_sigma": full.mean_sigma(),
        }
        if k_shot_draws > 0:
            curve = k_shot_curve(rows, ks=(k,), n_draws=k_shot_draws, seed=seed, s_tau=s_tau, s_sigma=s_sigma)
            entry[f"k{k}_median_site_mae_log"] = curve["median_site_mae_log"][str(k)]["pooled"]
        out.append(entry)
    return out


def posterior_predictive_check(
    blasts: Sequence[Blast], *, level: float = 0.90, s_tau: float = S_TAU, s_sigma: float = S_SIGMA
) -> list[dict[str, object]]:
    """Per site, the observed mean of ``d`` against its leave-site-out predictive interval.

    The model is fitted on the other sites; the predictive distribution of the mean of the site's ``n``
    log rock-factor signals is a mixture of Gaussians, and the probability-integral value of the observed
    mean in it shows where the site falls. A site outside its interval is a site the hierarchy did not
    expect.
    """
    sites = site_data(blasts)
    rows = []
    for held in sites:
        others = [s for s in sites if s.name != held.name]
        post = fit_posterior(others, s_tau=s_tau, s_sigma=s_sigma)
        mixture = post.new_site_mean_of(held.lnE, held.n)
        lo, hi = mixture.interval(level)
        rows.append(
            {
                "site": held.name,
                "n": held.n,
                "observed_mean_d": held.mean,
                "predictive_median": mixture.median(),
                "interval_90": [lo, hi],
                "pit": float(mixture.cdf(held.mean)),
                "inside": bool(lo <= held.mean <= hi),
            }
        )
    return rows
