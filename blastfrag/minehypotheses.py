"""The other mines as hypotheses about how this one behaves, revised by its measured blasts.

At a mine nobody has modelled, two questions come before the size itself: how far the mine sits from the
others, and how much its own blasts differ from one another. Both decide what three measured blasts are
worth. One spread for all mines answers them with an average mine. Here every mine is one of 450 hypotheses,
the combinations of four things a mine can be:

* the spread of its **level** (:data:`LEVELS`);
* the **strength** with which its sizes answer to Kuznetsov's design term (:data:`STRENGTHS`);
* what blasts of **like design** share beyond that (:data:`LIKE_DESIGNS`, a size and a reach);
* the **scatter** of its blasts (:data:`SCATTERS`).

Under one hypothesis the logarithms of the sizes of a mine are jointly Gaussian::

    ln x50 = shared part + level + strength * z + like-design residual + scatter
    z      = kz - mean of kz,       kz = -0.8 ln q + ln(q B S H) / 6

The shared part is what all mines have in common: a mean, a level per way of measuring, slopes on ``z``, on
the in-situ block size and the modulus and, for sizes read on photographs, on the pattern ratios, plus a level
for what the mine works (:data:`DEPOSITS`) and one for its country. The weights of the four tables, the shared
part and the spreads of the last two levels are learned from other mines by expectation maximisation
(:func:`learn_mine_prior`).

**At a new mine** the measured blasts reweigh the 450 hypotheses by how well each explains them, and every
hypothesis predicts the next blasts by Gaussian conditioning on the measured ones. The prediction is the
mixture. A mine whose blasts came out alike is treated as quiet, and one whose sizes followed the design is
allowed to follow it. With nothing measured the weights are those of the other mines.

**What the package ships.** ``data/mine_hypotheses_prior.json``: the learned weights, the shared part with its
covariance, the spreads, and the constants that centre the inputs, learned from openly published blasts of 139
mines and quarries. The rows of the sources are not in it. The corpus and the fines-counted sites of this
package are among them, so a prediction of one of those sites is not a prediction of a new mine.

**What was tested.** ``docs/methods/21_mine-hypotheses.md`` has the declared test on 37 unseen sites, clause
by clause. The stated uncertainty after one to three measured blasts was supported. The point was not shown to
be better than the mean of the measured blasts or than a back-solved rock factor.

**Missing inputs.** An input that is not a finite positive number, or that the blast names in
``meta["imputed"]``, sits at the mean of the mines and says nothing. The burden comes from
``meta["absolute"]["burden_m"]``, else from ``B/D`` and the hole diameter; a blast with ``B/D`` alone gets
:data:`NOMINAL_DIAMETER_MM`, whose error is one constant for the mine and is absorbed by its level.
"""

from __future__ import annotations

import itertools
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import resources
from typing import Sequence

import numpy as np

from .distributions import GaussianMixture
from .geometry import blast_diameter
from .models import PLAUSIBLE_X50_M
from .types import Blast, Prediction

__all__ = [
    "DEPOSITS", "FACTORS", "FINES_COUNTED", "LEVELS", "LIKE_DESIGNS", "Mine", "MineHypotheses", "MinePrior",
    "NOMINAL_DIAMETER_MM", "PHOTOGRAPHS", "SCATTERS", "STRENGTHS", "blast_from_dimensions", "design_term",
    "learn_mine_prior", "load_mine_hypotheses_test", "load_mine_prior", "measurement_class",
]

LEVELS: tuple[float, ...] = (0.25, 0.5, 1.0)
"""Standard deviations of the level of a mine, in ``ln x50``."""

STRENGTHS: tuple[float, ...] = (0.05, 0.35, 0.9)
"""Standard deviations of the mine's own slope on the design term, around the shared one."""

LIKE_DESIGNS: tuple[tuple[float, float], ...] = (
    (0.001, 1.0),
    (0.1, 0.05), (0.1, 0.2), (0.1, 0.7),
    (0.22, 0.05), (0.22, 0.2), (0.22, 0.7),
    (0.45, 0.05), (0.45, 0.2), (0.45, 0.7),
)
"""The residual shared by blasts of like design: its standard deviation, and the distance between two designs
(in the logarithms of the eight inputs) over which it fades. The first entry is no such residual."""

SCATTERS: tuple[float, ...] = (0.05, 0.1, 0.18, 0.3, 0.6)
"""Standard deviations of the size of one blast around everything else."""

FACTORS: tuple[str, ...] = ("level", "strength", "like design", "scatter")
"""The names of the four tables, in the order of :attr:`MinePrior.weights`."""

PHOTOGRAPHS = "photographs"
"""The class of a size read by image analysis of the muckpile; the default of a blast that says nothing."""

FINES_COUNTED = "fines-counted"
"""The class of a size whose fines were sieved, screened or weighed."""

NOMINAL_DIAMETER_MM = 100.0
"""The hole diameter used for a blast that gives neither a burden nor a diameter."""

DEPOSITS: dict[str, str] = {
    "altered": "a copper, gold, silver, molybdenum or polymetallic deposit of the porphyry, skarn or "
               "epithermal family",
    "carbonate": "limestone, dolomite, marble or calcite",
    "clastic": "sandstone, siltstone, claystone or the overburden of coal",
    "crystalline": "granite, gneiss, basalt, andesite or another igneous or metamorphic rock",
    "iron": "iron ore",
}
"""What a mine works, in five families; a mine of the first is ``altered`` whatever its host rock. A mine of
none of them (borates, gypsum, bauxite, a rock nobody named) has no family: ``None``."""

SCHEMA = "blastfrag.mine-prior/v1"

_TABLES = (LEVELS, STRENGTHS, LIKE_DESIGNS, SCATTERS)
_INDEX = np.array(list(itertools.product(*(range(len(t)) for t in _TABLES))))
_LEVEL2 = np.array(LEVELS)[_INDEX[:, 0]] ** 2
_STRENGTH2 = np.array(STRENGTHS)[_INDEX[:, 1]] ** 2
_LIKE2, _REACH2 = (np.array(LIKE_DESIGNS)[_INDEX[:, 2]] ** 2).T
_SCATTER2 = np.array(SCATTERS)[_INDEX[:, 3]] ** 2

SHARED: tuple[str, ...] = (
    "mean", "level, fines counted", "slope of z, photographs", "slope of z, fines counted",
    "slope of block size", "slope of modulus", "slope of S/B, photographs", "slope of H/B, photographs",
    "slope of B/D, photographs", "slope of T/B, photographs",
)
"""The coefficients every mine shares, in the order of :attr:`MinePrior.coefficients`; the levels of the
groups follow them."""

_SHARED_MEAN = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
_SHARED_SD = np.array([2.0, 1.0, 0.6, 0.6, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
_GROUPS = ("deposit", "country")
_GROUP_SD, _GROUP_SD_WEIGHT = 0.4, 2.0
_ROUNDS = 12
_NEGLIGIBLE = 1e-4


@dataclass(frozen=True)
class Mine:
    """The measured blasts of one mine, with what it works (a key of :data:`DEPOSITS`) and its country."""

    name: str
    blasts: tuple[Blast, ...]
    deposit: str | None = None
    country: str | None = None


def measurement_class(blast: Blast) -> str:
    """How the blast's size was, or will be, measured: ``meta["size_class"]``, else photographs.

    The fines-counted external sites say it through their ``role``.
    """
    value = blast.meta.get("size_class")
    if value is None:
        return FINES_COUNTED if blast.meta.get("role") == "fines-counted-external" else PHOTOGRAPHS
    if value not in (PHOTOGRAPHS, FINES_COUNTED):
        raise ValueError(
            f"{blast.blast_id}: size_class is {value!r}, not {PHOTOGRAPHS!r} or {FINES_COUNTED!r}"
        )
    return value


def blast_from_dimensions(
    blast_id: str,
    *,
    burden_m: float,
    spacing_m: float,
    bench_height_m: float,
    powder_factor_kg_m3: float,
    hole_diameter_mm: float | None = None,
    stemming_m: float | None = None,
    in_situ_block_m: float | None = None,
    E_GPa: float | None = None,
    x50_m: float | None = None,
    size_class: str = PHOTOGRAPHS,
    site: str = "",
) -> Blast:
    """A blast from what a planner knows. Whatever is left out is unknown to the method, never guessed."""
    for name, value in (("burden_m", burden_m), ("spacing_m", spacing_m), ("bench_height_m", bench_height_m),
                        ("powder_factor_kg_m3", powder_factor_kg_m3)):
        if not _known(value):
            raise ValueError(f"{blast_id}: {name} must be a positive number, got {value!r}")
    absolute = {"burden_m": float(burden_m)}
    if _known(hole_diameter_mm):
        absolute["hole_diameter_mm"] = float(hole_diameter_mm)
    return Blast(
        blast_id=blast_id,
        site=site,
        S_over_B=spacing_m / burden_m,
        H_over_B=bench_height_m / burden_m,
        B_over_D=1000.0 * burden_m / hole_diameter_mm if _known(hole_diameter_mm) else math.nan,
        T_over_B=stemming_m / burden_m if _known(stemming_m) else math.nan,
        Pf_kg_m3=powder_factor_kg_m3,
        XB_m=in_situ_block_m if _known(in_situ_block_m) else math.nan,
        E_GPa=E_GPa if _known(E_GPa) else math.nan,
        x50_m=x50_m,
        meta={"size_class": size_class, "absolute": absolute},
    )


def _known(value: float | None) -> bool:
    return value is not None and math.isfinite(value) and value > 0


def _burden_m(blast: Blast) -> float | None:
    """The burden the blast gives, or the one its hole diameter gives; ``None`` when it gives neither."""
    absolute = blast.meta.get("absolute")
    burden = absolute.get("burden_m") if isinstance(absolute, dict) else None
    if _known(burden):
        return float(burden)
    diameter, _ = blast_diameter(blast)
    return None if diameter is None or not _known(blast.B_over_D) else blast.B_over_D * diameter / 1000.0


def design_term(blast: Blast) -> float:
    """Kuznetsov's design term ``-0.8 ln q + ln(q B S H) / 6`` of one blast."""
    burden = _burden_m(blast)
    if burden is None:
        burden = blast.B_over_D * NOMINAL_DIAMETER_MM / 1000.0
    if not all(map(_known, (burden, blast.S_over_B, blast.H_over_B, blast.Pf_kg_m3))):
        raise ValueError(
            f"{blast.blast_id}: the mine hypotheses need the powder factor, S/B, H/B and a burden (printed, "
            "or from B/D), each a positive number"
        )
    volume = burden**3 * blast.S_over_B * blast.H_over_B
    return -0.8 * math.log(blast.Pf_kg_m3) + math.log(blast.Pf_kg_m3 * volume) / 6.0


def _ln_inputs(blast: Blast) -> list[float]:
    """The logarithms of burden, S/B, H/B, B/D, T/B, powder factor, block size, modulus; NaN when unknown."""
    imputed = blast.meta.get("imputed") or ()
    named = [("burden", _burden_m(blast))]
    named += [(f, getattr(blast, f)) for f in ("S_over_B", "H_over_B", "B_over_D", "T_over_B", "Pf_kg_m3",
                                               "XB_m", "E_GPa")]
    return [math.log(v) if name not in imputed and _known(v) else math.nan for name, v in named]


_RATIOS, _ROCK = slice(1, 5), slice(6, 8)


class _Table:
    """The arrays of a list of blasts: design term, the eight logged inputs, way of measuring, ``ln x50``."""

    __slots__ = ("kz", "ln", "fines", "y")

    def __init__(self, blasts: Sequence[Blast]) -> None:
        self.kz = np.array([design_term(b) for b in blasts], dtype=float)
        self.ln = np.array([_ln_inputs(b) for b in blasts], dtype=float).reshape(-1, 8)
        self.fines = np.array([measurement_class(b) == FINES_COUNTED for b in blasts], dtype=float)
        self.y = np.array([math.nan if b.x50_m is None else math.log(b.x50_m) for b in blasts], dtype=float)


def _centre_and_spread(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and standard deviation of each column over the numbers that were given."""
    known = np.isfinite(values)
    n = np.maximum(known.sum(axis=0), 1)
    centre = np.where(known, values, 0.0).sum(axis=0) / n
    spread = np.sqrt((np.where(known, values - centre, 0.0) ** 2).sum(axis=0) / n)
    return centre, np.where(spread > 0, spread, 1.0)


@dataclass(frozen=True)
class MinePrior:
    """What the other mines say: the weights of the four tables, and what all mines share.

    ``coefficients`` and ``covariance`` run over :data:`SHARED` and then over ``groups``, the ``(kind, name)``
    of every deposit family and country that was seen; ``spreads`` holds the standard deviation of the level
    of each kind, which is what a family or a country nobody has seen adds to the uncertainty.
    """

    weights: tuple[np.ndarray, ...]
    coefficients: np.ndarray
    covariance: np.ndarray
    groups: tuple[tuple[str, str], ...]
    spreads: dict[str, float]
    kz_mean: float
    ln_mean: np.ndarray
    ln_sd: np.ndarray
    meta: dict[str, object] = field(default_factory=dict)

    # -- the model -----------------------------------------------------------------------------

    def ln_weights(self) -> np.ndarray:
        """Log weight of each of the 450 hypotheses."""
        return _ln_weights(self.weights)

    def design(self, t: _Table, deposit: str | None = None, country: str | None = None) -> np.ndarray:
        """One row per blast over the coefficients."""
        own = {"deposit": deposit, "country": country}
        levels = np.array([float(own[kind] == name) for kind, name in self.groups])
        return np.column_stack([_shared_design(t, self.kz_mean, self.ln_mean, self.ln_sd),
                                np.tile(levels, (len(t.kz), 1))])

    def unseen_variance(self, deposit: str | None, country: str | None) -> float:
        """The variance a deposit family or a country adds when no mine of the prior has it.

        A mine without a family adds none: that is how the mines without one were learned. A country that is
        not given is one nobody has seen.
        """
        new = 0.0
        if deposit is not None and ("deposit", deposit) not in self.groups:
            new += self.spreads["deposit"] ** 2
        if country is None or ("country", country) not in self.groups:
            new += self.spreads["country"] ** 2
        return new

    # -- the document --------------------------------------------------------------------------

    def to_dict(self) -> dict[str, object]:
        """A plain-JSON document; :meth:`from_dict` reads it back."""
        upper = np.triu_indices(len(self.coefficients))
        return {
            "schema": SCHEMA,
            "levels": list(LEVELS), "strengths": list(STRENGTHS),
            "like_designs": [list(v) for v in LIKE_DESIGNS], "scatters": list(SCATTERS),
            "weights": {name: _plain(w) for name, w in zip(FACTORS, self.weights)},
            "shared": list(SHARED),
            "groups": [list(g) for g in self.groups],
            "coefficients": _plain(self.coefficients),
            "covariance_upper": _plain(self.covariance[upper]),
            "spreads": {k: float(f"{v:.10g}") for k, v in self.spreads.items()},
            "kz_mean": float(f"{self.kz_mean:.10g}"),
            "ln_mean": _plain(self.ln_mean), "ln_sd": _plain(self.ln_sd),
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, doc: dict) -> "MinePrior":
        tables = [list(LEVELS), list(STRENGTHS), [list(v) for v in LIKE_DESIGNS], list(SCATTERS)]
        if (doc.get("schema") != SCHEMA or doc["shared"] != list(SHARED)
                or [doc[k] for k in ("levels", "strengths", "like_designs", "scatters")] != tables):
            raise ValueError(f"not a {SCHEMA} document of these hypotheses")
        n = len(doc["coefficients"])
        half = np.zeros((n, n))
        half[np.triu_indices(n)] = doc["covariance_upper"]
        return cls(
            weights=tuple(np.array(doc["weights"][name]) for name in FACTORS),
            coefficients=np.array(doc["coefficients"]),
            covariance=half + half.T - np.diag(np.diag(half)),
            groups=tuple((kind, name) for kind, name in doc["groups"]),
            spreads=dict(doc["spreads"]),
            kz_mean=doc["kz_mean"],
            ln_mean=np.array(doc["ln_mean"]),
            ln_sd=np.array(doc["ln_sd"]),
            meta=dict(doc["meta"]),
        )


def _plain(values: np.ndarray) -> list[float]:
    return [float(f"{v:.10g}") for v in values]


def _ln_weights(weights: Sequence[np.ndarray]) -> np.ndarray:
    return sum(np.log(w)[_INDEX[:, j]] for j, w in enumerate(weights))


def _normalised(ln_w: np.ndarray) -> np.ndarray:
    w = np.exp(ln_w - ln_w.max())
    return w / w.sum()


def _shared_design(t: _Table, kz_mean: float, ln_mean: np.ndarray, ln_sd: np.ndarray) -> np.ndarray:
    z, photo = t.kz - kz_mean, 1.0 - t.fines
    scaled = np.nan_to_num((t.ln - ln_mean) / ln_sd)
    return np.column_stack([np.ones_like(z), t.fines, z * photo, z * t.fines, scaled[:, _ROCK],
                            scaled[:, _RATIOS] * photo[:, None]])


def _distance2(a: np.ndarray, b: np.ndarray, ln_mean: np.ndarray) -> np.ndarray:
    """Squared distance between two sets of designs; an unknown input sits at the mean of the mines."""
    a, b = np.nan_to_num(a - ln_mean), np.nan_to_num(b - ln_mean)
    return ((a[:, None] - b[None]) ** 2).sum(axis=2)


def _covariances(za: np.ndarray, zb: np.ndarray, d2: np.ndarray) -> np.ndarray:
    """Covariance of blasts of one mine under each hypothesis, without the scatter: (450, a, b)."""
    return (_LEVEL2[:, None, None] + _STRENGTH2[:, None, None] * np.outer(za, zb)
            + _LIKE2[:, None, None] * np.exp(-0.5 * d2 / _REACH2[:, None, None]))


def _with_scatter(k: np.ndarray) -> np.ndarray:
    return k + _SCATTER2[:, None, None] * np.eye(k.shape[1])


# -- learning ------------------------------------------------------------------------------------


def learn_mine_prior(mines: Sequence[Mine], meta: dict[str, object] | None = None) -> MinePrior:
    """Learn the weights, the shared part and the spreads from the measured blasts of several mines.

    Two passes of twelve rounds of expectation maximisation: the first without the levels of the deposit
    families and countries, the second with them. This is how the shipped prior was made; a company with many
    mines of its own can learn its own.
    """
    mines = [m for m in mines if any(b.x50_m is not None for b in m.blasts)]
    if len(mines) < 3:
        raise ValueError("a mine prior needs measured blasts of at least three mines")
    if len({m.name for m in mines}) != len(mines):
        raise ValueError("every mine needs a name of its own")
    for m in mines:
        _check_deposit(m.deposit)
    tables = [_Table([b for b in m.blasts if b.x50_m is not None]) for m in mines]
    kz_mean = float(np.concatenate([t.kz for t in tables]).mean())
    ln_mean, ln_sd = _centre_and_spread(np.concatenate([t.ln for t in tables]))
    blocks = []
    for t in tables:
        k = _with_scatter(_covariances(t.kz - kz_mean, t.kz - kz_mean, _distance2(t.ln, t.ln, ln_mean)))
        half_ln_det = np.log(np.diagonal(np.linalg.cholesky(k), axis1=1, axis2=2)).sum(axis=1)
        blocks.append((_shared_design(t, kz_mean, ln_mean, ln_sd), np.linalg.inv(k), half_ln_det, t.y))

    weights = [np.full(len(table), 1.0 / len(table)) for table in _TABLES]
    precision, shift = 1.0 / _SHARED_SD**2, _SHARED_MEAN / _SHARED_SD**2
    b = _SHARED_MEAN
    for _ in range(_ROUNDS):
        weights, b, _ = _round(blocks, weights, b, precision, shift)

    groups = tuple((kind, name) for kind in _GROUPS
                   for name in sorted({getattr(m, kind) for m in mines} - {None}))
    spreads = {kind: _GROUP_SD for kind in _GROUPS}
    for i, (m, (f, *rest)) in enumerate(zip(mines, blocks)):
        levels = [float(getattr(m, kind) == name) for kind, name in groups]
        blocks[i] = (np.column_stack([f, np.tile(levels, (len(f), 1))]), *rest)
    b, shift = np.append(b, np.zeros(len(groups))), np.append(shift, np.zeros(len(groups)))
    for _ in range(_ROUNDS):
        own = np.array([1.0 / spreads[kind] ** 2 for kind, _ in groups])
        weights, b, covariance = _round(blocks, weights, b, np.append(precision, own), shift)
        for kind in _GROUPS:  # the second moment of the levels, with a weak prior at _GROUP_SD
            i = [len(SHARED) + j for j, (k, _) in enumerate(groups) if k == kind]
            moment = _GROUP_SD_WEIGHT * _GROUP_SD**2 + (b[i] ** 2 + np.diag(covariance)[i]).sum()
            spreads[kind] = math.sqrt(moment / (_GROUP_SD_WEIGHT + len(i)))
    counts = {"n_mines": len(mines), "n_blasts": int(sum(len(t.y) for t in tables))}
    return MinePrior(tuple(weights), b, covariance, groups, spreads, kz_mean, ln_mean, ln_sd,
                     {**counts, **(meta or {})})


def _round(
    blocks: Sequence[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]],
    weights: Sequence[np.ndarray],
    b: np.ndarray,
    precision: np.ndarray,
    shift: np.ndarray,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """One round: how likely each hypothesis is at each mine, then the weights and the shared part again."""
    ln_w = _ln_weights(weights)
    a, h = np.diag(precision), shift.copy()
    counts = [np.ones(len(w)) for w in weights]
    for f, inverse, half_ln_det, y in blocks:
        r = y - f @ b
        q = _normalised(ln_w - half_ln_det - 0.5 * np.einsum("cij,i,j->c", inverse, r, r))
        p = np.einsum("c,cij->ij", q, inverse)
        a += f.T @ p @ f
        h += f.T @ p @ y
        for j, c in enumerate(counts):
            c += np.bincount(_INDEX[:, j], q, len(c))
    covariance = np.linalg.inv(a)
    return [c / c.sum() for c in counts], covariance @ h, covariance


def _check_deposit(deposit: str | None) -> None:
    if deposit is not None and deposit not in DEPOSITS:
        raise ValueError(f"the deposit is {deposit!r}, not one of {', '.join(DEPOSITS)} or None")


# -- the shipped prior ---------------------------------------------------------------------------

_PRIOR_FILE = "mine_hypotheses_prior.json"


@lru_cache(maxsize=1)
def load_mine_prior() -> MinePrior:
    """The prior shipped with the package, learned from openly published blasts of 139 mines and quarries."""
    path = resources.files("blastfrag") / "data" / _PRIOR_FILE
    return MinePrior.from_dict(json.loads(path.read_text(encoding="utf-8")))


@lru_cache(maxsize=1)
def _test_text() -> str:
    path = resources.files("blastfrag") / "data" / "mine_hypotheses_test.json"
    return path.read_text(encoding="utf-8")


def load_mine_hypotheses_test() -> dict[str, object]:
    """What the declared test of 2026-12-24 found on 37 unseen sites, as data: a fresh dict on every call.

    ``questions`` holds the four questions with their outcome (and the outcome with papers resampled) and
    every comparison with its interval; ``errors``, ``coverage`` and ``crps`` run over ``measured``, the
    numbers of measured blasts, with ``sites`` the sites behind each; ``by_site`` has the 39 sites scored, two
    of which print an 80 percent size only and count in no outcome. ``released_prior`` is not the test: it is
    the shipped form, learned again and predicted paper by paper on sites that helped to choose it.
    """
    return json.loads(_test_text())


# -- the prediction ------------------------------------------------------------------------------


class MineHypotheses:
    """Predict the next blasts of one mine, with their uncertainty, from the few it has measured.

    >>> model = MineHypotheses()
    >>> known = blast_from_dimensions("1", burden_m=3, spacing_m=3.5, bench_height_m=10,
    ...                               powder_factor_kg_m3=0.5, x50_m=0.30)
    >>> plan = blast_from_dimensions("2", burden_m=3, spacing_m=3.5, bench_height_m=10,
    ...                              powder_factor_kg_m3=0.7)
    >>> p = model.predict([plan], measured=[known], deposit="carbonate", country="Turkey")[0]
    >>> low, high = p.interval_90_m
    >>> low < p.x50_m < high
    True
    """

    name = "mine-hypotheses"

    def __init__(self, prior: MinePrior | None = None) -> None:
        self.prior = load_mine_prior() if prior is None else prior

    def _reweighed(
        self, measured: Sequence[Blast], deposit: str | None, country: str | None
    ) -> tuple[_Table, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The measured blasts, their design rows and residuals, their covariances, and the 450 weights."""
        _check_deposit(deposit)
        if any(b.x50_m is None or not _known(b.x50_m) for b in measured):
            raise ValueError("every measured blast needs its size, x50_m, a positive number")
        t, p = _Table(measured), self.prior
        f = p.design(t, deposit, country)
        r = t.y - f @ p.coefficients
        ln_w = p.ln_weights()
        z = t.kz - p.kz_mean
        k = _with_scatter(_covariances(z, z, _distance2(t.ln, t.ln, p.ln_mean)))
        k += f @ p.covariance @ f.T + p.unseen_variance(deposit, country)
        if len(measured):
            low = np.linalg.cholesky(k)
            a = np.linalg.solve(low, np.broadcast_to(r[None, :, None], (len(ln_w), len(r), 1)))[:, :, 0]
            ln_w = ln_w - np.log(np.diagonal(low, axis1=1, axis2=2)).sum(axis=1) - 0.5 * (a**2).sum(axis=1)
        return t, f, r, k, _normalised(ln_w)

    def beliefs(
        self, measured: Sequence[Blast] = (), *, deposit: str | None = None, country: str | None = None
    ) -> dict[str, list[float]]:
        """The weight of every value of the four tables, once the measured blasts have been read.

        ``beliefs()["scatter"]`` against ``beliefs(measured)["scatter"]`` is what the mine's own blasts said
        about how much they differ; the same for ``"level"``, ``"strength"`` and ``"like design"``.
        """
        w = self._reweighed(measured, deposit, country)[-1]
        return {name: np.bincount(_INDEX[:, j], w, len(table)).tolist()
                for j, (name, table) in enumerate(zip(FACTORS, _TABLES))}

    def predict(
        self,
        blasts: Sequence[Blast],
        measured: Sequence[Blast] = (),
        *,
        deposit: str | None = None,
        country: str | None = None,
    ) -> list[Prediction]:
        """One prediction per blast, in order, all of one mine; ``x50_m`` of ``blasts`` is never read.

        ``measured`` holds the blasts of the same mine whose size is known, ``deposit`` what it works (a key
        of :data:`DEPOSITS`) and ``country`` its country in English (``prior.groups`` lists those seen).

        The point is the exponential of the mean of ``ln x50``. Every answer carries ``interval_90_m`` and
        ``distribution``, the mixture of ``ln x50``: ``distribution.cdf(math.log(0.5))`` is the probability of
        a size below half a metre.
        """
        if len({b.site for b in (*blasts, *measured)}) > 1:
            raise ValueError("the blasts are of more than one site: predict one mine at a time")
        known, f, r, k, w = self._reweighed(measured, deposit, country)
        if not len(blasts):
            return []
        p, t = self.prior, _Table(blasts)
        fq = p.design(t, deposit, country)
        zq, z, new = t.kz - p.kz_mean, known.kz - p.kz_mean, p.unseen_variance(deposit, country)
        mean = np.repeat((fq @ p.coefficients)[None], len(w), axis=0)
        variance = (_LEVEL2[:, None] + _STRENGTH2[:, None] * zq**2 + (_LIKE2 + _SCATTER2)[:, None]
                    + np.einsum("ij,jk,ik->i", fq, p.covariance, fq) + new)
        if len(measured):
            cross = _covariances(z, zq, _distance2(known.ln, t.ln, p.ln_mean)) + f @ p.covariance @ fq.T + new
            gain = np.linalg.solve(k, cross)
            mean = mean + np.einsum("cij,i->cj", gain, r)
            variance = variance - np.einsum("cij,cij->cj", gain, cross)
        keep = w > _NEGLIGIBLE
        detail = {"n_measured": len(measured), "deposit": deposit, "country": country,
                  "country_seen": ("country", country) in p.groups}
        return [self._answer(b, GaussianMixture(w[keep], mean[keep, j], np.sqrt(variance[keep, j])), detail)
                for j, b in enumerate(blasts)]

    def _answer(self, blast: Blast, distribution: GaussianMixture, detail: dict[str, object]) -> Prediction:
        value = math.exp(distribution.mean())
        if not PLAUSIBLE_X50_M[0] <= value <= PLAUSIBLE_X50_M[1]:
            return Prediction(
                method=self.name, blast_id=blast.blast_id, x50_m=None, detail=dict(detail),
                abstain_reason=f"the method returned {value:.4g} m, outside the plausible fragment range "
                               f"{PLAUSIBLE_X50_M[0]} to {PLAUSIBLE_X50_M[1]} m",
            )
        low, high = distribution.interval(0.90)
        return Prediction(method=self.name, blast_id=blast.blast_id, x50_m=value, detail=dict(detail),
                          interval_90_m=(math.exp(low), math.exp(high)), distribution=distribution)
