"""The ladder: every rung behind one interface, so they can be compared fairly.

An arm here is anything that turns a blast into a :class:`~blastfrag.types.Prediction`. That includes
closed-form equations that need no data, published equations whose coefficients are constants,
equations refitted from the corpus, and learned models that must be trained. Putting them behind one
interface is what lets a benchmark score them on the same rows under the same protocol.

Two arms are not models at all and run on every case anyway: the null model, which predicts the
training mean, and the oracle, which returns the measurement. They bracket what any real arm can
achieve, and a rung that does not sit between them is reporting something other than skill.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

from .classical import (
    IN_SITU_CAP_SOURCE,
    CrushZoneParameters,
    cunningham_uniformity_index,
    kuznetsov_x50_m,
    rosin_rammler,
    swebrec,
)
from .fanmodel import FAN_ENERGY_INPUTS, FAN_PARAMETERS, fan_curve, fan_state
from .geometry import GeometryUnavailable, has_absolute_geometry, reconstruct_pattern
from .rockfactor import SITE_ROCK_FACTOR
from .types import Blast, Group, Prediction, SizeDistribution
from .xpfrag import XP_FRAG_INPUTS, delay_function, xp_frag_curve

__all__ = [
    "Arm",
    "PLAUSIBLE_X50_M",
    "NullModel",
    "Oracle",
    "Kuznetsov",
    "KuznetsovTransfer",
    "InSituCap",
    "KuzRam",
    "GroupDiscriminant",
    "FanEnergy2023",
    "XpFrag2017",
    "PublishedRegression",
    "RefittedRegression",
    "LADDER",
    "TIERS",
]


PLAUSIBLE_X50_M = (0.001, 3.0)
"""What a muckpile mean fragment size can physically be, in metres.

Deliberately wide: the corpus spans 0.02 to 0.96 m, and this is three times looser at the top. It is
a domain check, not a calibration. Anything outside it is a model that has left the problem.
"""


class Arm(ABC):
    """One rung of the ladder.

    ``fit`` is a no-op for the closed-form arms, which is why it has a default: a benchmark can call
    it uniformly without special-casing, and an arm that genuinely needs data overrides it.

    Three provenance attributes say what an arm's free quantities were fitted on, because a split
    protocol only means something for quantities that are fitted on its training rows:

    ``in_sample_corpus``
        The arm's coefficients were fitted, by their source, on the 97-blast training corpus itself.
        No protocol that splits that corpus holds out a blast the arm has not seen, so its score under
        any of them is an in-sample fit and never a transfer result.
    ``uses_site_constant``
        The arm reads a per-site constant that was derived from information about that same site
        (the back-solved rock factor). Under leave-one-site-out it therefore carries knowledge of the
        held-out site that the fitted arms are never given.
    ``router_in_sample``
        The arm fits its own coefficients on the training rows but selects which ones to apply with
        the published discriminant, which is in sample for the corpus.
    """

    name: str
    tier: str
    lane: str
    source: str
    fitted_on: str = "the training rows of each split"
    in_sample_corpus: bool = False
    uses_site_constant: bool = False
    router_in_sample: bool = False
    #: Set on an arm that returns another arm's mean size and differs only in curve shape.
    shares_mean_size_with: str | None = None

    def provenance(self) -> dict[str, object]:
        """What this arm's free quantities were fitted on, for a report or an artifact."""
        return {
            "fitted_on": self.fitted_on,
            "in_sample_corpus": self.in_sample_corpus,
            "uses_site_constant": self.uses_site_constant,
            "router_in_sample": self.router_in_sample,
        }

    def fit_summary(self) -> dict[str, object]:
        """What the last ``fit`` chose or inferred, for a report: empty for an arm that chooses nothing.

        An arm that selects a setting on its training rows (a kernel, a hyperparameter set) returns it
        here, with a ``selection`` string the benchmark counts across the folds and draws.
        """
        return {}

    def fit(self, blasts: Sequence[Blast]) -> "Arm":
        """Train on a set of blasts. Closed-form arms ignore this and return themselves."""
        return self

    @abstractmethod
    def predict_one(self, blast: Blast) -> Prediction:
        """Predict for one blast, or abstain with a reason."""

    def predict(self, blasts: Sequence[Blast]) -> list[Prediction]:
        return [self.predict_one(b) for b in blasts]

    def _abstain(self, blast: Blast, reason: str) -> Prediction:
        return Prediction(
            method=self.name, blast_id=blast.blast_id, x50_m=None, abstain_reason=reason
        )

    def _guarded(self, blast: Blast, value: float, **kwargs) -> Prediction:
        """Return a prediction, or abstain when it is not a fragment size.

        A muckpile fragment is between a millimetre and a couple of metres. Outside that the model
        has left the domain, and the number is arithmetic rather than a prediction.

        This is not hypothetical. Holding one site out and refitting the published power law makes it
        extrapolate to **10.48 m**, and a benchmark that scores that number rather than refusing it
        reports a variance explained of -11355 for a fold, which then swamps every other fold it is
        pooled with. Refusing is both more truthful and more informative: the arm did not do badly on
        that site, it declined to answer.
        """
        if not math.isfinite(value) or not PLAUSIBLE_X50_M[0] <= value <= PLAUSIBLE_X50_M[1]:
            return Prediction(
                method=self.name,
                blast_id=blast.blast_id,
                x50_m=None,
                abstain_reason=(
                    f"the model returned {value:.4g} m, which is outside the plausible fragment "
                    f"range {PLAUSIBLE_X50_M[0]} to {PLAUSIBLE_X50_M[1]} m. This is the model leaving "
                    "its domain, not a prediction."
                ),
                **kwargs,
            )
        return Prediction(
            method=self.name, blast_id=blast.blast_id, x50_m=value, **kwargs
        )


# ---------------------------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------------------------

class NullModel(Arm):
    """Predict the training mean for every blast.

    The comparison every other arm is measured against. On the published hold-out it scores a root
    mean square error of 0.147 m, and the classical arm's 0.128 m improves on that by 13 percent.
    """

    name = "null"
    tier = "control"
    lane = "live"
    source = "the mean measured size of the training blasts"
    fitted_on = "the mean measured size of the training rows of each split"

    def __init__(self, mean_m: float | None = None) -> None:
        self.mean_m = mean_m

    def fit(self, blasts: Sequence[Blast]) -> "NullModel":
        sizes = [b.x50_m for b in blasts if b.x50_m is not None]
        if not sizes:
            raise ValueError("the null model needs measured sizes to average")
        self.mean_m = sum(sizes) / len(sizes)
        return self

    def predict_one(self, blast: Blast) -> Prediction:
        if self.mean_m is None:
            return self._abstain(blast, "the null model has not been fitted")
        return self._guarded(blast, self.mean_m)


class Oracle(Arm):
    """Return the measurement. The ceiling, and a check that the harness is wired correctly.

    An oracle that does not score perfectly means the scoring code is broken, not that the model is.
    """

    name = "oracle"
    tier = "control"
    lane = "offline"
    source = "the measured value itself"
    fitted_on = "the measurement it returns"

    def predict_one(self, blast: Blast) -> Prediction:
        if blast.x50_m is None:
            return self._abstain(blast, "this blast has no measured size")
        return Prediction(method=self.name, blast_id=blast.blast_id, x50_m=blast.x50_m)


# ---------------------------------------------------------------------------------------------
# Classical
# ---------------------------------------------------------------------------------------------

class Kuznetsov(Arm):
    """The classical mean-size equation on the reconstructed pattern.

    Needs a rock volume and a charge mass, so it **abstains** on any blast whose site publishes no
    hole diameter. That refusal is the whole reason the geometry module raises instead of guessing.

    The rock factor comes from the per-site values recovered by back-solving the published
    predictions, which is the only source of factors for this corpus: both papers say the factor was
    estimated per blast and neither prints one. Those values are derived rather than published, and
    every prediction carries that in its detail.
    """

    name = "kuznetsov"
    tier = "classical"
    lane = "live"
    source = (
        "Kuznetsov 1973 with Cunningham's explosive-strength correction, as printed in Hudaverdi, "
        "Kulatilake and Kuzu 2010 doi:10.1002/nag.957 Eq. 1"
    )
    fitted_on = (
        "nothing in any split: the per-site rock factor is back-solved from the 2012 paper's "
        "published Kuz-Ram predictions for that site's own hold-out blasts"
    )
    uses_site_constant = True

    def __init__(
        self,
        rock_factors: dict[str, float] | None = None,
        *,
        timing_factor: float = 1.0,
    ) -> None:
        self.rock_factors = dict(rock_factors if rock_factors is not None else SITE_ROCK_FACTOR)
        self.timing_factor = timing_factor

    def predict_one(self, blast: Blast) -> Prediction:
        if not has_absolute_geometry(blast):
            return self._abstain(
                blast,
                f"{blast.site} publishes no hole diameter, so rock volume and charge mass cannot "
                "be resolved; this equation needs both",
            )
        factor = self.rock_factors.get(blast.site)
        if factor is None:
            return self._abstain(
                blast, f"no rock factor is available for {blast.site}"
            )
        try:
            pattern = reconstruct_pattern(blast)
        except GeometryUnavailable as exc:
            return self._abstain(blast, str(exc))
        return self._guarded(
            blast,
            kuznetsov_x50_m(pattern, factor, timing_factor=self.timing_factor),
            detail={
                "rock_factor": factor,
                "rock_factor_origin": "back-solved per site from the published predictions, derived",
                "rock_volume_m3": pattern.rock_volume_m3,
                "charge_mass_kg": pattern.charge_mass_kg,
                "timing_factor": self.timing_factor,
            },
        )


class KuznetsovTransfer(Arm):
    """The classical mean-size equation with a rock factor that uses nothing from the target site.

    :class:`Kuznetsov` reads a per-site rock factor back-solved from the published predictions for
    that same site. Under leave-one-site-out that is knowledge of the held-out site, which the fitted
    arms never receive, so its cross-site score could in principle be borrowed rather than earned.

    This arm removes the borrowing. ``fit`` takes the training rows, looks up the recovered factor of
    every training site that has one, and fits a straight line in logarithms against the site's mean
    Young modulus::

        ln A = a + b ln E

    with one point per site, so a 22-blast quarry and a six-blast mine weigh the same. The factor for
    a blast is then predicted from its own modulus, which an engineer has before the first blast at a
    new mine.

    The relation is a **calibration of this package, not a published equation**. The modulus is used
    because it is the one rock property the corpus records for every blast and the one both 2025
    studies rank as the most important input. The recovered factors and the site moduli correlate at
    about 0.87 on this corpus; the residual is real and travels with the arm's score.
    """

    name = "kuznetsov-transfer"
    tier = "classical"
    lane = "live"
    source = (
        "Kuznetsov 1973 with Cunningham's correction (Hudaverdi et al. 2010 Eq. 1); rock factor "
        "predicted from Young's modulus by a log-linear fit over the training sites' recovered "
        "factors, a calibration of this package"
    )
    fitted_on = (
        "the training rows of each split: one point per training site, its recovered rock factor "
        "against its mean Young modulus"
    )

    #: Fewer sites than this and a two-parameter line through them is an interpolation, not a fit.
    MIN_SITES = 3

    def __init__(
        self,
        site_factors: dict[str, float] | None = None,
        *,
        timing_factor: float = 1.0,
    ) -> None:
        self.site_factors = dict(site_factors if site_factors is not None else SITE_ROCK_FACTOR)
        self.timing_factor = timing_factor
        self.intercept: float | None = None
        self.slope: float | None = None
        self.fit_sites: tuple[str, ...] = ()

    def fit(self, blasts: Sequence[Blast]) -> "KuznetsovTransfer":
        import numpy as np

        moduli: dict[str, list[float]] = {}
        for blast in blasts:
            if blast.site in self.site_factors:
                moduli.setdefault(blast.site, []).append(blast.E_GPa)
        sites = sorted(moduli)
        if len(sites) < self.MIN_SITES:
            raise ValueError(
                f"the transfer rock factor needs at least {self.MIN_SITES} training sites with a "
                f"recovered factor, got {len(sites)}"
            )
        x = np.log([sum(moduli[s]) / len(moduli[s]) for s in sites])
        y = np.log([self.site_factors[s] for s in sites])
        slope, intercept = np.polyfit(x, y, 1)
        self.slope, self.intercept = float(slope), float(intercept)
        self.fit_sites = tuple(sites)
        return self

    def rock_factor_for(self, E_GPa: float) -> float:
        """The rock factor this fit predicts for a rock of the given Young modulus."""
        if self.intercept is None or self.slope is None:
            raise ValueError("the transfer rock factor has not been fitted")
        return math.exp(self.intercept + self.slope * math.log(E_GPa))

    def predict_one(self, blast: Blast) -> Prediction:
        if self.intercept is None:
            return self._abstain(blast, "the transfer rock factor has not been fitted")
        if not has_absolute_geometry(blast):
            return self._abstain(
                blast,
                f"{blast.site} publishes no hole diameter, so rock volume and charge mass cannot "
                "be resolved; this equation needs both",
            )
        try:
            pattern = reconstruct_pattern(blast)
        except GeometryUnavailable as exc:
            return self._abstain(blast, str(exc))
        factor = self.rock_factor_for(blast.E_GPa)
        return self._guarded(
            blast,
            kuznetsov_x50_m(pattern, factor, timing_factor=self.timing_factor),
            detail={
                "rock_factor": factor,
                "rock_factor_origin": (
                    f"predicted from E = {blast.E_GPa:g} GPa by ln A = {self.intercept:.4f} + "
                    f"{self.slope:.4f} ln E, fitted over {len(self.fit_sites)} training sites"
                ),
                "fit_sites": list(self.fit_sites),
                "rock_volume_m3": pattern.rock_volume_m3,
                "charge_mass_kg": pattern.charge_mass_kg,
                "timing_factor": self.timing_factor,
            },
        )



class InSituCap(Arm):
    """Another arm's mean size, capped at the blast's in-situ block size: a declared choice.

    A blast breaks blocks and does not fuse them, so no fragment is larger than the in-situ block it
    came from (:func:`blastfrag.classical.cap_at_in_situ_block`). The classical equation does not read
    the block size, and on the training corpus it predicts a mean size above the block on three Reocin
    blasts (Rc1 to Rc3), while no measured mean size anywhere exceeds its block. This arm returns the
    base prediction where it is below the block and the block size where it is not.

    It is **not a published relation**, and its provenance says so (``declared_not_published``). It
    inherits everything else from the arm it caps: tier, lane, what it was fitted on and the
    provenance flags, so a capped arm that reads a site constant is reported as one.
    """

    def __init__(self, base: Arm) -> None:
        self.base = base
        self.name = f"{base.name}-capped"
        self.tier = base.tier
        self.lane = base.lane
        self.source = f"{base.source}; capped at the in-situ block size, {IN_SITU_CAP_SOURCE}"
        self.fitted_on = base.fitted_on
        self.in_sample_corpus = base.in_sample_corpus
        self.uses_site_constant = base.uses_site_constant
        self.router_in_sample = base.router_in_sample

    def provenance(self) -> dict[str, object]:
        return self.base.provenance() | {"caps": self.base.name, "declared_not_published": True}

    def fit(self, blasts: Sequence[Blast]) -> "InSituCap":
        self.base.fit(blasts)
        return self

    def predict_one(self, blast: Blast) -> Prediction:
        uncapped = self.base.predict_one(blast)
        if uncapped.abstained:
            return Prediction(
                method=self.name,
                blast_id=blast.blast_id,
                x50_m=None,
                abstain_reason=uncapped.abstain_reason,
                extrapolated=uncapped.extrapolated,
                group=uncapped.group,
                detail=uncapped.detail,
            )
        value = float(uncapped.x50_m)  # type: ignore[arg-type]
        return Prediction(
            method=self.name,
            blast_id=blast.blast_id,
            x50_m=min(value, blast.XB_m),
            extrapolated=uncapped.extrapolated,
            group=uncapped.group,
            detail=uncapped.detail
            | {
                "capped_from_m": value,
                "in_situ_block_m": blast.XB_m,
                "cap_binds": value > blast.XB_m,
            },
        )

class KuzRam(Kuznetsov):
    """The full classical model: the mean size plus a Rosin-Rammler distribution around it.

    The mean size is identical to :class:`Kuznetsov`; what this adds is the shape, and therefore the
    percentile sizes an engineer actually specifies against.

    Because the mean size is shared, this arm and the two below it are ONE predictor of ``x50``, not
    three, and a benchmark of mean size must count them once. Their curve shapes differ, and no
    dataset held for this package records a measured size distribution, so the shapes are
    model output that nothing here validates. ``shares_mean_size_with`` says so in code.
    """

    name = "kuz-ram"
    shares_mean_size_with = "kuznetsov"
    source = (
        "Kuznetsov 1973 with the Cunningham 1987 uniformity index and the Rosin-Rammler "
        "distribution, as printed in Amoako, Jha and Zhong 2022 doi:10.3390/mining2020013 "
        "Eqs. 3, 5 and 7"
    )

    def distribution(self, blast: Blast) -> SizeDistribution | None:
        """The full size distribution for one blast, or ``None`` where the arm abstains."""
        prediction = self.predict_one(blast)
        if prediction.abstained:
            return None
        assert prediction.x50_m is not None
        pattern = reconstruct_pattern(blast)
        return rosin_rammler(prediction.x50_m, cunningham_uniformity_index(pattern))


class Swebrec(KuzRam):
    """The classical mean size with the three-parameter Swebrec distribution around it.

    The upper size limit defaults to the larger of burden and spacing, which is the closure the
    literature states. The undulation parameter is the caller's; there is no published fit for it on
    this corpus.
    """

    name = "swebrec"
    source = "Ouchterlony 2005, as printed in Amoako, Jha and Zhong 2022 Eqs. 10 and 11"
    shares_mean_size_with = "kuznetsov"

    def __init__(self, *args, undulation: float = 2.0, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.undulation = undulation

    def distribution(self, blast: Blast) -> SizeDistribution | None:
        prediction = self.predict_one(blast)
        if prediction.abstained:
            return None
        assert prediction.x50_m is not None
        pattern = reconstruct_pattern(blast)
        x_max = max(pattern.burden_m, pattern.spacing_m)
        return swebrec(prediction.x50_m, x_max, self.undulation)


class CrushZone(KuzRam):
    """The classical coarse branch composed with a crushed-zone fines branch.

    The mechanism is sourced; the branch constants are not published anywhere held for this work and
    are the caller's. Both facts travel with every distribution this returns.
    """

    name = "crush-zone"
    tier = "semi-mechanistic"
    source = (
        "structure from Amoako, Jha and Zhong 2022 section 3 describing Kanchibotla et al. 1999 "
        "and Djordjevic 1999; branch constants caller-supplied"
    )
    shares_mean_size_with = "kuznetsov"

    def __init__(self, *args, parameters: CrushZoneParameters | None = None, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.parameters = parameters or CrushZoneParameters()

    def distribution(self, blast: Blast) -> SizeDistribution | None:
        from .classical import crush_zone

        prediction = self.predict_one(blast)
        if prediction.abstained:
            return None
        assert prediction.x50_m is not None
        pattern = reconstruct_pattern(blast)
        return crush_zone(
            prediction.x50_m, cunningham_uniformity_index(pattern), self.parameters
        )


# ---------------------------------------------------------------------------------------------
# Statistical
# ---------------------------------------------------------------------------------------------

# Hudaverdi, Kulatilake and Kuzu 2010 Eq. 8. Unstandardised discriminant coefficients, canonical
# correlation 0.973. Verified in this package: it reproduces the published group membership of all
# 97 training blasts and all 14 hold-out blasts with zero errors, and the two groups are perfectly
# separated (the low-modulus maximum is 10.318 against a high-modulus minimum of 13.067).
DISCRIMINANT_COEFFICIENTS: dict[str, float] = {
    "S_over_B": 4.467,
    "H_over_B": -0.551,
    "B_over_D": -0.123,
    "T_over_B": 1.642,
    "Pf_kg_m3": -3.005,
    "XB_m": 0.309,
    "E_GPa": 0.208,
}
DISCRIMINANT_CONSTANT = 3.577

#: Midpoint between the two group centroids, measured on the shipped corpus. Any score above this
#: is the high-modulus group. Measured rather than published: the source prints the function and the
#: group memberships, from which the boundary follows.
DISCRIMINANT_BOUNDARY = 11.821


def discriminant_score(blast: Blast) -> float:
    """The published discriminant score. Above the boundary is the high-modulus group."""
    return (
        sum(coefficient * getattr(blast, name) for name, coefficient in DISCRIMINANT_COEFFICIENTS.items())
        + DISCRIMINANT_CONSTANT
    )


def assign_group(blast: Blast) -> Group:
    """Which rock-stiffness group a blast belongs to, by the published discriminant function.

    This is a real gate rather than a label lookup: the group-specific regressions and the
    group-specific neural networks are selected by it, so a blast the corpus never saw still gets
    routed the way the source authors would have routed it.
    """
    return 1 if discriminant_score(blast) > DISCRIMINANT_BOUNDARY else 2


class GroupDiscriminant(Arm):
    """Not a size predictor: the router the group-specific arms depend on.

    It is in the ladder because it is a promised method with a published equation and a measurable
    accuracy, and because its accuracy bounds everything downstream of it. It predicts a group, so it
    abstains on size and reports the group in its detail.
    """

    name = "group-discriminant"
    tier = "statistical"
    lane = "live"
    source = "Hudaverdi, Kulatilake and Kuzu 2010 doi:10.1002/nag.957 Eq. 8"
    fitted_on = "all 97 blasts of the training corpus, by Hudaverdi et al. 2010"
    in_sample_corpus = True

    def predict_one(self, blast: Blast) -> Prediction:
        return Prediction(
            method=self.name,
            blast_id=blast.blast_id,
            x50_m=None,
            abstain_reason="this arm assigns a rock-stiffness group rather than a fragment size",
            group=assign_group(blast),
            detail={"discriminant_score": discriminant_score(blast)},
        )

    def accuracy(self, blasts: Sequence[Blast]) -> dict[str, object]:
        """How often the published function reproduces the published group membership."""
        labelled = [b for b in blasts if b.group is not None]
        errors = [b.blast_id for b in labelled if assign_group(b) != b.group]
        return {
            "n_labelled": len(labelled),
            "n_misassigned": len(errors),
            "misassigned": errors,
            "accuracy": 1.0 - len(errors) / len(labelled) if labelled else float("nan"),
        }


@dataclass(frozen=True, slots=True)
class RegressionCoefficients:
    """A power-law regression: an intercept and one exponent per feature."""

    intercept: float
    exponents: dict[str, float]
    source: str = ""

    def predict(self, blast: Blast) -> float:
        value = self.intercept
        for name, exponent in self.exponents.items():
            value *= getattr(blast, name) ** exponent
        return value


# Hudaverdi 2010 Eqs. 9 and 10, identical to Kulatilake 2012 Eqs. 15 and 16. Transcribed verbatim.
PUBLISHED_COEFFICIENTS: dict[Group, RegressionCoefficients] = {
    1: RegressionCoefficients(
        intercept=208.0,
        exponents={
            "S_over_B": 2.788,
            "H_over_B": 0.112,
            "B_over_D": 0.027,
            "T_over_B": -0.321,
            "Pf_kg_m3": -0.360,
            "XB_m": 0.233,
            "E_GPa": -1.802,
        },
        source="Hudaverdi et al. 2010 Eq. 9, high modulus, R2 0.708 on 35 blasts",
    ),
    2: RegressionCoefficients(
        intercept=0.60,
        exponents={
            "S_over_B": 0.547,
            "H_over_B": 0.535,
            "B_over_D": 0.427,
            "T_over_B": -0.101,
            "Pf_kg_m3": -0.115,
            "XB_m": 0.434,
            "E_GPa": -1.202,
        },
        source="Hudaverdi et al. 2010 Eq. 10, low modulus, R2 0.739 on 62 blasts",
    ),
}
# The two intercepts differ by a factor of 347 while both return metres, which looks like a unit
# error and is not: the modulus exponents differ by 0.6 and the modulus spans 9.57 to 60 GPa, so the
# modulus term absorbs the gap. Verified numerically before these were accepted.


class PublishedRegression(Arm):
    """The two published group-specific power-law regressions, coefficients verbatim.

    Which equation fires is decided by the published discriminant function rather than by the
    corpus's group label, so the arm works on a blast the corpus never saw.
    """

    name = "published-regression"
    tier = "statistical"
    lane = "live"
    source = "Hudaverdi, Kulatilake and Kuzu 2010 doi:10.1002/nag.957 Eqs. 9 and 10"
    fitted_on = "all 97 blasts of the training corpus, by Hudaverdi et al. 2010"
    in_sample_corpus = True

    def __init__(self, coefficients: dict[Group, RegressionCoefficients] | None = None) -> None:
        self.coefficients = coefficients or PUBLISHED_COEFFICIENTS

    def predict_one(self, blast: Blast) -> Prediction:
        group = assign_group(blast)
        coefficients = self.coefficients[group]
        return self._guarded(
            blast,
            coefficients.predict(blast),
            group=group,
            detail={"equation": coefficients.source, "discriminant_score": discriminant_score(blast)},
        )


class RefittedRegression(Arm):
    """The same functional form, refitted from the corpus rather than taken as constants.

    Fitting a power law is a linear least squares in logarithms, so this needs no optimiser and no
    dependency beyond numpy. Comparing the refitted coefficients against the published ones is a real
    result: it says whether the published equation is the one the published data supports.
    """

    name = "refitted-regression"
    tier = "statistical"
    lane = "live"
    source = "the published functional form, coefficients refitted from the training rows supplied"
    router_in_sample = True

    def __init__(self) -> None:
        self.coefficients: dict[Group, RegressionCoefficients] = {}

    def fit(self, blasts: Sequence[Blast]) -> "RefittedRegression":
        import numpy as np

        from .types import FEATURES

        self.coefficients = {}
        for group in (1, 2):
            rows = [
                b for b in blasts if b.x50_m is not None and b.x50_m > 0 and assign_group(b) == group
            ]
            if len(rows) <= len(FEATURES):
                # Refusing to fit is correct here: seven exponents from seven or fewer rows is an
                # interpolation dressed as a regression.
                continue
            design = np.array(
                [[1.0] + [math.log(getattr(b, name)) for name in FEATURES] for b in rows]
            )
            target = np.array([math.log(b.x50_m) for b in rows])  # type: ignore[arg-type]
            solution, *_ = np.linalg.lstsq(design, target, rcond=None)
            self.coefficients[group] = RegressionCoefficients(  # type: ignore[index]
                intercept=float(math.exp(solution[0])),
                exponents={name: float(c) for name, c in zip(FEATURES, solution[1:])},
                source=f"refitted from {len(rows)} training blasts in group {group}",
            )
        return self

    def predict_one(self, blast: Blast) -> Prediction:
        group = assign_group(blast)
        coefficients = self.coefficients.get(group)
        if coefficients is None:
            return self._abstain(
                blast,
                f"no refitted equation for group {group}: the training rows supplied did not "
                "contain enough of that group to fit seven exponents",
            )
        return self._guarded(
            blast,
            coefficients.predict(blast),
            group=group,
            detail={"equation": coefficients.source},
        )


class FanEnergy2023(Arm):
    """The fragment size-energy fan model of Sanchidrian and Ouchterlony 2023, published and not refitted.

    Source: Sanchidrian, J.A. and Ouchterlony, F. (2023), Rock Mech Rock Eng 56:8869-8889,
    doi:10.1007/s00603-023-03496-9, CC BY 4.0; parameters of its Table 3, three variants (``par-12``,
    ``par-13``, ``par-14``, the last the default). It predicts ``x50`` and the size curve for P = 3 to 100
    from inputs the corpus does not print (P-wave velocity, in-row delay, joint orientation, compressive
    strength, explosive energy), read from ``Blast.meta`` under :data:`blastfrag.fanmodel.FAN_ENERGY_INPUTS`.
    Without any of them it abstains and names them; it never imputes, and it never reads the corpus's total
    powder factor.
    """

    name = "fan-energy-2023"
    tier = "semi-mechanistic"
    lane = "live"
    in_sample_corpus = False
    fitted_on = "186 sieved full-scale blasts of Sanchidrian and Ouchterlony 2023, Table 3, not refitted"
    ENERGY_FACTOR_KEY = "energy_factor_above_grade_MJ_m3"
    JO_RANGE = (10.0, 40.0)

    def __init__(self, variant: str = "par-14") -> None:
        if variant not in FAN_PARAMETERS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(FAN_PARAMETERS)}")
        self.variant = variant
        self.params = FAN_PARAMETERS[variant]
        self.source = (
            "Sanchidrian and Ouchterlony 2023 doi:10.1007/s00603-023-03496-9 (CC BY 4.0), "
            f"Table 3 {variant}, "
            "Eqs. 4, 17, 19c, 20, 24, 25, 26"
        )

    @staticmethod
    def _positive(value: object) -> float | None:
        try:
            v = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        return v if math.isfinite(v) and v > 0.0 else None

    def _inputs(self, blast: Blast) -> tuple[dict[str, float], list[str]]:
        meta = blast.meta or {}
        values: dict[str, float] = {}
        bad: list[str] = []
        energy = self._positive(meta.get(self.ENERGY_FACTOR_KEY))
        energy_keys = ("powder_factor_above_grade_kg_m3", "explosive_energy_MJ_kg")
        for key in FAN_ENERGY_INPUTS:
            if key in energy_keys and energy is not None:
                continue
            raw = meta.get(key)
            if key == "youngs_modulus_GPa" and key not in meta:
                raw = blast.E_GPa
            v = self._positive(raw)
            if v is None:
                bad.append(key)
            else:
                values[key] = v
        if energy is None and not any(k in bad for k in energy_keys):
            energy = values["powder_factor_above_grade_kg_m3"] * values["explosive_energy_MJ_kg"]
        if energy is not None:
            values["energy_MJ_m3"] = energy
        return values, bad

    def _compute(self, blast: Blast) -> tuple[Prediction | None, dict | None]:
        values, bad = self._inputs(blast)
        if bad:
            return self._abstain(
                blast,
                "the fan model needs inputs the blast does not carry (missing, not finite or not positive): "
                + ", ".join(bad) + "; it never imputes them",
            ), None
        jo = values["joint_orientation_index"]
        if not self.JO_RANGE[0] <= jo <= self.JO_RANGE[1]:
            return self._abstain(
                blast,
                f"joint_orientation_index {jo:g} is outside Lilly's index range {self.JO_RANGE[0]:g} to "
                f"{self.JO_RANGE[1]:g}",
            ), None
        kw = dict(
            H=values["bench_height_m"], S=values["spacing_m"], B=values["burden_m"],
            SJ=values["joint_spacing_m"], JO=jo, energy_MJ_m3=values["energy_MJ_m3"],
            cP=values["p_wave_velocity_m_s"], dt_ms=values["in_row_delay_ms"],
            sigma_c_MPa=values["ucs_MPa"], Y_GPa=values["youngs_modulus_GPa"], params=self.params,
        )
        grid, sizes = fan_curve(**kw)
        if not all(math.isfinite(x) for x in sizes) or any(b <= a for a, b in zip(sizes, sizes[1:])):
            return self._abstain(
                blast, "the fan curve is not finite and strictly increasing in P for these inputs"
            ), None
        state = fan_state(**kw)
        x50 = sizes[grid.index(50)]
        detail = {
            "variant": self.variant,
            "Pi": state["Pi"],
            "fC": state["fC"],
            "E_star": state["E_star"],
            "curve": {"P": grid, "x_m": sizes},
            "source": self.source,
        }
        return None, {"x50": x50, "detail": detail}

    def predict_one(self, blast: Blast) -> Prediction:
        abstained, result = self._compute(blast)
        if abstained is not None:
            return abstained
        assert result is not None
        return self._guarded(blast, result["x50"], detail=result["detail"])

    def distribution(self, blast: Blast) -> SizeDistribution | None:
        """The fan curve itself as a size distribution (P = 3 to 100), or ``None`` where the arm abstains."""
        prediction = self.predict_one(blast)
        if prediction.abstained:
            return None
        assert prediction.x50_m is not None
        curve = prediction.detail["curve"]
        return SizeDistribution(
            method=self.name,
            sizes_m=list(curve["x_m"]),
            passing=[P / 100.0 for P in curve["P"]],
            x50_m=prediction.x50_m,
            detail={"variant": self.variant, "source": self.source},
        )


class XpFrag2017(Arm):
    """The xP-frag model of Sanchidrian and Ouchterlony 2017, published and not refitted.

    Source: Sanchidrian, J.A. and Ouchterlony, F. (2017), Rock Mech Rock Eng 50:781-806,
    doi:10.1007/s00603-016-1131-9, CC BY 4.0; the P-functions of its Table 8, fitted on 169 sieved
    blasts that do not include El Aljibe. It predicts ``x50`` (P = 0.5) and the size curve for P = 0.05
    to 1 (fractions) from inputs the corpus does not print, read from ``Blast.meta`` under
    :data:`blastfrag.xpfrag.XP_FRAG_INPUTS`. The powder factor is the TOTAL one. Without any input it
    abstains and names it; it never imputes, never reads the corpus's ``Pf_kg_m3`` and never reuses the
    above-grade key of the fan model. A zero delay and a vertical hole are valid.
    """

    name = "xp-frag-2017"
    tier = "semi-mechanistic"
    lane = "live"
    in_sample_corpus = False
    fitted_on = (
        "169 sieved blasts of Sanchidrian and Ouchterlony 2017 (its Table 1), Table 8 P-functions, "
        "not refitted"
    )
    source = (
        "Sanchidrian and Ouchterlony 2017 doi:10.1007/s00603-016-1131-9 (CC BY 4.0), Table 8, Eqs. 42 to 53"
    )
    ENERGY_FACTOR_KEY = "total_energy_factor_MJ_m3"
    JO_RANGE = (10.0, 40.0)
    ZERO_ALLOWED = ("in_row_delay_ms", "hole_inclination_deg")

    @staticmethod
    def _number(value: object, allow_zero: bool) -> float | None:
        try:
            v = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return None
        if not math.isfinite(v) or v < 0.0 or (v == 0.0 and not allow_zero):
            return None
        return v

    def _inputs(self, blast: Blast) -> tuple[dict[str, float], list[str]]:
        meta = blast.meta or {}
        values: dict[str, float] = {}
        bad: list[str] = []
        energy = self._number(meta.get(self.ENERGY_FACTOR_KEY), False)
        energy_keys = ("total_powder_factor_kg_m3", "explosive_energy_MJ_kg")
        for key in XP_FRAG_INPUTS:
            if key in energy_keys and energy is not None:
                continue
            raw = meta.get(key)
            if key == "youngs_modulus_GPa" and key not in meta:
                raw = blast.E_GPa
            v = self._number(raw, key in self.ZERO_ALLOWED)
            if v is None or (key == "hole_inclination_deg" and v >= 90.0):
                bad.append(key)
            else:
                values[key] = v
        if energy is None and not any(k in bad for k in energy_keys):
            energy = values["total_powder_factor_kg_m3"] * values["explosive_energy_MJ_kg"]
        if energy is not None:
            values["energy_MJ_m3"] = energy
        return values, bad

    def _compute(self, blast: Blast) -> tuple[Prediction | None, dict | None]:
        values, bad = self._inputs(blast)
        if bad:
            return self._abstain(
                blast,
                "xP-frag needs inputs the blast does not carry (missing, not finite, negative, or zero where "
                "zero is not valid; the inclination must be below 90 degrees): "
                + ", ".join(bad) + "; it never imputes them",
            ), None
        jo = values["joint_orientation_index"]
        if not self.JO_RANGE[0] <= jo <= self.JO_RANGE[1]:
            return self._abstain(
                blast,
                f"joint_orientation_index {jo:g} is outside Lilly's index range {self.JO_RANGE[0]:g} to "
                f"{self.JO_RANGE[1]:g}",
            ), None
        kw = dict(
            H=values["bench_height_m"], S=values["spacing_m"], B=values["burden_m"],
            sj=values["joint_spacing_m"], JO=jo, energy_MJ_m3=values["energy_MJ_m3"],
            cP=values["p_wave_velocity_m_s"], dt_ms=values["in_row_delay_ms"],
            sigma_c_MPa=values["ucs_MPa"], E_GPa=values["youngs_modulus_GPa"],
            theta_deg=values["hole_inclination_deg"],
        )
        grid, sizes = xp_frag_curve(**kw)
        if not all(math.isfinite(x) for x in sizes) or any(b <= a for a, b in zip(sizes, sizes[1:])):
            return self._abstain(
                blast, "the xP-frag curve is not finite and strictly increasing in P for these inputs"
            ), None
        pi_t = kw["cP"] * (kw["dt_ms"] / 1000.0) / kw["S"]
        detail = {
            "Pi_t": pi_t,
            "ft": delay_function(pi_t, 0.5),
            "curve": {"P": grid, "x_m": sizes},
            "source": self.source,
        }
        return None, {"x50": sizes[grid.index(0.5)], "detail": detail}

    def predict_one(self, blast: Blast) -> Prediction:
        abstained, result = self._compute(blast)
        if abstained is not None:
            return abstained
        assert result is not None
        return self._guarded(blast, result["x50"], detail=result["detail"])

    def distribution(self, blast: Blast) -> SizeDistribution | None:
        """The xP-frag curve as a size distribution (P = 0.05 to 1), or ``None`` where the arm abstains."""
        prediction = self.predict_one(blast)
        if prediction.abstained:
            return None
        assert prediction.x50_m is not None
        curve = prediction.detail["curve"]
        return SizeDistribution(
            method=self.name,
            sizes_m=list(curve["x_m"]),
            passing=list(curve["P"]),
            x50_m=prediction.x50_m,
            detail={"source": self.source},
        )


TIERS: tuple[str, ...] = ("control", "classical", "semi-mechanistic", "statistical", "learned")

LADDER: dict[str, type[Arm]] = {
    "null": NullModel,
    "oracle": Oracle,
    "kuznetsov": Kuznetsov,
    "kuznetsov-transfer": KuznetsovTransfer,
    "kuz-ram": KuzRam,
    "swebrec": Swebrec,
    "crush-zone": CrushZone,
    "group-discriminant": GroupDiscriminant,
    "published-regression": PublishedRegression,
    "refitted-regression": RefittedRegression,
    "fan-energy-2023": FanEnergy2023,
    "xp-frag-2017": XpFrag2017,
}
"""The rungs implemented in the core. Learned rungs register themselves from ``blastfrag.learned``."""
