"""blastfrag: blast-fragmentation prediction from a bench pattern, scored by variance explained.

The package implements the published ladder for predicting muckpile fragment size from a
drill-and-blast design, from the 1973 classical mean-size equation to the 2025 stacking ensemble,
and it scores every one of them against the same real measured blasts under three split protocols.

Three things distinguish it from a formula collection.

**It refuses rather than guesses.** A model that needs rock volume and charge mass cannot run on a
dimensionless corpus, so it abstains with a reason instead of inventing a burden. Abstention is a
first-class result.

**It names the statistic.** Two different quantities are called ``R2`` in this literature and they
differ by a factor of two and a half on the published hold-out. Every figure this package returns
carries the name of what it is, and a null model that predicts the training mean runs beside it.

**It checks its own data against the paper it came from.** Loading the training corpus reproduces
the source's own descriptive statistics from the shipped rows. That gate found five transcription
defects, two of them on the regression target.

Quick start::

    import blastfrag as bf

    train = bf.load_training_corpus()
    holdout = bf.load_holdout(protocol="2012")

    kuzram = bf.KuzRam()
    preds = [kuzram.predict(b) for b in holdout]
    print(bf.score(holdout, preds))
"""

from __future__ import annotations

__version__ = "0.14.000"
__all__ = [
    "__version__",
    # types
    "Blast",
    "Pattern",
    "Rock",
    "Explosive",
    "ANFO",
    "Prediction",
    "SizeDistribution",
    "FEATURES",
    # data
    "load_training_corpus",
    "load_holdout",
    "load_field_holdout",
    "load_fines_counted_sites",
    "FINES_COUNTED_DIGEST",
    "sieved_report",
    "external_report",
    "load_all",
    "check_source_integrity",
    "validate_blast",
    "envelope_report",
    "ContractViolation",
    "TRAINING_ENVELOPE",
    "PUBLISHED_DESCRIPTIVE_STATS",
    # geometry
    "SITE_GEOMETRY",
    "GeometryUnavailable",
    "has_absolute_geometry",
    "reconstruct_pattern",
    "verify_reconstruction",
]

from .benchmark import (
    BENCHMARK_SCHEMA,
    KILL_CRITERION,
    KILL_CRITERION_DATA,
    PUBLISHED_NETWORK_WIDTHS,
    PUBLISHED_RANDOM_SPLIT_R2,
    SUPPORTS,
    ArmResult,
    BenchmarkResult,
    ProtocolResult,
    default_arms,
    network_width_sweep,
    run_benchmark,
    run_fixed_holdout,
)
from .classical import (
    IN_SITU_CAP_SOURCE,
    cap_at_in_situ_block,
    crush_zone,
    cunningham_uniformity_index,
    kuznetsov_x50_m,
    modified_uniformity_index,
    rosin_rammler,
    sieve_grid,
    swebrec,
)
from .datasets import (
    FINES_COUNTED_DIGEST,
    PUBLISHED_DESCRIPTIVE_STATS,
    TRAINING_ENVELOPE,
    ContractViolation,
    check_source_integrity,
    envelope_report,
    load_all,
    load_field_holdout,
    load_fines_counted_sites,
    load_holdout,
    load_training_corpus,
    validate_blast,
)
from .fanmodel import FAN_ENERGY_INPUTS, cooperation_function, fan_curve, fan_size
from .geometry import (
    SITE_GEOMETRY,
    GeometryUnavailable,
    has_absolute_geometry,
    reconstruct_pattern,
    verify_reconstruction,
)
from .metrics import (
    Score,
    bootstrap_interval,
    null_model_score,
    quantile,
    score,
    summarise_draws,
    training_mean,
    worst_rows,
)
from .models import (
    LADDER,
    TIERS,
    Arm,
    CrushZone,
    FanEnergy2023,
    GroupDiscriminant,
    InSituCap,
    Kuznetsov,
    KuznetsovTransfer,
    KuzRam,
    NullModel,
    Oracle,
    PublishedRegression,
    RefittedRegression,
    Swebrec,
    XpFrag2017,
    assign_group,
    discriminant_score,
)
from .rockfactor import (
    SCHEMES,
    SITE_ROCK_FACTOR,
    back_solve_rock_factor,
    derive_site_rock_factors,
    rock_factor,
)
from .splits import (
    LeakageError,
    Split,
    all_protocols,
    deduplicated_split,
    duplicate_groups,
    leave_one_site_out,
    random_split,
    repeated_deduplicated_splits,
    repeated_random_splits,
)
from .types import (
    ANFO,
    FEATURES,
    Blast,
    Explosive,
    Pattern,
    Prediction,
    Rock,
    SizeDistribution,
)
from .xpfrag import XP_FRAG_INPUTS, xp_frag_curve, xp_frag_size

__all__ += [
    # classical
    "kuznetsov_x50_m", "cunningham_uniformity_index", "modified_uniformity_index",
    "rosin_rammler", "swebrec", "crush_zone", "cap_at_in_situ_block", "IN_SITU_CAP_SOURCE", "sieve_grid",
    # rock factor
    "rock_factor", "SCHEMES", "SITE_ROCK_FACTOR", "back_solve_rock_factor",
    "derive_site_rock_factors",
    # ladder
    "Arm", "LADDER", "TIERS", "NullModel", "Oracle", "Kuznetsov", "KuznetsovTransfer", "InSituCap", "KuzRam",
    "Swebrec",
    "CrushZone", "GroupDiscriminant", "PublishedRegression", "RefittedRegression",
    "FanEnergy2023", "FAN_ENERGY_INPUTS", "fan_size", "fan_curve", "cooperation_function",
    "XpFrag2017", "XP_FRAG_INPUTS", "xp_frag_size", "xp_frag_curve",
    "assign_group", "discriminant_score",
    # splits
    "Split", "LeakageError", "random_split", "deduplicated_split", "leave_one_site_out",
    "all_protocols", "duplicate_groups", "repeated_random_splits", "repeated_deduplicated_splits",
    # metrics
    "Score", "score", "null_model_score", "bootstrap_interval", "worst_rows", "training_mean",
    "quantile", "summarise_draws",
]

__all__ += [
    "run_benchmark", "run_fixed_holdout", "default_arms", "KILL_CRITERION", "SUPPORTS",
    "network_width_sweep", "PUBLISHED_NETWORK_WIDTHS",
    "PUBLISHED_RANDOM_SPLIT_R2",
    "BenchmarkResult", "ProtocolResult", "ArmResult",
    # portable export: reading a document needs no optional dependency
    "export_arm", "predict_portable", "PORTABLE_SCHEMA", "PortableError",
]

from .anchored import ShrunkAnchor, ShrunkAnchorImputed, ShrunkAnchorTransfer  # noqa: E402
from .criteria import POOLED_KILL, RESIDUAL_KILL  # noqa: E402
from .datasets import STAT_TOLERANCE_UNITS, integrity_report  # noqa: E402
from .distributions import CensoredStudentT, GaussianMixture  # noqa: E402
from .export import (  # noqa: E402
    PORTABLE_SCHEMA,
    PortableError,
    export_arm,
    predict_portable,
    predict_portable_interval,
)
from .external import external_report  # noqa: E402
from .minehypotheses import (  # noqa: E402
    DEPOSITS,
    Mine,
    MineHypotheses,
    MinePrior,
    blast_from_dimensions,
    learn_mine_prior,
    load_mine_hypotheses_test,
    load_mine_prior,
)
from .partial import blasts_from_partial_dimensions  # noqa: E402
from .passing import (  # noqa: E402
    PassingPrediction,
    load_passing_test,
    passing_from_size,
    predict_passing,
    size_from_passing,
)
from .pooling import (  # noqa: E402
    PooledRockFactor,
    k_shot_curve,
    posterior_predictive_check,
    prior_sensitivity,
)
from .scalefree import ScaleFreeAnchor  # noqa: E402
from .sieved import sieved_report  # noqa: E402
from .sizecurve import CurvePrediction, load_curve_test, predict_curve  # noqa: E402

__all__ += [
    "BENCHMARK_SCHEMA", "KILL_CRITERION_DATA", "POOLED_KILL", "RESIDUAL_KILL",
    "integrity_report", "STAT_TOLERANCE_UNITS", "GaussianMixture", "CensoredStudentT",
    "predict_portable_interval",
    "PooledRockFactor", "k_shot_curve", "prior_sensitivity", "posterior_predictive_check",
    "ShrunkAnchor", "ShrunkAnchorTransfer", "ScaleFreeAnchor", "ShrunkAnchorImputed",
    # one mine, its measured blasts, and what 139 other sites say about it
    "MineHypotheses", "blast_from_dimensions", "DEPOSITS", "Mine", "MinePrior", "learn_mine_prior",
    "load_mine_prior", "load_mine_hypotheses_test",
    # the same mine, when it measures only the share of the pile passing one size
    "predict_passing", "PassingPrediction", "size_from_passing", "passing_from_size", "load_passing_test",
    # the same mine, when it measures the whole size curve; and a design with a length nobody printed
    "predict_curve", "CurvePrediction", "load_curve_test", "blasts_from_partial_dimensions",
]
