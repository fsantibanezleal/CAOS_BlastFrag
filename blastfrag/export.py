"""A portable form of every fitted arm, and a reference predictor that reads it.

The learned arms are fitted with numpy, scikit-learn and xgboost. A browser has none of those, and
ONNX Runtime Web has no tree-ensemble kernel, so the only faithful way to run a fitted forest in a
browser is to walk its trees. This module writes each fitted arm as plain JSON: the network's
weights, the support vectors and dual coefficients, and every tree as four flat arrays. It also
provides :func:`predict_portable`, a dependency-free Python walker that reads that JSON, so a
consumer in another language can be tested against a reference that is itself tested against the
original arm.

Two numeric details decide whether a port agrees with the original to the last digit:

* scikit-learn casts inputs to 32-bit floats before comparing them with a tree's 64-bit
  thresholds, and XGBoost compares 32-bit inputs with 32-bit split values and accumulates 32-bit
  leaf values. A port must round the (standardised) input to 32 bits before every tree comparison,
  and for XGBoost accumulate in 32 bits; :func:`f32` is that rounding.
* The plausibility guard and the network's output clamp are part of the arm, so they are part of
  the export, and the walker applies them.

Schema ``blastfrag.portable/v1``. Every document carries ``schema``, ``arm``, ``kind``,
``engine_version``, ``features`` (the input order) and ``plausible_x50_m``; the rest depends on
``kind``.
"""

from __future__ import annotations

import json
import math
import re
import struct
from typing import Mapping, Sequence

from .models import (
    DISCRIMINANT_BOUNDARY,
    DISCRIMINANT_COEFFICIENTS,
    DISCRIMINANT_CONSTANT,
    PLAUSIBLE_X50_M,
    Arm,
    KuznetsovTransfer,
    RefittedRegression,
)
from .types import FEATURES, Blast

__all__ = [
    "PORTABLE_SCHEMA", "export_arm", "predict_portable", "predict_portable_interval", "f32", "PortableError",
]

PORTABLE_SCHEMA = "blastfrag.portable/v1"


class PortableError(ValueError):
    """Raised when an arm cannot be exported, or a document cannot be read."""


def f32(value: float) -> float:
    """Round a Python float to the nearest 32-bit float, as ``Math.fround`` does in a browser.

    Like ``Math.fround``, a magnitude beyond the 32-bit range becomes an infinity rather than an
    error, and a NaN stays a NaN.
    """
    try:
        return struct.unpack("f", struct.pack("f", value))[0]
    except OverflowError:
        return math.copysign(math.inf, value)


# ---------------------------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------------------------

def _router() -> dict[str, object]:
    return {
        "coefficients": [DISCRIMINANT_COEFFICIENTS[name] for name in FEATURES],
        "constant": DISCRIMINANT_CONSTANT,
        "boundary": DISCRIMINANT_BOUNDARY,
        "rule": "group 1 when the score is strictly above the boundary, else group 2",
    }


def _sklearn_tree(tree) -> dict[str, list]:
    """One fitted scikit-learn regression tree as four flat arrays.

    ``t`` holds the threshold at an internal node and the leaf value at a leaf; a node is a leaf
    when ``left`` is -1.
    """
    t = tree.tree_
    left = [int(v) for v in t.children_left]
    right = [int(v) for v in t.children_right]
    feature = [int(v) if left[i] != -1 else -1 for i, v in enumerate(t.feature)]
    values = [
        float(t.value[i][0][0]) if left[i] == -1 else float(t.threshold[i])
        for i in range(t.node_count)
    ]
    return {"left": left, "right": right, "feature": feature, "t": values}


def _forest(model) -> dict[str, object]:
    return {"trees": [_sklearn_tree(estimator) for estimator in model.estimators_]}


_FLOAT = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")


def _xgboost(model) -> dict[str, object]:
    """One fitted XGBoost regressor as flat arrays, read from the library's own JSON model.

    In that format a leaf's value is stored in ``split_conditions`` at the leaf's index, and the
    model's starting value is ``base_score``, which recent releases write as a bracketed string.
    """
    booster = model.get_booster()
    document = json.loads(booster.save_raw(raw_format="json"))
    learner = document["learner"]
    objective = learner.get("objective", {}).get("name")
    if objective not in {"reg:squarederror", None}:
        raise PortableError(f"only squared-error regression is supported, got {objective!r}")
    match = _FLOAT.search(str(learner["learner_model_param"]["base_score"]))
    if match is None:
        raise PortableError("the boosting model carries no readable base score")
    trees = []
    for tree in learner["gradient_booster"]["model"]["trees"]:
        left = [int(v) for v in tree["left_children"]]
        right = [int(v) for v in tree["right_children"]]
        feature = [int(v) if left[i] != -1 else -1 for i, v in enumerate(tree["split_indices"])]
        trees.append(
            {
                "left": left,
                "right": right,
                "feature": feature,
                # The JSON prints each 32-bit value as a short decimal, which parses to a nearby
                # 64-bit float. Rounding it back is what makes an input equal to a split value land
                # on the same side as it does inside the library: without it, 3 of 100 trees took
                # the other branch on one blast.
                "t": [f32(float(v)) for v in tree["split_conditions"]],
            }
        )
    return {"base_score": f32(float(match.group(0))), "trees": trees}


def _standardise(arm) -> dict[str, list[float]]:
    return {"mean": list(arm.mean), "sd": list(arm.sd)}


def export_arm(arm: Arm, *, engine_version: str | None = None) -> dict[str, object]:
    """The portable JSON document for one FITTED arm.

    Supported: the published network, both support-vector variants, the random forest, gradient
    boosting, the stacking ensemble, the refitted power law, the transfer form of the Kuznetsov
    equation, the partially pooled rock factor, the site-centred residual learner, the Gaussian process
    the quantile boosting, the three shrunk Kuznetsov anchors (published factor, transfer and imputed
    diameter) and the scale-free anchor. Raises
    :class:`PortableError` for anything else or for an arm that was never
    fitted.
    """
    from . import __version__
    from .anchored import ShrunkAnchor, ShrunkAnchorImputed
    from .learned import (
        GaussianProcess,
        GradientBoosting,
        PublishedNeuralNetwork,
        QuantileBoosting,
        RandomForest,
        StackingEnsemble,
        SupportVectorRegression,
    )
    from .pooling import PooledRockFactor
    from .residual import SiteCentredResidual
    from .scalefree import Z90, ScaleFreeAnchor

    base: dict[str, object] = {
        "schema": PORTABLE_SCHEMA,
        "arm": arm.name,
        "engine_version": engine_version or __version__,
        "features": list(FEATURES),
        "plausible_x50_m": list(PLAUSIBLE_X50_M),
        "provenance": arm.provenance(),
    }

    if isinstance(arm, PublishedNeuralNetwork):
        if not arm.networks:
            raise PortableError("the network has not been fitted")
        groups = {}
        for group, networks in arm.networks.items():
            low, high = arm.target_range[group]
            groups[str(group)] = {
                "minimum": list(arm.scalers[group].minimum),
                "maximum": list(arm.scalers[group].maximum),
                "target_low": low,
                "target_high": high,
                "n_hidden": arm.hidden[group],
                "networks": [list(map(float, net.weights)) for net in networks],
            }
        return base | {
            "kind": "network",
            "router": _router(),
            "activation": "logistic",
            "layout": "W1 row-major (inputs by hidden), b1, W2, b2",
            "output": "each network's output clamped to [0, 1], rescaled to the target range, averaged",
            "groups": groups,
        }

    if isinstance(arm, (SupportVectorRegression, RandomForest, GradientBoosting, StackingEnsemble)):
        if arm.model is None:
            raise PortableError(f"{arm.name} has not been fitted")
        common = base | {"standardise": _standardise(arm)}
        if isinstance(arm, SupportVectorRegression):
            model = arm.model
            return common | {
                "kind": "svr",
                "kernel": model.kernel,
                "gamma": float(model._gamma),
                "degree": int(model.degree),
                "coef0": float(model.coef0),
                "support_vectors": [list(map(float, row)) for row in model.support_vectors_],
                "dual_coef": [float(v) for v in model.dual_coef_[0]],
                "intercept": float(model.intercept_[0]),
            }
        if isinstance(arm, RandomForest):
            return common | {"kind": "forest", **_forest(arm.model)}
        if isinstance(arm, GradientBoosting):
            return common | {"kind": "xgboost", **_xgboost(arm.model)}
        stack = arm.model
        return common | {
            "kind": "stacking",
            "forest": _forest(stack.forest),
            "boosting": _xgboost(stack.boosting),
            "meta": {
                "coef": [float(v) for v in stack.meta.coef_],
                "intercept": float(stack.meta.intercept_),
                "inputs": ["forest", "boosting"],
            },
        }

    if isinstance(arm, RefittedRegression):
        if not arm.coefficients:
            raise PortableError("the refitted regression has not been fitted")
        return base | {
            "kind": "power-law",
            "router": _router(),
            "groups": {
                str(group): {
                    "intercept": c.intercept,
                    "exponents": [c.exponents[name] for name in FEATURES],
                }
                for group, c in arm.coefficients.items()
            },
        }

    if isinstance(arm, KuznetsovTransfer):
        if arm.intercept is None:
            raise PortableError("the transfer rock factor has not been fitted")
        return base | {
            "kind": "kuznetsov-transfer",
            "rock_factor": {
                "intercept": arm.intercept,
                "slope": arm.slope,
                "form": "ln A = intercept + slope * ln E",
                "fit_sites": list(arm.fit_sites),
            },
            "timing_factor": arm.timing_factor,
            "note": (
                "needs absolute geometry; the portable reader returns the rock factor and leaves the "
                "Kuznetsov mean-size equation to the consumer's own implementation"
            ),
        }

    if isinstance(arm, PooledRockFactor):
        if arm.posterior is None:
            raise PortableError("the pooled rock factor has not been fitted")
        return base | {"kind": "pooled-rock-factor", **_pooled(arm)}

    if isinstance(arm, SiteCentredResidual):
        if arm.model is None or arm.pooled is None or arm.pooled.posterior is None:
            raise PortableError("the site-centred residual has not been fitted")
        return base | {
            "kind": "site-centred-residual",
            "anchor": _pooled(arm.pooled),
            "inputs": list(_residual_inputs()),
            "signs": list(_residual_signs()),
            "centring": (
                "each input minus the mean of that input over the blasts of the same site; for a site "
                "not in training the mean is taken over the planned design of its own blasts and is "
                "passed to the reader as site_mean"
            ),
            "baseline": _hgb_baseline(arm.model),
            "trees": _hgb_trees(arm.model),
            "output": "factor = exp(anchor + correction); multiply by the Kuznetsov size at A = 1",
        }

    if isinstance(arm, ScaleFreeAnchor):
        if arm.weights is None or arm.state is None or arm.tau2 is None or arm.sig2 is None:
            raise PortableError("the scale-free anchor has not been fitted")
        st = arm.state
        return base | {
            "kind": "scale-free-anchor",
            "weights": {"diameter_free": float(arm.weights[0]), "block": float(arm.weights[1])},
            "rock_factor": {
                "intercept": st.a,
                "slope": st.b,
                "form": "ln A = intercept + slope * ln E",
            },
            "c_diameter_free": st.c_d,
            "c_block": st.c_x,
            "grand_mean_ln_m": st.gm,
            "gamma": [float(g) for g in st.gamma],
            "inputs": ["XB_m", "H_over_B"],
            "interval_sd_ln": float(math.sqrt(arm.tau2 + arm.sig2)),
            "z90": Z90,
            "site_mean": (
                "four means over the blasts of the same site in the batch: the scale-free term (ln of the "
                "Kuznetsov size at a rock factor of one and a hole diameter of one metre), ln E_GPa, ln XB_m "
                "and ln H_over_B; passed to the reader as site_mean"
            ),
            "output": (
                "L_d = intercept + slope * site mean of ln E + site mean of the scale-free term "
                "+ c_diameter_free; L_x = site mean of ln XB_m + c_block; "
                "ln x50 = w_d L_d + w_x L_x + (1 - w_d - w_x) grand mean "
                "+ (w_d + w_x) gamma . (ln inputs - their site means); x50 = min(exp(ln x50), XB_m); "
                "the 90 "
                "percent interval is x50 * exp(-+ z90 * interval_sd_ln)"
            ),
        }

    if isinstance(arm, ShrunkAnchor):
        if arm.w is None or arm.gamma is None or arm.gm is None:
            raise PortableError("the shrunk anchor has not been fitted")
        doc = base | {
            "kind": "shrunk-anchor",
            "transfer": bool(arm.transfer),
            "w": float(arm.w),
            "gamma": [float(g) for g in arm.gamma],
            "grand_mean_ln_m": float(arm.gm),
            "inputs": ["XB_m", "H_over_B"],
            "site_mean": (
                "three means over the blasts of the same site in the batch: ln of the Kuznetsov size at a "
                "rock factor of one (metres), ln XB_m and ln H_over_B; passed to the reader as site_mean"
            ),
            "output": (
                "ln x50 = (1 - w) (site level + gamma . (ln inputs - their site means)) + w grand mean, "
                "x50 = min(exp(ln x50), XB_m); the site level is ln A plus the site mean of ln k1"
            ),
            "imputed_half_ln_d": None,
            "predictive": {
                "tau2": float(arm.tau2),  # type: ignore[arg-type]
                "sig2": float(arm.sig2),  # type: ignore[arg-type]
                "n_sites": int(arm.n_sites),  # type: ignore[arg-type]
                "n_rows": int(arm.n_rows),  # type: ignore[arg-type]
                "imputed_var": float(arm.imp_var) if isinstance(arm, ShrunkAnchorImputed) else 0.0,
            },
        }
        if isinstance(arm, ShrunkAnchorImputed):
            doc["imputed_half_ln_d"] = float(arm.half_ln_d)  # type: ignore[arg-type]
            doc["site_mean"] = (
                str(doc["site_mean"])
                + "; ln k1 of a blast of a site that publishes no hole diameter is the scale-free term "
                "(ln of the Kuznetsov size at a rock factor of one and a hole diameter of one metre) plus "
                "imputed_half_ln_d, which is half the mean log hole diameter in metres of the training sites "
                "that publish one"
            )
        if arm.transfer:
            intercept, slope = arm._line  # type: ignore[misc]
            doc["rock_factor"] = {
                "intercept": intercept,
                "slope": slope,
                "form": "ln A = intercept + slope * ln E",
            }
        else:
            doc["rock_factors"] = dict(sorted(arm.rock_factors.items()))
        return doc

    if isinstance(arm, GaussianProcess):
        if arm.model is None:
            raise PortableError("the Gaussian process has not been fitted")
        return base | {"kind": "gaussian-process", "standardise": _standardise(arm), **_gp(arm)}

    if isinstance(arm, QuantileBoosting):
        if not arm.models:
            raise PortableError("the quantile boosting has not been fitted")
        return base | {
            "kind": "quantile-boosting",
            "standardise": _standardise(arm),
            "levels": [float(a) for a in arm.models],
            "models": {
                str(a): {
                    "init": float(m.init_.constant_[0][0]),
                    "learning_rate": float(m.learning_rate),
                    "trees": [_gbr_tree(t[0].tree_) for t in m.estimators_],
                }
                for a, m in arm.models.items()
            },
            "output": (
                "exp of the median level is the point; the outer levels, sorted, are the 90 percent interval"
            ),
        }

    raise PortableError(f"{arm.name} has no portable form")


def _residual_inputs() -> tuple[str, ...]:
    from .residual import Z_NAMES

    return Z_NAMES


def _residual_signs() -> tuple[int, ...]:
    from .residual import MONOTONE_SIGNS

    return MONOTONE_SIGNS


def _pooled(arm) -> dict[str, object]:
    """The grid posterior of the pooled rock factor as the arrays a reader needs for a site with no data."""
    post = arm.posterior
    return {
        "model": "d = ln x50 - ln Kuznetsov(A = 1) = theta_site + e; theta ~ N(a + b ln E, tau^2)",
        "weights": [float(v) for v in post.weights],
        "tau": [float(v) for v in post.tau],
        "sigma": [float(v) for v in post.sigma],
        "beta_mean": [[float(v) for v in row] for row in post.beta_mean],
        "beta_cov": [[[float(v) for v in r] for r in m] for m in post.beta_cov],
        "bisection_steps": 56,
        "output": "factor = exp(median of the mixture of d at ln E); multiply by the Kuznetsov size at A = 1",
        "scope": "a site with no data; a site seen in training is not carried in the portable form",
    }


def _hgb_baseline(model) -> float:
    return float(model._baseline_prediction.ravel()[0])


def _hgb_trees(model) -> list[dict[str, list]]:
    trees = []
    for stage in model._predictors:
        nodes = stage[0].nodes
        left = [int(v) if not leaf else -1 for v, leaf in zip(nodes["left"], nodes["is_leaf"])]
        right = [int(v) if not leaf else -1 for v, leaf in zip(nodes["right"], nodes["is_leaf"])]
        trees.append(
            {
                "left": left,
                "right": right,
                "feature": [
                    int(f) if not leaf else -1 for f, leaf in zip(nodes["feature_idx"], nodes["is_leaf"])
                ],
                "t": [
                    float(v) if not leaf else float(val)
                    for v, val, leaf in zip(nodes["num_threshold"], nodes["value"], nodes["is_leaf"])
                ],
            }
        )
    return trees


def _gbr_tree(tree) -> dict[str, list]:
    left = [int(v) for v in tree.children_left]
    return {
        "left": left,
        "right": [int(v) for v in tree.children_right],
        "feature": [int(f) if left[i] != -1 else -1 for i, f in enumerate(tree.feature)],
        "t": [
            float(tree.threshold[i]) if left[i] != -1 else float(tree.value[i][0][0])
            for i in range(len(left))
        ],
    }


def _gp(arm) -> dict[str, object]:
    kernel = arm.model.kernel_
    scale = kernel.k1.k1.constant_value
    base = kernel.k1.k2
    spec: dict[str, object] = {"name": arm.selected_kernel, "scale": float(scale)}
    if arm.selected_kernel == "rbf":
        spec["length_scale"] = float(base.length_scale)
    elif arm.selected_kernel in ("matern-3-2", "matern-5-2"):
        spec |= {"length_scale": float(base.length_scale), "nu": float(base.nu)}
    elif arm.selected_kernel == "rational-quadratic":
        spec |= {"length_scale": float(base.length_scale), "alpha": float(base.alpha)}
    elif arm.selected_kernel == "dot-product":
        spec["sigma_0"] = float(base.sigma_0)
    else:
        raise PortableError(f"unsupported kernel {arm.selected_kernel!r}")
    return {
        "kernel": spec,
        "noise": float(kernel.k2.noise_level),
        "x_train": [[float(v) for v in row] for row in arm.model.X_train_],
        "alpha": [float(v) for v in arm.model.alpha_],
        "y_mean": float(arm.model._y_train_mean),
        "y_std": float(arm.model._y_train_std),
        "output": "exp of the posterior mean of ln x50",
    }


# ---------------------------------------------------------------------------------------------
# Reference predictor
# ---------------------------------------------------------------------------------------------

def _features(blast_or_features: Blast | Mapping[str, float] | Sequence[float]) -> list[float]:
    if isinstance(blast_or_features, Blast):
        return list(blast_or_features.features())
    if isinstance(blast_or_features, Mapping):
        return [float(blast_or_features[name]) for name in FEATURES]
    values = [float(v) for v in blast_or_features]
    if len(values) != len(FEATURES):
        raise PortableError(f"expected {len(FEATURES)} features, got {len(values)}")
    return values


def _group(router: Mapping, x: Sequence[float]) -> int:
    score = sum(c * v for c, v in zip(router["coefficients"], x)) + router["constant"]
    return 1 if score > router["boundary"] else 2


def _walk(tree: Mapping, z32: Sequence[float]) -> float:
    left, right, feature, t = tree["left"], tree["right"], tree["feature"], tree["t"]
    node = 0
    while left[node] != -1:
        node = left[node] if z32[feature[node]] <= t[node] else right[node]
    return t[node]


def _walk_xgb(tree: Mapping, z32: Sequence[float]) -> float:
    left, right, feature, t = tree["left"], tree["right"], tree["feature"], tree["t"]
    node = 0
    while left[node] != -1:
        node = left[node] if z32[feature[node]] < t[node] else right[node]
    return t[node]


def _forest_value(forest: Mapping, z32: Sequence[float]) -> float:
    total = 0.0
    for tree in forest["trees"]:
        total += _walk(tree, z32)
    return total / len(forest["trees"])


def _xgb_value(boosting: Mapping, z32: Sequence[float]) -> float:
    total = f32(boosting["base_score"])
    for tree in boosting["trees"]:
        total = f32(total + _walk_xgb(tree, z32))
    return total


def _logistic(v: float) -> float:
    return 1.0 / (1.0 + math.exp(-v))


def _mixture_cdf(weights, means, sds, x: float) -> float:
    return sum(
        w * 0.5 * (1.0 + math.erf((x - m) / (s * math.sqrt(2.0)))) for w, m, s in zip(weights, means, sds)
    )


def _mixture_median(weights, means, sds, steps: int = 56) -> float:
    span = 10.0 * max(sds)
    lo, hi = min(m - span for m in means), max(m + span for m in means)
    for _ in range(steps):
        mid = 0.5 * (lo + hi)
        if _mixture_cdf(weights, means, sds, mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _pooled_new_site(doc: Mapping, ln_e: float, *, blast_noise: bool) -> float:
    """The median of ``theta`` (or of ``d`` when ``blast_noise``) of a site with no data, from the grid."""
    means, sds = [], []
    for tau, sigma, beta, cov in zip(doc["tau"], doc["sigma"], doc["beta_mean"], doc["beta_cov"]):
        mean = beta[0] + beta[1] * ln_e
        var = cov[0][0] + ln_e * (cov[0][1] + cov[1][0]) + ln_e * ln_e * cov[1][1] + tau * tau
        if blast_noise:
            var += sigma * sigma
        means.append(mean)
        sds.append(math.sqrt(var))
    return _mixture_median(doc["weights"], means, sds, doc.get("bisection_steps", 56))


def _walk_hgb(tree: Mapping, z: Sequence[float]) -> float:
    left, right, feature, t = tree["left"], tree["right"], tree["feature"], tree["t"]
    node = 0
    while left[node] != -1:
        node = left[node] if z[feature[node]] <= t[node] else right[node]
    return t[node]


def _gp_kernel_value(spec: Mapping, a: Sequence[float], b: Sequence[float]) -> float:
    name, scale = spec["name"], spec["scale"]
    d2 = sum((u - v) ** 2 for u, v in zip(a, b))
    if name == "rbf":
        return scale * math.exp(-0.5 * d2 / spec["length_scale"] ** 2)
    if name in ("matern-3-2", "matern-5-2"):
        r = math.sqrt(d2) / spec["length_scale"]
        if spec["nu"] == 1.5:
            return scale * (1.0 + math.sqrt(3.0) * r) * math.exp(-math.sqrt(3.0) * r)
        return scale * (1.0 + math.sqrt(5.0) * r + 5.0 * r * r / 3.0) * math.exp(-math.sqrt(5.0) * r)
    if name == "rational-quadratic":
        return scale * (1.0 + d2 / (2.0 * spec["alpha"] * spec["length_scale"] ** 2)) ** (-spec["alpha"])
    if name == "dot-product":
        return scale * (spec["sigma_0"] ** 2 + sum(u * v for u, v in zip(a, b)))
    raise PortableError(f"unsupported kernel {name!r}")


def _walk_gbr(tree: Mapping, z32: Sequence[float]) -> float:
    left, right, feature, t = tree["left"], tree["right"], tree["feature"], tree["t"]
    node = 0
    while left[node] != -1:
        node = left[node] if z32[feature[node]] <= t[node] else right[node]
    return t[node]


def predict_portable_interval(
    document: Mapping,
    blast_or_features: Blast | Mapping[str, float] | Sequence[float],
    *,
    site_mean: Sequence[float] | None = None,
    site: str | None = None,
    level: float = 0.90,
    diameter_imputed: bool | None = None,
) -> tuple[tuple[float, float] | None, str | None]:
    """The central ``level`` interval of the size, in metres, from a ``shrunk-anchor`` document, at zero
    revealed blasts: the censored predictive of the arm. Its centre is the log of the point
    (:func:`predict_portable`); ``site_part = tau2 + imputed_var (only where the blast has no published hole
    diameter) + tau2 / n_sites``, ``scale^2 = site_part + sig2`` and ``df = scale^4 / (site_part^2 /
    (n_sites - 1) + sig2^2 / (n_rows - n_sites))``, real valued; the interval is the two quantiles of a
    Student-t of ``df`` degrees of freedom, times ``scale`` plus the centre, the upper one at most
    ``ln XB_m``.

    Returns ``((low, high), None)``, or ``(None, reason)`` where :func:`predict_portable` declines or the
    document has no ``predictive`` object. ``diameter_imputed`` says whether the blast is one without a
    published hole diameter, whose imputed value adds ``imputed_var`` to the site variance; left as None
    it is read from a :class:`~blastfrag.types.Blast` and taken as False for features.
    """
    from .distributions import CensoredStudentT
    from .geometry import has_absolute_geometry

    if document.get("kind") != "shrunk-anchor":
        return None, f"a {document.get('kind')} document has no portable interval"
    predictive = document.get("predictive")
    if predictive is None:
        return None, "the document has no predictive object"
    value, reason = predict_portable(document, blast_or_features, site_mean=site_mean, site=site)
    if value is None:
        return None, reason
    x = _features(blast_or_features)
    if diameter_imputed is None:
        diameter_imputed = isinstance(blast_or_features, Blast) and not has_absolute_geometry(
            blast_or_features
        )
    n_sites, n_rows = predictive["n_sites"], predictive["n_rows"]
    tau2_site = predictive["tau2"] + (predictive["imputed_var"] if diameter_imputed else 0.0)
    site_part = tau2_site + predictive["tau2"] / n_sites
    scale2 = site_part + predictive["sig2"]
    df = scale2**2 / (site_part**2 / (n_sites - 1) + predictive["sig2"] ** 2 / (n_rows - n_sites))
    distribution = CensoredStudentT(
        math.log(value), math.sqrt(scale2), max(df, 1.0), math.log(x[FEATURES.index("XB_m")])
    )
    low, high = distribution.interval(level)
    return (math.exp(low), math.exp(high)), None


def _plausible(document: Mapping, value: float) -> tuple[float | None, str | None]:
    low, high = document["plausible_x50_m"]
    if not math.isfinite(value) or not low <= value <= high:
        return None, (
            f"the model returned {value:.4g} m, which is outside the plausible fragment range "
            f"{low} to {high} m"
        )
    return value, None


def predict_portable(
    document: Mapping,
    blast_or_features: Blast | Mapping[str, float] | Sequence[float],
    *,
    site_mean: Sequence[float] | None = None,
    site: str | None = None,
) -> tuple[float | None, str | None]:
    """Predict the mean fragment size, in metres, from a portable document.

    Returns ``(value, None)``, or ``(None, reason)`` where the arm would have abstained. For a
    ``kuznetsov-transfer``, ``pooled-rock-factor`` or ``site-centred-residual`` document the value
    returned is the ROCK FACTOR, not a size: the Kuznetsov equation needs absolute geometry, which the
    seven ratios do not carry, so the consumer multiplies the factor by its own Kuznetsov size at a rock
    factor of one. The residual document also needs ``site_mean``: the mean of the six non-modulus inputs
    over the planned blasts of the site, in the order of its ``inputs``; without it the reader declines.
    A ``shrunk-anchor`` document returns the size itself and needs ``site_mean`` (the site means of ln k1,
    ln XB_m and ln H_over_B, as its ``site_mean`` field says); the published-factor form also needs ``site``.
    A document with ``imputed_half_ln_d`` set (the imputed-diameter arm) takes, for a blast of a site without
    a published hole diameter, ``scale_free_term + imputed_half_ln_d`` as that blast's ln k1 in the mean.
    A ``scale-free-anchor`` document returns the size itself and needs ``site_mean`` of length four (the
    scale-free term, ln E_GPa, ln XB_m and ln H_over_B), and no site name.
    """
    if document.get("schema") != PORTABLE_SCHEMA:
        raise PortableError(f"unknown schema {document.get('schema')!r}")
    x = _features(blast_or_features)
    kind = document["kind"]

    if kind == "kuznetsov-transfer":
        rf = document["rock_factor"]
        return math.exp(rf["intercept"] + rf["slope"] * math.log(x[FEATURES.index("E_GPa")])), None

    if kind == "pooled-rock-factor":
        log_e = math.log(x[FEATURES.index("E_GPa")])
        return math.exp(_pooled_new_site(document, log_e, blast_noise=True)), None

    if kind == "site-centred-residual":
        if site_mean is None:
            return None, (
                "the site-centred residual needs site_mean, the mean design of the site's planned blasts"
            )
        by_name = dict(zip(FEATURES, x))
        z = [by_name[name] - m for name, m in zip(document["inputs"], site_mean)]
        correction = document["baseline"] + sum(_walk_hgb(t, z) for t in document["trees"])
        anchor = _pooled_new_site(document["anchor"], math.log(by_name["E_GPa"]), blast_noise=False)
        return math.exp(anchor + correction), None

    if kind == "shrunk-anchor":
        if site_mean is None or len(site_mean) != 3:
            reason = (
                "the shrunk anchor needs site_mean, the site means of ln k1, ln XB and ln H/B of its blasts"
            )
            if document.get("imputed_half_ln_d") is not None:
                reason += (
                    "; ln k1 of a blast without a published hole diameter is its scale-free term plus "
                    "imputed_half_ln_d"
                )
            return None, reason
        by_name = dict(zip(FEATURES, x))
        if document["transfer"]:
            rf = document["rock_factor"]
            ln_a = rf["intercept"] + rf["slope"] * math.log(by_name["E_GPa"])
        else:
            factor = document["rock_factors"].get(site) if site is not None else None
            if factor is None:
                return None, f"no rock factor is available for {site}"
            ln_a = math.log(factor)
        level = ln_a + site_mean[0]
        within = sum(
            g * (math.log(by_name[name]) - m)
            for g, name, m in zip(document["gamma"], document["inputs"], site_mean[1:])
        )
        w = document["w"]
        value = min(math.exp((1.0 - w) * (level + within) + w * document["grand_mean_ln_m"]), by_name["XB_m"])
        return _plausible(document, value)

    if kind == "scale-free-anchor":
        if site_mean is None or len(site_mean) != 4:
            return None, (
                "the scale-free anchor needs site_mean, the four site means of the scale-free term, ln E, "
                "ln XB and ln H/B of its blasts"
            )
        by_name = dict(zip(FEATURES, x))
        rf = document["rock_factor"]
        w_d, w_x = document["weights"]["diameter_free"], document["weights"]["block"]
        l_d = rf["intercept"] + rf["slope"] * site_mean[1] + site_mean[0] + document["c_diameter_free"]
        l_x = site_mean[2] + document["c_block"]
        within = sum(
            g * (math.log(by_name[name]) - m)
            for g, name, m in zip(document["gamma"], document["inputs"], site_mean[2:])
        )
        lp = w_d * l_d + w_x * l_x + (1.0 - w_d - w_x) * document["grand_mean_ln_m"] + (w_d + w_x) * within
        return _plausible(document, min(math.exp(lp), by_name["XB_m"]))

    if kind == "gaussian-process":
        mean, sd = document["standardise"]["mean"], document["standardise"]["sd"]
        z = [(v - m) / (s if s > 0 else 1.0) for v, m, s in zip(x, mean, sd)]
        total = sum(
            a * _gp_kernel_value(document["kernel"], z, row)
            for a, row in zip(document["alpha"], document["x_train"])
        )
        value = math.exp(total * document["y_std"] + document["y_mean"])
        return _plausible(document, value)

    if kind == "quantile-boosting":
        mean, sd = document["standardise"]["mean"], document["standardise"]["sd"]
        z = [(v - m) / (s if s > 0 else 1.0) for v, m, s in zip(x, mean, sd)]
        z32 = [f32(v) for v in z]  # scikit-learn compares 32-bit inputs with the 64-bit thresholds
        median = document["models"][str(0.5)]
        ln = median["init"] + median["learning_rate"] * sum(_walk_gbr(t, z32) for t in median["trees"])
        return _plausible(document, math.exp(ln))

    if kind == "power-law":
        group = _group(document["router"], x)
        coefficients = document["groups"].get(str(group))
        if coefficients is None:
            return None, f"no refitted equation for group {group}"
        value = coefficients["intercept"]
        for v, exponent in zip(x, coefficients["exponents"]):
            value *= v ** exponent
    elif kind == "network":
        group = _group(document["router"], x)
        spec = document["groups"].get(str(group))
        if spec is None:
            return None, f"no network was trained for group {group}"
        scaled = [
            0.5 if hi == lo else (v - lo) / (hi - lo)
            for v, lo, hi in zip(x, spec["minimum"], spec["maximum"])
        ]
        n_in, n_h = len(x), spec["n_hidden"]
        cut = n_in * n_h
        outputs = []
        for w in spec["networks"]:
            hidden = [
                _logistic(sum(scaled[i] * w[i * n_h + j] for i in range(n_in)) + w[cut + j])
                for j in range(n_h)
            ]
            raw = sum(h * w[cut + n_h + j] for j, h in enumerate(hidden)) + w[cut + 2 * n_h]
            clamped = min(1.0, max(0.0, raw))
            outputs.append(clamped * (spec["target_high"] - spec["target_low"]) + spec["target_low"])
        value = sum(outputs) / len(outputs)
    else:
        mean, sd = document["standardise"]["mean"], document["standardise"]["sd"]
        z = [(v - m) / (s if s > 0 else 1.0) for v, m, s in zip(x, mean, sd)]
        z32 = [f32(v) for v in z]
        if kind == "svr":
            gamma, degree, coef0 = document["gamma"], document["degree"], document["coef0"]
            total = document["intercept"]
            for coefficient, sv in zip(document["dual_coef"], document["support_vectors"]):
                if document["kernel"] == "rbf":
                    k = math.exp(-gamma * sum((a - b) ** 2 for a, b in zip(sv, z)))
                elif document["kernel"] == "poly":
                    k = (gamma * sum(a * b for a, b in zip(sv, z)) + coef0) ** degree
                else:
                    raise PortableError(f"unsupported kernel {document['kernel']!r}")
                total += coefficient * k
            value = total
        elif kind == "forest":
            value = _forest_value(document, z32)
        elif kind == "xgboost":
            value = _xgb_value(document, z32)
        elif kind == "stacking":
            forest = _forest_value(document["forest"], z32)
            boosting = _xgb_value(document["boosting"], z32)
            meta = document["meta"]
            value = meta["coef"][0] * forest + meta["coef"][1] * boosting + meta["intercept"]
        else:
            raise PortableError(f"unknown kind {kind!r}")

    low, high = document["plausible_x50_m"]
    if not math.isfinite(value) or not low <= value <= high:
        return None, (
            f"the model returned {value:.4g} m, which is outside the plausible fragment range "
            f"{low} to {high} m"
        )
    return value, None
