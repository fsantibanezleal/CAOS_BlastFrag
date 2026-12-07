"""The learned rungs: the published network, and the 2025 ensembles.

Three of the four arms here are fully specified in their source papers, down to the hidden width,
the training algorithm, the normalisation and the hyperparameters, so they are reproductions rather
than reimplementations. That matters: a learned arm whose architecture was guessed cannot be
compared with the number its paper reports.

The published network is written against numpy directly, including its Levenberg-Marquardt training,
because it is a seven-input single-hidden-layer network and pulling in a deep-learning framework to
fit forty weights would be absurd. The tree and support-vector arms need scikit-learn and xgboost,
which is why they are extras.

One arm from the 2025 literature is deliberately NOT reproduced. Its optimiser's update rule is not
transcribable with confidence from the copy held for this work, and a hand-rolled approximation
shipped under that name would be a fabricated method. It appears in the documentation as prior art
with its published numbers, attributed, and not as a rung.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Sequence

from .models import Arm, assign_group
from .types import FEATURES, Blast, Group, Prediction

__all__ = [
    "MinMaxScaler",
    "BackPropNetwork",
    "PublishedNeuralNetwork",
    "SupportVectorRegression",
    "RandomForest",
    "GradientBoosting",
    "StackingEnsemble",
    "GaussianProcess",
    "QuantileBoosting",
    "GP_KERNELS",
    "QUANTILE_ALPHAS",
    "LEARNED_LADDER",
]


@dataclass(slots=True)
class MinMaxScaler:
    """The normalisation the published network uses, Kulatilake et al. 2012 Eq. 11.

    ``y = (x - x_min) / (x_max - x_min)``, fitted on the training rows only. Which normalisation is
    used is not cosmetic: the published network uses min-max and the 2025 ensembles use a standard
    score, and silently substituting one for the other changes every number a learned arm returns.
    """

    minimum: list[float] = field(default_factory=list)
    maximum: list[float] = field(default_factory=list)

    def fit(self, rows: Sequence[Sequence[float]]) -> "MinMaxScaler":
        columns = list(zip(*rows))
        self.minimum = [min(c) for c in columns]
        self.maximum = [max(c) for c in columns]
        return self

    def transform(self, row: Sequence[float]) -> list[float]:
        out = []
        for value, low, high in zip(row, self.minimum, self.maximum):
            span = high - low
            out.append(0.5 if span == 0 else (value - low) / span)
        return out

    def inverse_scalar(self, value: float, low: float, high: float) -> float:
        return value * (high - low) + low


class BackPropNetwork:
    """A single-hidden-layer network trained by Levenberg-Marquardt, in numpy.

    The architecture is the one the source specifies: seven inputs, ``N`` hidden units with a
    logistic activation, one linear output. The source justifies the single hidden layer on Cybenko's
    universal approximation result and reports that Levenberg-Marquardt "showed the highest
    stability among the four training algorithms" it compared and "reached the global minimum with
    the lowest number of training cycles".

    Levenberg-Marquardt is implemented here rather than borrowed because no mainstream Python
    library ships it for neural networks, and substituting gradient descent would not be the
    published method. It is a Gauss-Newton step damped toward gradient descent::

        (J'J + lambda I) delta = -J' r

    with the damping raised on a step that increases the loss and lowered on one that decreases it.
    """

    def __init__(self, n_hidden: int, *, seed: int = 0, max_iter: int = 200) -> None:
        self.n_hidden = n_hidden
        self.seed = seed
        self.max_iter = max_iter
        self.weights: list[float] = []
        self.n_inputs = len(FEATURES)
        self.history: list[float] = []

    # The parameter vector is laid out as: input-to-hidden weights (n_inputs * n_hidden), hidden
    # biases (n_hidden), hidden-to-output weights (n_hidden), output bias (1).
    def _n_parameters(self) -> int:
        return self.n_inputs * self.n_hidden + self.n_hidden + self.n_hidden + 1

    def _forward(self, weights, X):
        import numpy as np

        n_in, n_h = self.n_inputs, self.n_hidden
        cut = n_in * n_h
        W1 = weights[:cut].reshape(n_in, n_h)
        b1 = weights[cut : cut + n_h]
        W2 = weights[cut + n_h : cut + 2 * n_h]
        b2 = weights[cut + 2 * n_h]
        hidden = 1.0 / (1.0 + np.exp(-(X @ W1 + b1)))
        return hidden @ W2 + b2, hidden, W2

    def _jacobian(self, weights, X):
        import numpy as np

        n_in, n_h = self.n_inputs, self.n_hidden
        _output, hidden, W2 = self._forward(weights, X)
        n = X.shape[0]
        J = np.zeros((n, self._n_parameters()))
        # d(out)/d(W2) = hidden ; d(out)/d(b2) = 1
        delta_hidden = hidden * (1.0 - hidden) * W2  # n by n_h
        # Input-to-hidden, laid out to match the row-major reshape in _forward: W1[i, j] is
        # weights[i * n_h + j]. Verified against a central finite difference in the test suite.
        for i in range(n_in):
            for j in range(n_h):
                J[:, i * n_h + j] = delta_hidden[:, j] * X[:, i]
        cut = n_in * n_h
        J[:, cut : cut + n_h] = delta_hidden
        J[:, cut + n_h : cut + 2 * n_h] = hidden
        J[:, cut + 2 * n_h] = 1.0
        return J

    def fit(self, X, y) -> "BackPropNetwork":
        """Fit by Levenberg-Marquardt.

        THE SEED IS DRAWN BEFORE ANY TRAINING, not inside it. A network whose initial weights depend
        on how many models were fitted earlier in the same process is not reproducible, and the bug
        is invisible because every individual run looks fine.
        """
        import numpy as np

        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        rng = np.random.default_rng(self.seed)
        # Nguyen-Widrow-ish scaling: small enough that the logistic units start in their linear
        # region, which is where Gauss-Newton behaves.
        weights = rng.normal(0.0, 0.5, size=self._n_parameters())

        damping = 1e-2
        prediction, _hidden, _W2 = self._forward(weights, X)
        loss = float(np.mean((prediction - y) ** 2))
        self.history = [loss]

        for _ in range(self.max_iter):
            residual = prediction - y
            J = self._jacobian(weights, X)
            JtJ = J.T @ J
            Jtr = J.T @ residual
            improved = False
            for _attempt in range(12):
                try:
                    step = np.linalg.solve(JtJ + damping * np.eye(JtJ.shape[0]), -Jtr)
                except np.linalg.LinAlgError:
                    damping *= 10.0
                    continue
                candidate = weights + step
                candidate_prediction, _h, _w = self._forward(candidate, X)
                candidate_loss = float(np.mean((candidate_prediction - y) ** 2))
                if candidate_loss < loss:
                    weights, prediction, loss = candidate, candidate_prediction, candidate_loss
                    damping = max(damping / 10.0, 1e-12)
                    improved = True
                    break
                damping *= 10.0
            self.history.append(loss)
            if not improved or (len(self.history) > 2 and abs(self.history[-2] - loss) < 1e-12):
                break

        self.weights = list(weights)
        return self

    def predict(self, X):
        import numpy as np

        if not self.weights:
            raise RuntimeError("the network has not been fitted")
        output, _hidden, _W2 = self._forward(np.asarray(self.weights), np.asarray(X, dtype=float))
        return output


class PublishedNeuralNetwork(Arm):
    """The published seven-input network, per rock-stiffness group, with the published sweep.

    Reproduces Kulatilake, Hudaverdi and Wu 2012 section 5 as specified:

    - one network per group, trained on that group's rows only;
    - min-max normalisation of inputs and target, their Eq. 11;
    - Levenberg-Marquardt training;
    - the hidden width swept over the range two published heuristics allow, 6 to 15;
    - eight simulations at each width, scored by root mean square error and by correlation, with the
      best width chosen on the held-out rows exactly as the source did.

    Two consequences of the published design matter under leave-one-site-out and are stated rather
    than corrected. The output is clamped to the range of training targets (see ``predict_one``), so a
    held-out site whose fragments are coarser than every training site cannot be predicted at all:
    Reocin, mean 0.616 m, is the case. And the hidden widths are fixed at the published optima,
    which the source chose on its own hold-out.

    The published optima are 9 hidden units for the high-modulus group and 7 for the low-modulus
    group. Whether this reproduction lands on the same widths is a **result**, not an assumption, and
    it is reported rather than asserted: the source's own tables show the choice is unstable, with
    the correlation for one group swinging between 0.11 and 0.81 across adjacent widths.
    """

    name = "published-neural-net"
    tier = "learned"
    lane = "offline-train-live-infer"
    source = "Kulatilake, Hudaverdi and Wu 2012 doi:10.1007/s10706-012-9496-3 section 5"
    router_in_sample = True

    def __init__(
        self,
        *,
        hidden: dict[Group, int] | None = None,
        n_simulations: int = 8,
        seed: int = 0,
        sweep: tuple[int, ...] = tuple(range(6, 16)),
    ) -> None:
        self.hidden = dict(hidden) if hidden else {1: 9, 2: 7}
        self.n_simulations = n_simulations
        self.seed = seed
        self.sweep = sweep
        self.scalers: dict[Group, MinMaxScaler] = {}
        self.target_range: dict[Group, tuple[float, float]] = {}
        self.networks: dict[Group, list[BackPropNetwork]] = {}
        self.sweep_report: dict[Group, list[dict[str, float]]] = {}

    def _rows(self, blasts: Sequence[Blast], group: Group):
        return [b for b in blasts if b.x50_m is not None and assign_group(b) == group]

    def fit(self, blasts: Sequence[Blast]) -> "PublishedNeuralNetwork":
        for group in (1, 2):
            rows = self._rows(blasts, group)
            if len(rows) < 10:
                continue
            features = [list(b.features()) for b in rows]
            scaler = MinMaxScaler().fit(features)
            X = [scaler.transform(f) for f in features]
            targets = [b.x50_m for b in rows]
            low, high = min(targets), max(targets)  # type: ignore[type-var]
            span = high - low or 1.0
            y = [(t - low) / span for t in targets]  # type: ignore[operator]

            self.scalers[group] = scaler
            self.target_range[group] = (low, high)  # type: ignore[assignment]
            self.networks[group] = [
                BackPropNetwork(self.hidden[group], seed=self.seed * 1000 + group * 100 + k).fit(X, y)
                for k in range(self.n_simulations)
            ]
        return self

    def sweep_hidden_width(
        self, train: Sequence[Blast], validation: Sequence[Blast]
    ) -> dict[Group, dict[str, object]]:
        """Reproduce the published width sweep and report where it lands.

        Returns, per group, the best width by root mean square error on the validation rows and the
        full table, so the instability the source's own tables show is visible rather than hidden
        behind a single chosen number.
        """
        out: dict[Group, dict[str, object]] = {}
        for group in (1, 2):
            validation_rows = self._rows(validation, group)
            if not validation_rows or len(self._rows(train, group)) < 10:
                continue
            table: list[dict[str, float]] = []
            for width in self.sweep:
                arm = PublishedNeuralNetwork(
                    hidden={1: width, 2: width}, n_simulations=self.n_simulations, seed=self.seed
                ).fit(train)
                predictions = arm.predict(validation_rows)
                paired = [
                    (b.x50_m, p.x50_m)
                    for b, p in zip(validation_rows, predictions)
                    if b.x50_m is not None and p.x50_m is not None
                ]
                if len(paired) < 2:
                    continue
                rmse = math.sqrt(sum((m - q) ** 2 for m, q in paired) / len(paired))
                mean_m = sum(m for m, _ in paired) / len(paired)
                mean_q = sum(q for _, q in paired) / len(paired)
                cov = sum((m - mean_m) * (q - mean_q) for m, q in paired)
                var_m = sum((m - mean_m) ** 2 for m, _ in paired)
                var_q = sum((q - mean_q) ** 2 for _, q in paired)
                r = cov / math.sqrt(var_m * var_q) if var_m > 0 and var_q > 0 else float("nan")
                table.append({"hidden": width, "rmse": rmse, "correlation": r})
            if table:
                best = min(table, key=lambda row: row["rmse"])
                out[group] = {
                    "best_hidden": int(best["hidden"]),
                    "best_rmse": best["rmse"],
                    "published_optimum": {1: 9, 2: 7}[group],
                    "table": table,
                }
        self.sweep_report = {g: v["table"] for g, v in out.items()}  # type: ignore[assignment]
        return out

    def predict_one(self, blast: Blast) -> Prediction:
        group = assign_group(blast)
        networks = self.networks.get(group)
        if not networks:
            return self._abstain(
                blast, f"no network was trained for group {group} on the rows supplied"
            )
        scaler = self.scalers[group]
        low, high = self.target_range[group]
        x = [scaler.transform(list(blast.features()))]

        # The target was min-max normalised onto [0, 1], so that interval is the whole of what a
        # network fitted on it can assert. A raw output outside it is the network extrapolating past
        # every size it has ever seen, so the output is clamped to the nearest value it can assert.
        #
        # This is not cosmetic. On one hold-out blast the eight simulations disagree wildly, and
        # without the clamp their mean lands at zero and drags the arm's variance explained from
        # positive to -1.18 on its own. The source reports the same instability on the same blast:
        # its own eight simulations there run from 0.23 to 0.96 m, a coefficient of variation of
        # 0.56, and it notes the cause, which is that this blast shares every input with a training
        # blast except one.
        raw = [float(net.predict(x)[0]) for net in networks]
        clamped = [min(1.0, max(0.0, v)) for v in raw]
        values = [v * (high - low) + low for v in clamped]

        mean = sum(values) / len(values)
        ordered = sorted(values)
        middle = len(ordered) // 2
        median = (
            ordered[middle]
            if len(ordered) % 2
            else 0.5 * (ordered[middle - 1] + ordered[middle])
        )
        spread = (
            math.sqrt(sum((v - mean) ** 2 for v in values) / (len(values) - 1))
            if len(values) > 1
            else 0.0
        )
        return self._guarded(
            blast,
            mean,
            group=group,
            detail={
                "n_simulations": len(values),
                "simulations_m": values,
                "median_m": median,
                "simulation_spread_m": spread,
                "n_clamped": sum(1 for r, c in zip(raw, clamped) if r != c),
                "hidden_units": self.hidden[group],
                "n_parameters": self.n_inputs_times(group),
                # The source reports a coefficient of variation per blast across its simulations,
                # reaching 0.76 on one row. Carrying it makes the instability visible on every
                # prediction rather than only in a table nobody reads.
                "coefficient_of_variation": spread / mean if mean > 0 else float("nan"),
            },
        )

    def n_inputs_times(self, group: Group) -> int:
        """Free parameters in this group's network.

        Worth reporting on every prediction, because the published architecture is generous
        relative to the data: seven hidden units on the low-modulus group is 64 parameters fitted
        to 62 blasts, and nine on the high-modulus group is 82 fitted to 35.
        """
        width = self.hidden[group]
        return len(FEATURES) * width + width + width + 1


class _SklearnArm(Arm):
    """Shared plumbing for the scikit-learn arms, including a standard-score normaliser.

    The 2025 source normalises with a standard score rather than the min-max the 2012 network uses,
    and that difference is preserved rather than unified.
    """

    tier = "learned"
    lane = "offline-train-live-infer"

    def __init__(self) -> None:
        self.model = None
        self.mean: list[float] = []
        self.sd: list[float] = []

    def _build(self):
        raise NotImplementedError

    def _standardise(self, features: Sequence[float]) -> list[float]:
        return [
            (v - m) / (s if s > 0 else 1.0) for v, m, s in zip(features, self.mean, self.sd)
        ]

    def fit(self, blasts: Sequence[Blast]) -> "_SklearnArm":
        rows = [b for b in blasts if b.x50_m is not None]
        if len(rows) < 10:
            raise ValueError(f"{self.name} needs at least 10 measured blasts, got {len(rows)}")
        columns = list(zip(*[b.features() for b in rows]))
        self.mean = [sum(c) / len(c) for c in columns]
        self.sd = [
            math.sqrt(sum((v - m) ** 2 for v in c) / len(c))
            for c, m in zip(columns, self.mean)
        ]
        X = [self._standardise(b.features()) for b in rows]
        y = [b.x50_m for b in rows]
        self.model = self._build()
        self.model.fit(X, y)
        return self

    def predict_one(self, blast: Blast) -> Prediction:
        if self.model is None:
            return self._abstain(blast, f"{self.name} has not been fitted")
        value = float(self.model.predict([self._standardise(blast.features())])[0])
        return self._guarded(blast, value, group=assign_group(blast))


class SupportVectorRegression(_SklearnArm):
    """Support-vector regression, in both published parameterisations.

    Two sources tune it on this corpus and reach opposite conclusions about the kernel. Amoako 2022
    searched 2700 combinations across four kernels and chose a radial basis function with a
    regularisation of 5.25 and an epsilon of 0.04, noting radial models "have better generalization
    abilities". Sui 2025 used a degree-five polynomial with a regularisation of 1 and reported this
    arm as the WORST of its three single learners.

    Both ship. The disagreement is the point, and averaging them would erase it.
    """

    name = "svr"
    source = "Amoako, Jha and Zhong 2022 section 4.2.1; Sui et al. 2025 section 4"

    def __init__(self, *, variant: str = "rbf-amoako") -> None:
        super().__init__()
        if variant not in {"rbf-amoako", "poly-sui"}:
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.name = f"svr-{variant}"

    def _build(self):
        from sklearn.svm import SVR

        if self.variant == "rbf-amoako":
            return SVR(kernel="rbf", C=5.25, epsilon=0.04)
        return SVR(kernel="poly", degree=5, C=1.0)


class RandomForest(_SklearnArm):
    """Random forest with the hyperparameters the 2025 stacking study settled on.

    The source prints two parameter sets. Its single learners were first tuned to
    ``random_state = 1, n_estimators = 50``; the final parameters, stated where the stacked model is
    built, are ``random_state = 27, n_estimators = 76``. Which set produced its standalone forest
    figure (variance explained 0.797) is not stated unambiguously in the copy held for this work.
    This arm uses the final set, the same forest the stacking arm contains, so its score is not an
    exact reproduction of 0.797 and is never presented as one.
    """

    name = "random-forest"
    source = "Sui, Zhou, Zhao, Yang and Zou 2025 doi:10.3390/app15031254, final parameters"

    def _build(self):
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(n_estimators=76, random_state=27)


class GradientBoosting(_SklearnArm):
    """Gradient boosting with the 2025 study's parameters.

    The source's final boosting parameters are ``random_state = 42, learning_rate = 0.5``; its single
    learner was first tuned with a learning rate of 1.9, and as with the forest, which set produced
    its standalone figure (0.758) is not stated unambiguously. The number of trees is not printed, so
    the library default of 100 is used. The source reports the consequence of this setting itself:
    "the prediction bias of the XGBoost model in the testing set is more pronounced, and its
    prediction accuracy is much worse than in the training set, indicating that the model is
    overfitting". Reproduced with the final parameters, the overfitting left visible.
    """

    name = "xgboost"
    source = "Sui et al. 2025, final parameters: learning rate 0.5, seed 42"

    def _build(self):
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "the xgboost arm needs the 'boost' extra: pip install blastfrag[boost]"
            ) from exc
        return XGBRegressor(learning_rate=0.5, random_state=42, n_estimators=100)


class _InSampleStack:
    """Forest and boosting under a linear meta-learner trained on their in-sample predictions.

    Written out rather than taken from scikit-learn's ``StackingRegressor`` because that class always
    trains the meta-learner on out-of-fold predictions, which is the cross-validation the source
    says it cancelled. Exposes ``forest``, ``boosting`` and ``meta`` so the portable export can read
    the three fitted parts.
    """

    def __init__(self) -> None:
        from sklearn.ensemble import RandomForestRegressor
        from sklearn.linear_model import LinearRegression

        try:
            from xgboost import XGBRegressor
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "the stacking arm needs the 'boost' extra: pip install blastfrag[boost]. A "
                "different boosting library would be a different method, so none is substituted."
            ) from exc
        self.forest = RandomForestRegressor(n_estimators=76, random_state=27)
        self.boosting = XGBRegressor(learning_rate=0.5, random_state=42, n_estimators=100)
        self.meta = LinearRegression()

    def _base(self, X):
        import numpy as np

        return np.column_stack([self.forest.predict(X), self.boosting.predict(X)])

    def fit(self, X, y) -> "_InSampleStack":
        self.forest.fit(X, y)
        self.boosting.fit(X, y)
        self.meta.fit(self._base(X), y)
        return self

    def predict(self, X):
        return self.meta.predict(self._base(X))


class StackingEnsemble(_SklearnArm):
    """The 2025 state of the art on this corpus: forest and boosting under a linear meta-learner.

    The source chose a plain linear regression as the meta-learner deliberately, "to avoid
    overfitting caused by excessive complexity", having found its boosting base learner overfitting.
    Final base parameters, as printed: random forest ``random_state = 27, n_estimators = 76``;
    XGBoost ``random_state = 42, learning_rate = 0.5``.

    **Cross-validation was cancelled while the stacked model was built.** The source, in the
    paragraph describing that construction: "the first attempt was to use cross-validation to
    increase the generalization ability of the model, but the cross-validated model had a poor
    prediction effect on the test set, and the stacking fusion model itself could effectively
    improve the residuals, thus canceling the cross-validation". In a stacked model the
    cross-validation that can be cancelled is the out-of-fold scheme that produces the meta-learner's
    training inputs, so this arm trains the meta-learner on the base learners' IN-SAMPLE predictions.
    That reading is this package's; the source does not spell out the mechanism. Releases before
    0.3.0 passed ``cv=2`` to scikit-learn's ``StackingRegressor``, which is a different method.

    On a 97-row corpus containing 17 rows that duplicate another row's feature vector, a test score
    that improves when cross-validation is removed is a symptom with a mechanism, and it is the reason
    this package scores every learned arm under three split protocols rather than one.
    """

    name = "stacking"
    source = "Sui, Zhou, Zhao, Yang and Zou 2025 doi:10.3390/app15031254 sections 3 and 4"

    def _build(self):
        return _InSampleStack()


# ---------------------------------------------------------------------------------------------
# The two published interval methods
# ---------------------------------------------------------------------------------------------

GP_KERNELS: tuple[str, ...] = ("rbf", "matern-3-2", "matern-5-2", "rational-quadratic", "dot-product")
"""The five kernels Gao et al. 2018 compare, in the order that breaks a tie in the selection."""

QUANTILE_ALPHAS: tuple[float, ...] = (0.05, 0.5, 0.95)
"""The levels of the quantile boosting arm: a 90 percent central interval and the median as the point."""


def _gp_kernel(name: str):
    """One of the five kernels, each with a learned noise level so the interval is for a new blast."""
    from sklearn.gaussian_process.kernels import (
        RBF,
        ConstantKernel,
        DotProduct,
        Matern,
        RationalQuadratic,
        WhiteKernel,
    )

    scale = ConstantKernel(1.0, (1e-3, 1e3))
    noise = WhiteKernel(0.1, (1e-5, 1e1))
    if name == "rbf":
        return scale * RBF(1.0, (1e-2, 1e2)) + noise
    if name == "matern-3-2":
        return scale * Matern(1.0, (1e-2, 1e2), nu=1.5) + noise
    if name == "matern-5-2":
        return scale * Matern(1.0, (1e-2, 1e2), nu=2.5) + noise
    if name == "rational-quadratic":
        return scale * RationalQuadratic(1.0, 1.0, (1e-2, 1e2), (1e-2, 1e2)) + noise
    if name == "dot-product":
        return scale * DotProduct(1.0, (1e-3, 1e3)) + noise
    raise ValueError(f"unknown kernel {name!r}; the kernels are {GP_KERNELS}")


def _fit_gp(kernel_name: str, X, y):
    import warnings

    from sklearn.exceptions import ConvergenceWarning
    from sklearn.gaussian_process import GaussianProcessRegressor

    model = GaussianProcessRegressor(
        kernel=_gp_kernel(kernel_name), normalize_y=True, n_restarts_optimizer=0, random_state=0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        warnings.simplefilter("ignore", RuntimeWarning)
        model.fit(X, y)
    return model


class GaussianProcess(_SklearnArm):
    """Gaussian-process regression on the seven standardised inputs, with a log target.

    Gao et al. 2018 (doi:10.1007/s00366-017-0544-8) test five kernels on blast fragmentation and report
    the process as better than the support-vector and neuro-fuzzy models they compare it with; the split
    they used is not stated on the pages held for this work. The kernel is chosen here among the same five
    (radial basis, Matern 3/2, Matern 5/2, rational quadratic, and a dot product with white noise) by
    cross-validation grouped by site INSIDE the training rows, on the held-out mean log predictive density,
    so a held-out site never takes part in the choice. The predictive variance is the process's own, noise
    included, and turns into a 90 percent interval on ``x50`` by exponentiation: the arm is a log-normal
    predictor, and its point is the median.

    Like every learned arm it reads the Young modulus, which takes one value per site, so under a
    leave-one-site-out split it is asked about a modulus it has never seen at a site it has never seen.
    """

    name = "gaussian-process"
    source = "Gao et al. 2018 doi:10.1007/s00366-017-0544-8, five kernels, chosen by grouped cross-validation"

    #: Folds of the grouped cross-validation that chooses the kernel (fewer when fewer sites remain).
    CV_FOLDS = 3

    def __init__(self) -> None:
        super().__init__()
        self.selected_kernel: str | None = None
        self.kernel_scores: dict[str, float] = {}

    def _build(self):  # pragma: no cover - fit is overridden
        raise NotImplementedError

    def fit_summary(self) -> dict[str, object]:
        if self.selected_kernel is None:
            return {}
        return {
            "selected_kernel": self.selected_kernel,
            "selection": self.selected_kernel,
            "kernel_scores": dict(self.kernel_scores),
        }

    def fit(self, blasts: Sequence[Blast]) -> "GaussianProcess":
        import numpy as np
        from sklearn.model_selection import GroupKFold

        rows = [b for b in blasts if b.x50_m is not None]
        if len(rows) < 10:
            raise ValueError(f"{self.name} needs at least 10 measured blasts, got {len(rows)}")
        columns = list(zip(*[b.features() for b in rows]))
        self.mean = [sum(c) / len(c) for c in columns]
        self.sd = [math.sqrt(sum((v - m) ** 2 for v in c) / len(c)) for c, m in zip(columns, self.mean)]
        X = np.array([self._standardise(b.features()) for b in rows])
        y = np.array([math.log(b.x50_m) for b in rows])  # type: ignore[arg-type]
        groups = np.array([b.site for b in rows])

        n_splits = min(self.CV_FOLDS, len(set(groups)))
        scores: dict[str, float] = {}
        for kernel in GP_KERNELS:
            total, count = 0.0, 0
            for train, valid in GroupKFold(n_splits=n_splits).split(X, y, groups):
                model = _fit_gp(kernel, X[train], y[train])
                mean, std = model.predict(X[valid], return_std=True)
                std = np.maximum(std, 1e-9)
                log_density = -0.5 * np.log(2 * math.pi * std**2) - 0.5 * ((y[valid] - mean) / std) ** 2
                total += float(np.sum(log_density))
                count += len(valid)
            scores[kernel] = total / count
        self.kernel_scores = scores
        self.selected_kernel = max(GP_KERNELS, key=lambda k: scores[k])  # ties go to the earlier kernel
        self.model = _fit_gp(self.selected_kernel, X, y)
        return self

    def predict_one(self, blast: Blast) -> Prediction:
        from .distributions import GaussianMixture

        if self.model is None:
            return self._abstain(blast, f"{self.name} has not been fitted")
        mean, std = self.model.predict([self._standardise(blast.features())], return_std=True)
        mu, sd = float(mean[0]), max(float(std[0]), 1e-9)
        mixture = GaussianMixture([1.0], [mu], [sd])
        lo, hi = mixture.interval(0.90)
        return self._guarded(
            blast,
            math.exp(mu),
            group=assign_group(blast),
            interval_90_m=(math.exp(lo), math.exp(hi)),
            distribution=mixture,
            detail={"kernel": self.selected_kernel, "ln_sd": sd},
        )


class QuantileBoosting(_SklearnArm):
    """Gradient boosting with the quantile loss at 0.05, 0.5 and 0.95, on ``ln x50``.

    Wang et al. 2026 (China Safety Science Journal 36(2), 163-171) build prediction intervals for
    fragmentation with quantile LightGBM tuned by a genetic algorithm. This engine uses scikit-learn's
    ``GradientBoostingRegressor(loss="quantile")`` instead, because it adds no dependency to the engine,
    and fixes a small declared model (150 shallow trees, learning rate 0.05) rather than tuning one on ten
    sites: it is the method, not that paper's tuned model. The median is the point; the other two levels
    give the 90 percent band, and crossed quantiles are put in order rather than returned crossed. Three
    quantiles are not a distribution function, so the arm carries an interval and no distribution.
    """

    name = "quantile-boosting"
    source = (
        "quantile gradient boosting after Wang et al. 2026 (LightGBM there, scikit-learn's quantile loss "
        "here), levels 0.05, 0.5 and 0.95"
    )

    N_ESTIMATORS = 150
    LEARNING_RATE = 0.05
    MAX_DEPTH = 2
    MIN_SAMPLES_LEAF = 5

    def __init__(self) -> None:
        super().__init__()
        self.models: dict[float, object] = {}

    def _build(self):  # pragma: no cover - fit is overridden
        raise NotImplementedError

    def fit(self, blasts: Sequence[Blast]) -> "QuantileBoosting":
        from sklearn.ensemble import GradientBoostingRegressor

        rows = [b for b in blasts if b.x50_m is not None]
        if len(rows) < 10:
            raise ValueError(f"{self.name} needs at least 10 measured blasts, got {len(rows)}")
        columns = list(zip(*[b.features() for b in rows]))
        self.mean = [sum(c) / len(c) for c in columns]
        self.sd = [math.sqrt(sum((v - m) ** 2 for v in c) / len(c)) for c, m in zip(columns, self.mean)]
        X = [self._standardise(b.features()) for b in rows]
        y = [math.log(b.x50_m) for b in rows]  # type: ignore[arg-type]
        self.models = {
            alpha: GradientBoostingRegressor(
                loss="quantile",
                alpha=alpha,
                n_estimators=self.N_ESTIMATORS,
                learning_rate=self.LEARNING_RATE,
                max_depth=self.MAX_DEPTH,
                min_samples_leaf=self.MIN_SAMPLES_LEAF,
                random_state=0,
            ).fit(X, y)
            for alpha in QUANTILE_ALPHAS
        }
        self.model = self.models[0.5]
        return self

    def predict_one(self, blast: Blast) -> Prediction:
        if not self.models:
            return self._abstain(blast, f"{self.name} has not been fitted")
        x = [self._standardise(blast.features())]
        levels = [float(self.models[a].predict(x)[0]) for a in QUANTILE_ALPHAS]  # type: ignore[attr-defined]
        mid = float(self.models[0.5].predict(x)[0])  # type: ignore[attr-defined]
        # crossed levels are put in order, so the band always holds the point: it spans the three levels
        lo, hi = min(levels), max(levels)
        return self._guarded(
            blast,
            math.exp(mid),
            group=assign_group(blast),
            interval_90_m=(math.exp(lo), math.exp(hi)),
            detail={"quantiles_ln": [lo, mid, hi]},
        )


LEARNED_LADDER: dict[str, type[Arm]] = {
    "published-neural-net": PublishedNeuralNetwork,
    "svr": SupportVectorRegression,
    "random-forest": RandomForest,
    "xgboost": GradientBoosting,
    "stacking": StackingEnsemble,
    "gaussian-process": GaussianProcess,
    "quantile-boosting": QuantileBoosting,
}
