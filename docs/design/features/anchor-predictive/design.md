# Design: the censored predictive of the shrunk anchor

`CensoredStudentT` in `blastfrag/distributions.py`; the predictive of the three shrunk-anchor arms in
`blastfrag/anchored.py`. Specified in a brief before its code (0.8.0, 2026-12-13), after an exploration of
predictive forms for the imputed anchor found the rule, and amended before the build to give the Student-t real
degrees of freedom.

**Hypothesis.** The anchor already holds the variance components of its own inner leave-one-site-out (`tau2`
between the sites' mean errors, `sig2` of a blast around its site's mean error). A Student-t on those, centred at the
log of the point and censored at the log of the in-situ block, gives the package's first predictive distribution for a
mine it has never seen, with every point prediction unchanged as its median, sharper and better scored than the pooled
rock factor and than the best learned distribution.

**Method.** `Y = min(c + scale T, ln XB)`, `T` a standard Student-t of `df` degrees of freedom. At zero revealed
blasts `c` is the log of the arm's point; after `k` revealed blasts it is the log of the plain point plus the
calibration shift. `site_part = v_k + tau2 / S` with `v_k = tau2_site` at `k = 0` and `1 / (k / sig2 + 1 / tau2_site)`
after, `tau2_site = tau2` plus the imputation variance where the diameter is imputed; `scale^2 = site_part + sig2`;
`df = scale^4 / (site_part^2 / (S - 1) + sig2^2 / (N - S))` (Welch-Satterthwaite, `S` the training sites, `N` the
training rows, the denominator of `sig2` being `N - S`). The imputation variance is the variance of the training
sites' `0.5 ln D` times `1 + 1 / m`.

**Numerics.** The Student-t distribution function is the regularized incomplete beta function (the continued fraction
of Numerical Recipes), its quantile a bisection on it with Newton steps where they stay inside the bracket, both in
numpy; scipy is not a dependency and is the oracle of the tests only. The CRPS is the integral
`2 int (1{y < q(p)} - p)(q(p) - y) dp` on the midpoint grid of 2,000 cells; the standard quantiles of the grid are
kept per degrees of freedom.

**Evaluation.** Leave-one-site-out over all blasts, plain and twin-excluded, against the comparator chosen by the
criterion's rule; coverage at zero and at three revealed blasts; three revealed blasts on the blasts with geometry
against the pooled rock factor's own curve under the same draws. The interval score against quantile boosting is
reported and does not decide.

**Kill criterion.** `PREDICTIVE_KILL`, pinned by hash, declared after the exploration and before the code.

**Portable.** The `shrunk-anchor` kind gains `predictive` (`tau2`, `sig2`, `n_sites`, `n_rows`, `imputed_var`) and
`predict_portable_interval` reproduces the zero-blast interval from the document to 1e-9 in log.

**Not in scope.** The Fragmenta app, publication, any change to a point prediction.
