# The censored predictive of the shrunk anchor

The three shrunk-anchor arms of 0.8.0 (`shrunk-anchor`, `shrunk-anchor-transfer`, `shrunk-anchor-imputed`, in
`blastfrag/anchored.py`) return a predictive distribution of $\ln x_{50}$ beside their point, at zero and at $k$
revealed blasts: **the censored predictive of the shrunk anchor**, a Student-t distribution with real degrees of
freedom, centred on the point and censored at the in-situ block size. It is the sixth method of this package. No
point prediction of any arm changes; the point is the median of the distribution at every blast.

---

## 1. The method

The anchor's fit already holds the variance components of its own inner leave-one-site-out ([the shrunk anchor](13_shrunk-anchor.md),
section 3): $\tau^2$, the variance between the sites' mean inner held-out log errors (how far a new site's level can
sit from the prediction), and $\sigma^2$, the variance of a blast's error around its site's mean error. With $S$ the
number of training sites and $N$ the number of training rows (the denominator of $\sigma^2$ is $N-S$):

$$
Y \;=\; \min\!\big(c + s\,T_\nu,\; \ln X_B\big),
\qquad
s^2 \;=\; v_k + \frac{\tau^2}{S} + \sigma^2,
\qquad
\nu \;=\; \frac{s^4}{\dfrac{(v_k+\tau^2/S)^2}{S-1} + \dfrac{\sigma^4}{N-S}} ,
$$

with $T_\nu$ a standard Student-t of $\nu$ degrees of freedom (a real number, never rounded) and

$$
v_0=\tau_{\text{site}}^2,\qquad
v_k=\Big(\frac{k}{\sigma^2}+\frac{1}{\tau_{\text{site}}^2}\Big)^{-1}\ (k\ge 1),\qquad
\tau_{\text{site}}^2=\tau^2+\mathbb 1[\text{diameter imputed}]\,\upsilon^2 ,
$$

where $k$ is the number of the site's revealed blasts used by the calibration shift and $\upsilon^2$ the imputation
variance, below. The centre is $c=\ln(\text{point})$ at $k=0$, and $c=\ln(\text{plain point})+\delta_k$ after $k$
revealed blasts, $\delta_k$ being the arm's calibration shift ([the shrunk anchor](13_shrunk-anchor.md), section 4);
this is the uncapped value the engine's calibrated prediction takes before its cap. Its median is
$\min(c,\ln X_B)$, the log of the arm's point, at every $k$: an invariant, tested to $10^{-9}$ at every blast, the
capped ones included.

**Why each term.**

- *$\tau^2$ and $\sigma^2$* are the only measured spreads of the arm: a new mine's level error and a blast's error
  around its mine's level. Both come from held-out predictions of sites the fit left out, so the spread is an
  out-of-site spread.
- *$v_k$* is the posterior variance of the site's level after $k$ blasts, the same normal-normal argument as the shift
  ($\delta_k$ believes the $k$ errors in the proportion $(k/\sigma^2)/(k/\sigma^2+1/\tau^2)$); at $k=0$ it is the prior
  $\tau_{\text{site}}^2$.
- *$\tau^2/S$* is the uncertainty of the arm's own level, estimated from $S$ sites.
- *$\upsilon^2$* is the imputation variance, only for a blast with no hole diameter, neither in the site registry nor printed by the blast. The diameter
  enters only as $\tfrac12\ln D$, one number per site ([the imputed anchor](15_imputed-anchor.md), section 1); over the
  $m$ training sites that publish one, $h_j=\tfrac12\ln D_j$, and $\upsilon^2=\operatorname{var}(h,\,\text{ddof}=1)\,(1+1/m)$,
  the predictive variance of one more site's value; 0 below two sites and 0 for the arms without imputation.
- *The Welch-Satterthwaite $\nu$* gives the sum of two variance estimates, one on $S-1$ and one on $N-S$ degrees of
  freedom, the degrees of freedom of the sum. It depends on $k$ and on whether the diameter is imputed.
- *The censoring* is the physical cap: the size cannot exceed the in-situ block. The probability above $\ln X_B$ is an
  atom at $\ln X_B$ of mass $1-F_\nu\big((\ln X_B-c)/s\big)$, one half where the point itself is capped. The quantile
  function returns $\ln X_B$ above the atom's lower edge, so the 90 percent interval's upper end is at most $X_B$.

**The scoring rule.** The continuous ranked probability score of $\ln x_{50}$ at $y$ is
$\mathrm{CRPS}=2\int_0^1\big(\mathbb 1\{y<q(p)\}-p\big)\big(q(p)-y\big)\,dp$, $q$ the quantile function of $Y$, integrated
on the midpoint grid $p_i=(i+\tfrac12)/2000$ (`CRPS_GRID_N`). It is exact for the atom, because the integrand is taken
on the quantile function. Tested against a Monte Carlo of $10^6$ draws within $2\times10^{-3}$ with and without an
atom, and against the closed form of the uncensored Student-t within $10^{-3}$.

**Numerics.** The package depends on numpy only. The Student-t distribution function is the regularized incomplete
beta function by the continued fraction of Numerical Recipes, its quantile a bisection on it whose steps are Newton
steps where they stay inside the bracket. Both are tested against `scipy.stats.t` (scipy is the oracle of the tests and
is not imported by the package): the distribution function to $10^{-10}$ for $\nu$ from 1 to 200, the quantile to
$10^{-8}$ for $\nu$ from 2 to 200, real $\nu$ included.

**The degrees of freedom were chosen after comparing two rules on this corpus.** With $\nu=S-1$ (the degrees of
freedom of the site spread alone) and with the Welch-Satterthwaite $\nu$ above, on the same draws of revealed blasts
(all 97 blasts; the exploration script of each, run unchanged against this branch):

| Rule | k = 0 CRPS, coverage, width | k = 3 CRPS, coverage, width |
|---|---|---|
| $\nu=S-1$ | 0.247, 0.887, 1.69 | 0.135, 0.959, 1.05 |
| Welch-Satterthwaite | 0.247, 0.887, 1.61 | 0.134, 0.936, 0.94 |

Equal score, coverage nearer the 0.90 level once blasts are revealed and narrower intervals: the second rule was kept.

**The choice decides the first clause of the criterion.** The comparison was run after the criterion of section 2 was
written. At the declared seed the plain-run interval of the first clause is -0.2310 to -0.0003 with $\nu=S-1$, which
reads supported, and -0.2323 to +0.0007 with the Welch-Satterthwaite $\nu$, which reads refuted (section 3); the point
difference is -0.1077 and -0.1079. The rule was kept for its calibration once blasts are revealed, and it turns the
outcome against the method; the published outcome is the refuted one.

## 2. The criterion, and when it was written

`criteria.PREDICTIVE_KILL` (id `anchor-predictive`) was written on 2026-12-13, after the exploration that found the
rule and before its implementation, and says so in its text and in `declared_after_exploration`. It is pinned by
digest (`tests/test_anchor_predictive.py`). Its text, verbatim:

> The censored predictive of the shrunk anchor was found on 2026-12-13 by an exploration of predictive forms for the
> imputed shrunk anchor on this corpus, and this criterion was written after that exploration. Under
> leave-one-site-out over all blasts, the predictive of the imputed shrunk anchor is supported if (1) its mean
> continuous ranked probability score of ln x50 is below, by at least 0.03, that of the comparator, the arm with the
> lowest such score among the arms that answer every blast with a predictive distribution, are fitted on the training
> rows only and are not methods of this package, and the site-resampled 90 percent interval of the difference lies
> below zero both in the plain run and in the twin-excluded run; (2) the pooled coverage of its 90 percent intervals is
> at least 0.85 at zero revealed blasts and at three revealed blasts; and (3) on the blasts with resolvable geometry, at
> three revealed blasts, its mean score is below that of the pooled rock factor under the same draws by at least 0.03.
> It is partial if (1) holds and one of (2) and (3) fails, and refuted otherwise. The interval score against quantile
> boosting is reported beside it and does not decide it.

The comparator is chosen by the rule, never named: the benchmark computes the mean CRPS of every arm of the run that
qualifies and takes the lowest (`extensions["anchor_predictive"]["candidates"]` lists every arm with its score or the
reason it did not qualify). In the default run it is `gaussian-process`. `criteria.evaluate_predictive` applies the
criterion; every benchmark run writes it under `verdict["proposed_methods"]["anchor-predictive"]`.

## 3. Results

The release benchmark (`scripts/benchmark_document.py`, 100 draws, 2,000 site resamples, seed 0, schema
`blastfrag.benchmark/v3.2`), the imputed arm against `gaussian-process`, mean CRPS of $\ln x_{50}$ (lower is better),
the difference with its site-resampled 90 percent interval:

| Run | Blasts | Imputed anchor | `gaussian-process` | Difference, 90% interval |
|---|---|---|---|---|
| Leave-one-site-out | 97 | 0.2466 | 0.3544 | -0.1079 (-0.2323 to +0.0007) |
| Twin-excluded | 97 | 0.2515 | 0.3684 | -0.1168 (-0.2438 to -0.0042) |

Coverage and width of its 90 percent intervals, and the score against the pooled rock factor (the draws are the pooled
rock factor's, median over draws; "all" is every blast with a measured size, "geometry" the 91 with resolvable
geometry):

| Revealed blasts | Coverage, all | Mean log width, all | CRPS, all | CRPS, geometry | Pooled rock factor, geometry: CRPS, coverage, width |
|---|---|---|---|---|---|
| 0 | 0.887 | 1.61 | 0.2466 | 0.2559 | 0.311, 0.912, 2.15 |
| 1 | 0.943 | 1.07 | 0.1559 | 0.1586 | 0.224, 0.902, 1.33 |
| 2 | 0.935 | 0.98 | 0.1421 | 0.1426 | 0.203, 0.904, 1.20 |
| 3 | 0.925 | 0.95 | 0.1354 | 0.1355 | 0.193, 0.906, 1.15 |
| 5 | 0.936 | 0.92 | 0.1271 | 0.1272 | 0.190, 0.913, 1.09 |

Interval score (alpha 0.1, log scale) against `quantile-boosting`, an interval-only arm, reported and not deciding: 2.096
against 3.540, difference -1.443 (-3.513 to +0.083).

**The verdict of the default run is refuted.** The three clauses read: (2) coverage 0.887 at zero and 0.925 at three
revealed blasts, floor 0.85, holds; (3) 0.1355 against 0.1932 for the pooled rock factor, a gain of 0.058 against a
needed 0.03, holds; (1) the point difference of -0.108 is beyond the needed 0.03 and the twin-excluded interval lies
below zero, **but the plain-run interval's upper end is +0.0007, not below zero**. The text says refuted otherwise, and
the criterion was not edited. The upper end sits on the boundary: with the resampling seed varied from 0 to 9 (the
declared seed is 0) the plain-run upper end is -0.0057 to +0.0033 and lies below zero for seven of ten seeds, and the
twin-excluded one is below zero for ten of ten (-0.0109 to -0.0042). The point estimate, -0.108, does not move. With
ten sites the difference to the best learned distribution is large and its interval touches zero.

**Reproduction of the exploration.** The exploration reported, over all 97 blasts at zero revealed blasts, CRPS 0.247,
coverage 0.887, width 1.61 (Welch-Satterthwaite) and 0.354 for `gaussian-process`; the engine measures 0.2466, 0.8866,
1.609 and 0.3544. At three revealed blasts the exploration's draws (numpy `default_rng(1000 k + d)`, 50 draws) gave CRPS
0.134, coverage 0.936, width 0.94 and geometry CRPS 0.135; the engine, on the pooled rock factor's draws, 0.1354, 0.925,
0.95 and 0.1355. Run unchanged against this branch the exploration script reproduces its own table (k = 1, 2, 3, 5:
CRPS 0.165, 0.141, 0.134, 0.125). The difference to the exploration's resampling interval (-0.230 to -0.004) is the
resampling: the engine draws sites with `random.Random(seed).choice`, as `bootstrap_difference_interval` does.

## 4. What it cannot be checked on

A sealed confirmation was declared before it was looked at: Granite-NE (Sui et al. 2025, five blasts, outside the
corpus, 250 mm hole diameter published, Young's modulus below the corpus range), the imputed anchor and the Gaussian
process each fitted on all 97 corpus blasts. **It failed as declared**: the anchor's mean CRPS is not below the Gaussian
process's. Recorded at the exploration with $\nu=S-1$: anchor 0.131, five of five inside the 90 percent interval, mean
log width 1.76; Gaussian process 0.094, five of five, 1.32. The engine, with the Welch-Satterthwaite $\nu$: anchor
0.128, five of five, 1.68; Gaussian process 0.094, five of five, 1.32. One site with Young's modulus outside the
corpus range; reported, and it does not decide the criterion.

## 5. Running it elsewhere

`export_arm` writes the shrunk anchor's portable kind with a `predictive` object, `{"tau2", "sig2", "n_sites",
"n_rows", "imputed_var"}` (`imputed_var` 0.0 for the two arms without imputation), beside every earlier field,
unchanged. `predict_portable_interval(document, blast, site_mean=..., site=...)` returns the 90 percent interval at zero
revealed blasts from the document: the centre is the log of `predict_portable`'s point, the scale and the degrees of
freedom follow section 1, and the upper end is capped at the block size. It reproduces the arm's interval to $10^{-9}$ in
log on every blast of every held-out site, Miami (the imputed diameter, the cap binding) included
(`tests/test_anchor_predictive.py`). After revealed blasts a reader applies $v_k$ of section 1 and the shift.

## 6. Limits

- **It does not cover where the level is wrong.** At zero revealed blasts the coverage over all blasts is 0.887, but
  per site it is 1.0 at every site but two: 0.36 at Mrica and 0.56 at Dongri-Buzurg, the two sites with the largest
  level errors of the transfer form (error shares of 14 and 20 percent). A mine like those is mispriced by the point and
  the interval together.
- **It over-covers once blasts are revealed**: about 0.93 to 0.94 at a 0.90 level, because the shrunk site variance plus
  $\tau^2/S$ is conservative. The intervals are wider than they need to be there.
- **Ten sites, nine with a diameter.** $\tau^2$ is estimated from nine or ten site means; the imputation variance from
  nine diameters.
- **It is sharper where it is right and no better at a mine unlike the corpus**: the sealed confirmation failed, the
  Gaussian process was sharper and its CRPS lower on the five.
- **The criterion's first clause is not met at the declared resampling seed.** See section 3.
