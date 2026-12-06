# The two published interval methods: Gaussian process and quantile boosting

Two published ways of putting an interval on a fragmentation prediction are implemented so that the pooled
rock factor is compared with them on the same protocols, under the same coverage statistic.

## Gaussian process (`gaussian-process`)

Gao et al. 2018 (doi:10.1007/s00366-017-0544-8) compare five kernels on blast fragmentation. This arm fits a
Gaussian process on the seven standardised inputs with a log target and chooses among the same five kernels
(radial basis, Matern 3/2, Matern 5/2, rational quadratic, and a dot product with white noise) by
**cross-validation grouped by site inside the training rows**, scored by the held-out mean log predictive
density, so a held-out site never takes part in the choice. With kernel $k=c\,k_0+\sigma_n^2\delta$, the
predictive mean of $\ln x_{50}$ at $\mathbf x$ is $\mu=\mathbf k_*^\top\boldsymbol\alpha$ (rescaled by the
normalised target's standard deviation), with $\boldsymbol\alpha=(K+\sigma_n^2I)^{-1}\mathbf y$, and the
predictive variance includes the noise, so the interval is for a new blast. The point is the median
$\exp(\mu)$. The split the source used is not stated on the pages held for this work; this arm does not claim
to reproduce its numbers.

## Quantile boosting (`quantile-boosting`)

Wang et al. 2026 (China Safety Science Journal 36(2), 163-171) build prediction intervals for fragmentation with
quantile LightGBM. This engine uses scikit-learn's `GradientBoostingRegressor(loss="quantile")` (Koenker and
Bassett 1978, doi:10.2307/1913643, for the loss) instead, so no dependency is added, at levels 0.05, 0.5 and
0.95 with a fixed small model (150 trees of depth 2, learning rate 0.05). The median is the point; the outer
levels, put in order if crossed, are the 90 percent interval. Three quantiles are not a distribution function,
so this arm carries an interval and no distribution, and it has no continuous ranked probability score.

## Reported on every protocol

Both arms report the coverage of their 90 percent interval and the mean log width on random-8020,
dedup-random and leave-one-site-out, next to the pooled rock factor.

## References

- Gao, W. et al. (2018). doi:10.1007/s00366-017-0544-8
- Koenker, R. and Bassett, G. (1978). Regression quantiles. doi:10.2307/1913643
- Wang et al. (2026). China Safety Science Journal 36(2), 163-171.
