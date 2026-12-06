# The partially pooled rock factor

`PooledRockFactor` (`blastfrag/pooling.py`, arm `pooled-rock-factor`, added in 0.5.0) keeps the Kuznetsov
mean-size equation and changes what is done with its one free constant, the rock factor $A$. Instead of a
single line through the site means ([the transfer rung](07_transfer.md)) it treats the sites as a sample from
a population, shrinks each site toward a line in the Young modulus by as much as the data justify, and returns
a predictive distribution, not a number. It also answers a question the other arms cannot: how many measured
blasts at a new mine are worth having.

---

## 1. The model

Write $k_{ij} = \ln x_{50}^{\mathrm{Kuz}}(\text{design}_{ij};\,A = 1)$ for the Kuznetsov size of blast $i$ at
site $j$ with the rock factor set to one, computed from the reconstructed pattern (Hudaverdi et al. 2010,
doi:10.1002/nag.957, Eq. 1). Because $x_{50}$ is proportional to $A$, the measured size gives a signal that
carries only the rock:

$$
d_{ij} \;=\; \ln x_{50,ij} - k_{ij}.
$$

The hierarchy is

$$
d_{ij} = \theta_j + \varepsilon_{ij},\quad \varepsilon_{ij}\sim\mathcal N(0,\sigma^2),\qquad
\theta_j = a + b\ln E_j + \eta_j,\quad \eta_j\sim\mathcal N(0,\tau^2),
$$

with $E_j$ the site's Young modulus (GPa), $\theta_j = \ln A_j$, $\tau$ the between-site spread that a
modulus does not explain and $\sigma$ the within-site scatter. The priors are declared and fixed:

| Quantity | Prior | Why |
|---|---|---|
| $a$, $b$ | $\mathcal N(0, 10^2)$ | vague on the scale of a log factor, which is of order one |
| $\tau$ | half-normal, scale $s_\tau = 1.0$ | a weakly informative prior for a between-group spread with few groups (Gelman 2006, doi:10.1214/06-BA117A) |
| $\sigma$ | half-normal, scale 0.5 | the within-site scatter of $d$ is far below one on this corpus |

A site with a single resolvable blast still enters: its mean is that blast and its sum of squares is zero.
Sites with fewer than two resolvable blasts are listed in `fit_summary()["thin_sites"]`. The arm needs at least
three sites with resolvable geometry and refuses to fit with fewer. The six Miami blasts publish no hole
diameter, so rock volume and charge mass cannot be resolved; the arm abstains on them with the same reason
mechanism as the other Kuznetsov arms.

## 2. Exact quadrature, not sampling

Every conditional of the model is Gaussian once $(\tau,\sigma)$ is fixed, so only those two numbers need to be
integrated numerically. Two sufficient statistics per site, its mean $\bar d_j$ and its sum of squares
$\mathrm{SS}_j$, give the marginal likelihood of $(\tau,\sigma)$ with $a$, $b$ and every $\theta_j$ integrated
out:

$$
\log p(\mathbf d\mid\tau,\sigma)=\sum_j\Big[-\tfrac{n_j-1}{2}\ln(2\pi\sigma^2)-\tfrac12\ln n_j-\tfrac{\mathrm{SS}_j}{2\sigma^2}\Big]
-\tfrac12\ln|C|-\tfrac12\,\bar{\mathbf d}^\top C^{-1}\bar{\mathbf d}-\tfrac J2\ln 2\pi,
$$

where the site means $\bar{\mathbf d}$ are jointly Gaussian with covariance $C=\mathrm{diag}(v_j)+10^2XX^\top$,
$v_j=\tau^2+\sigma^2/n_j$ and $X_j=(1,\ln E_j)^\top$. The matrix determinant lemma and the Woodbury identity
reduce $C$ to the $2\times2$ matrix $M = I + 10^2\sum_j X_jX_j^\top/v_j$, so nothing larger than $2\times2$ is
factorised per cell:

$$
\ln|C| = \sum_j\ln v_j + \ln|M|,\qquad
\bar{\mathbf d}^\top C^{-1}\bar{\mathbf d}=\sum_j\frac{\bar d_j^2}{v_j} - 10^2\,g^\top M^{-1} g,\quad g=\sum_j\frac{X_j\bar d_j}{v_j}.
$$

The log posterior of $(\tau,\sigma)$ is that marginal plus the two
half-normal log densities and the Jacobian of the log spacing, on an $81\times81$ grid, log-spaced over
$[0.005, 3]$ in both. Cells are normalised, then the cells of smallest mass are dropped while their cumulative
mass stays at or below $10^{-8}$, which leaves a few hundred cells. For each cell the posterior of the line
$(a,b)$ is Gaussian with covariance $(I/10^2+\sum_j X_jX_j^\top/v_j)^{-1}$, and the site effects with the line integrated out have mean
$\Sigma D\bar{\mathbf d}$ and covariance $\Sigma=(I+\Pi D)^{-1}\Pi$, where $\Pi=\tau^2I+10^2XX^\top$ and
$D=\mathrm{diag}(n_j/\sigma^2)$.

The predictive distribution of a blast at a new site with modulus $E$ is therefore exactly a weighted sum of
Gaussians, one per cell:

$$
d_{\mathrm{new}}\;\sim\;\sum_{c} w_c\,\mathcal N\!\big(x^\top m_c,\; x^\top S_c x+\tau_c^2+\sigma_c^2\big),\qquad x=(1,\ln E)^\top,
$$

and the predicted size is $\exp(k+\operatorname{median})$, its 90 percent interval the 5th and 95th percentiles
(by bisection on the mixture distribution function), and the continuous ranked probability score is a closed
form (Gneiting and Raftery 2007, doi:10.1198/016214506000001437). A site with $k$ revealed blasts is just a data
site, so the same machinery gives the distribution after $k$ shots.

The quadrature is exact up to the grid, which is tested three ways in `tests/test_pooling.py`: against brute
force (the full $n\times n$ Gaussian density, and direct conditioning) on a small synthetic case; against
a refined grid; and against a direct numerical integral over $(\tau,\sigma)$. Two full runs give identical
numbers because nothing is random in the fit.

**Why not MCMC.** A sampler would add a dependency, a seed, a warm-up and a convergence diagnostic to answer a
question that has two unknowns after the conditionals are integrated. The grid is deterministic, bounded in
time and testable against a closed form. The tradeoff is recorded in the SDD (`docs/design/SDD.md`, Tradeoffs).

## 3. The k-shot curve

`k_shot_curve` reveals $k\in\{0,1,2,3,5\}$ blasts of each held-out site (100 seeded draws for $k\ge1$; $k=0$
is deterministic) and scores the rest. The comparator is the same equation with the rock factor back-solved
from the revealed blasts alone, with no pooling and no line; at $k=0$ it is the transfer arm. A site with fewer
than $k+1$ resolvable blasts is skipped for that $k$ and listed. The curve is reported per site and pooled, with
the coverage of the 90 percent intervals, the mean log width and the continuous ranked probability score.

## 4. The prior sweep and the predictive check

`prior_sensitivity` repeats the zero-shot score and the three-shot error at $s_\tau\in\{0.25,0.5,1,2\}$, so a
reader sees how much of a result is the prior. `posterior_predictive_check` fits on the other sites and places
each site's observed mean $\bar d_j$ in its leave-site-out predictive mixture, reporting the probability
integral value and whether it falls inside the 90 percent interval (Gelman et al. 1996, Statistica Sinica 6).

## 5. Measured on the corpus (2026-12-06)

Held out by site over the 91 blasts with resolvable geometry (variance explained about the identity line, metres;
two runs byte-identical):

| Revealed blasts k | Pooled score | Back-solved from k | Pooled median site abs log error | Back-solved | Pooled 90% coverage | Blasts scored |
|---|---|---|---|---|---|---|
| 0 | 0.177 | 0.298 (the transfer arm) | 0.324 | 0.308 | 0.912 | 91 |
| 1 | 0.471 | 0.385 | 0.276 | 0.277 | 0.902 | 82 |
| 2 | 0.531 | 0.502 | 0.232 | 0.241 | 0.904 | 73 |
| 3 | 0.575 | 0.567 | 0.230 | 0.235 | 0.906 | 64 |
| 5 | 0.594 | 0.595 | 0.218 | 0.219 | 0.913 | 46 |

Scores at k of 1 and more are medians over 100 seeded draws; the 5th percentile of the pooled score at k = 1 is
-0.243 against -1.160 for the back-solved factor, so pooling mostly removes the bad draws. The prior sweep moves the
coverage from 0.879 (scale 0.25) to 0.934 (scale 2) and the k = 0 score by less than 0.002; the posterior mean of the
between-site spread is 0.38 to 0.49 and of the within-site spread 0.307.

Against its declared criterion the method is **refuted**: coverage 0.912 passes (floor 0.80) and the k = 3 gain over
the transfer arm at k = 0 is 0.078 (needed 0.05), but the k = 0 score of 0.177 is below the floor of 0.278. The
transfer arm's line runs through rock factors recovered from the source paper's published predictions; this model
infers each site's factor from the measured sizes, and those factors follow `ln E` less closely, so its line
transfers worse to a site it has not seen.
## 6. Where it breaks

- With nine sites the between-site spread $\tau$ is weakly identified; the prior sweep shows how far the answer
  moves with it.
- The line in $\ln E$ is a calibration of this package; a rock property the corpus does not record does not
  enter it, and a site whose factor is off the line is absorbed in $\tau$, which widens every interval.
- The Miami blasts carry no hole diameter and are abstained on, not imputed.
- The intervals are for the site's rock factor and the blast scatter; they are not for an error in the
  reconstructed geometry.

## 7. Using it on your own blasts

```python
import blastfrag as bf
arm = bf.PooledRockFactor().fit(bf.load_training_corpus())
prediction = arm.predict_one(blast)          # x50_m, interval_90_m and a distribution on ln x50
```

A blast needs the seven inputs and resolvable absolute geometry (a hole diameter). Passing the blasts you
have already measured at the new site together with the corpus gives that site its own posterior.

## 8. References

- Hudaverdi, T., Kuzu, C. and Fowell, R. J. (2010). Analysis of blast fragmentation. doi:10.1002/nag.957
- Gelman, A. (2006). Prior distributions for variance parameters in hierarchical models. doi:10.1214/06-BA117A
- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction and estimation. doi:10.1198/016214506000001437
- Gelman, A., Meng, X.-L. and Stern, H. (1996). Posterior predictive assessment of model fitness via realized discrepancies. Statistica Sinica 6, 733-760.
