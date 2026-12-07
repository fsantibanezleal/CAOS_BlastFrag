# The site-centred residual learner

`SiteCentredResidual` (`blastfrag/residual.py`, arm `site-centred-residual`, added in 0.5.0) asks one question
of the learned rung: if the learner is only allowed to see what varies inside a mine, does it still add
anything to a pooled rock factor? Every learned arm in [the learned rung](06_learned.md) loses its score at a
new mine, and the reason is visible in its inputs. The Young modulus takes one value per site, so a tree that
splits on it holds a site label, not a rock law. This arm removes that route.

---

## 1. The model

$$
\ln x_{50} \;=\; \underbrace{\hat\theta_j}_{\text{pooled anchor}} \;+\; \underbrace{k(\text{design})}_{\text{Kuznetsov term, }A=1} \;+\; g(\mathbf z),
$$

- $\hat\theta_j$ is the posterior median of the site's $\ln A$ from [the pooled rock factor](09_pooled-rock-factor.md)
  for a training site, and its leave-site-out zero-shot median for a held-out one.
- $k$ is the design term of the pooled arm.
- $g$ is a histogram gradient-boosted regressor (scikit-learn `HistGradientBoostingRegressor`, Friedman 2001,
  doi:10.1214/aos/1013203451) on $\mathbf z$, the six inputs other than the modulus, **each centred on its own
  site's mean design**: $z_{ij} = u_{ij}-\bar u_j$ for $u=(S/B,\,H/B,\,B/D,\,T/B,\,P_f,\,X_B)$.

The held-out site's mean design is its planned design and is known before it is blasted, so centring uses
nothing about its outcomes; a centred input carries no site identifier, because every site is centred to zero.
A single blast of an unseen site is centred on itself, and its correction is $g(\mathbf 0)$.

## 2. Monotone signs, derived

At a fixed hole diameter, which is constant inside a site, the Kuznetsov equation in the ratios of the corpus
reads

$$
x_{50}\;\propto\;P_f^{-19/30}\,(B/D)^{1/2}\,(S/B)^{1/6}\,(H/B)^{1/6}.
$$

The exponents follow from the burden $B$, rock volume per hole $V=BSH$ and charge $Q$ per hole at fixed
diameter $D$ and fixed stemming and charge-length fractions: $x_{50}\propto A\,(V/Q)^{0.8}Q^{1/6}\,
\mathrm{RWS}^{-19/30}$ (Hudaverdi et al. 2010, doi:10.1002/nag.957, Eq. 1), the powder factor is $P_f=Q/V$,
and $Q\propto D^2 H$ at fixed linear charge density. Substituting $V/Q=1/P_f$ and $Q^{1/6}\propto (D^2H)^{1/6}$,
with $D$ fixed, gives the sign of the partial derivative of $\ln x_{50}$ in each ratio. `tests/test_residual.py`
checks the signs by a finite difference of the design term on the shipped blasts.

| Input | Sign in `ln x50` | Constraint passed to scikit-learn |
|---|---|---|
| $S/B$ | positive | 1 |
| $H/B$ | positive | 1 |
| $B/D$ | positive | 1 |
| $T/B$ | none in the equation | 0 (unconstrained) |
| $P_f$ | negative | -1 |
| $X_B$ | none in the equation | 0 (unconstrained) |

so the order is `(S_over_B, H_over_B, B_over_D, T_over_B, Pf_kg_m3, XB_m) -> (1, 1, 1, 0, -1, 0)`. A sign of 0
means unconstrained, which is how scikit-learn spells it. The correction is constrained to the same sign as the
equation so the total response $k+g$ never reverses the equation's direction.

## 3. Choosing the hyperparameters without the held-out site

A grid of 12 settings (depth 2 or 3, l2 regularisation 1, 10 or 100, and two pairs of learning rate and
iterations) is searched by **nested leave-one-site-out inside the training sites**. For each training site the
pooled model and the correction are refitted on the other training sites and the site is predicted as a
held-out one would be, its anchor from the model without it and its inputs centred on its own mean design. The
search table and the error of the correction-free anchor are returned by `fit_summary()` and written into the
benchmark, so a reader sees whether the correction beat doing nothing inside the training sites.

## 4. What it reports

- the selected setting per outer fold (`selection_counts` in the benchmark),
- the partial dependence of $g$ along each input over its training range, the others at their site mean
  (`partial_dependence()`), with the sign of each input,
- the score on both row sets against the best Kuznetsov-family arm on the same blasts, with a site-resampled
  95 percent interval of the difference, and its declared kill criterion ([the kill criteria](11_kill-criteria.md)).

## 5. Measured on the corpus (2026-12-06)

Held out by site over the 91 resolvable blasts, the residual learner scores 0.200 (site-resampled 95 percent interval
-1.14 to 0.58), against 0.352 for the capped Kuznetsov arm, the best of its family on the same blasts: a difference of
-0.152 with interval -0.675 to 0.134. Its 90 percent intervals cover 0.923 of the held-out blasts. Under the random
80/20 protocol its median draw scores 0.648, under the deduplicated protocol 0.749.

Against its declared criterion it is **refuted** on both row sets: it is not 0.05 above the family's best arm and the
interval of the difference includes zero. The finding is that the within-site design response is not learnable from
ten sites with these inputs. Its score sits between the pooled anchor's 0.177 and the capped arm's 0.352, so the
correction adds 0.023 over the anchor it starts from, and the anchor's gap to the published-factor line remains.
## 6. Where it breaks

- Ten sites give a few dozen centred design points per site; a correction that stays near zero is a legitimate
  outcome and the grid includes the settings that produce it.
- Centring removes the site level but not a site-specific slope: if the design effect differs between mines the
  pooled correction averages them.
- The anchor error of a held-out site passes straight into the prediction; the learner cannot repair it.

## 7. Using it on your own blasts

Fit on the corpus, then call `predict` on **all the planned blasts of a site together** so the site mean design
is taken from them; `predict_one` centres a single blast on itself.

## 8. References

- Friedman, J. H. (2001). Greedy function approximation: a gradient boosting machine. doi:10.1214/aos/1013203451
- Hudaverdi, T., Kuzu, C. and Fowell, R. J. (2010). Analysis of blast fragmentation. doi:10.1002/nag.957
