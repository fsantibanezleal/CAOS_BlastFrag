# The scale-free Kuznetsov anchor

`ScaleFreeAnchor` (`blastfrag/scalefree.py`, arm `scale-free-anchor`, added in 0.7.0) is the fourth method of this
package. It closes the gap the shrunk anchor leaves open: the Kuznetsov arms need the hole diameter, Miami publishes
none, and so on those six blasts every Kuznetsov arm abstains and only the learned arms answer, with mean errors of a
factor of 3.4 to 5.4.

---

## 1. The diameter is a site constant

With the pattern ratios $S/B$, $H/B$, $B/D$, $T/B$ and the powder factor $P_f$ fixed, the rock volume per hole and the
charge mass per hole both scale with $B^3$. The Kuznetsov equation with Cunningham's correction (Kuznetsov 1973;
Hudaverdi et al. 2010 Eq. 1) is

$$
x_{50} \;=\; A\,\Big(\frac{V}{Q}\Big)^{0.8} Q^{1/6} \Big(\frac{\mathrm{RWS}}{115}\Big)^{-19/30},
$$

so at fixed ratios $(V/Q)$ is constant and $Q^{1/6}\propto B^{1/2}$: $x_{50}\propto B^{1/2}$. The burden is
$B=(B/D)\,D$, hence

$$
\ln k_1 \;-\; \tfrac12 \ln D \;=\; s(B/D,\,S/B,\,H/B,\,T/B,\,P_f),
$$

where $k_1$ is the Kuznetsov size at a rock factor of one. The function $s$ depends on the ratios and the powder
factor alone; it is `scale_free_term`, evaluated with the engine's own equation on a pattern with a hole diameter of
exactly one metre (`unit_diameter_pattern`, a device to evaluate the ratio-only term and not a reconstruction of any
real pattern). On the 91 blasts with resolvable geometry the identity holds to $8.9\times10^{-16}$ and is pinned by a
test.

The consequence: a ratio-only record lacks a single number, the site's $\tfrac12\ln D$, and that number is a
constant of the site. It can be learned across the training sites instead of invented. The in-situ block size $X_B$
gives a second length scale that needs no diameter.

## 2. The model

For blast $i$ of site $j$ in a batch, with $\mathbf z_i=(\ln X_{B,i},\,\ln (H/B)_i)$ and the rock-factor line
$\ln A=a+b\ln E$ fitted over the training sites that have a published rock factor (site-mean $\ln E$ against $\ln A$):

$$
L^{d}_j \;=\; \overline{\big(a + b\ln E + s\big)}_j + c_d,
\qquad
L^{x}_j \;=\; \overline{\ln X_B}_j + c_x,
$$

$$
\ln \hat x_{50,i} \;=\; w_d\,L^{d}_j + w_x\,L^{x}_j + (1-w_d-w_x)\,\bar m
\;+\; (w_d+w_x)\,\boldsymbol\gamma^\top(\mathbf z_i-\bar{\mathbf z}_j),
\qquad
\hat x_{50,i} \;=\; \min\!\big(e^{\ln \hat x_{50,i}},\,X_{B,i}\big).
$$

- $L^{d}_j$, the **diameter-free level**, is the Kuznetsov level of the site at a unit hole diameter. The constant
  $c_d$ is the mean over the training sites with a published rock factor of each site's mean residual
  $\ln x_{50}-(a+b\ln E+s)$; it absorbs the typical $\tfrac12\ln D$ of the corpus and the bias of the line.
- $L^{x}_j$, the **block level**, is the site's mean in-situ block size plus $c_x$, the mean over training sites of
  each site's mean $\ln x_{50}-\ln X_B$.
- $\bar m$ is the grand mean of the training site means of $\ln x_{50}$ (each site weighs one).
- $\boldsymbol\gamma$ is the within-site fixed-effect response: least squares, no intercept, of the site-centred
  $\ln x_{50}$ on the site-centred $\mathbf z$ over the training blasts. It enters with the weight the two levels
  carry, so a prediction shrunk fully to $\bar m$ carries no within-site term.
- $(w_d,w_x)$ are the only tuned quantities, chosen from the 66 points of the simplex at step 0.1
  ($w_d,w_x\ge0$, $w_d+w_x\le1$) by a leave-one-site-out **inside** the training sites of each fold: each inner
  held-out site's levels come from a fit without it, and the score is the mean absolute log error of the pooled
  inner held-out predictions (lowest wins; ties keep the first point). The held-out site never informs its own
  weights.

The centring and the levels use inputs only. A held-out site's mean design and mean block size are its planned
values, known before it is blasted; no measured size of the target site is read (tested: the prediction is
identical with the measured size absent and set to an arbitrary value, and a spy on `fit` shows the held-out site
in no fit of any fold). The module never reads a hole diameter: the only diameter in it is the unit one, and a test
enforces that.

**The interval.** From the same inner leave-one-site-out at the chosen weights, $\tau^2$ is the variance between sites
of the mean inner held-out error and $\sigma^2$ the pooled variance of a blast around its site's mean error. The 90
percent interval is $\hat x_{50}\,\exp\!\big(\pm1.645\sqrt{\tau^2+\sigma^2}\big)$, the predictive spread of a blast at
a mine the model has not seen.

Fitted on all 97 blasts: $w_d=0.8$, $w_x=0.1$ (the grand mean takes 0.1), $\tau^2=0.2085$, $\sigma^2=0.0496$. Across
the ten outer folds the chosen weights are $(0.8, 0.0)$ on six, $(0.8, 0.1)$ on Miami and Reocin, $(0.8, 0.2)$ on
Dongri-Buzurg and $(0.4, 0.4)$ on Akdaglar: the diameter-free level carries the prediction in nine folds of ten.

## 3. Results

Leave-one-site-out, variance explained about the identity line in metres, site-resampled intervals (2,000 draws,
seed 0, 90 percent), all numbers from the engine's own split. The comparator is the best-scoring arm that answers
every blast among the arms fitted on the training rows only: `quantile-boosting`.

| Protocol | Blasts | Score | Comparator | Difference, 90% interval |
|---|---|---|---|---|
| Leave-one-site-out | 97 | 0.236 | `quantile-boosting` 0.049 | 0.187 (0.048 to 0.480) |
| Twin-excluded | 97 | 0.043 | `quantile-boosting` -0.137 | 0.180 (0.038 to 0.480) |

On the six Miami blasts, which have no absolute geometry, the mean absolute log error is 0.161. The learned arms
score 1.238 (`gaussian-process`) to 1.695 (the published network), `quantile-boosting` 1.361 and the null 1.495.
`published-regression` reaches 0.177 there but is fitted on all 97 blasts, Miami included, so it is in
sample. **The cap does this work, not the levels**: Miami's measured mean size is 0.865 of its in-situ block on
average, the highest ratio of the corpus, every uncapped prediction of the arm lies above the block, and all six
predictions are the block size itself. Predicting the block size for every Miami blast gives the same 0.161. What
the arm adds there is that it answers at all and is capped by construction; the learned arms are not.

**Where it does not win.** On the 91 blasts with resolvable geometry the arm scores 0.159, below
`shrunk-anchor-transfer` (0.361), which reads the real diameter. The method's gain is that it answers every blast;
where the diameter is known, the shrunk anchor is the better predictor. A composition (the transfer anchor where
geometry exists, the scale-free anchor where it does not) scores 0.420 over all 97 blasts in the exploration. The same
score is reached by `shrunk-anchor-imputed` of this release ([method](15_imputed-anchor.md)), which keeps the
transfer anchor and imputes only the missing diameter; on Miami both are capped at the block.

**Interval coverage** at an unseen mine, 90 percent nominal, leave-one-site-out:

| Arm | Coverage | Mean log width |
|---|---|---|
| `scale-free-anchor` | 0.845 | 1.65 |
| `shrunk-anchor-transfer` | 0.835 | 1.50 |
| `shrunk-anchor` | 0.890 | 1.55 |
| `pooled-rock-factor` | 0.912 | 2.15 |
| `quantile-boosting` | 0.711 (Miami 0 of 6) | 1.31 |

**What else was scored, on the same protocol, none dropped** (all 97 blasts, comparator 0.049): the block level
alone ($-0.007$); the diameter-free level alone, shrunk (0.201, interval $-0.012$ to 0.502); the full model without
the cap (0.184) or without the within-site term (0.185, interval $-0.015$ to 0.430); the diameter-free level without
the cap (0.155). On the 91 blasts with geometry, nine variants of the transfer form (stemming, powder factor and
spacing in the response or at the site level, the block level added, the within-site term removed) scored 0.176 to
0.370 against 0.298 and none moved its interval above zero in both the plain and the twin-excluded runs.

## 4. The criterion, and when it was written

`criteria.SCALE_FREE_KILL` (digest `037faf4be7be7d3312e550759edf0c9e72aa8a86caeb57c51801f7e62cfbb0d3`) was written
**after** the exploration that found the method and says so in its text and in `declared_after_exploration`. Under
leave-one-site-out over all blasts it is supported if (1) the score exceeds by at least 0.05 that of the comparator,
(2) the site-resampled 90 percent interval of the difference lies above zero, and (3) on the blasts of the sites
without absolute geometry the mean absolute log error is below the comparator's; partial if (1) holds and one of
(2) and (3) fails; refuted otherwise. `criteria.evaluate_scale_free` applies it, and every benchmark run writes the
outcome under `verdict["proposed_methods"]["scale-free-anchor"]` with the full-corpus fit under
`extensions["scale_free_anchor"]`. The comparator is chosen by rule, not by name: controls (null, oracle), arms
fitted in sample, arms that read a site constant, arms whose router is fitted in sample and arms that abstain on any
blast are excluded (tested with one decoy of each kind).

Against the arms that existed before it, the criterion holds: 0.236 against 0.049, interval above zero, 0.161
against 1.361 on Miami. The default run of 0.7.0 also holds `shrunk-anchor-imputed`, which answers every blast and
is none of the arms the rule excludes, so the rule picks it as the comparator and the verdict there is **refuted**:
0.236 against 0.420. The criterion was not edited; the method is superseded by
[the shrunk anchor with an imputed diameter](15_imputed-anchor.md).

## 5. A sealed confirmation on a mine outside the corpus, and its failure

Before the implementation, a confirmation on Granite-NE (Sui et al. 2025, five blasts, a mine outside the corpus,
no published rock factor, $E=5.6$ GPa, below the corpus range of 9.57 to 60 GPa) was declared in writing: every arm
fitted on all 97 blasts predicts the five, and the confirmation passes if the scale-free anchor's mean absolute log
error is below that of the best learned arm. Result, mean absolute log error (signed mean log error):

| Arm | Granite-NE |
|---|---|
| `scale-free-anchor` | 0.276 (-0.276) |
| `gaussian-process` | 0.024 (-0.013) |
| `kuznetsov-transfer` | 0.105 (-0.067) |
| `shrunk-anchor-transfer` | 0.107 (+0.052) |
| `quantile-boosting` | 0.520 (+0.520) |
| `random-forest` | 0.552 (+0.552) |
| `xgboost` | 0.754 (+0.754) |
| `stacking` | 0.758 (+0.758) |
| `svr-rbf` | 0.809 (-0.809) |

**The confirmation fails as declared.** The arm is below most learned arms and above the Gaussian process and the
two geometry arms, which read the published 250 mm diameter it does not use. Its error is a uniform underprediction:
the rock-factor line is extrapolated below the corpus range of $E$, and the learned constant $c_d$ stands in for a
diameter larger than the corpus typical. It is one site and does not decide the criterion; it is reported because
it was declared.

## 6. Running it elsewhere

`export_arm` writes `kind: "scale-free-anchor"` with the weights, the rock-factor line, $c_d$, $c_x$, $\bar m$,
$\boldsymbol\gamma$, the interval's $\sqrt{\tau^2+\sigma^2}$ and the normal quantile.
`predict_portable(document, blast, site_mean=[mean s, mean ln E, mean ln X_B, mean ln H/B])` returns the size in
metres; it reproduces the fitted arm on every site batch of the corpus, Miami included, to a relative $10^{-12}$
(`tests/test_scalefree.py`), and declines without the four site means.

## 7. Limits

- Ten sites, nine with a published rock factor. The weights are chosen on nine sites at a time; the intervals of the
  gain are wide, and the twin-excluded run drops the score from 0.236 to 0.043 while keeping the difference.
- The constant $c_d$ is a corpus-typical diameter. A mine whose holes are far from the corpus typical carries that
  offset in full, as Granite-NE shows; the arm is for records that lack the diameter, not a replacement for it.
- The within-site response is not a causal design response. The pooled within-site $R^2$ of the arm's predictions is
  0.32, but 0.05 without Miami; the Kuznetsov equation scores $-0.79$ and every learned arm is negative. No
  within-site claim is made.
- The rock-factor line extrapolates outside 9.57 to 60 GPa.
