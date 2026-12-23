# The shrunk anchor with an imputed diameter

`ShrunkAnchorImputed` (`blastfrag/anchored.py`, arm `shrunk-anchor-imputed`, added in 0.7.0) is
`shrunk-anchor-transfer` extended to the blasts whose record has no hole diameter. It is the fifth method of this
package and, of the arms fitted on the training rows that answer every blast, the one with the highest score.

---

## 1. One number per site

With the pattern ratios fixed, the Kuznetsov size scales as $B^{1/2}$ and $B=(B/D)\,D$
([the scale-free anchor](14_scale-free-anchor.md), section 1), so

$$
\ln k_1 \;=\; s(B/D,\,S/B,\,H/B,\,T/B,\,P_f) \;+\; \tfrac12 \ln D ,
$$

with $s$ the Kuznetsov size at a rock factor of one and a unit hole diameter (`scale_free_term`). A ratio-only
record lacks exactly one number, the site's $\tfrac12\ln D$. The shrunk anchor reads the real one where it is
published; where it is not, this arm takes the mean over the training sites that publish one,

$$
\widehat{\tfrac12 \ln D} \;=\; \frac{1}{2\,|J_D|}\sum_{j\in J_D} \ln D_j ,
$$

each site weighing one. The published diameter is the registry's value for the site, and otherwise the finite positive
value the blast itself prints in `meta["absolute"]["hole_diameter_mm"]`, so nothing is imputed for a blast that
prints one; a training site whose blasts have several diameters enters with $\exp\overline{\ln D}$. The arm computes
$\ln k_1=s+\widehat{\tfrac12\ln D}$. Everything else is the shrunk anchor's
transfer form ([method](13_shrunk-anchor.md), section 2): the site anchor $a_j=\ln A_j+\overline{\ln k}_j$ with
$\ln A_j$ from the line in $\ln E$, the within-site slopes on $\ln X_B$ and $\ln H/B$, the shrinkage toward the grand
mean by a weight chosen by a nested leave-one-site-out, and the cap at the in-situ block.

Two properties follow from the construction and are tested:

- on every blast with absolute geometry the prediction is that of `shrunk-anchor-transfer` fitted on the same rows
  (the transfer form leaves every training blast without absolute geometry out of its fit, and the imputation acts
  only at prediction, so the fit is identical);
- the imputed diameter is an input statistic of the training sites, never an outcome; the held-out site enters no
  fit.

The scale-free anchor ([method](14_scale-free-anchor.md)) replaced the missing diameter by a constant fitted to the
measured sizes, which also absorbed the bias of the rock-factor line; that constant, fitted on nine sites, is what
cost it on the sites with geometry. This arm keeps the real diameter wherever it exists and imputes only the
missing one.

## 2. Results

Leave-one-site-out, variance explained about the identity line in metres, site-resampled intervals (2,000 draws,
seed 0, 90 percent). The comparator is the best-scoring arm that answers every blast among the arms fitted on the
training rows only that are not methods of this package: `quantile-boosting`.

| Protocol | Blasts | Score | Comparator | Difference, 90% interval |
|---|---|---|---|---|
| Leave-one-site-out | 97 | 0.420 | `quantile-boosting` 0.049 | 0.370 (0.187 to 0.817) |
| Twin-excluded | 97 | 0.370 | `quantile-boosting` -0.137 | 0.508 (0.317 to 0.902) |

Against the scale-free anchor it gains 0.183 over all 97 blasts (interval -0.048 to 0.486) and 0.327 in the
twin-excluded run (0.047 to 0.610). On the 91 blasts with geometry it scores 0.361, the shrunk anchor's score,
because its predictions there are the shrunk anchor's.

On the six Miami blasts every prediction is the in-situ block size: the cap binds, as it does for the scale-free
anchor, and the mean absolute log error is 0.161, the error of predicting the block size. What the arm contributes
on Miami is an answer that the Kuznetsov family could not give and that the cap keeps physical; the learned arms
answer it with mean absolute log errors of 1.238 (`gaussian-process`) to 1.695, `quantile-boosting` 1.361.

## 3. The criterion, and when it was written

`criteria.IMPUTED_KILL` was written on 2026-12-13, after the second exploration that found the arm and before its
implementation, and says so in its text and in `declared_after_exploration`. Supported if (1) the score exceeds the
comparator's (the best arm answering every blast that is not a method of this package) by at least 0.05, (2) the
site-resampled 90 percent interval of the difference lies above zero both in the plain and in the twin-excluded run,
and (3) the score is not below the scale-free anchor's; partial if (1) holds and one of the others fails; refuted
otherwise. It is stricter than the scale-free anchor's criterion in two ways: it asks for the interval in both runs,
and it must not lose to the method of this package it supersedes. `criteria.evaluate_imputed` applies it; every
benchmark run writes it under `verdict["proposed_methods"]["shrunk-anchor-imputed"]` with the comparison under
`extensions["shrunk_anchor_imputed"]`.

**What it does to the scale-free anchor.** The scale-free anchor's declared rule picks as its comparator the best
arm that answers every blast; with this arm in the ladder that is this arm, and the scale-free anchor's verdict in
the default run is the one its unchanged criterion gives against it. Neither criterion was edited to avoid that.

## 4. What it cannot be checked on

The field holdout Granite-NE publishes a 250 mm hole diameter, so this arm equals `shrunk-anchor-transfer` there
(mean absolute log error 0.107, against 0.024 for the Gaussian process). No mine outside the corpus without a
published diameter is held for a confirmation; the search for one is recorded as blocked on data.

## 5. Running it elsewhere

`export_arm` writes the shrunk anchor's portable kind with `imputed_half_ln_d`. A reader computes the site mean of
$\ln k_1$ over the site's blasts, using $s+$`imputed_half_ln_d` for the blasts without geometry, and passes it to
`predict_portable`; the reader reproduces the fitted arm on every site batch of the corpus, Miami included, to a
relative $10^{-12}$ (`tests/test_imputed.py`).

## 6. Limits

- Ten sites, nine with a diameter and nine with a rock factor. The imputed diameter is a corpus mean; a mine whose
  holes are far from it carries half the logarithm of the ratio as a level error (about 0.35 for a factor of two).
- The only blasts it imputes in this corpus are Miami's, and there the cap decides; its gain over the learned arms on
  all 97 blasts comes from the shrunk anchor's skill on the 91 blasts with geometry plus an answer on Miami. It is
  the shrunk anchor made complete, not a new level model.
- The within-site response is the shrunk anchor's, with the same limits: not a causal design response.
