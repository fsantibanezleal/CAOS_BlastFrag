# Methods

The prediction ladder. Each page derives its models term by term from a primary source, states where
the model fails, and records anything the source did not print.

1. [The classical rung](methods/01_classical.md), the mean-size equation and the uniformity index.
2. [Distributions](methods/02_distributions.md), Rosin-Rammler, Swebrec and the crush-zone
   composition: shapes around the classical mean size that no held dataset validates.
3. [The rock factor](methods/03_rock-factor.md), three published schemes that disagree, and a fourth
   recovered from the data.
4. [The statistical rung](methods/04_statistical.md), the group router and the two published
   regressions.
5. [The protocol-sensitivity benchmark](methods/05_protocol-sensitivity.md), **start here**: the
   result the package exists to produce.
6. [The learned rung](methods/06_learned.md), the published network reproduced, and what happened.
7. [The transfer rung](methods/07_transfer.md), the classical equation with a rock factor that uses
   nothing from the target site.
8. [Diagnostics](methods/08_diagnostics.md), the outlier screen and two views of feature importance.
9. [The partially pooled rock factor](methods/09_pooled-rock-factor.md), a method of this package: the rock
   factor of each site pooled toward a line in Young's modulus, exact inference, and how many measured blasts
   calibrate a new mine.
10. [The site-centred residual learner](methods/10_site-centred-residual.md), a method of this package: a monotone
    correction of the design response on inputs centred within each site.
11. [The kill criteria](methods/11_kill-criteria.md) of the two methods, declared as data before the run.
12. [Interval arms](methods/12_interval-arms.md), Gaussian process regression and quantile gradient boosting.
13. [The shrunk Kuznetsov anchor](methods/13_shrunk-anchor.md), a method of this package: the Kuznetsov level of
    the site, a within-site response, shrinkage chosen by a nested leave-one-site-out.
14. [The scale-free Kuznetsov anchor](methods/14_scale-free-anchor.md), a method of this package: the hole diameter
    is a site constant, so the Kuznetsov level is taken at a unit diameter and the constant is learned; it answers
    every blast, the sites without a published diameter included. Superseded in the same release by 15.
15. [The shrunk anchor with an imputed diameter](methods/15_imputed-anchor.md), a method of this package: the
    shrunk anchor where the diameter is published, the training mean of the published diameters where it is not;
    of the arms fitted on the training rows that answer every blast, it scores highest.
16. [The censored predictive of the shrunk anchor](methods/16_anchor-predictive.md), a method of this package: a
    Student-t of real degrees of freedom on the anchor's own variance components, censored at the in-situ block,
    centred on each point; the first predictive distribution of the package for a mine it has never seen.
17. [The fragment size-energy fan model](methods/17_fan-energy-model.md), a published model of Sanchidrian and Ouchterlony
    2023 (three variants, parameters as printed): the size at every percentage passing from geometry, rock and energy;
    it abstains without its inputs, so it answers no blast of the corpus.
18. [The xP-frag model](methods/18_xp-frag-model.md), a published model of Sanchidrian and Ouchterlony 2017 (the
    P-functions of its Table 8, P a fraction, the total powder factor): the size at every fraction passing; fitted
    without El Aljibe; it abstains without its inputs, so it answers no blast of the corpus.
19. [The fines-counted external sites and the report of the two published sieve-fitted models](methods/19_fines-counted-sites.md):
    32 openly licensed blasts of five sites whose fines were counted (package data, pinned by digest), and
    `sieved_report()`, which runs the size-energy fan model (2023) and xP-frag on the corpus and on them, with the
    fit flag of each site.
20. [The benchmark arms on the fines-counted external sites](methods/20_external-report.md): `external_report()`, every
    arm fitted on the corpus and scored on the 32 external blasts with the printed hole diameter and without it, and
    after 1 to 3 of a site's blasts are measured; a description of five sites, not a test of any method.
21. [The mine hypotheses](methods/21_mine-hypotheses.md), a method of this package: the next blast of a mine from the few it has
    measured, with an interval that depends on how alike they came out; learned from 139 sites. A declared test on 37 unseen sites
    supports the stated uncertainty and refutes a better point than the mean of the measured blasts.
22. [The share of the pile passing one size](methods/22_share-passing-one-size.md), a method of this package: the same, for a mine
    that measures only the percent over its crusher's or its loader's size. A declared test on 20 unseen mines supports the predicted share
    against both usual practices and refutes the interval as it was tested.
23. [The whole size curve of the next blast](methods/23_whole-size-curve.md), a method of this package: any percent from 10 to 90 of the next pile, with its uncertainty,
    for a mine that measured one to three curves. A declared test on 19 unseen mines supports the distribution against three usual practices, at its coarse end and, narrowly and not with papers resampled, over the curve; it does not
    support a closer size. A fourth practice scored afterwards is level with it at those mines.

## The ladder at a glance

Held out by site: variance explained about the identity line under leave-one-site-out, over every
blast, with the site-resampled 95 percent interval. Random: the median of 100 random 80/20 draws.

| Rung | Tier | Fitted on | Random | Held out by site |
|---|---|---|---|---|
| null, predict the training mean | control | training rows | -0.036 | -0.216 (-1.28 to -0.15) |
| oracle, return the measurement | control | the measurement | 1.000 | 1.000 |
| classical mean size, site factor | classical | a factor recovered from the site's own published predictions | 0.303 | 0.311 (-0.96 to 0.70) |
| classical mean size, transfer factor | classical | training sites only | 0.312 | 0.298 (-1.10 to 0.72) |
| Rosin-Rammler, Swebrec, crush zone | classical, semi-mechanistic | as the classical mean size | shape only | shape only |
| rock-factor schemes | classical | published ratings | an input | an input |
| group router | statistical | all 97 blasts, by its source | routes | exact on all 109 labelled blasts |
| published regression | statistical | **all 97 blasts, by its source (in sample)** | 0.805 | 0.802, in sample |
| refitted regression | statistical | training rows | 0.686 | -4.075 (-19.48 to 0.02) |
| published neural network | learned | training rows | 0.362 | -0.626 (-3.35 to 0.01) |
| support vector, radial and polynomial | learned | training rows | 0.665, 0.395 | -0.387, -4.546 |
| random forest | learned | training rows | 0.749 | -0.231 (-2.78 to 0.38) |
| gradient boosting | learned | training rows | 0.704 | -0.034 (-2.23 to 0.42) |
| stacking ensemble | learned | training rows | 0.703 | -0.035 (-2.25 to 0.42) |
| Gaussian process regression | learned | training rows | 0.626 | -0.026 (-0.87 to 0.17) |
| quantile gradient boosting, median | learned | training rows | 0.728 | 0.049 (-1.45 to 0.49) |
| partially pooled rock factor, no blast of the site | this package | training sites only | 0.622 | 0.177 (-1.18 to 0.56) |
| site-centred residual learner | this package | training sites only | 0.648 | 0.200 (-1.14 to 0.58) |

Apart from the in-sample regression, no interval excludes zero: ten sites do not separate any of these
arms from predicting the corpus mean, or from each other. The two methods of this package are refuted by
their declared criteria (2026-12-06); the pooled rock factor's intervals are calibrated (coverage 0.912) and
its k-shot curve is in [its page](methods/09_pooled-rock-factor.md).

The table predates the methods of 0.6.0 and 0.7.0, whose scores are reported on their pages with 90 percent
intervals of the difference to a comparator: the shrunk anchor ([13](methods/13_shrunk-anchor.md)), the scale-free
anchor ([14](methods/14_scale-free-anchor.md), 0.236 over all 97 blasts) and the shrunk anchor with an imputed
diameter ([15](methods/15_imputed-anchor.md), 0.420 over all 97 blasts, interval of the difference to
`quantile-boosting` 0.187 to 0.817).

## Not implemented, and why

A 2025 hybrid combining a convolutional network, a least-squares support-vector machine and a
Newton-Raphson-based optimiser reports strong numbers on a superset of this corpus. It is **not**
reproduced here: the optimiser's update rule is not transcribable with confidence from the copy held
for this work, and a hand-rolled approximation shipped under that name would be a fabricated method.
It appears in the documentation as prior art with its published figures, attributed.

There is no discrete-element, grain-based or hybrid stress blasting model here either. Those are
mechanistic simulations with no engine, no licence and no reference output available for this work,
and a cheap substitute under one of those names would be worse than their absence.
