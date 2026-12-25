# blastfrag

[![CI](https://github.com/fsantibanezleal/CAOS_BlastFrag/actions/workflows/ci.yml/badge.svg)](https://github.com/fsantibanezleal/CAOS_BlastFrag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Blast-fragmentation prediction from a bench pattern. The published ladder from the 1973 classical
mean-size equation to the 2025 stacking ensemble, scored on real measured blasts under three split
protocols, with the statistic named (variance explained, not squared correlation).

```bash
pip install blastfrag
```

## Why this exists

Predicting the mean fragment size of a muckpile from a drill-and-blast design matters downstream:
Hudaverdi, Kulatilake and Kuzu 2010 (`doi:10.1002/nag.957`) write that blasting has a significant
impact on loading, crushing and grinding, and that a suitable size distribution raises crusher and
mill throughput and lowers comminution energy. The literature offers one widely used closed-form model
and, since 2012, a series of learned ones fitted to the same 97-blast corpus. Working through it
against that corpus turns up things a formula collection would hide.

**How a model is scored decides what it appears to do.** On random 80/20 splits of the corpus, the
learned arms explain a median 0.66 to 0.75 of the variance over 100 draws. With each of the ten
campaigns held out in turn, every one of them loses between 0.74 and 4.94 of that, and the best lands
within a few hundredths of zero. The 2025 headline of 0.943 sits above every one of 100 reproductions
of its own protocol.

**Ten sites cannot separate the survivors.** The classical mean-size equation scores about 0.30 under
every protocol, whether its rock factor comes from the site itself or is predicted from Young's
modulus over the other sites. Site-resampled intervals put it, and every learned arm, across zero.
Whether the learned tier meets the declared criterion depends on whether one six-blast campaign is
scored.

**The classical equation predicts fragments larger than the blocks they come from.** It does not read
the in-situ block size, and on three Reocin blasts it predicts a mean size above it, while no measured
mean size anywhere exceeds its block. Capping it at the block, a declared choice of this package rather
than a published relation, lifts its held-out score from 0.311 to 0.352; the interval still spans zero.

**The published network's width is not where its own procedure lands.** Reproduced, the source's
selection on its hold-out picks 8 and 11 hidden units, not the published 9 and 7, and held out by site
no width from 6 to 15 explains any variance.

**The classical model, as published, barely beats a constant.** On the published twelve-blast
hold-out it explains 0.232 of the variance about the identity line, and its root-mean-square error of
0.1279 m improves on predicting the training mean by 13 percent. The figure usually quoted for it,
0.57, is a squared correlation, a different quantity.

**The corpus is dimensionless, so the classical model could not run on it at all.** It needs rock
volume and charge mass per hole and the published table has only ratios. The source's own prose gives
a hole diameter for eight of its ten sites, which closes the system, and the reconstruction is
asserted against fifteen dimensional constraints the same prose states.

**The rock factors both source papers say they estimated were never printed.** Back-solving them from
the published predictions recovers values that are near constant within each site and ordered by rock
stiffness.

## What it does

```python
import blastfrag as bf

train = bf.load_training_corpus()          # 97 real bench blasts, ten sites
holdout = bf.load_holdout(protocol="2012") # the published validation set, leakage flagged

pattern = bf.reconstruct_pattern(train[0])
pattern.rock_volume_m3, pattern.charge_mass_kg
```

Loading the training corpus runs a two-part integrity gate. The first part reproduces the source
paper's own descriptive statistics from the shipped rows; the second compares a content digest
against a pinned value. The first says the file still is the published table, the second says it has
not moved since it was corrected.

That gate found five transcription defects in the corpus as it was first assembled, two of them on
the regression target.

## Refusing rather than guessing

A model that needs a rock volume cannot run on a site whose scale is unpublished. One of the ten
sites is in exactly that position, and its six rows are the geometry negative control:

```python
miami = [b for b in train if b.site == "Miami"][0]
bf.reconstruct_pattern(miami)   # raises GeometryUnavailable, with the reason
```

Abstention is a first-class result throughout: a `Prediction` carries either a value or a reason, and
never a number that was filled in to avoid a hole.

## Naming the statistic

Two different quantities are called `R2` in this literature and they differ by a factor of two and a
half on the same twelve blasts. Every figure this package returns carries the name of what it is, and
a null model that predicts the training mean runs beside every other arm.

## Datasets

| Set | Rows | Source |
|---|---|---|
| training corpus | 97 | Hudaverdi, Kulatilake and Kuzu 2010, `doi:10.1002/nag.957`, Tables I and II |
| published hold-out | 14 | the union of the 2010 Table VIII and the 2012 Tables 4 and 5, `doi:10.1007/s10706-012-9496-3` |
| field hold-out | 5 | Sui, Zhou, Zhao, Yang and Zou 2025, `doi:10.3390/app15031254`, CC BY 4.0 |
| fines-counted external sites | 32 | five sites of Ouchterlony, Sanchidrian and Moser 2017, Segarra et al. 2018 and Sanchidrian et al. 2022, CC BY 4.0 (`load_fines_counted_sites()`, [method](docs/methods/19_fines-counted-sites.md)) |

Numeric values are experimental facts reused with citation. The source PDFs are not redistributed.

The field hold-out is an extrapolation by construction: its Young modulus of 5.6 GPa sits below the
corpus minimum of 9.57 GPa, on the feature two independent 2025 studies both rank most important.
Predictions on it are stamped.

## The benchmark

```python
result = bf.run_benchmark(train, bf.default_arms(), n_repeats=100, n_boot=2000)
print(result.verdict["outcome"])
```

Random protocols are repeated and reported by their spread; leave-one-site-out is pooled and scored
on every blast and on the blasts with resolvable geometry, each with a site-resampled interval; every
score is also reported on the rows every size-predicting arm answered; every arm declares what it was
fitted on, and arms fitted on the corpus itself are reported apart from the arms that transfer. See
[the protocol-sensitivity benchmark](docs/methods/05_protocol-sensitivity.md).
`bf.network_width_sweep(train, holdout)` sweeps the published network's hidden width under the
source's protocol and held out by site ([the learned rung](docs/methods/06_learned.md), section 2.5).

Pin BLAS to one thread for these runs (`OPENBLAS_NUM_THREADS=1`, likewise `OMP_` and `MKL_`). The
network's matrices are tiny, and on a loaded machine a multi-threaded BLAS spends its time spinning:
one fit at width 15 took more than six minutes against 1.9 s on one thread (2026-10-05). With the four arms of 0.5.0 and their extensions the
default benchmark took 1,506 s of processor time on one thread (25 minutes; 2026-12-06) and, with every arm of
0.8.0 and its extensions, 1,782 s (30 minutes; 2026-12-13); the width sweep about two.

## The next blast of a mine, with its uncertainty (0.12.0)

```python
model = bf.MineHypotheses()
shot = [bf.blast_from_dimensions(str(i), burden_m=3, spacing_m=3.5, bench_height_m=10, powder_factor_kg_m3=q, x50_m=x)
        for i, (q, x) in enumerate([(0.50, 0.30), (0.55, 0.29), (0.50, 0.31)])]
plan = bf.blast_from_dimensions("next", burden_m=3, spacing_m=3.5, bench_height_m=10, powder_factor_kg_m3=0.60)
p = model.predict([plan], measured=shot, deposit="carbonate", country="Turkey")[0]
p.x50_m, p.interval_90_m
```

`MineHypotheses` holds 450 hypotheses of how a mine behaves (how far its level sits, how strongly its sizes answer to the
design, what like designs share, how much single blasts scatter), weighed by 1,058 blasts of 139 sites and weighed again by the
blasts the mine has measured. Three sizes that agree give a narrow interval, three that differ a wide one. A test declared
before scoring, on 37 sites no training data contained, supports the uncertainty it states after one to three measured blasts
(lower CRPS than a normal at the mean of the measured blasts or at the back-solved rock factor; its 90 percent intervals
held 88.5 percent of the blasts). **The same test refutes a better point** than the mean of the measured blasts: use it for the
interval. Most of the gain comes from what the other mines teach; weighing the hypotheses again after one to three blasts does not
improve the average score, and after five or more it brings a small gain. See [the method page](docs/methods/21_mine-hypotheses.md) and [the sources of its
prior](docs/data/04_mine-hypotheses-sources.md).

## A mine that measures only the share passing one size (0.13.0)

```python
shot = [(bf.blast_from_dimensions(str(i), burden_m=3, spacing_m=3.5, bench_height_m=6, powder_factor_kg_m3=q), share)
        for i, (q, share) in enumerate([(0.30, 0.78), (0.33, 0.84)])]
plan = bf.blast_from_dimensions("next", burden_m=3, spacing_m=3.5, bench_height_m=6, powder_factor_kg_m3=0.40)
p = bf.predict_passing([plan], shot, size_m=0.60, deposit="crystalline", country="Indonesia")[0]
p.passing, p.interval_90, p.chance_of_at_least(0.80)
```

Many mines report only the percent of the pile over the size their crusher or loader takes. `predict_passing` reads that number at the
measured blasts and predicts it for the next one. A test declared before scoring, on 20 mines the released prior had not seen, supports the predicted
share after one to three measured blasts: 1.6 points closer than the mean of the measured shares and 0.7 points closer than a rock factor solved
from them. **The same test refuted the interval**, which held 73.5 percent of the blasts; the one that ships is wider and no declared test covers it. 18 of the 20
mines are in Indonesia. See [the method page](docs/methods/22_share-passing-one-size.md).

## A mine that measures the whole size curve (0.14.0)

```python
pattern = dict(burden_m=5, spacing_m=5.8, bench_height_m=10)
shot = [bf.blast_from_dimensions(str(q), powder_factor_kg_m3=q, **pattern) for q in (0.62, 0.70)]
curves = [{0.2: 0.16, 0.5: 0.41, 0.8: 0.82}, {0.2: 0.13, 0.5: 0.36, 0.8: 0.70}]     # share passing: size in metres
plan = bf.blast_from_dimensions("next", powder_factor_kg_m3=0.80, **pattern)
p = bf.predict_curve([plan], list(zip(shot, curves)), deposit="crystalline", country="Ghana")[0]
p.size_m(0.8), p.interval_90_m(0.8), p.chance(0.8, 0.80)
```

A crusher asks for the 80 or 90 percent size, not for the mean. `predict_curve` reads the curves a mine has measured and gives any percent from 10 to 90 of the next pile, with its interval and the chance of meeting a size. A test declared
before scoring, on 19 mines nothing here had learned from, supports that distribution after one to three curves, against the mean of the measured curves and two rock factors
solved from them: clearly at 80 and 90 percent, narrowly over the whole curve, where it is better at 12 of the 19 mines and the support does not hold with papers resampled in place of mines. Its 90 percent interval held 84 percent of the blasts, and all 19 mines
measure with photographs. **The test does not support that the size itself is closer**, and a fourth practice scored after it, that rock factor with the mean measured shape, is level with the method at those mines. See
[the method page](docs/methods/23_whole-size-curve.md). `blasts_from_partial_dimensions` builds the blasts of a mine whose burden, spacing or bench height nobody wrote down.

## The benchmark arms on the external sites (0.11.0)

`bf.external_report()` scores every arm of the benchmark, fitted on the corpus alone, on the 32 blasts of the five
external sites below, with the hole diameter printed or withheld and before and after 1 to 3 blasts of a site are
measured. With no measured blast the shrunk anchor is 2.3 to 2.5 times too coarse at four of the five sites and 1.4
times too fine at the fifth; one measured blast brings its mean absolute log error from 0.754 to 0.279. The report
describes five sites and tests no method: see [the method page](docs/methods/20_external-report.md).

An arm that needs a hole diameter reads it from the site registry and, where the registry has none, from the blast's own
`meta["absolute"]["hole_diameter_mm"]`.

## Fines-counted external sites (0.10.0)

`bf.load_fines_counted_sites()` returns 32 blasts of five quarries whose fragment size was counted (sieving, or sieving
of the fines combined with image analysis above 120 mm), with the inputs the two published sieve-fitted models read and a
flag for whether each model was fitted on that site. `bf.sieved_report()` scores both models and the corpus-mean null on
them and reports their coverage of the corpus (none). See [the method page](docs/methods/19_fines-counted-sites.md).

## Two published models for sieved blasts (0.9.0)

**`fan-energy-2023`** ([method](docs/methods/17_fan-energy-model.md)) and **`xp-frag-2017`**
([method](docs/methods/18_xp-frag-model.md)) are the two models Sanchidrian and Ouchterlony fitted on sieved full-scale
blasts (186 and 169 of them), with their printed parameters, not refitted. They need inputs the 97-blast corpus does not
print (P-wave velocity, in-row delay, joint spacing and orientation, compressive strength, explosive energy, absolute
geometry), carried in `Blast.meta`; without them they abstain and name what is missing, so they are not in the default
benchmark. They return x50 and the whole size curve from one formula per percentage passing, with no assumed
distribution shape.

## The censored predictive of the shrunk anchor (0.8.0)

The three shrunk-anchor arms now return a predictive distribution of ln x50 beside their point, at zero and at k
revealed blasts ([method](docs/methods/16_anchor-predictive.md)): a Student-t distribution with real degrees of freedom
(Welch-Satterthwaite) on the arm's own variance components, centred on the point, censored at the in-situ block size, so
the point is its median at every blast and no point prediction changed. `Prediction.interval_90_m` and
`Prediction.distribution` (`blastfrag.CensoredStudentT`, numpy only) carry it; the portable document of the arm gains a
`predictive` object and `predict_portable_interval` reproduces the zero-blast interval from it. Mean continuous ranked
probability score (CRPS) of ln x50, held out by site over all 97 blasts, against the arm of lowest score among those that
answer every blast with a distribution and are not methods of this package (`gaussian-process`):

| Run | Imputed anchor | `gaussian-process` | Difference, 90% site interval |
|---|---|---|---|
| Leave-one-site-out | 0.247 | 0.354 | -0.108 (-0.232 to +0.001) |
| Twin-excluded | 0.252 | 0.368 | -0.117 (-0.244 to -0.004) |

| Revealed blasts | 0 | 1 | 2 | 3 | 5 |
|---|---|---|---|---|---|
| Coverage of the 90% interval, all blasts | 0.887 | 0.943 | 0.935 | 0.925 | 0.936 |
| CRPS, 91 blasts with geometry | 0.256 | 0.159 | 0.143 | 0.136 | 0.127 |
| CRPS of the pooled rock factor, same draws | 0.311 | 0.224 | 0.203 | 0.193 | 0.190 |

**Its declared criterion (`PREDICTIVE_KILL`, written after the exploration that found the rule) is refuted in the
default run:** the coverage floor (0.85 at zero and at three blasts) and the gain over the pooled rock factor at three
blasts (0.058 against 0.03) hold, and the twin-excluded interval lies below zero, but the plain-run interval's upper
end is +0.0007 at the declared resampling seed (below zero for seven of ten seeds). The criterion was not edited. The
sealed confirmation on Granite-NE failed as declared (anchor CRPS 0.128, Gaussian process 0.094, five of five inside
both). Limits: 0.36 coverage at Mrica and 0.56 at Dongri-Buzurg at zero blasts, and over-coverage (about 0.93 to 0.94)
once blasts are revealed. The benchmark schema moves to `blastfrag.benchmark/v3.2` (additive: the anchor arms carry
distribution scores, `extensions["anchor_predictive"]` and `verdict["proposed_methods"]["anchor-predictive"]` are new).

## The shrunk anchor with an imputed diameter (0.7.0)

**`shrunk-anchor-imputed`** ([method](docs/methods/15_imputed-anchor.md)) is the shrunk Kuznetsov anchor made
complete. The hole diameter enters the Kuznetsov size only as half its logarithm, one number per site, so a record
without a diameter lacks exactly that number; the arm takes the mean over the training sites that publish one and
otherwise is `shrunk-anchor-transfer`, whose predictions it equals on every blast with geometry. Held out by site:

| Protocol | Blasts | Score | Comparator | Difference, 90% site interval | Verdict |
|---|---|---|---|---|---|
| Leave-one-site-out | 97 | 0.420 | `quantile-boosting` 0.049 | 0.370 (0.187 to 0.817) | supported |
| Twin-excluded | 97 | 0.370 | `quantile-boosting` -0.137 | 0.508 (0.317 to 0.902) | |

It scores 0.183 above the scale-free anchor over all blasts (interval -0.048 to 0.486) and 0.327 in the
twin-excluded run (0.047 to 0.610). On Miami, the one site without a diameter, its six answers are the in-situ block
size (the cap binds), mean absolute log error 0.161. Its criterion was written after the exploration that found it
and before the implementation; it asks for the interval above zero in both runs and for a score not below the
scale-free anchor's. No mine outside the corpus without a published diameter is held to confirm it on.

## The scale-free Kuznetsov anchor (0.7.0)

**`scale-free-anchor`** ([method](docs/methods/14_scale-free-anchor.md)) answers the blasts the Kuznetsov arms cannot:
those whose record has no hole diameter. With the pattern ratios fixed, the Kuznetsov size scales as the square root
of the burden, and the burden is the ratio B/D times the diameter, so the diameter enters only as a constant of the
site. The arm takes the Kuznetsov level at a unit diameter, learns the constant over the training sites, adds the
in-situ block size as a second length scale, and shrinks both toward the mean of the site means with weights chosen
by a nested leave-one-site-out. It never reads or assumes a diameter. Held out by site over all 97 blasts:

| Protocol | Score | Comparator | Difference, 90% site interval |
|---|---|---|---|
| Leave-one-site-out | 0.236 | `quantile-boosting` 0.049 | 0.187 (0.048 to 0.480) |
| Twin-excluded | 0.043 | `quantile-boosting` -0.137 | 0.180 (0.038 to 0.480) |

Against those comparators its criterion holds. In the default run of 0.7.0 its unchanged rule picks
`shrunk-anchor-imputed`, which also answers every blast, and the verdict is refuted (0.236 against 0.420): the
method is superseded in the same release.

On the six Miami blasts, which have no absolute geometry, its mean absolute log error is 0.161 against 1.24 to 1.70
for the learned arms. That is the cap at the in-situ block: all six predictions are the block size, and predicting
the block size gives the same 0.161; the learned arms are not capped. Its 90 percent intervals cover 0.845 of the blasts held out by site. Where the diameter is
known it is the weaker predictor (0.159 against 0.361 for `shrunk-anchor-transfer` over the 91 blasts with geometry).
A confirmation on Granite-NE, a mine outside the corpus, was declared before the implementation and failed: 0.276
mean absolute log error against 0.024 for the Gaussian process. The criterion was written after the exploration
that found the method, and says so.

## The shrunk Kuznetsov anchor (0.6.0)

**`shrunk-anchor`** and **`shrunk-anchor-transfer`** ([method](docs/methods/13_shrunk-anchor.md)) keep what the
Kuznetsov equation gets right, the level of a site, and replace what it gets wrong, the direction inside one: the
rock factor and the mean design term set the site's level, within-site slopes on ln XB and ln H/B set the
response, and the result is shrunk toward the mean of the site means by a weight chosen by a nested
leave-one-site-out on the log error, then capped at the in-situ block. Held out by site over the 91 blasts with geometry:

| Arm | Score | Comparator | Difference, 90% site interval | Verdict |
|---|---|---|---|---|
| `shrunk-anchor` | 0.481 | `kuznetsov-capped` 0.352 | 0.129 (0.030 to 0.332) | supported |
| `shrunk-anchor-transfer` | 0.361 | `kuznetsov-transfer` 0.298 | 0.063 (-0.094 to 0.466) | partial |

The criterion was written after the exploration that found the method, and says so. With the Reocin twin removed
from training when the other is held out, the published-factor form keeps its gain (0.452 against 0.352) and the
transfer form a small one (0.306 against 0.284).

A new mine that has measured a few blasts calibrates the anchor with them (`predict(blasts, revealed=...)`, an
empirical-Bayes shift of the site's level). On the pooled rock factor's k-shot protocol, same draws, the median
site's log error with three blasts revealed is 0.192, against 0.235 for the rock factor back-solved from those
blasts and 0.230 for the pooled rock factor; it is lower than both at every count from one to five.

## Two methods of 0.5.0, and two published interval methods

0.5.0 adds two methods that attack the site level, where 83.8 percent of the variance of `ln x50` lies, and judges
each by a kill criterion declared as data and pinned by hash before the scored run
([the criteria](docs/methods/11_kill-criteria.md)):

- **`pooled-rock-factor`** ([method](docs/methods/09_pooled-rock-factor.md)): the Kuznetsov rock factor of each site
  partially pooled toward a line in `ln E`, with exact Bayesian inference (closed-form Gaussian conditionals and a
  declared 81 by 81 quadrature over the two spreads), a predictive distribution for a mine the model has not seen,
  and a k-shot curve for how many measured blasts calibrate it.
- **`site-centred-residual`** ([method](docs/methods/10_site-centred-residual.md)): a monotone boosted correction of
  the design response, on inputs centred within each site, added to the pooled anchor.
- **`gaussian-process`** (Gao et al. 2018) and **`quantile-boosting`** (the quantile method of Wang et al. 2026,
  with scikit-learn's quantile loss): two published predictors that also give an interval
  ([interval arms](docs/methods/12_interval-arms.md)).

Held out by site (91 resolvable blasts, variance explained about the identity line in metres; 2026-12-06):

| Arm | Score | 90% interval coverage |
|---|---|---|
| `kuznetsov-capped` | 0.352 | |
| `kuznetsov-transfer` | 0.298 | |
| `site-centred-residual` | 0.200 | 0.923 |
| `pooled-rock-factor`, no blast of the site | 0.177 | 0.912 |
| `quantile-boosting` (median) | 0.028 (0.049 over all 97) | 0.758 |
| `gaussian-process` | -0.075 | 0.868 |

Both methods of this package are refuted by their criteria. The pooled rock factor's intervals are calibrated
(coverage 0.912, 0.879 to 0.934 across a four-fold sweep of the prior on the between-site spread) and three measured
blasts cut the median site's absolute log error from 0.308 to 0.230, but with no blast of the site its point
prediction (0.177) falls below the floor of 0.278: the line it learns from the rock factors the measured sizes imply
transfers worse than the line through the factors recovered from the published predictions. With one measured blast
it scores 0.471 against 0.385 for the factor back-solved from that blast alone. The residual learner scores 0.152
below the best Kuznetsov arm (interval -0.675 to 0.134): the within-site design response is not learnable from ten
sites. With quantile boosting added, the median of a published learned predictor is positive over all 97 blasts and
0.266 above the null, so the criterion on the published learned predictors is met as written on both row sets; its
interval spans zero and the null's held-out predictions are anti-correlated with the measurements, so the margin
overstates the skill.

## Running a fitted arm elsewhere

`bf.export_arm(arm)` writes a fitted learned arm as plain JSON (network weights, support vectors, flat
tree arrays) and `bf.predict_portable(document, blast)` reads it with no dependency. The walker
reproduces the forest, the boosting arm and the stacked model exactly, and the rest to $10^{-12}$; see
[the portable export](docs/data/03_portable-export.md).

## Documentation

The [`docs/`](docs/README.md) wiki carries the theory, every equation term by term with its source,
the data contract, the benchmark's definitions and results, and the reasoning behind each modelling
choice.

## Scope

No mechanistic simulation: there is no discrete-element or hybrid stress blasting model here, and no
engine, licence or reference output was available to build one on. No non-ideal detonics. No
flyrock and no ground vibration. Model constants that no primary source prints, including the timing
factor of the modified classical model and the crush-zone branch parameters, are exposed as
user-supplied values with documented ranges rather than invented. The in-situ cap is a declared
modelling choice, labelled on every result. The design document is [`docs/design/SDD.md`](docs/design/SDD.md).

## Licence

MIT. See [LICENSE](LICENSE).
