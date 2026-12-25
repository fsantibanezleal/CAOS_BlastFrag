# Changelog

All notable changes to this project. Format follows Keep a Changelog; newest on top.

## [0.14.000] - 2026-12-25

The whole size curve of the next blast of a mine, as a distribution, from the curves of the few it has measured. No existing prediction, prior or benchmark artifact changes.

### Added

- `predict_curve(blasts, measured, deposit=, country=)` (`blastfrag/sizecurve.py`): the size that any percent from 10 to 90 of the next pile will pass, its 90 percent interval and `chance(share, size)`. The median is that of the
  mine hypotheses, as released; the shape is one spread above it and one under it, drawn towards the curves of the mine. Method page `docs/methods/23_whole-size-curve.md` (issue #84).
- What a test on 19 unseen mines, declared on 2026-12-25 before scoring, says of it with one to three measured curves. The distribution over the whole curve is **supported** with mines resampled, narrowly against two of three usual practices (CRPS of the
  logarithm of the size 0.246, which is 0.014, 0.039 and 0.015 lower; lower at 12 of the 19 mines; the 90 percent interval held 83.9 percent of the blasts, averaged over the mines), and **not supported** with papers resampled, where its bound stands at zero. The 80 and 90 percent sizes alone are
  **supported** both ways. That the size itself is closer is **partial**, and not supported with papers resampled.
- What was found after the test: a fourth practice, the rock factor solved from the measured blasts with the mean shape of their curves, is level with the method at those 19 mines. At four quarries
  that sieved their fines it scored better (CRPS 0.141 against 0.163).
- `blasts_from_partial_dimensions(designs)` (`blastfrag/partial.py`): the blasts of a mine whose burden, spacing or bench height was not written down, filled from the usual ratios and marked as filled.
- `load_curve_test()`: every figure of that test as data, its first run, the same scores by group and the fourth practice, the last two computed afterwards.

### Documentation, after the release

- At the four quarries that sieved their fines the fourth practice of the size curve gave closer sizes than `predict_curve` (an error of 0.197 against 0.234). Its better CRPS there (0.141 against 0.163) came in part from its width, taken from the
  other three quarries. With the scatter it has at the mines that photograph, the width it was given in the declared test, its CRPS is 0.159, level with the method. `docs/methods/23_whole-size-curve.md` prints both widths.

## [0.13.000] - 2026-12-25

The next blast of a mine that measures only the share of the pile passing one size. No existing prediction, prior or benchmark artifact
changes.

### Added

- `predict_passing(blasts, measured, size_m=, deposit=, country=)` (`blastfrag/passing.py`): the share of the next blast's pile that will pass
  the size, its 90 percent interval, the mean size it implies and `chance_of_at_least(share)`. The mine hypotheses and their prior are used as
  released. `size_from_passing` and `passing_from_size` are the line both ways. Method page `docs/methods/22_share-passing-one-size.md` (issue #79).
- What a declared test on 20 unseen mines says of it, run once on 2026-12-25 with one to three measured blasts: the predicted share is **supported** (error
  10.7 points, 1.6 lower than the mean of the measured shares and 0.7 lower than a rock factor solved from them); its interval is
  **refuted** (it held 73.5 percent of the blasts, under the 80 declared).
- The interval that ships is wider than the tested one: it adds how much the steepness of the curves differs between mines and between blasts, two numbers read from the
  printed curves of 61 other mines. No declared test covers it.
- `load_passing_test()`: every figure of that test as data, and what the widened interval held afterwards.

## [0.12.000] - 2026-12-24

The next blast of a mine from the few it has measured, with an uncertainty that depends on that mine. No existing arm, default
set, prediction or benchmark artifact changes.

### Added

- `MineHypotheses` (`blastfrag/minehypotheses.py`): `predict(blasts, measured, deposit=, country=)` returns the point, the 90
  percent interval and the whole distribution of ln x50 as a mixture over 450 hypotheses of how a mine behaves, reweighed by its
  measured blasts; `beliefs(measured)` returns the weights. Method page `docs/methods/21_mine-hypotheses.md` (issue #68).
- What a declared test on 37 unseen sites says of it, run once on 2026-12-24: the stated uncertainty after one to three measured
  blasts is **supported** (CRPS 0.015 and 0.019 lower than normals at the mean of the measured blasts and at the back-solved rock factor;
  coverage 88.5 percent); two facts known with nothing measured are supported with sites resampled and refuted with papers
  resampled; a better point than the mean of the measured blasts is **refuted**, after 1 to 3 and after 5 to 20 blasts.
- `data/mine_hypotheses_prior.json` (`blastfrag.mine-prior/v1`): what was learned from 1,058 blasts of 139 sites, without their rows.
  The sources are in `docs/data/04_mine-hypotheses-sources.md`. `learn_mine_prior(mines)` learns the same from any set of mines.
- `load_mine_hypotheses_test()`: every figure of that test as data, with the rule and the outcome of each comparison.
- `blast_from_dimensions`: a `Blast` from burden, spacing, bench height and powder factor; what is left out stays unknown.

### Documentation, after the release (in the repository, not in the package on PyPI)

- The page of the mine hypotheses measures what the reweighing alone is worth (section 6): after one to three measured blasts it
  does not improve the average score, after five or more it brings a small gain, and the rest of the gain over the usual practices
  comes from what other mines teach.
- The same section tabulates, at the ten campaigns of the corpus, what happens when three measured blasts agree: the reweighed
  interval holds fewer of the other blasts, 0.43 against 0.86 at Reocin. The pages say that almost all the blasts of the prior are
  surface blasts, not all.

## [0.11.000] - 2026-12-23

An arm that needs a hole diameter now reads the one the blast prints when the site registry has none, and one function
scores every arm of the benchmark on the fines-counted external sites. No prediction on the 97-blast corpus or on the
five Granite-NE blasts changes, and no benchmark artifact changes.

### Fixed

- The hole diameter of a blast was looked up by site name only, so the 32 blasts of `load_fines_counted_sites()`, which
  all print theirs (38 to 90 mm), were refused with "publishes no hole diameter" and `shrunk-anchor-imputed` used the
  corpus mean of 124.5 mm for them (issue #64). `blast_diameter` (`blastfrag/geometry.py`) takes the registry's value
  first and otherwise the finite positive value in `meta["absolute"]["hole_diameter_mm"]`, per blast. **Predictions
  change for a blast outside the registry that carries that value.** The mean absolute log error of
  `shrunk-anchor-imputed` on Barap, Vandle, Langasen, El Aljibe 2018 and El Aljibe 2022 was 0.166, 1.020, 0.953, 0.946
  and 1.046 with the imputed diameter and is 0.335, 0.890, 0.819, 0.812 and 0.912 with the printed one.

### Added

- `external_report()` (`blastfrag/external.py`, schema `blastfrag.external/v1`): every arm of `default_arms()` except
  the controls, fitted on the corpus and scored on the 32 blasts of the five sites, with the hole diameter printed and
  withheld, with the reason of every abstention; and, for the arms that take revealed blasts, the error, the interval
  coverage and the interval width after 1, 2 and 3 blasts of a site are measured, over every choice of them, beside the
  mean of the revealed sizes. With no measured blast the shrunk anchor is 2.3 to 2.5 times too coarse at four of the
  five sites and 1.4 times too fine at Barap; one measured blast brings its mean error from 0.754 to 0.279, and the mean
  of the revealed sizes is slightly closer (0.234). Method page `docs/methods/20_external-report.md`.

## [0.10.000] - 2026-12-22

The 32 blasts of five external sites whose fragment size was counted by sieving (whole or in part, or sieving of the
fines combined with image analysis above 120 mm) ship as package data, and one function reports the two published
sieve-fitted models on the corpus and on those sites. No arm, default set or benchmark artifact changes.

### Added

- `blastfrag/data/fines_counted_sites.csv` and `load_fines_counted_sites()`: Barap (7 blasts), Vandle (4) and Langasen
  (4) from Ouchterlony, Sanchidrian and Moser 2017 (doi:10.1007/s00603-016-1094-x), El Aljibe 2018 (6) from Segarra et
  al. 2018 (doi:10.1007/s00603-018-1470-9) and El Aljibe 2022 (11) from Sanchidrian et al. 2022
  (doi:10.1007/s00603-022-02856-1), each CC BY 4.0, with the per-site rock, delay and energy values of Sanchidrian and
  Ouchterlony 2017 (Tables 3 and 4) and 2023 (Table 2). A value the source does not print stays blank and the arms
  abstain; every derived value names its rule (`meta["derived"]`); the file is pinned by `FINES_COUNTED_DIGEST`, checked
  on load. Each blast carries `meta["in_fit"]`: the 2023 fan model was fitted on all five sites, xP-frag on the three
  Swedish ones and not on El Aljibe. Zhenjiang (Wang and Zhu 2020) is not shipped: its source prints no licence.
- `sieved_report()` (`blastfrag/sieved.py`, schema `blastfrag.sieved/v1`): for the fan model (par-12, par-13, par-14)
  and xP-frag, the coverage of the 97-blast corpus (none: it prints none of their extra inputs) and the per-site and
  per-blast log errors on the five sites with the in-fit flags; the corpus-mean null on the same sites; and fixtures
  (inputs, x50, curve) for a port to check itself against. On El Aljibe 2018 and 2022 the fan model, in fit, has a mean
  absolute log error of 0.177 and 0.293 (par-12) and xP-frag, out of fit, 0.118 and 0.432; xP-frag answers Vandle in fit
  (0.259); both abstain on Barap and Langasen, whose per-blast delay or energy is not printed. Method page
  `docs/methods/19_fines-counted-sites.md`.
- Exports: `load_fines_counted_sites`, `FINES_COUNTED_DIGEST`, `sieved_report`.

## [0.09.000] - 2026-12-22

Two published models fitted on sieved full-scale blasts join the ladder as arms that answer only where their inputs are
given. Neither is in the benchmark's default arm set, so every benchmark artifact is unchanged; on the 97-blast corpus
both abstain on every blast, because the corpus prints none of the rock, delay and energy inputs they need.

### Added

- `fan-energy-2023` (`FanEnergy2023`, `blastfrag/fanmodel.py`): the fragment size-energy fan model of Sanchidrian and
  Ouchterlony 2023 (Rock Mech Rock Eng 56:8869-8889, doi:10.1007/s00603-023-03496-9, CC BY 4.0), Eqs. 4, 17, 19c, 20,
  24 to 26 with the three parameter sets of its Table 3 (`par-12`, `par-13`, `par-14`, default `par-14`), not refitted.
  It returns x50 and the curve x_P for P = 3 to 100 percent (`Prediction.detail["curve"]`, `distribution()`), reads its
  inputs from `Blast.meta` under `FAN_ENERGY_INPUTS` (powder factor above grade, explosive energy, P-wave velocity,
  in-row delay, joint spacing and orientation, compressive strength, Young's modulus, absolute B, S, H) and abstains
  naming every missing key. Parity tests: the cooperation function peaks near 2.09 at Pi about 35 (the paper's Fig. 12),
  Pi 51.5 and 53.5 for El Aljibe 2018 (Table 2), and par-12 x50 0.221 m for El Aljibe 2018 B1 with a six-blast mean
  absolute log error of 0.177. Method page `docs/methods/17_fan-energy-model.md`.
- `xp-frag-2017` (`XpFrag2017`, `blastfrag/xpfrag.py`): xP-frag of Sanchidrian and Ouchterlony 2017 (Rock Mech Rock Eng
  50:781-806, doi:10.1007/s00603-016-1131-9, CC BY 4.0), Eq. 42 with the delay function Eq. 43 and the P-functions of
  its Table 8 (P a fraction from 0.05 to 1), total powder factor, not refitted; inputs under `XP_FRAG_INPUTS`, the same
  abstention. Its 169 fitting blasts do not include El Aljibe, so it can be scored out of sample there. Parity tests: the
  P-functions at P = 0.5 (its Fig. 8), the delay function's minimum 0.432 near Pi_t 36 (Fig. 7), and the sample blast of
  its Table 9 (x50 418.3 mm and x80 770.5 mm at zero delay, x50 181.0 mm at 30 ms; Fig. 14). Method page
  `docs/methods/18_xp-frag-model.md`.
- Exports: `FanEnergy2023`, `FAN_ENERGY_INPUTS`, `fan_size`, `fan_curve`, `cooperation_function`, `XpFrag2017`,
  `XP_FRAG_INPUTS`, `xp_frag_size`, `xp_frag_curve`; both arms are registered in `LADDER`.

## [0.08.000] - 2026-12-13

### Added

- `CensoredStudentT(loc, scale, df, upper)` (`blastfrag/distributions.py`, numpy only, exported from the package): the
  predictive of ln x50 `min(loc + scale T, upper)` with `T` a Student-t of real `df` degrees of freedom, so the
  probability above the cap is an atom at it. `cdf`, `quantile`, `quantiles`, `interval`, `median` (closed form),
  `atom` and `crps` (the integral of the quantile function on a midpoint grid of 2,000 cells, `CRPS_GRID_N`); no `mean`.
  The distribution function is the regularized incomplete beta function (continued fraction) and the quantile a
  bisection with Newton steps, tested against `scipy.stats.t` (a test-only oracle: the package still depends on numpy
  only) to 1e-10 and 1e-8 for `df` from 1 or 2 to 200, non-integers included.
- The censored predictive of the shrunk anchor: `shrunk-anchor`, `shrunk-anchor-transfer` and
  `shrunk-anchor-imputed` return `Prediction.interval_90_m` and `Prediction.distribution` at zero and after `k`
  revealed blasts, centred on the point (plus the calibration shift), scale and degrees of freedom from the arm's own
  variance components (`tau2`, `sig2`, `n_sites`, the new `n_rows`, and the imputation variance `imp_var` where the
  diameter is imputed; Welch-Satterthwaite `df`). Every point prediction is unchanged at every `k` (to a relative 1e-10 across platforms), and
  its median equals the point. `imputation_variance` and `ShrunkAnchor.predictive`. Method:
  `docs/methods/16_anchor-predictive.md`.
- `anchored.k_shot_curve` gains `by_k` (coverage, CRPS, mean log width and mean absolute log error per revealed count,
  the aggregation of `pooling.k_shot_curve`) and `row_set="all"`, the same draws over every blast with a size.
- `criteria.PREDICTIVE_KILL` (id `anchor-predictive`, digest pinned in `tests/test_anchor_predictive.py`) and
  `criteria.evaluate_predictive`; `metrics.bootstrap_crps_difference_interval`,
  `bootstrap_interval_score_difference_interval`, `bootstrap_paired_mean_interval` and `interval_score_ln`.
- Benchmark: `extensions["anchor_predictive"]` (the comparator chosen by the criterion's rule with every candidate
  recorded, plain and twin-excluded CRPS and difference intervals, coverage and width at zero and three revealed
  blasts, the geometry-row score at three beside the pooled rock factor's, the interval score against quantile
  boosting) and `verdict["proposed_methods"]["anchor-predictive"]` with its statement.
- Portable: the `shrunk-anchor` kind gains a `predictive` object (`tau2`, `sig2`, `n_sites`, `n_rows`, `imputed_var`);
  `predict_portable_interval` returns the zero-blast 90 percent interval from a document, to 1e-9 in log of the arm's
  on every blast of every held-out site, Miami included.
- SDD feature folder `docs/design/features/anchor-predictive/` (AP-001 to AP-040), method page 16, README section.

### Changed

- The three anchor arms now return an interval and a distribution (until 0.7.0 they returned points only), so their
  protocol rows in the benchmark carry the distribution scores (coverage, CRPS, width).
- The benchmark document schema moves by a minor step, `blastfrag.benchmark/v3.2` (additive over v3.1: every v3.1
  field keeps its place; the new keys are `extensions["anchor_predictive"]`, `verdict["proposed_methods"]
  ["anchor-predictive"]` and the anchor arms' distribution scores).
- The portable document of the shrunk anchor has one more key, `predictive`; every earlier field and value is unchanged.
- `tests/test_imputed.py::test_the_documents_of_the_two_existing_arms_read_as_before` expects the `predictive` key;
  `tests/test_proposed_benchmark.py` expects schema 3.2.

### Limits

- The criterion `anchor-predictive` is **refuted** in the default release run: the coverage and the gain over the pooled
  rock factor hold, the twin-excluded interval lies below zero, but the plain-run 90 percent interval of the CRPS
  difference to the Gaussian process ends at +0.0007 at the declared resampling seed (below zero for seven of ten seeds).
  The criterion was not edited.
- The sealed confirmation on Granite-NE failed as declared (anchor CRPS 0.128, Gaussian process 0.094; five of five
  inside both).
- Coverage at zero revealed blasts is 0.36 at Mrica and 0.56 at Dongri-Buzurg, and the intervals over-cover (about 0.93
  to 0.94 at a 0.90 level) once blasts are revealed.
- The default benchmark takes 1,782 s of processor time (2,399 s wall on a loaded machine; 2026-12-13).

## [0.07.000] - 2026-12-12

### Added

- `scale-free-anchor` (`blastfrag/scalefree.py`, numpy only): the Kuznetsov mean size at a unit hole diameter. With the
  ratios fixed, x50 scales as B^(1/2) and B = (B/D) D, so the hole diameter enters only as a site constant and
  `ln k1 - 0.5 ln D` is a function of the ratios and the powder factor alone (`scale_free_term`, evaluated on the
  pattern of `unit_diameter_pattern`, a device and not a reconstruction). The arm replaces the unknown diameter by a
  constant learned over the training sites, adds the in-situ block size as a second length scale, and shrinks both
  levels toward the grand mean with the within-site fixed-effect response, weights `(w_d, w_x)` chosen on a 66-point
  simplex by an inner leave-one-site-out. It answers every blast, Miami included (no diameter is assumed), with a 90
  percent interval. Leave-one-site-out variance explained about the identity line over all 97 blasts: 0.2365 (twin
  excluded 0.043), against 0.049 for `quantile-boosting`, the best arm that answers every blast; Miami mean absolute
  log error 0.161 against 1.361 (the cap at the in-situ block binds on all six Miami blasts; predicting the block size
  gives the same 0.161). Registered in `default_arms` after `shrunk-anchor-transfer`, in `TWIN_ARMS`, exported
  from the package. Tests: `tests/test_scalefree.py`.
- `criteria.SCALE_FREE_KILL` and `criteria.evaluate_scale_free`: the criterion of the arm, pinned by digest
  (`037faf4be7be`) and declared after the exploration that found it. Supported if the score beats the best comparator
  that answers every blast by 0.05, the site-resampled 90 percent interval of the difference lies above zero, and the
  mean absolute log error on the blasts without absolute geometry is below the comparator's; partial if the margin
  holds and one of the other two fails.
- Benchmark: `extensions["scale_free_anchor"]` (full-corpus fit and the comparison) and
  `verdict["proposed_methods"]["scale-free-anchor"]` with its statement. Schema stays `blastfrag.benchmark/v3.1`
  (additive).
- Portable form `kind: "scale-free-anchor"` in `export_arm`, read by `predict_portable(..., site_mean=[mean scale-free
  term, mean ln E, mean ln XB, mean ln H/B])`; it reproduces the fitted arm on every site batch of the corpus to a
  relative 1e-12.
- `shrunk-anchor-imputed` (`ShrunkAnchorImputed` in `blastfrag/anchored.py`): `shrunk-anchor-transfer` with the missing
  hole diameter of a blast without absolute geometry imputed. Since x50 scales as B^(1/2), `ln k1 = scale_free_term +
  0.5 ln D` and a record without a diameter lacks one number per site; it is replaced by the mean over the training
  sites that publish a diameter, each site weighing one (`imputed_half_ln_d`, `imputed_diameter_mm` and
  `n_diameter_sites` in the fit summary). On a blast with geometry every prediction is `shrunk-anchor-transfer`'s.
  Leave-one-site-out variance explained over all 97 blasts: 0.420 (twin excluded 0.370), against 0.049 for
  `quantile-boosting`; Miami mean absolute log error 0.161, all six answers equal to the in-situ block size (the cap
  binds). Registered after `scale-free-anchor`, in `TWIN_ARMS`, exported from the package; `METHODS_OF_THIS_PACKAGE`
  names the arms the comparator rule never picks. Because it answers every blast and is not a method excluded by the
  scale-free rule, it is now the comparator of `scale-free-anchor` in a run that holds both. Tests:
  `tests/test_imputed.py`.
- `criteria.IMPUTED_KILL` and `criteria.evaluate_imputed`: pinned by digest (`3dd3d63a8a22`), declared after the second
  exploration. Supported if the score beats the best comparator that answers every blast and is not a method of this
  package by 0.05, the site-resampled 90 percent interval of the difference lies above zero in the plain and the
  twin-excluded run, and the score is not below the scale-free anchor's.
- Benchmark: `extensions["shrunk_anchor_imputed"]` and `verdict["proposed_methods"]["shrunk-anchor-imputed"]`
  (schema stays `blastfrag.benchmark/v3.1`, additive). Portable form: field `imputed_half_ln_d` of kind
  `shrunk-anchor` (null for the two existing arms, whose documents are otherwise unchanged).
- `docs/methods/14_scale-free-anchor.md`, `docs/methods/15_imputed-anchor.md` and the README sections of the two
  methods.

### Limits

- A confirmation on Granite-NE (Sui et al. 2025, five blasts outside the corpus, E 5.6 GPa below the corpus range),
  declared before the implementation, failed: mean absolute log error 0.276 against 0.024 for `gaussian-process`.
  The learned diameter constant is a corpus-typical one; where the diameter is known, `shrunk-anchor-transfer` is
  the better predictor (0.361 against 0.159 over the 91 blasts with geometry).
- The scale-free anchor is superseded in this release: in the default run its unchanged criterion takes
  `shrunk-anchor-imputed` as the comparator and gives refuted (0.236 against 0.420).
- `shrunk-anchor-imputed` has no confirmation outside the corpus: Granite-NE publishes its diameter, so the arm
  equals `shrunk-anchor-transfer` there, and no mine without a published diameter is held.

## [0.06.000] - 2026-12-08

### Added

- `shrunk-anchor` and `shrunk-anchor-transfer` (`blastfrag/anchored.py`, numpy only): the Kuznetsov rock factor enters at
  the site level (the mean of the anchor over the site's blasts), a within-site fixed-effect response to ln XB and
  ln H/B is fitted on site-centred inputs, and the prediction is shrunk toward the grand mean of the site means by a
  weight chosen by an inner leave-one-site-out over the training sites (scored by the mean absolute log error of the
  pooled inner predictions), then capped at the in-situ block size. The
  first reads the published (back-solved) rock factor of the site; the second reads the rock factor of the ln E line
  fitted over the training sites (a training site's anchor from the line of the other sites) and uses no site
  constant. Leave-one-site-out variance explained about the identity line over the 91 blasts with geometry: 0.481 and
  0.361, against 0.352 for `kuznetsov-capped` and 0.298 for `kuznetsov-transfer`. Registered in `default_arms` after
  `site-centred-residual`, exported from the package. Tests: `tests/test_anchored.py`.
  The inner score was the variance explained in metres first (0.469 and 0.358); the twin-excluded run showed it chose
  heavy shrinkage at the Reocin sites when their twin left training (0.305 and 0.218, below both comparators), and it
  was changed to the log error after that run was seen (twin-excluded: 0.452 and 0.306, against 0.352 and 0.284).
- `criteria.ANCHOR_KILL` and `criteria.evaluate_anchor`: the criterion of the two shrunk anchors, pinned by digest
  (`31a760dd39f7`), and declared after the exploration that found the method (its text and
  `declared_after_exploration` say so). Supported if the score beats the comparator (`kuznetsov-capped` for the
  published factor, `kuznetsov-transfer` for the transfer form) by at least 0.05 on the 91 blasts with geometry AND the
  site-resampled 90 percent interval of the difference lies above zero; partial if only the margin holds.
- Benchmark: `extensions["shrunk_anchor"]` (full-corpus fit of each arm and the comparison against its comparator) and
  `verdict["proposed_methods"]["shrunk-anchor"]`, `["shrunk-anchor-transfer"]`, each with its statement. Both arms join
  `PROPOSED_ARMS` and the twin-excluded run (`TWIN_ARMS`). Schema stays `blastfrag.benchmark/v3.1` (additive).
- Calibration by revealed blasts: `ShrunkAnchor.predict(blasts, revealed=...)` and `calibration_shift`, an
  empirical-Bayes shift of the site level with the between-site and within-site variances of the inner held-out errors
  (`fit_summary()["calibration"]`); `anchored.k_shot_curve` on the pooled arm's draws and comparator;
  `criteria.CALIBRATION_KILL` (digest `eaeed90a6513`, declared after the exploration) and
  `verdict["proposed_methods"]["shrunk-anchor-calibration"]`; `extensions["shrunk_anchor"]["k_shot"]`. Three blasts:
  0.192 against 0.235 (back-solved factor) and 0.230 (pooled rock factor).
- Portable form `kind: "shrunk-anchor"` in `export_arm`, read by `predict_portable(..., site_mean=[mean ln k1, mean
  ln XB, mean ln H/B], site=...)`, which returns the size in metres capped at XB; it reproduces the fitted arm on every
  site batch of the corpus to 1e-12.

## [0.05.001] - 2026-12-07

A fix to the portable reader of quantile boosting.

### Fixed

- `predict_portable` rounds the standardised input of a `quantile-boosting` document to 32 bits before it walks the
  trees, as scikit-learn does and as the reader already did for the forest and the other tree arms
  (`docs/data/03_portable-export.md`, rule 1). Before, an input just above a threshold whose 32-bit rounding is at or
  below it went the other way: 4 of 3,828 fixtures of the four 0.5.0 arms in Fragmenta's bake differed from the fitted
  model, the largest by 2.2 percent (Akdaglar Ad13, 0.18976 against 0.18563). The fitted arms, the exported documents
  and every score are unchanged.

### Added

- `tests/test_export.py::test_the_quantile_reader_compares_32_bit_inputs_like_scikit_learn`: a planted input just above a
  threshold that the fitted model sends left; red before the fix.

## [0.05.000] - 2026-12-06

Two methods of this package that attack the site level, two published interval methods, the kill criteria of the
two methods declared as data before the scored run, and three items left open by 0.4.0.

### Added

- `pooled-rock-factor` (`blastfrag/pooling.py`): the Kuznetsov rock factor of each site partially pooled toward a
  line in `ln E`, `theta_j ~ N(a + b ln E_j, tau^2)`, with exact inference: closed-form Gaussian conditionals given
  the two spreads and a declared 81 by 81 log-spaced quadrature over them (numpy only, deterministic across
  machines). A predictive mixture for a site the model has not seen, a k-shot curve (k in 0, 1, 2, 3, 5; 100 seeded
  draws) against the factor back-solved from the same k blasts, a prior sweep over the scale of the between-site
  spread, a leave-site-out posterior predictive check, a twin-excluded run for Reocin and Reocin-UG.
- `site-centred-residual` (`blastfrag/residual.py`): a monotone `HistGradientBoostingRegressor` on the six inputs
  other than E, centred within each site, added to the pooled anchor; monotone signs derived from the Kuznetsov
  equation; hyperparameters from a 12-point grid by nested leave-one-site-out.
- `gaussian-process` (Gao et al. 2018; kernel chosen among five by nested site-grouped cross-validation) and
  `quantile-boosting` (the quantile method of Wang et al. 2026 with scikit-learn's quantile loss), with the coverage
  of their 90 percent intervals.
- `blastfrag/criteria.py`: the kill criteria of the two methods as data, each pinned by the SHA-256 of its canonical
  form (BL-056); the benchmark margin is the named constant `KILL_MARGIN_OVER_NULL`.
- `integrity_report(blasts)`: per printed statistic of the corpus gate, the printed value, the recomputed value and
  the allowance (BL-055).
- Benchmark document schema `blastfrag.benchmark/v3.1`, additive: `extensions` and `verdict["proposed_methods"]`; a
  v3 reader still reads it. `scripts/benchmark_document.py` writes it as strict JSON.
- Portable export of the four new arms.

### Results (held out by site, 2026-12-06, two runs byte-identical, 1,506 s of processor time on one thread)

- Both methods of this package are refuted by their criteria. The pooled rock factor scores 0.177 with no blast of
  the site (floor 0.278); its 90 percent intervals cover 0.912 of the held-out blasts and three measured blasts cut
  the median site's absolute log error from 0.308 to 0.230 (gain 0.078, needed 0.05). The residual learner scores
  0.200 against 0.352 for `kuznetsov-capped` (difference interval -0.675 to 0.134).
- Quantile boosting's median scores 0.049 over all 97 blasts, 0.266 above the null: the criterion on the published
  learned predictors is met as written on both row sets and no longer depends on the row set. Its interval spans
  zero. Every arm of 0.4.0 keeps its numbers.

### Changed

- The criterion on the published learned predictors keeps the published arm set; the methods of this package are
  judged only by their own criteria.
- The outcome sentence and the transfer arm's reason name the methods (BL-061).
- A constant predictor's undefined Pearson correlation is written as null in the document (it was NaN, which strict
  JSON refuses).
## [0.04.000] - 2026-10-05

Three gaps the 0.3.0 audit left open, each designed before its code in the new design document, and that
document itself.

### Added

- `docs/design/SDD.md` (ADR-0075): the design of the package, written retroactively for 0.1.0 to 0.3.0 and before
  the code for this release, with seven feature documents whose 66 requirements each name the test that holds it.
  `scripts/check_sdd.py` fails CI when a named test does not exist.
- The in-situ block cap, a declared modelling choice rather than a published relation: no fragment is predicted
  larger than its in-situ block. `cap_at_in_situ_block` clamps a passing curve at the block size;
  `InSituCap(arm)` caps an arm's mean size and records where it bound; `kuznetsov-capped` joins the default
  ladder. On the corpus it binds on Rc1, Rc2 and Rc3 only (predicted 0.72 to 0.81 m against a 0.68 m block,
  measured 0.46 to 0.48 m) and lifts the classical arm from 0.311 to 0.352 held out by site and from 0.303 to
  0.399 at the median random draw; its interval still spans zero.
- Common support: every arm under every protocol is also scored on the rows every size-predicting arm answered
  (`detail["common"]`, per draw for the random protocols, with a site interval held out by site). Held out by site
  those are 79 blasts from nine sites; the tree models rise to 0.21 there because the rows other arms refuse are
  the hard ones, which is why the criterion stays on the two row sets declared before the run.
- `network_width_sweep`: the published network's hidden width under the source's protocol and held out by site.
  The source's procedure, reproduced, picks 8 and 11 hidden units rather than the published 9 and 7, and held out
  by site no width from 6 to 15 explains any variance (-0.57 to -1.49; the published pair -0.626).

### Changed

- The classical method page's closing section said the arm scores 0.311 held out by site "because it has nothing
  to overfit" and ranked it second to the in-sample regression; it now states the protocol-invariance of a
  fixed-coefficient arm, the transfer arm's 0.298 and the interval.
- The benchmark's timing note: pin BLAS to one thread. On a loaded machine one network fit at width 15 took more
  than six minutes multi-threaded against 1.9 s on one thread; the default benchmark takes about three minutes on
  one thread.

## [0.03.000] - 2026-10-04

An adversarial re-run of 0.2.2 found that several reported effects came from the evaluation design
rather than from the models. This release changes what the benchmark measures and reports; the kill
criterion's text is unchanged and a test now pins its hash.

### Added

- Repeated random protocols: `repeated_random_splits`, `repeated_deduplicated_splits`, and
  `run_benchmark(n_repeats=100)` scoring every draw on its own and reporting the spread
  (`detail["repeats"]`, `summarise_draws`, `quantile`). The protocol gap is computed from the median.
- Two supports for every leave-one-site-out score (`SUPPORTS`): every blast, and the blasts with
  resolvable geometry, where the classical arms can also answer. The criterion is evaluated on both
  and `depends_on_support` reports a disagreement.
- Site-resampled 95 percent intervals on every grouped score (`n_boot=2000`), per-site error for every
  arm, and every out-of-fold prediction.
- Arm provenance: `fitted_on`, `in_sample_corpus`, `uses_site_constant`, `router_in_sample`, and
  `shares_mean_size_with` on Kuz-Ram, Swebrec and the crush-zone composition. The verdict reports
  in-sample arms separately (`in_sample_arms`) and never lists them as transferring.
- `KuznetsovTransfer`: the classical equation with a rock factor predicted from Young's modulus by a
  log-linear fit over the training sites only. Held out by site it scores 0.298 against 0.311 for the
  arm that reads the held-out site's own factor.
- `blastfrag.diagnostics`: an Isolation Forest screen (reported, never applied as a filter),
  model-native feature importance, and resampling importance under leave-one-site-out.
- `blastfrag.export`: every fitted learned arm as plain JSON, with a dependency-free reference
  walker (`predict_portable`) that reproduces the forest, boosting and stacked arms exactly and the
  network and support-vector arms to 1e-12. Schema `blastfrag.portable/v1`.
- Docs: the protocol page rewritten with the definitions and the 0.3.0 results, new pages for the
  distributions, the transfer rung, the diagnostics and the portable export, two guides, and a
  generated figure of the three protocols.

### Changed

- **The stacking arm is built as the source describes**: base learners fitted on all training rows and
  the linear meta-learner on their in-sample predictions, the cross-validation the source cancelled.
  0.2.x used scikit-learn's out-of-fold stacking with two folds, a different method. Built this way
  the meta-learner gives the boosting learner a weight of 1.02, and held out by site the arm scores
  -0.035 instead of -0.951.
- The verdict's outcome sentence reports the row-set dependence, the absence of any interval above
  zero outside in-sample arms, and the null model's anti-correlation (-0.79) under leave-one-site-out.
- Bootstrap intervals use the interpolating quantile instead of an off-by-one index.
- CI follows ADR-0074: one Python version, no scikit-learn or xgboost installed, slow and training
  tests excluded; the full suite runs locally before every push.

### Removed

- The claims that the classical arm "improves when held out by site" and that deduplication raises
  the learned scores. Both were read off the single seed-0 draw; over 100 draws the classical arm
  scores 0.303 at the median random draw against 0.311 held out by site, and deduplication moves no
  forest, boosting or support-vector median by more than 0.015.
- `published-regression` from the list of arms that transfer: its coefficients were fitted by its
  source on these 97 blasts.
- The standalone forest's and boosting arm's comparison with the source's single-learner figures
  (0.797, 0.758): the source prints two parameter sets for those learners and does not say which
  produced them. `PUBLISHED_RANDOM_SPLIT_R2` keeps the stacking (0.943) and polynomial SVR (0.578)
  figures, whose parameters are unambiguous; 0.943 lies above all 100 reproduced draws.
- The silent fallback from XGBoost to scikit-learn's gradient boosting in the stacking arm.

## [0.02.002] - 2026-09-26

### Changed

- First release published on PyPI (trusted publishing, `publish.yml`). The tag now covers what main carries:
  the CI budget rules (ADR-0074), the archetype content guard in CI (ADR-0067) and the swept `.gitignore`.

## [0.02.001] - 2026-09-19

### Changed

- The package summary, the README, the module docstring, code comments, the docs wiki, a test
  name and a test docstring no longer use the word "honest"; each passage now says what it
  means: the statistic named (variance explained, not squared correlation), leave-one-site-out
  (held out by site), the leakage-free protocols, the other folds of a pooled score. No behaviour
  change.

## [0.02.000] - 2026-09-09

### Added

- The full ladder behind one interface: two controls, the classical rung, three distributions,
  three rock-factor schemes, the published group router, two regressions and five learned arms.
- The protocol-sensitivity benchmark, which is what the package exists to produce. Three split
  protocols, pooled folds, a kill criterion declared before the run, and a verdict.
- Levenberg-Marquardt training for the published network, written in numpy, with its Jacobian
  checked against a central finite difference.
- The metric suite. It never returns a bare variance figure, always names the statistic, and always
  runs a null model beside every arm. Bootstrap intervals resample the blast or the SITE.
- A plausibility guard: a prediction outside 0.001 to 3 m is refused with a reason rather than
  scored. One refitted fold extrapolated to 10.48 m.
- The docs wiki for every rung, written alongside the code.

### Findings

- **The learned tier does not generalise across sites.** Zero of six learned arms have positive
  variance explained under leave-one-site-out. The only two arms that transfer are the two whose
  coefficients are fixed rather than fitted: the published regression at 0.802 and the classical
  equation at 0.311. The classical equation gets BETTER under the honest protocol, from -0.027 on a
  random split, because it has nothing to overfit.
- **The published equation beats the numbers its own papers printed for it**, by 0.107 and 0.119 in
  variance explained on the two published hold-outs. Where the two papers disagree with each other,
  the recomputation lands on the earlier one four times out of four.
- **The published network's hold-out score is not reachable across thirty seeds.** The reproduction
  runs 0.167 to 0.636 against a published 0.910, and the shortfall concentrates in the two rows the
  source itself reports as its most unstable.
- **The group router is exact**, zero misassignments on all 109 labelled blasts.
- One hold-out row is irreproducible by both published models in the same direction, and no
  single-input correction reconciles them. Carried unresolved.

### Fixed

- The kill criterion, which as first written could pass on two failures. It asked only for a margin
  over the null; the first run produced a best learned arm at -0.034 against a null at -0.216 and
  the rule declared success. It now requires a positive score as well.

## [0.01.000] - 2026-09-09

### Added

- The three real corpora, as package data with full provenance: 97 published bench blasts, the
  14-row union of two published validation sets, and 5 field blasts from a CC BY source.
- A two-part source-integrity gate. It reproduces the source paper's own descriptive statistics from
  the shipped rows and compares a pinned content digest. Tested by reintroducing the original defect
  and requiring the gate to fail.
- The ingestion contract, with rejection bounds separate from the fitted envelope. Predicting outside
  the data requires an explicit opt-in and stamps every result.
- Absolute geometry reconstruction from the published per-site hole diameters, asserted against 15
  dimensional constraints the source states in prose. Nine sites reconstruct, one abstains.
- Typed records for blasts, patterns, rock, explosives, predictions and size distributions.
  A prediction carries either a value or a reason to abstain, never neither and never both.

### Fixed

- Five transcription defects in the assembled corpus against the published tables, two of them on
  the regression target: Db5 powder factor 0.33 to 0.39, Sm4 size 0.24 to 0.22, Ad15 size 0.22 to
  0.15, Ad17 powder factor 1.07 to 1.24, and Ad19 powder factor 1.47 to 1.26, where the row's own
  in situ block size had been copied into the neighbouring column.
