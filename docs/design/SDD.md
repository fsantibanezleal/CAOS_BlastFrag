# Software design document: blastfrag

ADR-0075 asks for this document before the code. **For everything up to 0.3.0 it was written afterwards, on
2026-10-05**, from the code, the tests and the research dossiers that preceded them, and it says so: each
retroactive requirement names the test that already held it, and its convergence was checked by running that
test, not assumed. The three features of 0.4.0 (the in-situ cap, the network width sweep, common support) and the five of 0.5.0
(the partially pooled rock factor, the site-centred residual learner, kill criteria as data, the two published
interval arms, the public integrity report) were designed here first, in `features/`, before their code. The shrunk
anchor of 0.6.0 was specified in a brief and recorded here afterwards (`features/shrunk-anchor/`, written
2026-12-13 from the tests that already held it); the two methods of 0.7.0 were specified in briefs before their code
and recorded here (`features/scale-free-anchor/`, `features/imputed-anchor/`); the censored predictive of 0.8.0 was
specified in a brief before its code and is in `features/anchor-predictive/`. The report of the benchmark arms on the
fines-counted external sites, `external_report()`, was designed in `features/external-report/` before its code. The
mine hypotheses of 0.12.0 were tested as research code first, under a declaration written before any size of the test
sites was scored, and their requirements are in `features/mine-hypotheses/`. The share passing one size of 0.13.0 went the same way: a declared test
of research code first, then `features/share-passing/`, then the code. So did the whole size curve of 0.14.0 (`features/whole-size-curve/`).

## Problem and non-goals

blastfrag predicts the mean fragment size `x50` of a bench blast from its design and its rock with the published
ladder of predictors, and measures what each prediction is worth at a mine the model has not seen. It is the
engine of the Fragmenta product; a product declares no package of its own (ADR-0057), so the science is here.

Non-goals, each something a reader could reasonably assume:

- **A mechanistic simulator.** No discrete-element, grain-based or hybrid stress model is implemented; no engine
  or reference output for one was available.
- **A validated passing curve from the design alone.** The corpus carries no measured size distribution, so its curve shapes
  (Rosin-Rammler, Swebrec, the crush zone, the in-situ cap) are models, not validated predictions.
- **Published constants that no held source prints.** The timing factor, the crush-zone branch constants and the
  in-situ cap are the caller's or declared choices of this package, labelled on every result.
- **A production design tool.** With ten sites no arm fitted without the corpus has a site-resampled interval
  above zero; nothing here is validated for a new mine.
- **A training stack in the core.** The core is numpy only; scikit-learn and XGBoost are extras.

## Contracts

- **Ingestion** (`blastfrag/datasets.py`, `validate_blast`): every blast is checked against contract bounds (a
  unit or entry error, rejected outright) and against the fitted envelope, the published minima and maxima of the
  source's own descriptive statistics. Out of the envelope is rejected unless the caller passes
  `allow_extrapolation=True`, and then every result is stamped. The shipped corpus must reproduce the source's
  printed descriptive statistics on every load (the source-integrity gate) and carries a pinned digest.
- **Results** (`blastfrag/types.py`): a `Prediction` carries a value or an abstention reason, never both and never
  neither; a `SizeDistribution` is a non-decreasing passing curve on a shared sieve grid. `score` refuses a missing
  row rather than dropping it.
- **Portable models** (`blastfrag/export.py`, schema `blastfrag.portable/v1`): every fitted learned arm as plain
  JSON with its input order, walked by a dependency-free reference (`predict_portable`) exactly for the trees and
  to 1e-12 for the network and the kernels.
- **Benchmark** (`blastfrag/benchmark.py`): `BenchmarkResult` with every arm under every protocol, the verdict on
  the declared criterion, the dataset digest and each arm's provenance. Since 0.5.0 its document
  (`to_document`) has schema `blastfrag.benchmark/v3.1`, additive over v3: `extensions` and
  `verdict["proposed_methods"]` are new, every v3 field keeps its place.
- **Kill criteria** (`blastfrag/criteria.py`): data pinned by SHA-256, applied by the benchmark.

## Lanes

A library has no web lane of its own; it declares what its consumers may run where.

- **Offline**: fitting the learned arms and the benchmark (191 s for the 0.4.0 default of 100 draws with BLAS pinned to
  one thread, measured on 2026-10-05; the 0.5.0 measurement is in the changelog, and about two minutes more for the network width sweep; see Risks). Never in CI
  (ADR-0074): CI runs the numpy-only tests.
- **Live in a consumer's browser**: the closed forms, which a consumer ports and holds to the engine by a parity
  test, and every learned arm through the portable export.
- **Replayed**: the benchmark and the per-case predictions a consumer bakes and commits.

## Method ladder

One acceptance criterion per method, each held by a named test in `features/ladder/requirements.md`:

| Method | Source | Accepted when |
|---|---|---|
| Kuznetsov mean size with Cunningham's strength term | Hudaverdi et al. 2010 Eq. 1 | it reproduces a published prediction and abstains where no absolute geometry exists |
| Site rock factor, back-solved | the published classical columns | it is near constant within a site and inside the published valid range |
| Transfer rock factor | a calibration of this package | it never reads the held-out site |
| In-situ cap (0.4.0) | declared choice | no prediction exceeds the in-situ block, and it equals the uncapped arm wherever it does not bind |
| Rosin-Rammler, Swebrec, crush zone | Amoako et al. 2022; Ouchterlony 2005 | they pass half at the mean size and are not benchmarked as separate predictors |
| Discriminant router | Hudaverdi et al. 2010 Eq. 8 | it reproduces every published membership and abstains on size |
| Published and refitted regressions | Hudaverdi et al. 2010 Eqs. 9 and 10 | the published one beats its own papers' tables; the refit refuses too few rows |
| Published network | Kulatilake et al. 2012 | it reproduces most hold-out rows closely, clamps to its target range, and its width choice is reported (0.4.0) |
| Support vector, forest, boosting, stacking | Amoako et al. 2022; Sui et al. 2025 | they use the published parameters; the stack trains its meta-learner on in-sample predictions |
| Partially pooled rock factor (0.5.0) | a method of this package; Kuznetsov equation | exact against brute force, no leakage, calibrated intervals; kill criterion `POOLED_KILL` |
| Site-centred residual learner (0.5.0) | a method of this package | signs follow the equation, no site identifier in its inputs; kill criterion `RESIDUAL_KILL` |
| Gaussian process, quantile boosting (0.5.0) | Gao et al. 2018; Wang et al. 2026 | five kernels chosen without the held-out site; three ordered levels |
| Shrunk Kuznetsov anchor, published and transfer forms (0.6.0) | a method of this package; Kuznetsov equation | reference scores reproduced, abstains without geometry, capped; kill criteria `ANCHOR_KILL`, `CALIBRATION_KILL` (`features/shrunk-anchor/`) |
| Scale-free Kuznetsov anchor (0.7.0) | a method of this package | the scale-free identity holds on every blast with geometry, no diameter read; kill criterion `SCALE_FREE_KILL` (`features/scale-free-anchor/`) |
| Shrunk anchor with an imputed diameter (0.7.0) | a method of this package | equals the transfer form on every blast with geometry, answers every blast; kill criterion `IMPUTED_KILL` (`features/imputed-anchor/`) |
| Censored predictive of the shrunk anchor (0.8.0) | a method of this package | the median equals every point, no point moves, the t distribution function and quantile match the reference to 1e-10 and 1e-8; kill criterion `PREDICTIVE_KILL` (`features/anchor-predictive/`) |
| Mine hypotheses (0.12.0) | a method of this package; Kuznetsov's design term | equal to the tested research code to 1e-9; the declared test supports its stated uncertainty and refutes its point against the mean of the measured blasts (`features/mine-hypotheses/`) |
| Share passing one size (0.13.0) | a method of this package; Rosin and Rammler's curve | equal to the tested research code to 1e-9, on the tested files; the declared test supports its share and refutes the interval it had (`features/share-passing/`) |
| Whole size curve (0.14.0) | a method of this package; Rosin and Rammler's curve with a spread on each side of the mean size | equal to the tested research code to 1e-9, on the tested files; the declared test supports its distribution at its coarse end and, narrowly and not with papers resampled, over the curve, and not that its size is closer; a fourth practice scored afterwards is level with it at those mines and gave closer sizes at four quarries that sieved their fines (`features/whole-size-curve/`) |
| Null and oracle | controls | they bracket every protocol |

## Cases

For an engine the cases are the datasets and the protocols:

- the training corpus, 97 blasts from ten campaigns (Hudaverdi et al. 2010, doi:10.1002/nag.957);
- the two published hold-outs, 13 blasts (2010) and 12 blasts (2012, doi:10.1007/s10706-012-9496-3), 14
  distinct blasts in all, one of which (Rc1, in the 2012 set) is also in the training table and is flagged;
- the field set, five blasts outside the envelope (Sui et al. 2025, doi:10.3390/app15031254), an extrapolation
  check by construction;
- the protocols: 100 random 80/20 draws, 100 draws after collapsing repeated input vectors, and leave one site
  out, each grouped score on two row sets (every blast; the blasts with resolvable geometry).

## Oracles

None of these is a model judging a model:

- **The source's own descriptive statistics** decide the corpus is the published one (they caught five
  transcription errors).
- **The source's narrative constraints** (bench heights, burden and spacing ranges at Murgul and Dongri-Buzurg,
  15 in all) decide the geometry reconstruction is right.
- **The published predictions** decide a transcribed equation is the published one.
- **The oracle arm** (the measured value) and **the null** (the training mean) bracket every protocol, which
  proves the harness.
- **The reference walker** decides a portable model is the fitted model.

## Deploy driver

PyPI, by trusted publishing on a published GitHub release (`.github/workflows/publish.yml`), because the product
consumes the engine as a pinned dependency (ADR-0057, ADR-0061). The measurement behind "numpy only in the core"
is the CI job that installs the core alone and runs the full integrity and reconstruction path.

## Risks and kill criteria

- **The kill criterion**, declared in `KILL_CRITERION` and pinned by a hash test: the learned tier counts as
  generalising across sites only if the best learned arm's variance explained under leave-one-site-out is both
  positive and at least 0.10 above the null's. Its positivity half was added after the first run declared success
  for an arm worse than a constant; the text has not changed since.
- **The two proposed methods' criteria** (0.5.0), declared as data in `blastfrag/criteria.py` and pinned by
  SHA-256 (`tests/test_criteria.py`), evaluated by the benchmark whatever the result:
  - the partially pooled rock factor is refuted if its zero-shot score is more than 0.02 below the transfer arm's,
    or its 90 percent intervals cover less than 0.80, or three revealed blasts do not lower the median site's
    absolute log error by 0.05 against the transfer arm's zero-shot median (the last alone is "partial");
  - the site-centred residual learner is refuted if, on both row sets, it is not 0.05 above the best
    Kuznetsov-family arm and the site-resampled 95 percent interval of the difference includes zero.
- **The criteria of 0.6.0 and 0.7.0**, declared as data in the same module and pinned the same way, each written
  after the exploration that found its method and saying so:
  - `ANCHOR_KILL` and `CALIBRATION_KILL`, the shrunk anchor's level and its calibration by revealed blasts;
  - `SCALE_FREE_KILL`: supported if the score beats the best arm that answers every blast by 0.05, the 90 percent
    interval of the difference lies above zero, and the error on the blasts without geometry is below the
    comparator's. In the default run of 0.7.0 the rule picks `shrunk-anchor-imputed` and the verdict is refuted;
    the criterion was not edited;
  - `IMPUTED_KILL`: supported if the score beats the best arm that answers every blast and is not a method of this
    package by 0.05, the interval lies above zero in the plain and the twin-excluded run, and the score is not
    below the scale-free anchor's.
  - `PREDICTIVE_KILL` (0.8.0): supported if the mean continuous ranked probability score of the imputed anchor's
    predictive is lower than the comparator's (the arm with the lowest such score among those that answer every blast
    with a distribution, fitted on the training rows only, not a method of this package) by 0.03 with the interval
    below zero in the plain and the twin-excluded run, its 90 percent intervals cover at least 0.85 at zero and at three
    revealed blasts, and at three revealed blasts it scores below the pooled rock factor by 0.03 under the same
    draws; the interval score against quantile boosting is reported and does not decide.
- **A predictive that over- and under-covers.** The censored predictive covers about 0.89 at zero revealed blasts and
  about 0.94 once blasts are revealed (level 0.90), and its per-site coverage at zero blasts is 0.36 at Mrica and
  0.56 at Dongri-Buzurg, the two sites with the largest level errors of the transfer form; a sealed confirmation on the
  field holdout failed as declared (`docs/methods/16_anchor-predictive.md`).
- **A confirmation that cannot be run.** The field holdout publishes its diameter, so the imputed arm equals the
  transfer form there; the scale-free anchor's sealed confirmation on it failed and is reported.
- **A verdict that rests on one row set**: every grouped score is reported on both supports, and a verdict that
  differs between them says so.
- **A single lucky split**: the random protocols are repeated and reported as a spread.
- **Thread oversubscription.** On a loaded machine multi-threaded BLAS spins on the network's tiny matrices: one
  fit at width 15 took more than six minutes against 1.9 s single-threaded (2026-10-05). Consumers pin BLAS to one
  thread for a bake.

## Tradeoffs

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Posterior of the pooled rock factor | exact grid quadrature over the two spreads, Gaussian conditionals in closed form | MCMC (Hamiltonian Monte Carlo) | two unknowns after the conditionals are integrated; deterministic, no dependency, no seed, bounded time, tested against a closed form |
| Prior on the spreads | half-normal, scale 1.0 and 0.5, swept at 0.25, 0.5, 1 and 2 | flat or inverse-gamma | weakly informative with few groups (Gelman 2006); the sweep shows how much the answer is the prior |
| Learner on the residual | monotone histogram gradient boosting on centred inputs | a neural network or a free forest | signs follow from the equation; a small model suits ten sites |
| Interval for the comparators | the published method as written (Gaussian process, quantile boosting) | a tuned model | a comparator tuned on ten sites would not be the published method |

## ADR fit

| ADR | Rule | Where it fits here | Carried by |
|---|---|---|---|
| ADR-0057 | science in a separate package, two contracts | the whole repo | `blastfrag/`, the contracts above |
| ADR-0061 | PyPI by trusted publishing | release | `.github/workflows/publish.yml` |
| ADR-0067 | no em-dash, no emoji | every tracked file | `scripts/check_content_standards.py` |
| ADR-0069 | method vertical with an acceptance criterion | every arm | `features/ladder/requirements.md` |
| ADR-0074 | CI runs cheap checks only, no training | CI | `.github/workflows/ci.yml` (`-m "not slow and not trains"`) |
| ADR-0075 | every requirement names its gate | this document | `scripts/check_sdd.py` in CI |
| ADR-0016, ADR-0071, ADR-0078 | the web shell and its UI floor | do not apply: a library has no UI | none |
