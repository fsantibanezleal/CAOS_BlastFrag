# Design: the mine hypotheses

## Why

After one to three measured blasts a planner has two usual answers: the mean of the measured sizes, and a rock factor
solved backwards from them. Neither says how far the next blast may fall from it. The predictive distribution of the
shrunk anchor (0.8.0) says it with variances learned from the ten sites of the corpus, the same for every mine. A test
declared before scoring, on 37 sites no training data contains, supports the uncertainty of a method in which every mine
has its own level, strength of response, like-design residual and scatter, each a value of a small grid whose weights
come from other mines and are revised by the measured blasts.

## What

- **`MineHypotheses.predict(blasts, measured, deposit=, country=)`**: one mine per call, the point, the interval and the
  mixture.
- **`MineHypotheses.beliefs(measured)`**: the four tables of weights after the measured blasts, for a reader who wants
  to see what they said.
- **`blast_from_dimensions`**: a `Blast` from burden, spacing, bench height and powder factor; what is left out stays
  unknown.
- **`learn_mine_prior(mines)`**: the learner, and the way the shipped prior was made.
- **`data/mine_hypotheses_prior.json`** (`blastfrag.mine-prior/v1`): learned quantities only.
- **`load_mine_hypotheses_test()`** (`blastfrag.mine-hypotheses-test/v1`): the declared test's figures and outcomes, so that a
  product quotes them instead of typing them.

## Decisions

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Uncertainty of the scales | a mixture over a fixed grid | one spread for all mines; sampling | the single spread treats a quiet mine as an average one; the grid is exact, has no seed and costs milliseconds |
| Where it lives | a class of its own, not an `Arm` in `default_arms()` | an arm of the benchmark | the benchmark fits every arm on the corpus alone; this prior is learned on 139 sites, the corpus among them |
| What ships | learned quantities, with the list of sources | the rows | many sources print no licence that allows their rows |
| Missing inputs | unknown, at the mean of the mines | imputed values | a guessed modulus would move the answer without a reason |
| A country that is not given | as one nobody has seen | no added variance | the reader should pay for what is not said |
| What the page says of the point | the test refuted its gain | the cross-validation, where the gain is clear | the form was chosen on those sites |

## Limits

The prior that ships was learned after the test, with the 37 sites of the test among its mines: the test covers the
method, not this prior.
