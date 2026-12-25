# Design: the share of the pile passing one size

## Why

Many mines never report a mean size. They report one number per blast: the percent of the pile that stays over the size their crusher or
their loader takes, or the percent that passes it. `MineHypotheses.predict` reads mean sizes only, so it cannot help them.

A test was declared before scoring, on 20 mines the released prior had not seen. After one to three blasts measured that way it
supports the predicted share against both usual practices, the mean of the measured shares and a rock factor solved from them. It refutes the
interval, which held 73.5 percent of the blasts.

## What

- **`predict_passing(blasts, measured, size_m=, deposit=, country=)`**: one mine and one size per call; `measured` holds pairs of a blast and its share; the
  answer is a `PassingPrediction` per blast, with the share, its interval, the mean size it implies and the distribution.
- **`size_from_passing(passing, size_m)`** and **`passing_from_size(x50_m, size_m)`**: the line both ways.
- **`load_passing_test()`** (`blastfrag.passing-test/v1`): the declared test's figures and outcomes, and what was measured after it.

## Decisions

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| Between a share and a size | the Rosin-Rammler line with one spread, the mean of 61 mines | the mean curve of those mines | they tie on the open mines; one learned number in place of eight |
| Where the mine hypotheses change | nowhere: the reading goes in as a size and the answer comes back | a share as a second kind of observation inside them | the test covers the released method and prior as they are |
| The interval | that of the test, widened by the variance of the spread between mines and between blasts | the interval as tested; the error also in the weights and the conditioning | the tested one is refuted; the second does as well and moves the tested point |
| The size of that variance | read from the printed curves of the 61 mines | fitted on the 20 mines of the test | the 20 are then a check of it, although one made after the test |
| A share of 0 or 100 percent | held at 0.5 and 99.5 percent | refused | piles without blocks are common and say something |
| Several sizes in one call | refused | one reading per blast at its own size | not what the test asked |

## Limits

18 of the 20 mines of the test are in Indonesia, most of them coal overburden or andesite quarries, measured from photographs. The widened interval has no declared test.
