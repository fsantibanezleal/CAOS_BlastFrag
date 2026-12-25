# Design: the whole size curve of the next blast

## Why

The mean size is not what a crusher, a loader or a leach pad asks for. A mine that photographs its piles has the whole curve of each, and the package could use one point of it.

A test was declared before scoring, on 19 mines neither the prior nor the spreads had seen. After one to three measured curves it supports the stated distribution at the 80 and
90 percent sizes and, narrowly, over the whole curve, against the mean of the measured curves and two rock factors solved from the measured blasts. With papers resampled in place of mines the whole curve is not supported. It does not support that the size itself is closer.

## What

- **`predict_curve(blasts, measured, deposit=, country=)`**: one mine per call; `measured` holds pairs of a blast and its curve, `{share: size in metres}`. The answer is a `CurvePrediction` per blast.
- **`CurvePrediction`**: `size_m(share)`, `interval_90_m(share)`, `chance(share, size)`, `distribution(share)`, and the two spreads of the mine with their variance.
- **`blasts_from_partial_dimensions(designs)`**: the blasts of one mine from whatever lengths each gives.
- **`load_curve_test()`** (`blastfrag.curve-test/v1`): the declared test's figures and outcomes, and the same scores by group, named as computed after the test.

## Decisions

| Decision | Chosen | Rejected | Why |
|---|---|---|---|
| The shape | two lines that meet at the mean size | one line; a random function with a full covariance over the percents | one line does not follow both ends; the random function tied on the open mines |
| The interval | as tested, 83.9 percent of the blasts held | widened to 90 percent on the same mines | the tested one is inside its declared range, and a widened one would have no test |
| The percents answered | 10 to 90 | all | the test covers no other |
| A curve that does not enclose half the pile | refused, unless the blast carries its mean size | its mean size extrapolated | the test took such a size up to 20 points of percent away; a caller should say so and not have it done silently |
| The mean size between two points | read on the line through the two that enclose half the pile | through the two nearest to it | the declaration states it; the first run of the test used the nearest two for six blasts, and the test was scored again |
| A blast that carries its mean size and a curve | the mean size wins; a disagreement of more than 5 percent at half the pile is refused | silently one or the other | a caller cannot see which was used |
| A missing length | filled from the usual ratios and named: one burden and one bench height for the mine, a spacing that follows each burden | refused; filled blast by blast | six of the 19 mines need it |
| A length that is not a positive number | refused, `None` and NaN apart | filled in silence | a sign or a unit typed wrong is not a missing number |

## Limits

All 19 mines measured on photographs. The gain over the mean of the measured curves is in the first curve, and none of it in the fines. A fourth practice, the rock factor solved from the measured blasts with the mean shape of their curves,
was declared in size only; scored as a distribution afterwards it is level with the method at the 19 mines, behind it at the 61 open ones and its sizes are closer at four quarries that sieved their fines (an error of 0.197 against 0.234; its CRPS is 0.141 against 0.163 with the scatter of the other quarries and 0.159 with that of the open mines).
