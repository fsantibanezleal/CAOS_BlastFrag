# Design: the whole size curve of the next blast

## Why

The mean size is not what a crusher, a loader or a leach pad asks for. A mine that photographs its piles has the whole curve of each, and the package could use one point of it.

A test was declared before scoring, on 19 mines neither the prior nor the spreads had seen. After one to three measured curves it supports the stated distribution over the whole curve and at the 80 and
90 percent sizes alone, against the mean of the measured curves and two rock factors solved from the measured blasts. It does not support that the size itself is closer.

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
| A missing length | filled for the whole mine and named | refused; filled blast by blast | six of the 19 mines need it; one number per mine adds nothing between blasts |

## Limits

All 19 mines measured on photographs. The gain over the mean of the measured curves is in the first curve, and none of it in the fines. A fourth practice, the rock factor solved from the measured blasts with the mean shape of their curves,
was declared in size only; scored as a distribution afterwards it is level with the method at the 19 mines and behind it at the 61 open ones.
