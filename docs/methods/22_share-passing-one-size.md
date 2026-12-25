# The share of the pile passing one size

Many mines never report a mean size. They report one number per blast: the percent of the pile over the size their crusher or their loader
takes, or the percent that passes it. This page is for the planner of such a mine. `predict_passing` (`blastfrag/passing.py`) reads that number at the
blasts already measured and predicts it for the next one, with an interval and the chance of reaching a target.

```python
import blastfrag as bf

pattern = dict(burden_m=3, spacing_m=3.5, bench_height_m=6, hole_diameter_mm=76)
shot = [(bf.blast_from_dimensions(str(i), powder_factor_kg_m3=q, **pattern), share)
        for i, (q, share) in enumerate([(0.30, 0.78), (0.33, 0.84)])]           # 78 and 84 percent under 60 cm
plan = bf.blast_from_dimensions("next", powder_factor_kg_m3=0.40, **pattern)
p = bf.predict_passing([plan], shot, size_m=0.60, deposit="crystalline", country="Indonesia")[0]
p.passing                      # 0.826
p.interval_90                  # (0.534, 0.980)
p.chance_of_at_least(0.80)     # 0.57
p.x50_m                        # 0.308 m, the mean size that share implies
```

With nothing measured the same plan gets 73.7 percent and an interval from 31.6 to 99.1. Both sets of numbers are invented.

---

## 1. From a share to a size, and back

A Rosin-Rammler curve is a line in the right coordinates. With $p$ the share passing the size $x_p$,

$$
\ln x_p=\ln x_{50}+v\,g(p),\qquad g(p)=\ln\frac{-\ln(1-p)}{\ln 2},
$$

where the spread $v$ is the inverse of the uniformity index. So a share $p$ measured at a size $s$ is a mean size,

$$
\ln x_{50}=\ln s-v\,g(p),
$$

as soon as $v$ is known. A mine that reports one share does not know it. Here it is the mean of 61 mines and quarries whose papers print two or more points of
their curves, $v=0.723$ (a uniformity index of 1.38).

The measured shares become mean sizes, [the mine hypotheses](21_mine-hypotheses.md) predict the next one with nothing changed in them, and the answer goes back to
a share at $s$ on the same line. A share under 0.5 or over 99.5 percent is read as those ends, so a pile without blocks counts as one with half a percent of
them.

## 2. What a share does not say

No two curves are equally steep. If the spread of a blast is $v_j$ and not $v$, the size read from its share is off by $(v_j-v)\,g(p)$: nothing where half
the pile passes, much where almost all of it does. At the 61 mines the spread has a standard deviation of 0.21 between mines and of 0.17 between the blasts of one
mine. So the variance of every component of the answer grows by

$$
(0.21^2+0.17^2)\,g(\hat p)^2,
$$

with $\hat p$ the predicted share. The share itself does not move.

| Predicted share passing | 50 % | 70 % | 80 % | 90 % | 95 % | 99 % |
|---|---|---|---|---|---|---|
| Standard deviation of the added error of $\ln x_{50}$ | 0 | 0.15 | 0.23 | 0.32 | 0.40 | 0.51 |

## 3. The declared test

The method, the prior, the list of mines, two questions and the rule of each were fixed and hashed on 2026-12-25, before any share was scored. The prior is the one that ships,
which none of the 20 mines helped to learn. The test was run once; `bf.load_passing_test()` returns its figures, mine by mine. Score: mean absolute error of the share over the blasts not
measured, over 40 draws of the measured ones, averaged per mine over one, two and three measured blasts, then over mines. Intervals: 90 percent, mines resampled 10,000 times, and the same with clusters
of mines resampled (five quarries of one district are one cluster).

| Question | Outcome | What was found, in points of share |
|---|---|---|
| **The share**, after 1 to 3 measured blasts | **supported**, mines or clusters resampled | error 10.7; 1.6 lower than the mean of the measured shares (0.8 to 2.5) and 0.7 lower than a rock factor solved from them (0.2 to 1.2) |
| **The interval**, the main claim of the declaration | **refuted** | the distribution scores better than a normal at either of the two (CRPS 1.1 and 0.5 lower, both intervals below zero), but its 90 percent interval held 73.5 percent of the blasts, under the 80 declared |

| Measured blasts | 1 | 2 | 3 |
|---|---|---|---|
| Mines | 20 | 18 | 18 |
| This method, error in points of share | 11.8 | 10.4 | 10.0 |
| Mean of the measured shares | 13.5 | 12.0 | 11.5 |
| Rock factor solved from them, spread of this page | 12.5 | 11.2 | 10.8 |
| Rock factor solved from them, Cunningham's uniformity index | 12.3 | 11.0 | 10.6 |
| Random forest, a third of the inputs per split | 13.5 | 12.0 | 11.4 |
| Random forest | 13.5 | 12.1 | 11.4 |
| Gradient boosting | 13.6 | 12.3 | 11.7 |

The learners were trained on the same 139 mines, told the rock and the country, and moved by their mean error at the measured blasts. The declaration also named the mean rock factor of those mines; moved the same way it is the rock
factor solved from the measured blasts, so it has no row of its own. Against the rock factor with Cunningham's uniformity index the
gain is 0.5 points and not certain (1.2 lower to 0.2 higher); the rule asked only that the mean be lower.

The interval that was tested is the one without section 2.

## 4. After the test: why the interval was too narrow

Two things, both found on the same mines once they were open.

- **Piles without blocks.** Seven of the 20 mines print blasts with 100 percent passing, 28 in all. No continuous distribution reaches 100, so the test counted those as misses at any
  width. Read as 99.5 percent, as the method reads them, the interval held 82 percent.
- **The spread of the curves**, which section 2 now adds. Its two numbers come from the printed curves of the 61 other mines, not from the 20.

| Where | Mines | Blasts held, as tested (100 read as 99.5) | Blasts held, with section 2 | CRPS as tested, points | CRPS with section 2, points |
|---|---|---|---|---|---|
| The mines of the test | 20 | 82.3 % | 90.0 % | 7.7 | 7.5 |
| Mines the prior learned from, at their 80 percent size | 61 | 86.9 % | 92.5 % | 8.4 | 8.4 |
| Those of them printed that far, at their 95 percent size | 32 | 85.5 % | 94.7 % | 5.8 | 5.8 |

A simulation shows where the widened interval departs from its own model. Of ten million mines drawn from the prior, each with a steepness of its own, those that show the measured shares of an example have a next pile
between two percents nine times in ten. In the two examples of
[Fragmenta's notebook 07-06](https://github.com/fsantibanezleal/CAOS_Fragmenta/blob/main/notebooks/en/07-learning-at-a-new-mine/06-the-percent-under-one-size.ipynb) the lower end this
method states is 5 to 7 points under that, and the upper end up to 2. The lower end has a reason: what is steady in the steepness of a mine is already in its measured shares and cancels on the way back, and the formula adds it
again. The caution is kept: without the repeated part the interval held 87.1 percent of the blasts at the 20 mines, with it 90.0, at the same score. That part does not explain the upper end.

**No declared test covers the widened interval.** The figures at the 20 mines were measured after they were opened. The two numbers of section 2 were read at the other 61, where each mine was predicted from the mines
of the other papers. The widening buys coverage and not a better score: the CRPS moves by about a tenth of a point at most, with intervals that include zero, and at the 95 percent size the interval is now wider than it has to be.

## 5. Limits

- **It answers for the kind of mine it was tested on**: 18 of the 20 are in Indonesia. Of the 20, nine work coal overburden, seven are quarries of andesite or another crystalline rock and four of limestone. No metal mine is among them. 13 of the 20
  papers come from one university's journal. [Their list](../data/05_share-passing-sources.md).
- **It predicts what the photographs will say.** 19 of the 20 measured with image analysis, which misses fines and often misses what lies under the surface.
- **With nothing measured, or more than three blasts, nothing has tested it.** The function answers there too.
- **One size.** The measured shares and the answer are at the same size. Two sizes per blast say how steep the curve is, and this method does not read that.
- **An error of ten points is large.** It is what is left after one to three blasts; at single mines it went from 4 to 18 points.
- **Most of the gain comes from what the other mines teach**, as section 6 of [the mine hypotheses](21_mine-hypotheses.md) measures for mean sizes; it was not measured again for shares.

---

## Sources

- P. Rosin and E. Rammler (1933). The laws governing the fineness of powdered coal. *Journal of the Institute of Fuel* 7, 29-36.
- C. V. B. Cunningham (1983). The Kuz-Ram model for prediction of fragmentation from blasting. *Proc. 1st Int. Symp. on Rock Fragmentation by Blasting*, Lulea, 439-453.
- T. Gneiting and A. E. Raftery (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association* 102(477), 359-378.
  [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
