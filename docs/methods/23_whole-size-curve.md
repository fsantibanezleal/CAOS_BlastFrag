# The whole size curve of the next blast

A mean size says little to the people who receive the pile. A crusher cares for the blocks, a loader for the middle, a leach pad for the fines. This page is
for the planner of a mine that photographs its piles and keeps the curve of each one. `predict_curve` (`blastfrag/sizecurve.py`) reads the curves of the
blasts already measured and gives, for any percent from 10 to 90, the size that percent of the next pile will pass, with an interval and the chance of meeting a size.

```python
import blastfrag as bf

pattern = dict(burden_m=5, spacing_m=5.8, bench_height_m=10, hole_diameter_mm=165)
shot = [bf.blast_from_dimensions(str(q), powder_factor_kg_m3=q, **pattern) for q in (0.62, 0.70)]
curves = [{0.2: 0.16, 0.5: 0.41, 0.8: 0.82}, {0.2: 0.13, 0.5: 0.36, 0.8: 0.70}]     # share passing: size in metres
plan = bf.blast_from_dimensions("next", powder_factor_kg_m3=0.80, **pattern)
p = bf.predict_curve([plan], list(zip(shot, curves)), deposit="crystalline", country="Ghana")[0]
p.size_m(0.8)                  # 0.685 m, the size 80 percent of the next pile will pass
p.interval_90_m(0.8)           # (0.469, 0.994)
p.chance(0.8, 0.80)            # 0.81, the chance that 80 percent of it or more is under 80 cm
```

With nothing measured the same plan gets 0.541 m, from 0.203 to 1.441. Both sets of numbers are invented.

---

## 1. Two spreads, one on each side of the mean size

In the coordinate $g(p)=\ln\dfrac{-\ln(1-p)}{\ln 2}$ a Rosin-Rammler curve is a straight line. The curve that image analysis draws of a real pile bends: the slope
under the mean size is not the slope above it. So the size $x_p$ that a share $p$ of the pile passes is

$$
\ln x_p=\ln x_{50}+v\,g(p),\qquad v=\begin{cases}v_c & p>1/2\\ v_f & p<1/2.\end{cases}
$$

The mean size $x_{50}$ is the answer of [the mine hypotheses](21_mine-hypotheses.md), with nothing changed in them. The two spreads come from the mines and quarries
whose papers print two or more points of their curves: 61 for the one above the mean size, 55 for the one under it.

A measured curve is read at 10, 20, 35, 50, 65, 80 and 90 percent, at those its points enclose, on the line between the two points around each. Points under 5 and over 98 percent
are left out first. The mean size is read the same way, unless the blast carries its own `x50_m`, which then wins; a blast whose `x50_m` and curve disagree by more than 5 percent
at half the pile is refused. The spread on each side is the least-squares slope through the mean size.

## 2. What the mine's own curves change

Each spread of a mine is drawn around the mean $m$ of the other mines, with variance $b^2$ between mines and $w^2$ between the blasts of one mine. After $k$ measured curves whose
spreads average $\bar v$, the mine's spread is

$$
\hat v=m+(\bar v-m)\,\frac{k\,b^2}{k\,b^2+w^2},
$$

and what is still unknown of the next blast's curve stays in its size:

$$
\operatorname{var}\ln x_p=\max\left\{\operatorname{var}\ln x_{50}+g(p)^2\left(w^2+\frac{b^2w^2}{k\,b^2+w^2}\right)+2\,g(p)\,c,\;10^{-4}\right\},
$$

where $c$ is the covariance, inside a mine, between the spread and what the design leaves unexplained of the mean size. Every component of the mixture of $\ln x_{50}$ gets that
variance. The floor is at work in ordinary cases: $c$ is one number for all mines, and for the components that take a mine to be very regular it is larger than their variance allows. In the example above
that is 6 to 11 percent of the weight at 65 and 80 percent passing, and a quarter of it with a third curve that agrees with the two. The method was tested with the floor.

| | mean $m$ | $b^2$, between mines | $w^2$, between blasts | $c$ | one curve counts for | three count for |
|---|---|---|---|---|---|---|
| Above the mean size, $v_c$ | 0.720 | 0.038 | 0.029 | -0.022 | 57 % | 80 % |
| Under it, $v_f$ | 0.720 | 0.082 | 0.030 | 0.003 | 73 % | 89 % |

The two sides start at the same mean. They differ in how much mines differ: twice the variance in the fines. The covariance above the mean size is negative, so a pile
coarser than its design says is a little less spread there, and the large sizes are a little less uncertain than the mean size and the spread would make them apart.

A form with a random function in place of the two lines, with a full covariance over the percents, gave the same scores on the 61 mines and was dropped for the simpler one.

## 3. The declared test

The method, its eight numbers, the prior, the list of mines, three claims and the rule of each were fixed and hashed on 2026-12-25 before any curve was scored. The test
was scored twice, as told below. 19 mines, 125 blasts, [none of them among those the method learned from](../data/06_size-curve-sources.md), one to three curves measured. Scores are of the logarithm of the size, at the seven percents, averaged over up to ten
draws of the measured blasts, the blasts left out, the percents, the number of measured curves and the mines. Intervals: 90 percent, 10,000 resamples of mines; then of papers, the two papers of one
author taken as one, 17 in all. `bf.load_curve_test()` returns every figure of this section and the next.

It is compared with three practices, each with a normal as wide as that rule scatters inside the 61 mines, times $\sqrt{1+1/k}$: the mean of the measured curves; a rock factor solved from the
measured mean sizes with Cunningham's uniformity index; the same with the uniformity measured on the curves.

| Claim | Outcome | What was found |
|---|---|---|
| **The distribution over the whole curve**, the main claim | **supported** with mines resampled, narrowly against two of the three; **not supported** with papers resampled | CRPS 0.246: 0.014 lower than the mean of the measured curves (0.027 to 0.0002), 0.039 lower than the rock factor with Cunningham's index (0.071 to 0.009), 0.015 lower than with the measured uniformity (0.029 to 0.001); lower at 12 of the 19 mines each time; the 90 percent interval held 83.9 percent of the blasts, averaged over the mines, and the rule asked for 80 to 97 |
| **The size itself** over the whole curve | **partial**; not supported with papers resampled | error 0.333: 0.018 lower than the mean of the curves (0.036 lower to 0.002 higher), 0.059 lower than Cunningham's index (0.100 to 0.021), 0.019 lower than the measured uniformity (0.040 lower to 0.001 higher) |
| **The distribution at 80 and 90 percent** alone, 16 mines | **supported** | CRPS 0.016 lower than the mean of the curves (0.031 to 0.003), 0.034 lower than Cunningham's index (0.046 to 0.022), 0.033 lower than the measured uniformity (0.065 to 0.006) |

**With papers resampled the main claim stands at zero.** The interval against the mean of the measured curves ends at 0.00001 above it, and its side depends on the draw: in 40 repetitions of the resampling it ends below
zero 13 times. With mines resampled it does so in all 40. The other five comparisons of the two supported claims keep their side in all 40, whichever is resampled.

**These figures are of a second run.** The declaration reads a size between two printed points on the line through the two that enclose it. In the first run, the mean size of six of the 125 blasts, whose papers print none, was read from the two points nearest
to half the pile, both on one side of it. An independent review of this package found it. With the declared reading those sizes move by about 2 percent at most and one outcome changes: the main claim with papers resampled was
supported in the first run, by 0.00001. `load_curve_test()["first_run"]` keeps it.

**The size claim is not a claim of this package.** Nothing here says that the predicted size is closer than that of the practices over the whole curve. What the test supports is the statement as a
whole: a size with the uncertainty that goes with it.

| CRPS of the logarithm of the size, by percent passing | 10 | 20 | 35 | 50 | 65 | 80 | 90 | Whole curve |
|---|---|---|---|---|---|---|---|---|
| Mines | 9 | 14 | 15 | 18 | 17 | 16 | 9 | 19 |
| This method | 0.373 | 0.359 | 0.299 | 0.235 | 0.228 | 0.224 | 0.159 | 0.246 |
| Mean of the measured curves | 0.399 | 0.353 | 0.317 | 0.258 | 0.247 | 0.246 | 0.172 | 0.260 |
| Rock factor, Cunningham's index | 0.510 | 0.441 | 0.315 | 0.237 | 0.237 | 0.248 | 0.209 | 0.285 |
| Rock factor, measured uniformity | 0.409 | 0.358 | 0.291 | 0.237 | 0.234 | 0.240 | 0.250 | 0.261 |
| Blasts held by this method's interval | 85 % | 76 % | 78 % | 83 % | 82 % | 83 % | 94 % | 84 % |

| Error of the logarithm of the size, whole curve | |
|---|---|
| This method | 0.333 |
| Rock factor solved from the measured blasts, with the mean shape of their curves | 0.333 |
| Gradient boosting, moved the same way, with the measured shape | 0.347 |
| Mean of the measured curves | 0.350 |
| Rock factor, measured uniformity | 0.351 |
| Random forest, a third of the inputs per split; all of them | 0.352; 0.354 |
| Rock factor, Cunningham's index | 0.392 |

**The second row is a fourth practice, and at these 19 mines it is level with this method.** It moves the mean of the measured curves by what Kuznetsov's equation says of the change of design. The declaration compared it in size alone. Given
a normal like the other three after the test, its CRPS is 0.2485 against 0.2465: 0.002 higher, with an interval from 0.008 lower to 0.012 higher, and at 80 and 90 percent 0.003 higher (0.009 lower to 0.014 higher). At the 61 mines the two spreads
came from, each predicted from the mines of the other papers, the same rule is clearly behind (0.240 against 0.215; 0.017 to 0.034 higher), but the method was chosen on those mines. So the declared claim holds against the three practices it named, and whether this method is better than the fourth is
open.

**At four quarries that sieved their fines the sizes of the fourth practice came closer.** Ouchterlony, Sanchidrian and Moser (2017) print the curves of 15 blasts at Barap, Vandle and Langasen, and Sanchidrian et al. (2022) those of 11 at El Aljibe. None of these curves is behind the two spreads.
They are no test: they were scored after it, the four quarries were known, and their mean sizes are in the released prior, so each was scored with a prior learned from the other mines.

| CRPS of the logarithm of the size, 20 to 80 percent, one or two curves measured | Barap | Vandle | Langasen | El Aljibe | Mean |
|---|---|---|---|---|---|
| Blasts | 7 | 4 | 4 | 11 | 26 |
| This method | 0.190 | 0.130 | 0.134 | 0.197 | 0.163 |
| Mean of the measured curves | 0.155 | 0.137 | 0.158 | 0.285 | 0.184 |
| Rock factor solved from the measured blasts, with the mean shape of their curves | 0.155 | 0.142 | 0.096 | 0.169 | 0.141 |

The error of the logarithm of the size is 0.197 for the fourth practice, 0.234 for this method and 0.250 for the mean of the measured curves.

**Part of the lead in the table is a width.** There the normal of the two practices is as wide as their errors scatter inside the other three quarries, which sieve too. The spreads of this method come from mines that photograph, where the same rule scatters almost twice as much:

| Standard deviation of the logarithm of the size around the fourth practice, one mine at a time | 20 % | 35 % | 50 % | 65 % | 80 % |
|---|---|---|---|---|---|
| Inside the 61 mines the two spreads came from, all photographed | 0.424 | 0.372 | 0.337 | 0.327 | 0.320 |
| Inside three of the four quarries, the mean of the four choices | 0.281 | 0.193 | 0.195 | 0.175 | 0.148 |

Given the first row, as it was at the 19 mines, the fourth practice has a CRPS of 0.159 at these quarries (0.169, 0.160, 0.128 and 0.178), level with the 0.163 of this method, and its 90 percent interval holds 99.9 percent of the sizes. So its sizes are closer here whatever the width, and its distribution is better only for someone who already knows how piles scatter where they are sieved.

The mean sizes of these quarries follow Kuznetsov's equation: at 50 percent passing, where the shape plays no part, the rock factor scores 0.137 against 0.155 with the scatter of the other quarries, and 0.152 with that of the mines that photograph. And at two of them, Langasen and El Aljibe, the fines have a longer tail than photographs show: their mean spreads are 1.2 to 1.5, where the 61 mines average 0.72. This method moves the spreads of a mine towards those
of mines that photograph, and here that is the wrong way. Its 90 percent interval held 96 percent of the sizes, wider than it needs to be. **A mine that sieves its piles should score both on its own blasts before it relies on this one.**

## 4. Where the gain is, and where it is not

Computed after the outcomes were known, on the same scores. None of this is a claim.

- **In the first curve, against the mean of the curves.** With one curve measured the CRPS is 0.256 against 0.276 for the mean of the curves (19 mines). At the 13 mines with enough blasts for all three numbers of curves it is 0.237 against 0.256 with one,
  0.220 against 0.230 with two and 0.211 against 0.213 with three: by then the two are level. Against the two solved rock factors it does not shrink that way: 0.035 and 0.010 with one curve at the 19 mines, 0.062 and 0.030 with three at the 13.
- **In the middle and the blocks, not in the fines.** At 10 and 20 percent passing the CRPS is 0.002 above that of the mean of the measured curves (0.027 lower to 0.044 higher, 14 mines).
- **The interval is a little narrow.** It held 84 percent and not 90. At four mines it held 53 to 72 percent.
- **At the mines with a filled length too.** At the six mines whose burden, spacing or bench height nobody printed the CRPS is 0.233 against 0.250 for the mean of the curves; at the other 13, 0.253 against 0.265. What a missing length costs
  is measured in section 5.

## 5. A design with a length missing

The mine hypotheses need the burden, the spacing and the bench height. Many logs, and many papers, leave one out. `blasts_from_partial_dimensions` (`blastfrag/partial.py`) fills it from the
median ratios of 139 mines and quarries (101 to 107 of them for the diameter, the stemming and the burden in metres), and names what it filled, so the method uses the number in the design term and never takes it for a printed input.
A burden or a bench height is filled with one number for the mine; a spacing follows the burden of its blast. Where no blast gives a length and the others do not change, the filled one changes nothing between two blasts.

| Ratio | Median over the mines |
|---|---|
| Spacing over burden | 1.154 |
| Bench height over burden | 2.688 |
| Burden over hole diameter | 27.6 |
| Stemming over burden | 0.894 |
| Burden | 3.81 m |

The burden comes from the mine's median spacing, else from its hole diameter, else half way in logarithms between the usual burden and the one its stemming or its bench height would give. At 54 mines whose lengths are known, hiding
the bench height left the CRPS of the curve at 0.215, and hiding burden, spacing and bench height took it to 0.221.

```python
rows = [dict(powder_factor_kg_m3=q, hole_diameter_mm=165) for q in (0.62, 0.70, 0.80)]     # nobody wrote the pattern down
first, second, plan = bf.blasts_from_partial_dimensions(rows)
p = bf.predict_curve([plan], list(zip((first, second), curves)), deposit="crystalline", country="Ghana")[0]
p.size_m(0.8), p.chance(0.8, 0.80)      # 0.682 m, 0.82
```

## 6. Limits

- **It predicts what the photographs will say.** All 19 mines measured with image analysis (Split-Desktop at twelve, WipFrag at seven), which misses fines and what lies under the surface. None sieved, and at four quarries that did, the sizes of a simpler rule came closer (section 3). Holes of 38 mm or more.
- **The mines of the test**: eight in Indonesia, three in Turkey, three in Portugal, two in Nigeria, two in Ghana, one in Algeria. Two are gold mines. None carries the label of the altered deposits (porphyry, skarn, epithermal).
- **One share of each blast had been scored at seven of the 19 the same day**, in the test of [the share passing one size](22_share-passing-one-size.md). At the other twelve every comparison with the three practices goes the same way, with means alone, and the fourth is closer than this method in size (0.279 against 0.285). The declaration states
  one more size that was seen before it, outside the range that is scored.
- **From 10 to 90 percent, after one to three curves.** The function refuses other percents. It answers with nothing measured and with more curves, where no declared test covers it.
- **Any one prediction can be far off.** The mean error of 0.33 in the logarithm is a factor of 1.4.
- **Each percent is a distribution of its own.** The predicted sizes always grow with the percent. The ends of their intervals can cross at a mine whose fines have almost one size: with a fine spread near 0.25 the interval
  at 10 percent can end above the one at 20.

---

## Sources

- F. Ouchterlony, J. A. Sanchidrian and P. Moser (2017). Percentile fragment size predictions for blasted rock and the fragmentation-energy fan. *Rock Mechanics and Rock Engineering* 50, 751-779. [doi:10.1007/s00603-016-1094-x](https://doi.org/10.1007/s00603-016-1094-x)
- J. A. Sanchidrian, P. Segarra, F. Ouchterlony and S. Gomez (2022). The influential role of powder factor vs. delay in full-scale blasting: a perspective through the fragment size-energy fan. *Rock Mechanics and Rock Engineering* 55, 4209-4236. [doi:10.1007/s00603-022-02856-1](https://doi.org/10.1007/s00603-022-02856-1)
- P. Rosin and E. Rammler (1933). The laws governing the fineness of powdered coal. *Journal of the Institute of Fuel* 7, 29-36.
- C. V. B. Cunningham (1983). The Kuz-Ram model for prediction of fragmentation from blasting. *Proc. 1st Int. Symp. on Rock Fragmentation by Blasting*, Lulea, 439-453.
- T. Gneiting and A. E. Raftery (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association* 102(477), 359-378.
  [doi:10.1198/016214506000001437](https://doi.org/10.1198/016214506000001437)
