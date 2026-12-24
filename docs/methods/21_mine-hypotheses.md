# The mine hypotheses

A method of this package for the planner of a mine that has measured a few blasts, or none
(`blastfrag/minehypotheses.py`, class `MineHypotheses`). It returns the size of the next blast, its 90 percent interval
and its whole distribution. What it adds is in the interval: **how much three measured blasts are worth depends on the
mine**, and the method lets the measured blasts say it. On average most of its gain over the usual practices comes from
what it has learned from other mines, and little from that reweighing (section 6).

```python
import math
import blastfrag as bf

model = bf.MineHypotheses()
shot = [bf.blast_from_dimensions(str(i), burden_m=3, spacing_m=3.5, bench_height_m=10, hole_diameter_mm=102,
                                 stemming_m=2.5, powder_factor_kg_m3=q, x50_m=x)
        for i, (q, x) in enumerate([(0.50, 0.30), (0.55, 0.29), (0.50, 0.31)])]
plan = bf.blast_from_dimensions("next", burden_m=3, spacing_m=3.5, bench_height_m=10, hole_diameter_mm=102,
                                stemming_m=2.5, powder_factor_kg_m3=0.60)
p = model.predict([plan], measured=shot, deposit="carbonate", country="Turkey")[0]
p.x50_m                                  # 0.285 m
p.interval_90_m                          # (0.220, 0.367) m
p.distribution.cdf(math.log(0.40))       # 0.98, the probability of a size below 0.40 m
```

With 0.18, 0.52 and 0.27 m measured in place of 0.30, 0.29 and 0.31 the point is almost the same, 0.291 m, and the
interval is 0.131 to 0.634 m. Both sets are three blasts of similar design; the second says that this mine's blasts
differ, and the method believes it.

---

## 1. The model

A mine is one of 450 hypotheses, the combinations of four things a mine can be. Under a hypothesis $h$ the logarithms of
the sizes of its blasts are jointly Gaussian:

$$
\ln x_{50,i} \;=\; \mathbf f_i^\top \boldsymbol\beta \;+\; a \;+\; s\,z_i \;+\; g(\mathbf d_i) \;+\; e_i,
\qquad
z_i = k_i - \bar k,\quad k_i=-0.8\ln q_i+\tfrac16\ln(q_iB_iS_iH_i),
$$

| Term | What it is | Values its scale can take |
|---|---|---|
| $a\sim N(0,\sigma_a^2)$ | the level of the mine | $\sigma_a$: 0.25, 0.5, 1.0 |
| $s\sim N(0,\sigma_s^2)$ | how strongly its sizes answer to Kuznetsov's design term, around the shared slope | $\sigma_s$: 0.05, 0.35, 0.9 |
| $g$ | what blasts of like design share beyond that, $\operatorname{cov}(g_i,g_j)=\sigma_g^2\exp\!\big(-\lVert\mathbf d_i-\mathbf d_j\rVert^2/2\ell^2\big)$ | none, or $\sigma_g$: 0.1, 0.22, 0.45 with $\ell$: 0.05, 0.2, 0.7 |
| $e_i\sim N(0,\sigma_e^2)$ | the scatter of single blasts | $\sigma_e$: 0.05, 0.1, 0.18, 0.3, 0.6 |

$\mathbf d$ holds the logarithms of the eight inputs: burden, $S/B$, $H/B$, $B/D$, $T/B$, powder factor $q$, in-situ
block size and Young's modulus. The covariance of the blasts of a mine under $h$ is

$$
K^{(h)}_{ij}=\sigma_a^2+\sigma_s^2z_iz_j+\sigma_g^2e^{-\lVert\mathbf d_i-\mathbf d_j\rVert^2/2\ell^2}+\sigma_e^2\,\delta_{ij}.
$$

**What all mines share**, $\mathbf f^\top\boldsymbol\beta$: a mean; a level for sizes whose fines were counted by
sieving; a slope on $z$ for each of the two ways of measuring; slopes on the block size and the modulus; slopes on the
four pattern ratios for sizes read on photographs; a level for what the mine works and one for its country. The last two
are the two facts a planner always knows. Their levels are Gaussian with spreads learned from the mines; a country
nobody has seen adds its spread to the uncertainty and moves nothing.

**What is learned, and how.** Each of the four scales has a table of weights, $\pi_a,\pi_s,\pi_g,\pi_e$, and the weight
of a hypothesis is the product of its four entries. Expectation maximisation over the mines: at each round the
probability of every hypothesis at every mine,

$$
w^{(h)}_m\;\propto\;\pi^{(h)}\,\big|K^{(h)}_m\big|^{-1/2}\exp\!\Big(-\tfrac12\,\mathbf r_m^\top \big(K^{(h)}_m\big)^{-1}\mathbf r_m\Big),
\qquad \mathbf r_m=\mathbf y_m-F_m\boldsymbol\beta ,
$$

then the tables again as the mean of those probabilities (with one count added per entry), and $\boldsymbol\beta$ by
generalised least squares under a weak Gaussian prior of precision $\Lambda_0$ and mean $\boldsymbol\beta_0$, with
$P_m=\sum_h w^{(h)}_m\big(K^{(h)}_m\big)^{-1}$:

$$
\Lambda=\Lambda_0+\sum_m F_m^\top P_m F_m,\qquad
\boldsymbol\beta=\Lambda^{-1}\Big(\Lambda_0\boldsymbol\beta_0+\sum_m F_m^\top P_m\,\mathbf y_m\Big).
$$

Twelve rounds without the two facts, twelve with them. The covariance of $\boldsymbol\beta$, $V=\Lambda^{-1}$, stays in
the prediction.

## 2. The prediction

With the measured blasts $R$ of the new mine and a planned blast $*$, let $C^{(h)}=K^{(h)}+FVF^\top+\upsilon^2$, where
$\upsilon^2$ is the variance of a country or a family nobody has seen. The measured blasts do two things.

1. **They reweigh the hypotheses:** $w^{(h)}\propto\pi^{(h)}\,N\big(\mathbf
   y_R;\,F_R\boldsymbol\beta,\,C^{(h)}_{RR}\big)$.
2. **They condition each one:**

$$
\mu^{(h)}=\mathbf f_*^\top\boldsymbol\beta+C^{(h)}_{*R}\big(C^{(h)}_{RR}\big)^{-1}(\mathbf y_R-F_R\boldsymbol\beta),\qquad
v^{(h)}=C^{(h)}_{**}-C^{(h)}_{*R}\big(C^{(h)}_{RR}\big)^{-1}C^{(h)}_{R*}.
$$

The answer is the mixture $\sum_h w^{(h)}N(\mu^{(h)},v^{(h)})$ of $\ln x_{50}$: the point is the exponential of its
mean, the interval its 5 and 95 percent quantiles. `model.beliefs(measured)` returns the four tables after the measured
blasts, so that a reader can see what the mine said about itself.

One blast says little about scatter; the second and the third say most. In the example above the weight of the two
smallest scatters goes from 0.41 with nothing measured to 0.46 after one quiet blast and 0.82 after three, and to 0.01
after the three that differ.

## 3. The prior that ships

`blastfrag/data/mine_hypotheses_prior.json` holds the four tables, $\boldsymbol\beta$ with $V$, the two spreads and the
constants that centre the inputs. It was learned with `learn_mine_prior` from 1,058 measured blasts of 139 sites; [their
sources](../data/04_mine-hypotheses-sources.md) are listed, their rows are not shipped.

| Scale | Weights over its values |
|---|---|
| level 0.25, 0.5, 1.0 | 0.67, 0.30, 0.03 |
| strength 0.05, 0.35, 0.9 | 0.36, 0.49, 0.15 |
| scatter 0.05, 0.1, 0.18, 0.3, 0.6 | 0.13, 0.28, 0.32, 0.21, 0.05 |

The shared slope on Kuznetsov's design term is 0.31 for sizes read on photographs and 0.58 for counted fines, not 1:
across the 139 sites the measured size answers to the design at a fraction of the strength the equation gives it. Mines
of the altered family (porphyry, skarn, epithermal) sit 0.45 lower in $\ln x_{50}$ than the mean and Peruvian mines
another 0.51 lower; the two overlap in the data (most of the altered mines are in Peru), so neither number is an effect
of its own.

`learn_mine_prior(mines)` learns the same object from any set of mines; a company with many pits can learn its own.

## 4. The declared test

The method, its training data (768 blasts of 97 sites), the list of test sites, four questions and the rule of each were
fixed and hashed on 2026-12-24, before any size of the 37 test sites (264 blasts, 22 papers) was scored. The test was
run once, and `bf.load_mine_hypotheses_test()` returns all its figures, site by site. Score: mean absolute error of $\ln x_{50}$ over the blasts not revealed, over 40 draws of the revealed ones,
averaged per site and then over sites; 90 percent intervals by resampling sites, 10,000 times, with the same by
resampling papers beside.

| Question | Outcome | What was found |
|---|---|---|
| **The stated uncertainty** after 1 to 3 measured blasts, 25 sites | **supported**, sites or papers resampled | the CRPS is 0.015 lower (0.003 to 0.030) than that of a normal at the mean of the measured blasts and 0.019 lower (0.003 to 0.036) than that of a normal at the back-solved rock factor, each with the variance of the training sites; the 90 percent intervals held 88.5 percent of the blasts |
| **Nothing measured**, the two facts known, 37 sites | supported with sites resampled, **refuted with papers resampled** | 0.467 against 0.517 without the two facts, -0.049 (-0.101 to -0.004; papers -0.109 to +0.0004) |
| **The point** after 1 to 3 measured blasts, 25 sites | **refuted** | errors 0.298, 0.274, 0.247 after 1, 2 and 3 blasts, against the mean of the measured blasts 0.322, 0.288, 0.249: -0.016 (-0.036 to +0.002); against the back-solved factor -0.020 (-0.045 to +0.003) |
| **The point** after 5 to 20 measured blasts, 14 sites | **refuted** | -0.003 (-0.016 to +0.009) against the mean of the measured blasts, -0.028 (-0.063 to +0.003) against the back-solved factor |

So the use the test supports is the stated uncertainty. **The point is not shown to be better than the mean of the
measured blasts or than a rock factor solved backwards from them.** With nothing measured, four other methods told the
same two facts did better in the same test: a random forest 0.418, gradient boosting 0.431, a Gaussian process 0.437 and
the mean rock factor 0.457, against 0.467.

The 37 sites are mostly limestone and calcite quarries, 20 of them in Turkey; four are copper or gold mines. At five of
them the sizes of two blasts each had been printed in transcription notes before the declaration; at the 32 others the
CRPS differences are -0.016 and -0.021 and the coverage 89.2 percent.

## 5. After the test: the prior learned again

The shipped prior was learned again on all 139 sites, the 37 of the test among them, with the method unchanged and two
details put right: an input a source does not print sits at the mean of the training mines, and the corpus sites with a
published hole diameter have it. **No test covers this prior.** Each of the 129 sites with 50 percent sizes predicted
from the mines of the other papers gives

| Measured blasts | 0 | 1 | 2 | 3 | 5 | 8 | 12 | 20 |
|---|---|---|---|---|---|---|---|---|
| Sites | 129 | 97 | 92 | 72 | 48 | 30 | 17 | 8 |
| Mine hypotheses, mean absolute error of $\ln x_{50}$ | 0.427 | 0.272 | 0.246 | 0.231 | 0.197 | 0.194 | 0.188 | 0.201 |
| Mean of the measured blasts | | 0.307 | 0.268 | 0.252 | 0.216 | 0.207 | 0.213 | 0.236 |
| Back-solved rock factor | | 0.305 | 0.270 | 0.257 | 0.233 | 0.232 | 0.246 | 0.276 |
| Coverage of the 90 percent interval | 0.906 | 0.902 | 0.896 | 0.897 | 0.907 | 0.901 | 0.913 | 0.918 |
| CRPS, mine hypotheses | 0.307 | 0.201 | 0.180 | 0.168 | 0.142 | 0.139 | 0.133 | 0.141 |
| CRPS, normal at the mean of the measured blasts | | 0.230 | 0.200 | 0.189 | 0.161 | 0.153 | 0.155 | 0.166 |

The form was chosen on 95 of these sites, so these figures are an upper estimate of what a new mine will see, and the
difference to the mean of the measured blasts here (-0.028 after 1 to 3) is larger than the one the test found (-0.016).
The test stands.

## 6. What the reweighing alone is worth

The declared test compared the method with the usual practices, not with itself without its new part. An ablation did that
after the test, on the 129 sites of section 5, each predicted from the mines of the other papers. Two comparators share the
prior, the shared part and the conditioning on the measured blasts, and differ from the method in the weights only: the same
mixture with the weights of the prior, never revised, and one average mine whose four variances are the means of the prior.
The figures are differences in the CRPS, with 90 percent intervals from resampling sites; below zero the first of the two is
better.

| Difference | 1 to 3 measured, 97 sites | 5 or more, 48 sites | 1 to 3 measured, the 25 sites of the declared test |
|---|---|---|---|
| The method less the weights never revised | -0.0007 (-0.0018 to +0.0003) | -0.0038 (-0.0062 to -0.0015) | +0.0003 (-0.0025 to +0.0026) |
| The method less one average mine | -0.0029 (-0.0054 to -0.0007) | -0.0071 (-0.0101 to -0.0041) | +0.0014 (-0.0023 to +0.0050) |
| One average mine less the mean of the measured sizes | -0.0222 (-0.0297 to -0.0153) | -0.0146 (-0.0214 to -0.0082) | -0.0188 (-0.0319 to -0.0076) |

So the gain over the usual practices comes from what the other mines teach: the shared part, the two facts, and how large the
level, the slope, the likeness and the scatter usually are. After one to three measured blasts the reweighing changes the
interval of a single mine and does not improve the average score. After five or more it brings a small gain. The outcome of
section 4 is about the method as a whole and says nothing about this part.

It can also mislead: at a mine that scatters, three blasts that agree by luck are read as a quiet mine, and the interval is
too narrow. The ten campaigns of the corpus show it, each with a prior learned from the other nine and three blasts revealed
120 times. The table keeps the draws in which the largest of the three sizes was less than 1.25 times the smallest, and
compares the method with the same mixture with its weights never revised.

| Campaign | Standard deviation of $\ln x_{50}$ | Draws that agree | Inside the 90 percent interval | Inside, weights never revised | CRPS difference |
|---|---|---|---|---|---|
| Reocin-UG | 0.12 | 53 | 0.98 | 1.00 | +0.0025 |
| Mrica | 0.15 | 46 | 0.83 | 1.00 | -0.0021 |
| Akdaglar | 0.15 | 38 | 0.93 | 1.00 | -0.0008 |
| Soma | 0.21 | 24 | 0.83 | 0.98 | +0.0019 |
| Murgul | 0.21 | 13 | 1.00 | 1.00 | +0.0098 |
| Enusa | 0.22 | 42 | 0.80 | 0.94 | +0.0033 |
| Reocin | 0.27 | 13 | 0.43 | 0.86 | +0.0137 |
| Ozmert | 0.35 | 7 | 0.50 | 0.68 | +0.0157 |
| Dongri-Buzurg | 0.35 | 13 | 0.77 | 0.83 | +0.0064 |
| Miami | 0.63 | 37 | 0.67 | 0.67 | +0.0053 |

In those draws the reweighing helps at two campaigns and costs at eight. Ten campaigns teach a prior much less than 139
mines, so the shipped prior may do better; nobody has measured it. If a pit is known to vary, two or three more measured
blasts are worth more than a narrow interval.

## 7. Limits

- **It answers for the kind of mine it has seen**: almost all surface blasts, holes of 38 mm or more, sizes read mostly on
  photographs of the muckpile. Photographs miss fines; the prediction is of the size such a measurement would give. Say
  `size_class="fines-counted"` when the fines will be counted.
- **Coverage is an average over mines.** In the test the intervals held 88.5 percent of the blasts on average; at a
  single mine they may hold fewer.
- **The interval is of one blast**, not of the mean of a month of blasts.
- **A site of the prior is not a new mine.** The corpus and the fines-counted sites of this package are among the 139.
- **The two facts are coarse.** Five families and thirty countries, sixteen of them with one site; the level of a
  country with one site is mostly that site.
- **It is not in `default_arms()`**: the benchmark of the corpus fits every arm on the corpus alone, which this method
  does not.
