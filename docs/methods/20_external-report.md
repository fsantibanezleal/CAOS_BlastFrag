# The benchmark arms on the fines-counted external sites

`external_report()` (`blastfrag/external.py`, schema `blastfrag.external/v1`) answers one question: how did each
arm of this package, fitted on the corpus alone, do on the 32 blasts of five quarries whose fragment size was counted
([the sites](19_fines-counted-sites.md)), before and after some of a site's blasts are measured? It returns one
JSON-ready document. Every arm of `default_arms()` is in it except the controls `null` and `oracle`, so none is chosen
by its result. The scores describe what happened at these five sites; they test no method.

---

## 1. Two cases: the hole diameter printed or withheld

Several arms turn the seven ratios into a pattern in metres, and need the hole diameter for it. The diameter of a
blast is the value of the site registry (`SITE_GEOMETRY`) where the site has one, and otherwise the finite positive
value the blast prints in `meta["absolute"]["hole_diameter_mm"]` (`blast_diameter`, resolved per blast: the blasts of
Barap have diameters of 38, 51, 64 and 76 mm). None of the five sites is in the registry, so here the printed value is
the only source. A planner may or may not know it, so the report has two cases:

- `printed`: the blasts as shipped;
- `withheld`: copies of them without `hole_diameter_mm`. Only the arms with at least one row (prediction, interval or
  reason) that differs from the `printed` case are listed.

Each arm is fitted once on the 97 corpus blasts and asked in both cases.

## 2. What is computed

For a blast $i$ with measured size $x_i$, predicted size $\hat{x}_i$ and 90 percent interval $[l_i, u_i]$, over the
set $P_s$ of the blasts of site $s$ that the arm answers:

$$
e_i=\ln\frac{\hat{x}_i}{x_i},\qquad
\bar{e}_s=\frac{1}{|P_s|}\sum_{i\in P_s} e_i,\qquad
\mathrm{MAE}_s=\frac{1}{|P_s|}\sum_{i\in P_s}|e_i|,\qquad
C_s=\frac{1}{|P_s|}\sum_{i\in P_s}\mathbb 1[l_i\le x_i\le u_i] .
$$

A positive $e_i$ is a prediction that is too coarse, and $\exp(\bar{e}_s)$ is the geometric mean ratio of predicted to
measured. A blast the arm abstains on has no number, only the reason; an arm without intervals has no $C_s$. The null
is the geometric mean of the corpus sizes, 0.2516 m, the constant that suits a logarithmic error.

**Calibration.** The arms whose `predict` takes `revealed` blasts and answers at least one blast are also scored after
$k=0,1,2,3$ blasts of a site are measured. Every set $R$ of $k$ blasts of the site is revealed in turn (nothing is
drawn at random) and the other blasts are scored. The errors are pooled over all choices and left-out blasts:

$$
\mathrm{MAE}_s(k)=\frac{1}{\binom{n_s}{k}(n_s-k)}\sum_{|R|=k}\ \sum_{i\notin R}\big|\ln\hat{x}_i(R)-\ln x_i\big| .
$$

Beside it stands the simplest use of the same measurements, the geometric mean of the revealed sizes given to every
blast not revealed,

$$
\ln\tilde{x}(R)=\frac{1}{k}\sum_{j\in R}\ln x_j ,
$$

and the mean width of the interval in logarithms, $\ln(u_i/l_i)$. A site with fewer than $k+1$ blasts is skipped and
named. The figure for all sites is the unweighted mean of the site figures.

## 3. With no measured blast, diameter printed

Mean absolute log error per site, from a run of `external_report()`; a dash is an abstention on every blast of the
site. An asterisk marks a site where the arm answered only some blasts (`svr-poly`, 10 of 11 at El Aljibe 2022).

| Arm | Barap | Vandle | Langasen | El Aljibe 2018 | El Aljibe 2022 |
|---|---|---|---|---|---|
| null (corpus geometric mean) | 0.671 | 0.402 | 0.581 | 0.307 | 0.541 |
| `kuznetsov` | - | - | - | - | - |
| `kuznetsov-transfer` | 0.292 | 0.971 | 0.837 | 0.896 | 0.969 |
| `kuznetsov-capped` | - | - | - | - | - |
| `group-discriminant` | - | - | - | - | - |
| `published-regression` | 0.503 | 0.407 | 1.093 | 0.212 | 0.488 |
| `refitted-regression` | 0.438 | 0.464 | 1.255 | 0.073 | 0.520 |
| `published-neural-net` | 0.526 | 0.931 | 1.322 | 0.738 | 0.998 |
| `svr-rbf` | 0.872 | 0.231 | 0.222 | 0.307 | 0.283 |
| `svr-poly` | - | 0.781 | 1.156 | 0.688 | 1.674* |
| `random-forest` | 0.125 | 0.850 | 1.207 | 0.577 | 1.184 |
| `xgboost` | 0.129 | 0.992 | 1.238 | 0.312 | 1.126 |
| `stacking` | 0.129 | 0.995 | 1.239 | 0.305 | 1.124 |
| `gaussian-process` | 0.611 | 0.490 | 0.414 | 0.464 | 0.714 |
| `quantile-boosting` | 0.260 | 0.798 | 0.968 | 0.523 | 0.977 |
| `pooled-rock-factor` | 0.771 | 0.551 | 0.435 | 0.452 | 0.525 |
| `site-centred-residual` | 0.755 | 0.552 | 0.438 | 0.464 | 0.493 |
| `shrunk-anchor` | - | - | - | - | - |
| `shrunk-anchor-transfer` | 0.335 | 0.890 | 0.819 | 0.812 | 0.912 |
| `scale-free-anchor` | 0.157 | 0.891 | 0.955 | 0.863 | 1.066 |
| `shrunk-anchor-imputed` | 0.335 | 0.890 | 0.819 | 0.812 | 0.912 |

The dashes: `kuznetsov`, `kuznetsov-capped` and `shrunk-anchor` need a published rock factor, which no one has
back-solved for these sites, and `group-discriminant` assigns a group and predicts no size. `svr-poly` returns sizes
outside the plausible fragment range on every blast of Barap and on one of El Aljibe 2022, and the arm refuses them.

**The shrunk anchor with an imputed diameter** (`shrunk-anchor-imputed`, which here reads the printed diameter and
equals `shrunk-anchor-transfer`):

| | Barap | Vandle | Langasen | El Aljibe 2018 | El Aljibe 2022 |
|---|---|---|---|---|---|
| mean log error, printed | -0.335 | +0.890 | +0.819 | +0.812 | +0.912 |
| predicted over measured | 0.72 | 2.44 | 2.27 | 2.25 | 2.49 |
| inside the 90 percent interval, printed | 1.00 | 0.50 | 0.50 | 0.50 | 0.55 |
| mean absolute log error, withheld | 0.166 | 1.020 | 0.953 | 0.946 | 1.046 |
| mean log error, withheld | -0.042 | +1.020 | +0.953 | +0.946 | +1.046 |

With no measured blast it is 2.3 to 2.5 times too coarse at four of the five sites and 1.4 times too fine at Barap,
and its 90 percent interval then holds about half of the blasts at those four. Withholding the diameter makes the
four coarse sites coarser and Barap closer to the measurement. In the `withheld` case every other arm that needs a
diameter abstains on all 32 blasts.

## 4. After 1 to 3 blasts of the site are measured

`shrunk-anchor-imputed`, means over the five sites:

| Revealed blasts | MAE, printed | MAE, withheld | Inside 90 percent, printed | Inside 90 percent, withheld | MAE of the revealed mean |
|---|---|---|---|---|---|
| 0 | 0.754 | 0.826 | 0.609 | 0.609 | |
| 1 | 0.279 | 0.291 | 0.896 | 0.901 | 0.234 |
| 2 | 0.236 | 0.240 | 0.908 | 0.907 | 0.201 |
| 3 | 0.218 | 0.221 | 0.924 | 0.923 | 0.192 |

Per site, diameter printed, mean absolute log error of the calibrated arm, then of the revealed mean, then the share
inside the interval:

| Site | k = 1 | k = 2 | k = 3 |
|---|---|---|---|
| Barap | 0.229, 0.204, 0.98 | 0.209, 0.173, 0.98 | 0.201, 0.162, 0.99 |
| Vandle | 0.218, 0.175, 1.00 | 0.156, 0.145, 1.00 | 0.145, 0.140, 1.00 |
| Langasen | 0.319, 0.288, 0.83 | 0.296, 0.246, 0.92 | 0.263, 0.241, 1.00 |
| El Aljibe 2018 | 0.179, 0.097, 1.00 | 0.118, 0.083, 1.00 | 0.101, 0.079, 1.00 |
| El Aljibe 2022 | 0.451, 0.407, 0.67 | 0.399, 0.359, 0.64 | 0.380, 0.338, 0.63 |

`shrunk-anchor-transfer` takes revealed blasts too and gives the same figures in the `printed` case.

## 5. What this shows and what it does not

- One measured blast brings the mean error of the anchor from 0.754 to 0.279 and the share inside the interval to
  0.90, except at El Aljibe 2022, where it is 0.67 and does not rise with more blasts.
- The mean of the revealed sizes is slightly closer than the calibrated anchor at every k, at every site. Within a
  site the anchor's prediction differs between blasts only through the block size and $H/B$, and it hardly moves: the
  standard deviation of $\ln\hat{x}$ is 0.009 to 0.068 per site, against 0.079 to 0.352 for the measured sizes. After
  calibration the anchor is therefore close to one number per site, as the revealed mean is.
- With the calibration the anchor gives an interval, which the revealed mean does not.
- Why the level is off at these four sites is **not established**. Five sites do not establish a cause, and no arm is
  recommended from this table: thirty-two blasts at five quarries are a description, not a test of any method.
