# The shrunk Kuznetsov anchor

`ShrunkAnchor` and `ShrunkAnchorTransfer` (`blastfrag/anchored.py`, arms `shrunk-anchor` and
`shrunk-anchor-transfer`, added in 0.6.0) are the third method of this package. They answer the two findings of
0.5.0 together: 83.8 percent of the variance of $\ln x_{50}$ lies between sites, and inside a site the
Kuznetsov equation points the wrong way.

---

## 1. What the corpus says inside a site

Over the 91 blasts with resolvable geometry, after removing each site's mean:

- the Kuznetsov prediction at the site's published rock factor correlates $-0.11$ with the measured
  $\ln x_{50}$: a design the equation calls finer is, within a mine, measured slightly coarser;
- the powder factor $P_f$ has a positive within-site slope, the opposite of its physical effect. The designs
  were adapted to the rock: harder benches got more explosive and still broke coarser, so the slope measures
  the engineer's response to the rock, not the explosive's;
- $\ln X_B$, the in-situ block size, is the stable within-site predictor (correlation $+0.30$).

So the equation is right about the **level** of a site (with the right rock factor it ranks the mines) and
wrong about the **direction** inside one. The method keeps the first and replaces the second.

## 2. The model

For blast $i$ of site $j$, with $k_i$ the Kuznetsov size at a rock factor of one (Kuznetsov 1973 with
Cunningham's correction, Hudaverdi et al. 2010 Eq. 1) and $\mathbf z_i=(\ln X_{B,i},\,\ln (H/B)_i)$:

$$
a_j \;=\; \ln A_j + \overline{\ln k}_{j},
\qquad
\ln \hat x_{50,i} \;=\; (1-w)\,\big(a_j + \boldsymbol\gamma^\top(\mathbf z_i-\bar{\mathbf z}_j)\big) \;+\; w\,\bar m,
\qquad
\hat x_{50,i} = \min\!\big(e^{\ln \hat x_{50,i}},\,X_{B,i}\big).
$$

- $a_j$, the **site anchor**, is the Kuznetsov level of the site: its rock factor plus the mean design term over
  the site's blasts. The design term enters only through that mean.
- $\boldsymbol\gamma$ are within-site fixed-effect slopes: ordinary least squares, no intercept, of the
  site-centred $\ln x_{50}-a_j$ on the site-centred $\mathbf z$ over the training blasts.
- $\bar m$ is the mean over training sites of each site's mean $\ln x_{50}$ (each site weighs one).
- $w$ shrinks the site prediction toward $\bar m$. It is the only tuned quantity, chosen from
  $\{0, 0.1, \dots, 0.6\}$ by a leave-one-site-out **inside** the training sites of each fold (nested): the held-out
  site never informs its own weight. The inner score is the mean absolute log error of the pooled inner
  predictions (lowest wins; ties keep the smaller weight). See section 3 for why it is not the score in metres.
- The cap at the in-situ block size is the cap of `kuznetsov-capped`: a fragment larger than the block it came
  from is not a fragment.

The centring uses inputs only. A held-out site's mean design is its planned design, known before it is blasted;
a single blast is centred on itself and its within-site term is zero.

**The two forms.** `shrunk-anchor` reads $A_j$ from the published rock factor of the site (the factor
back-solved from published predictions, the same site constant `kuznetsov` reads). `shrunk-anchor-transfer` reads
$\ln A_j = \alpha + \beta \ln E_j$ from the line fitted over the training sites, as `kuznetsov-transfer` does, so
nothing of the target site is read; inside the fit, a training site's anchor comes from the line fitted without
that site, so the slopes and the weight are learned on anchors of the kind used at prediction.

## 3. Results

Leave-one-site-out over the 91 blasts with resolvable geometry, variance explained about the identity line in
metres, all numbers from the engine's own split:

| Arm | Score | Comparator | Comparator score | Mean absolute log error (arm, comparator) |
|---|---|---|---|---|
| `shrunk-anchor` | 0.481 | `kuznetsov-capped` | 0.352 | 0.342, 0.385 |
| `shrunk-anchor-transfer` | 0.361 | `kuznetsov-transfer` | 0.298 | 0.333, 0.396 |

Each form has a lower mean absolute log error than its comparator on 5 of the 9 held-out sites. With 2,000 site
resamples (seed 0) the criterion below gives:

| Arm | Difference | 90% site-resampled interval | Verdict |
|---|---|---|---|
| `shrunk-anchor` | 0.129 | 0.030 to 0.332 | supported |
| `shrunk-anchor-transfer` | 0.063 | -0.094 to 0.466 | partial |

The transfer form clears the margin but its interval includes zero. Every benchmark run writes these verdicts
under `verdict["proposed_methods"]`.

**Sensitivity to the Reocin twins.** Reocin and Reocin-UG are two views of one deposit. The benchmark's
twin-excluded run (`extensions["twin_excluded"]`) removes the other Reocin site from training when one is held
out. There `shrunk-anchor` scores 0.452 against 0.352 for `kuznetsov-capped` (which fits nothing, so its score
does not move; difference 0.100, 90 percent site-resampled interval -0.003 to 0.323), and
`shrunk-anchor-transfer` 0.306 against 0.284 for `kuznetsov-transfer`.

**How the inner score was chosen, and when.** The first version chose the weight by the score in metres. On the
plain protocol it gave 0.469 and 0.358, but in the twin-excluded run the inner choice moved to a weight of 0.5 for
both Reocin sites, the coarsest of the corpus, pulled them toward the grand mean, and both forms fell below their
comparators (0.305 against 0.352; 0.218 against 0.284). The score in metres is dominated by the coarse sites; the
mean absolute log error weighs every blast's relative error alike. The inner score was changed to it after that
run was seen, which is stated here and in the module; four inner scores were compared (metres, log error,
variance explained in logs, the site-averaged log error), and the log error was the one that held on both
protocols.

**What did not work, on the same protocol.** Fitting the Kuznetsov form to the measured sizes (0.18); free
log-linear models of the ratios (0.09 to 0.25); a search over 340 site-level descriptor configurations chosen by
the same nested protocol, which overfits ($-1.49$ and $-0.49$); shrinking toward the transfer prediction instead
of the grand mean (0.350). These are why the structure is fixed and only $w$ is tuned.

## 4. The criterion, and when it was written

`criteria.ANCHOR_KILL` (digest `31a760dd39f7ee44f33664e5ed0691ab4bbdb834bde3be6f9f166e3552f01112`) was written
**after** the exploration that found the method, and says so in its text and in `declared_after_exploration`.
Unlike the criteria of 0.5.0 it cannot guard against a structure chosen by looking at the held-out sites; its
guard is the nested choice of the weight. Supported if the score beats the comparator by at least 0.05 on the
same blasts AND the site-resampled 90 percent interval of the difference lies above zero; partial if the margin
holds and the interval includes zero; refuted otherwise.

## 5. Calibrating a new mine with its first blasts

A mine that has fired and measured $k$ blasts knows more than its inputs. `predict(blasts, revealed=...)`
moves the site's level by an empirical-Bayes shift of the revealed blasts' log errors $e_1,\dots,e_k$
(measured minus predicted, the site's design mean taken over the revealed and the planned blasts together):

$$
\delta \;=\; \bar e\;\frac{k/\sigma^2}{k/\sigma^2 + 1/\tau^2},
\qquad
\hat x_{50,i} \;=\; \min\!\big(\hat x^{(0)}_{50,i}\,e^{\delta},\; X_{B,i}\big),
$$

with $\tau^2$ the variance between sites of the mean inner held-out error at the chosen weight (how far a new
site's level can sit from the prediction) and $\sigma^2$ the variance of a blast around its site's mean error,
both from the same inner leave-one-site-out that chose $w$. One noisy blast moves the level a little; five move
it most of the way. The revealed blasts never enter the fit.

`anchored.k_shot_curve` scores it on the k-shot protocol of the pooled rock factor: the same seeded draws, the
same comparator (the Kuznetsov equation with the rock factor back-solved from the $k$ blasts alone; at
$k=0$ the transfer arm) and the same statistic (per site the mean over draws of the mean absolute log error of
the blasts not revealed, then the median over sites). 100 draws, seed 0, transfer form:

| Revealed blasts | Calibrated anchor | Back-solved factor | Pooled rock factor |
|---|---|---|---|
| 0 | 0.279 | 0.308 | 0.324 |
| 1 | 0.224 | 0.277 | 0.276 |
| 2 | 0.200 | 0.241 | 0.232 |
| 3 | 0.192 | 0.235 | 0.230 |
| 5 | 0.177 | 0.219 | 0.218 |

The comparator column equals the pooled curve's own comparator to $10^{-12}$ (`tests/test_anchored.py`): the
draws are the same. `criteria.CALIBRATION_KILL` (digest
`eaeed90a6513a71e475a95bcfd07dda81007cb1f0deb6be21088233f2cef9986`, declared after the exploration) supports the
calibration if at three blasts it is at least 0.03 below the back-solved factor, below it at every count from one
to five, and below the pooled rock factor at three. The benchmark writes its verdict under
`verdict["proposed_methods"]["shrunk-anchor-calibration"]`.

## 6. Running it elsewhere

`export_arm` writes `kind: "shrunk-anchor"` with $w$, $\boldsymbol\gamma$, $\bar m$ and either the per-site rock
factors or the $\ln E$ line. `predict_portable(document, blast, site_mean=[mean ln k, mean ln X_B, mean ln H/B],
site=...)` returns the size in metres; it reproduces the fitted arm on every site batch of the corpus to
$10^{-12}$ (`tests/test_anchored.py`).

## 7. Limits

- Miami publishes no hole diameter: the anchor cannot be computed and both arms abstain there.
- Ten sites. The weight is chosen on nine at a time; the intervals of the gain are wide and the twin removal
  shows how much one deposit carries.
- The within-site slopes describe how these mines adapted their designs, not a causal response to a design
  change. A planned change inside the corpus range moves the prediction along $\boldsymbol\gamma$; outside it,
  nothing in the data speaks.
