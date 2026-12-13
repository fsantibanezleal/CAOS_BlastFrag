# Design: the shrunk Kuznetsov anchor

`blastfrag/anchored.py` holds both forms and the calibration. Written after the code (0.6.0), on 2026-12-13.

**Hypothesis.** The Kuznetsov equation is right about the level of a site and wrong about the direction inside it;
a site-level anchor, a within-site fixed-effect response and shrinkage toward the grand mean beat the Kuznetsov
arms at a new mine.

**Method.** Site anchor = rock factor plus the mean design term; within-site slopes on ln XB and ln H/B; shrinkage
weight by a nested leave-one-site-out on the mean absolute log error; cap at the in-situ block; empirical-Bayes
calibration by revealed blasts. Equations in the method page.

**Evaluation.** Leave-one-site-out on the 91 blasts with geometry against `kuznetsov-capped` and
`kuznetsov-transfer`; the twin-excluded run; the k-shot curve against the back-solved factor and the pooled rock
factor.

**Kill criteria.** `ANCHOR_KILL` and `CALIBRATION_KILL`, pinned by hash, declared after the exploration.

**Missing data.** No absolute geometry: abstain (the imputed form of 0.7.0 answers these blasts). No rock factor
for the published form: abstain.
