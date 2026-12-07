# Design: the site-centred residual learner

`blastfrag/residual.py`.

**Hypothesis.** Once the site level is supplied by the pooled rock factor and the inputs are centred by site, a
monotone boosted correction of the six non-modulus inputs explains some of what varies inside a site, and does
so at a mine not seen.

**Method.** Anchor from the pooled posterior; correction by monotone histogram gradient boosting on centred
inputs; grid of 12 chosen by nested leave-one-site-out; signs from the Kuznetsov exponents; partial dependence
reported. Derivation in the method page.

**Evaluation.** Leave-one-site-out on both row sets against the best Kuznetsov-family arm on the same blasts,
site-resampled 95 percent interval of the difference, twin-excluded sensitivity.

**Kill criterion.** `RESIDUAL_KILL`, pinned by hash.

**Missing data.** Miami abstains. An unseen site is centred on the mean design of the blasts passed to
`predict`; a single blast is centred on itself.
