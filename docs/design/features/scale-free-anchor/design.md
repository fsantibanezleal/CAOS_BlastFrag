# Design: the scale-free Kuznetsov anchor

`blastfrag/scalefree.py`. Specified in a brief before its code (0.7.0).

**Hypothesis.** With the ratios fixed the Kuznetsov size scales as the square root of the burden, so the hole
diameter is a site constant; learned across sites, it lets a Kuznetsov level answer the blasts whose record has no
diameter, and that level with the block-size level beats every arm that answers every blast.

**Method.** The diameter-free level (rock-factor line plus the scale-free term plus a learned constant), the block
level, the grand mean, simplex weights by a nested leave-one-site-out, the within-site response, the cap, a
calibrated log-normal interval.

**Evaluation.** Leave-one-site-out over all 97 blasts and twin-excluded, against the best arm that answers every
blast; the blasts without geometry; interval coverage; a sealed confirmation on Granite-NE (failed, recorded).

**Kill criterion.** `SCALE_FREE_KILL`, pinned by hash, declared after the exploration.

**Missing data.** No diameter is ever read; fewer than three factor sites refuse to fit; unfitted abstains.
