# Design: the shrunk anchor with an imputed diameter

`ShrunkAnchorImputed` in `blastfrag/anchored.py`. Specified in a brief before its code (0.7.0, 2026-12-13), after a
second exploration of site-level structures found it.

**Hypothesis.** Since `ln k1 = s + 0.5 ln D` with `s` a function of the ratios and the powder factor, a record
without a diameter lacks one number per site. Imputing it by the training mean of the published diameters, and
keeping the shrunk anchor wherever the diameter exists, gives an arm that answers every blast and beats every arm
that answers every blast, including the scale-free anchor, which replaces the diameter by a fitted constant.

**Method.** `shrunk-anchor-transfer` unchanged on the blasts with geometry; on the others `ln k1 = s +
imputed_half_ln_d`, the mean of `0.5 ln D` over the training sites that publish a diameter, each site weighing one.
Weights, within-site response, cap and interval are the parent's.

**Evaluation.** Leave-one-site-out over all 97 blasts and twin-excluded, against the best arm that answers every
blast and is not a method of this package; against the scale-free anchor. No sealed confirmation exists: the field
holdout publishes its diameter.

**Kill criterion.** `IMPUTED_KILL`, pinned by hash, declared after the exploration and before the code. Supported if
the score beats the comparator by 0.05, the 90 percent interval of the difference lies above zero in the plain and
the twin-excluded run, and the score is not below the scale-free anchor's.

**Missing data.** No published rock factor at the predicted site: the transfer line gives it, as in the parent. No
training site with a diameter: the fit raises. Unfitted: abstain.

**Portable form.** Kind `shrunk-anchor` with `imputed_half_ln_d` (null for the two existing arms).
