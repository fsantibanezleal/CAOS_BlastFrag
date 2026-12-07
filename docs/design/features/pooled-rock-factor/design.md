# Design: the partially pooled rock factor

`blastfrag/pooling.py` holds the model, `blastfrag/distributions.py` the Gaussian mixture the posterior produces.

**Hypothesis.** Sharing strength between sites through a line in the Young modulus, with the spreads integrated
rather than fixed, gives calibrated 90 percent intervals at a mine not seen and a measurable gain from a few
measured blasts of that mine, at no cost to the zero-shot point score of the transfer arm.

**Method.** Hierarchical Gaussian model on the log rock-factor signal; exact grid quadrature over the two
spreads; Gaussian conditionals in closed form; predictive mixture; k-shot curve against a back-solved
comparator; prior sweep; posterior predictive check. Equations in the method page.

**Evaluation.** Leave-one-site-out on the 91 blasts with resolvable geometry (and the twin-excluded sensitivity),
the score of the transfer arm as comparator, the coverage of the 90 percent interval, the k-shot median site
error.

**Kill criterion.** `POOLED_KILL` in `blastfrag/criteria.py`, pinned by hash (`kill-criteria`).

**Tradeoff record** (also in the SDD): exact grid quadrature against MCMC. Chosen: the grid. Reasons: two unknowns
once the conditionals are integrated; deterministic; no new dependency; testable against a closed form; bounded
time. Rejected: Hamiltonian Monte Carlo (a dependency and a seed to carry for a two-dimensional integral).

**Missing data.** Miami (no hole diameter) abstains; thin sites are reported; fewer than three sites refuse.
