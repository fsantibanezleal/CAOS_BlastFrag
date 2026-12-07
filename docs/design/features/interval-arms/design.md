# Design: the two published interval arms

`blastfrag/learned.py`: `GaussianProcess` (Gao et al. 2018, five kernels, nested site-grouped selection) and
`QuantileBoosting` (Wang et al. 2026, scikit-learn quantile loss at 0.05, 0.5 and 0.95). Both are published
methods, implemented as comparators for the pooled rock factor and scored with the same coverage statistic on all
three protocols. Neither is a proposed method, so neither has a kill criterion of its own.
