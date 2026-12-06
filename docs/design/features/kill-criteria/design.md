# Design: kill criteria as data

`blastfrag/criteria.py` holds `POOLED_KILL` and `RESIDUAL_KILL`, each a sentence and the numbers it rests on, and
`evaluate_pooled` and `evaluate_residual`, which apply them to measured numbers. A comparison uses a declared
tolerance of 1e-12 so a margin of exactly 0.05 is not lost to floating-point subtraction. The benchmark calls the
evaluators and writes the result under `verdict["proposed_methods"]`; a failed criterion is a negative result,
reported as one, and the method is never dropped or retuned after the run.
