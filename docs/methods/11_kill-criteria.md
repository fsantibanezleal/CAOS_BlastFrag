# Kill criteria as data

A kill criterion written as a sentence can be reworded after a result is seen. From 0.5.0 each proposed method
declares its criterion as **data**, in `blastfrag/criteria.py`, before the method's first scored run, and the
test suite pins the SHA-256 of its canonical serialisation (sorted keys, separators `,` and `:`, ASCII):

| Criterion | Digest (SHA-256) |
|---|---|
| `POOLED_KILL` | `7985d3a9ff3a8ab737a8b40147613d0869db408641efef9f5c3465dd3e0d9310` |
| `RESIDUAL_KILL` | `bd8c58ad1809a3deb118fb0da92e4ade752b55cf3e6dc4373a69807fb7b9fca1` |

Editing a threshold changes the digest and fails `tests/test_criteria.py`; the edit is then visible and has to be
argued. The older `KILL_CRITERION` of the learned tier keeps its sentence, and its margin is now the named
constant `KILL_MARGIN_OVER_NULL` and its row sets `KILL_ROW_SETS`; `KILL_CRITERION_DATA` holds them as data.

## The partially pooled rock factor

Refuted if, under leave-one-site-out over the blasts with resolvable geometry, any clause holds:

1. at zero revealed blasts its score is below the transfer arm's score of the same run minus 0.02;
2. the pooled coverage of its 90 percent predictive intervals is below 0.80;
3. at three revealed blasts the median over held-out sites of the site's mean absolute log error is not below
   the transfer arm's zero-shot median by at least 0.05.

Passing the first two and failing the third is **partial**: calibrated intervals and an equal point score, with
no measured gain from three blasts. A comparison is made with a tolerance of $10^{-12}$ declared in the data,
because $0.30-0.25<0.05$ in floating point.

## The site-centred residual learner

Refuted if, on both row sets (all 97 blasts and the 91 with resolvable geometry), its score is not at least 0.05
above the best Kuznetsov-family arm (`kuznetsov`, `kuznetsov-transfer`, `kuznetsov-capped`) scored on the same
blasts AND the site-resampled 95 percent interval of the difference includes zero. Where the two row sets
disagree the verdict is "depends on the row set". A refutation with an interval through zero is reported as the
finding that the within-site response is not learnable from ten sites.

## What the benchmark does with them

`run_benchmark` computes both verdicts from the measured numbers and writes them under
`verdict["proposed_methods"]` with the digest of the criterion applied, whatever they are. A failed criterion
is a negative result and is reported as one; the method is not dropped or retuned after the run. The
benchmark schema moves additively to `blastfrag.benchmark/v3.1`: every v3 field keeps its place and meaning
(tested by a v3-reader test), and `extensions` plus `verdict["proposed_methods"]` are new.
