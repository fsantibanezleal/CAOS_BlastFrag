# Requirements: the shrunk Kuznetsov anchor

Written after its code (0.6.0), on 2026-12-13, from the code and the tests that already held it; each requirement
names that test. EARS. Method: `docs/methods/13_shrunk-anchor.md`.

| ID | Requirement | Gate |
|---|---|---|
| SA-001 | THE published-factor form SHALL reproduce its reference leave-one-site-out score. | `tests/test_anchored.py::test_published_anchor_reproduces_the_reference_score` |
| SA-002 | THE transfer form SHALL reproduce its reference leave-one-site-out score. | `tests/test_anchored.py::test_transfer_anchor_reproduces_the_reference_score` |
| SA-003 | IF a blast has no absolute geometry, THEN both forms SHALL abstain with a reason. | `tests/test_anchored.py::test_miami_abstains_with_a_reason` |
| SA-004 | EVERY prediction SHALL be at most its in-situ block size. | `tests/test_anchored.py::test_every_prediction_is_at_most_its_block_size` |
| SA-005 | A single blast SHALL be predicted as a batch of one blast of its site. | `tests/test_anchored.py::test_single_blast_equals_batch_of_one_blast_per_site` |
| SA-006 | THE chosen shrinkage weight SHALL lie in the declared grid and the fit summary SHALL record the selection. | `tests/test_anchored.py::test_chosen_w_is_in_the_grid_and_summary_has_a_selection` |
| SA-007 | THE prediction SHALL NOT read the measured size of the predicted blasts. | `tests/test_anchored.py::test_predict_never_reads_the_measured_size` |
| SA-008 | IF fewer than three training sites resolve, THEN THE fit SHALL raise. | `tests/test_anchored.py::test_fewer_than_three_sites_raises` |
| SA-009 | THE site-level anchor SHALL ignore the other sites of a batch. | `tests/test_anchored.py::test_site_level_anchor_ignores_other_sites_in_the_batch` |
| SA-010 | AN unfitted arm SHALL abstain. | `tests/test_anchored.py::test_unfitted_arm_abstains` |
| SA-011 | THE published-factor form SHALL be flagged as reading a site constant. | `tests/test_anchored.py::test_provenance_flags_the_site_constant` |
| SA-012 | THE portable reader SHALL reproduce the fitted arm on every site batch. | `tests/test_anchored.py::test_the_portable_reader_reproduces_the_fitted_arm_on_every_site_batch` |
| SA-013 | THE calibration SHALL move a site toward its revealed blasts and read only their sizes. | `tests/test_anchored.py::test_calibration_moves_a_site_toward_its_revealed_blasts_and_reads_only_their_sizes` |
| SA-014 | THE k-shot curve SHALL use the pooled rock factor's draws and its comparator. | `tests/test_anchored.py::test_the_k_shot_curve_uses_the_pooled_draws_and_beats_the_back_solved_factor` |
| SA-015 | `ANCHOR_KILL` SHALL be pinned by digest and SHALL say it was declared after the exploration. | `tests/test_criteria.py::test_the_anchor_criterion_is_pinned_and_says_it_was_declared_after_the_exploration` |
| SA-016 | THE anchor verdict SHALL follow its two clauses. | `tests/test_criteria.py::test_the_anchor_verdict_follows_its_two_clauses` |
| SA-017 | EACH form SHALL be judged against its declared comparator in the benchmark. | `tests/test_proposed_benchmark.py::test_each_shrunk_anchor_arm_is_judged_against_its_declared_comparator` |
