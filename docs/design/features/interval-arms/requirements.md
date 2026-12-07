# Requirements: the two published interval arms

Designed before its code (0.5.0). EARS. Method: `docs/methods/12_interval-arms.md`.

| ID | Requirement | Gate |
|---|---|---|
| IA-001 | THE five kernels of the source SHALL be declared. | `tests/test_probabilistic_arms.py::test_the_five_kernels_of_the_source_are_declared` |
| IA-002 | BOTH arms SHALL be in the default ladder and the learned registry. | `tests/test_probabilistic_arms.py::test_both_arms_are_in_the_default_ladder_and_the_learned_registry` |
| IA-003 | THE Gaussian process SHALL answer every row with an interval. | `tests/test_probabilistic_arms.py::test_the_gaussian_process_answers_every_row_with_an_interval` |
| IA-004 | THE kernel SHALL be chosen without the held-out site. | `tests/test_probabilistic_arms.py::test_the_kernel_is_chosen_without_the_held_out_site` |
| IA-005 | THE Gaussian process fit SHALL be deterministic. | `tests/test_probabilistic_arms.py::test_the_gaussian_process_fit_is_deterministic` |
| IA-006 | QUANTILE boosting SHALL fit three levels and order them. | `tests/test_probabilistic_arms.py::test_quantile_boosting_fits_three_levels_and_orders_them` |
| IA-007 | THE median level SHALL be the point. | `tests/test_probabilistic_arms.py::test_quantile_boosting_uses_the_median_as_its_point` |
| IA-008 | THE score SHALL report coverage only where intervals exist and count abstentions apart. | `tests/test_probabilistic_arms.py::test_the_distribution_score_counts_abstentions_apart` |
| IA-009 | BOTH arms SHALL export and the reader SHALL reproduce their point. | `tests/test_export.py::test_the_interval_arms_round_trip` |
| IA-010 | EVERY protocol SHALL report both arms. | `tests/test_proposed_benchmark.py::test_every_protocol_scores_every_new_arm` |
