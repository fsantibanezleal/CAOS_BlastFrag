# Requirements: the shrunk anchor with an imputed diameter

Specified in a brief before its code (0.7.0, 2026-12-13), after the exploration that found it, and recorded here on
2026-12-13. EARS. Method: `docs/methods/15_imputed-anchor.md`.

| ID | Requirement | Gate |
|---|---|---|
| IM-001 | THE arm SHALL reproduce the exploration under leave-one-site-out over all 97 blasts. | `tests/test_imputed.py::test_leave_one_site_out_reproduces_the_exploration_over_all_97_blasts` |
| IM-002 | THE twin-excluded run SHALL reproduce the exploration. | `tests/test_imputed.py::test_twin_excluded_reproduces_the_exploration` |
| IM-003 | ON every blast with absolute geometry, THE prediction SHALL be that of `shrunk-anchor-transfer`. | `tests/test_imputed.py::test_every_prediction_on_a_blast_with_geometry_is_the_transfer_arms` |
| IM-004 | THE fit of every fold SHALL be the transfer arm's fit. | `tests/test_imputed.py::test_the_fit_of_every_fold_is_the_transfer_arms_fit` |
| IM-005 | THE blasts without a diameter SHALL be answered, capped at the in-situ block. | `tests/test_imputed.py::test_miami_is_answered_by_the_cap_at_the_in_situ_block` |
| IM-006 | THE imputed diameter SHALL be the training mean of the published ones, each site weighing one. | `tests/test_imputed.py::test_the_imputed_diameter_is_the_training_mean_of_the_published_ones` |
| IM-007 | THE imputed diameter SHALL be recomputed over the training sites of each fold. | `tests/test_imputed.py::test_the_diameter_is_the_mean_over_the_training_sites_of_each_fold` |
| IM-008 | A blast without geometry SHALL take the scale-free term plus the imputed half log diameter. | `tests/test_imputed.py::test_a_blast_without_geometry_takes_the_scale_free_term_plus_the_imputed_half_log` |
| IM-009 | TRAINING rows without a size SHALL NOT count for the diameter. | `tests/test_imputed.py::test_training_rows_without_a_size_do_not_count_for_the_diameter` |
| IM-010 | THE fit summary SHALL carry the parent's keys and the imputation. | `tests/test_imputed.py::test_fit_summary_carries_the_parents_keys_and_the_imputation` |
| IM-011 | THE prediction SHALL NOT read the measured size of the predicted blasts. | `tests/test_imputed.py::test_predict_never_reads_the_measured_size` |
| IM-012 | THE held-out site SHALL never enter a fit. | `tests/test_imputed.py::test_the_held_out_site_never_enters_a_fit` |
| IM-013 | OUTPUT order SHALL be input order, and a single blast SHALL equal a batch of one. | `tests/test_imputed.py::test_output_order_is_input_order_and_a_single_blast_equals_a_batch_of_one` |
| IM-014 | IF a site batch mixes rows with and without geometry, THEN the rows without SHALL use the imputed level. | `tests/test_imputed.py::test_a_site_batch_mixing_rows_with_and_without_geometry_uses_the_imputed_level` |
| IM-015 | THE calibrated prediction with revealed blasts SHALL run for a site without geometry. | `tests/test_imputed.py::test_calibrated_prediction_with_revealed_blasts_still_runs_for_a_site_without_geometry` |
| IM-016 | IF unfitted, THEN the arm SHALL abstain; IF no training site publishes a diameter, THEN the fit SHALL raise. | `tests/test_imputed.py::test_unfitted_arm_abstains_and_a_training_set_without_a_diameter_site_raises` |
| IM-017 | THE arm SHALL be registered in the ladder, the twin arms and the package exports. | `tests/test_imputed.py::test_provenance_and_registration` |
| IM-018 | THE methods of this package SHALL be one tuple, matching the criterion's text. | `tests/test_imputed.py::test_methods_of_this_package_are_one_tuple_matching_the_criterion` |
| IM-019 | THE verdict SHALL follow the declared criterion's table. | `tests/test_imputed.py::test_the_imputed_verdict_table` |
| IM-020 | IF the scale-free anchor is absent, THEN the third clause SHALL NOT be evaluated and the verdict SHALL be at most partial. | `tests/test_imputed.py::test_without_the_scale_free_anchor_the_third_clause_is_not_evaluated_and_the_verdict_is_at_most_partial` |
| IM-021 | IF the twin-excluded interval is missing, THEN the second clause SHALL fail. | `tests/test_imputed.py::test_a_missing_twin_interval_fails_the_second_clause` |
| IM-022 | THE comparator rule SHALL exclude controls, in-sample, site-constant and abstaining arms and the methods of this package. | `tests/test_imputed.py::test_the_comparator_rule_excludes_controls_in_sample_site_constant_abstaining_and_this_packages_methods` |
| IM-023 | TIES SHALL keep the first arm, and a missing arm or candidate SHALL give none. | `tests/test_imputed.py::test_ties_keep_the_first_and_a_missing_arm_or_candidate_gives_none` |
| IM-024 | A twin-excluded prediction already run SHALL be reused. | `tests/test_imputed.py::test_a_twin_prediction_already_run_is_reused` |
| IM-025 | THE statement SHALL name the comparator, the numbers, the needs and the cap. | `tests/test_imputed.py::test_the_statement_names_the_comparator_the_numbers_the_needs_and_the_cap` |
| IM-026 | THE benchmark SHALL carry the comparison and the verdict. | `tests/test_imputed.py::test_the_reduced_benchmark_carries_the_comparison_and_the_verdict` |
| IM-027 | IN a run holding both arms, THE scale-free anchor's comparator SHALL be this arm, its criterion unedited. | `tests/test_imputed.py::test_a_run_holding_both_arms_gives_the_scale_free_anchor_the_imputed_arm_as_comparator` |
| IM-028 | THE scale-free comparison function SHALL be unchanged in behaviour. | `tests/test_imputed.py::test_the_scale_free_comparison_function_itself_is_unchanged_in_behaviour` |
| IM-029 | THE portable reader SHALL reproduce the fitted arm on every site batch, Miami included. | `tests/test_imputed.py::test_the_portable_reader_reproduces_the_fitted_arm_on_every_site_batch_miami_included` |
| IM-030 | THE portable documents of the two existing anchor arms SHALL read as before. | `tests/test_imputed.py::test_the_documents_of_the_two_existing_arms_read_as_before` |
