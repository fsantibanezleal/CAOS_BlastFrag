# Requirements: the censored predictive of the shrunk anchor

Specified in a brief before its code (0.8.0, 2026-12-13), after the exploration that found the rule, and amended
before the build to give the Student-t real degrees of freedom. EARS. Method: `docs/methods/16_anchor-predictive.md`.

| ID | Requirement | Gate |
|---|---|---|
| AP-001 | THE Student-t distribution function SHALL match `scipy.stats.t` to 1e-10 for real degrees of freedom from 1 to 200. | `tests/test_anchor_predictive.py::test_the_t_distribution_function_matches_scipy_for_real_degrees_of_freedom` |
| AP-002 | THE Student-t quantile SHALL match `scipy.stats.t` to 1e-8 for real degrees of freedom from 2 to 200. | `tests/test_anchor_predictive.py::test_the_t_quantile_matches_scipy_for_real_degrees_of_freedom` |
| AP-003 | THE quantile function SHALL invert the distribution function below the atom. | `tests/test_anchor_predictive.py::test_quantile_and_cdf_round_trip_below_the_atom` |
| AP-004 | THE median SHALL be the centre or the cap, whichever is lower, in closed form. | `tests/test_anchor_predictive.py::test_the_median_is_the_centre_or_the_cap_in_closed_form` |
| AP-005 | THE probability above the cap SHALL be an atom at the cap, and the quantile function SHALL return the cap above the atom's lower edge. | `tests/test_anchor_predictive.py::test_the_atom_sits_at_the_cap` |
| AP-006 | THE 90 percent interval SHALL be the 0.05 and 0.95 quantiles, its upper end at most the cap. | `tests/test_anchor_predictive.py::test_the_interval_is_the_quantiles_at_five_and_ninety_five_percent` |
| AP-007 | THE CRPS SHALL be integrated on the declared midpoint grid of 2,000 cells. | `tests/test_anchor_predictive.py::test_the_crps_grid_is_the_declared_midpoint_grid` |
| AP-008 | THE CRPS SHALL agree with a Monte Carlo of 1e6 draws within 2e-3, with and without an atom. | `tests/test_anchor_predictive.py::test_the_crps_agrees_with_monte_carlo_including_the_atom` |
| AP-009 | WHERE the cap is far above, THE CRPS SHALL equal the closed form of the Student-t within 1e-3. | `tests/test_anchor_predictive.py::test_the_uncensored_crps_matches_the_closed_form_of_the_t_distribution` |
| AP-010 | IF a parameter is invalid (scale not positive, degrees of freedom below one, a probability outside (0, 1)), THEN the distribution SHALL refuse it. | `tests/test_anchor_predictive.py::test_invalid_parameters_are_refused` |
| AP-011 | THE leave-one-site-out points of the three anchor arms SHALL equal those of 0.7.0 to four units in the last place (the stored values come from one platform; another BLAS differs in the last bit). | `tests/test_anchor_predictive.py::test_the_loso_points_of_the_three_arms_equal_the_070_values_to_four_ulps` |
| AP-012 | THE calibrated points of the three anchor arms SHALL equal those of 0.7.0 to four units in the last place. | `tests/test_anchor_predictive.py::test_the_calibrated_points_equal_the_070_values_to_four_ulps` |
| AP-013 | EVERY answered blast SHALL carry an interval and a censored distribution, and an abstention SHALL carry neither. | `tests/test_anchor_predictive.py::test_every_answered_blast_carries_an_interval_and_a_distribution_and_an_abstention_carries_none` |
| AP-014 | THE median of the predictive SHALL be the log of the point at every blast, the capped ones included, to 1e-9. | `tests/test_anchor_predictive.py::test_the_median_of_the_predictive_is_the_log_of_the_point_at_every_blast_including_the_capped` |
| AP-015 | AFTER calibration THE median SHALL still be the log of the point, a capped blast included. | `tests/test_anchor_predictive.py::test_after_calibration_the_median_is_still_the_log_of_the_point_including_a_capped_blast` |
| AP-016 | THE scale and the degrees of freedom SHALL follow the declared variance components and the Welch-Satterthwaite rule. | `tests/test_anchor_predictive.py::test_the_predictive_follows_the_declared_variance_and_degrees_of_freedom` |
| AP-017 | WHERE the diameter is imputed, THE imputation variance SHALL be added to the site part. | `tests/test_anchor_predictive.py::test_a_blast_without_a_diameter_adds_the_imputation_variance_to_the_site_part` |
| AP-018 | AFTER k revealed blasts THE site variance SHALL be the posterior variance of the site's level. | `tests/test_anchor_predictive.py::test_after_k_revealed_blasts_the_site_variance_is_the_posterior_of_the_site_level` |
| AP-019 | THE imputation variance SHALL be the variance of the sites' half log diameters times one plus one over m, and zero below two sites. | `tests/test_anchor_predictive.py::test_the_imputation_variance_is_the_variance_of_the_site_values_times_one_plus_one_over_m` |
| AP-020 | THE arm SHALL store the number of training rows of its fit. | `tests/test_anchor_predictive.py::test_n_rows_counts_the_training_rows_of_the_anchor_fit` |
| AP-021 | THE degrees of freedom SHALL be at least one. | `tests/test_anchor_predictive.py::test_the_degrees_of_freedom_are_at_least_one` |
| AP-022 | THE k-shot curve SHALL keep its mean-error fields and add the coverage, CRPS and width per revealed count. | `tests/test_anchor_predictive.py::test_the_k_shot_curve_keeps_its_mae_fields_and_adds_the_distribution_block` |
| AP-023 | AT zero revealed blasts THE k-shot row SHALL equal the pooled leave-one-site-out scores. | `tests/test_anchor_predictive.py::test_the_zero_blast_row_equals_the_pooled_leave_one_site_out_scores` |
| AP-024 | THE all-blasts k-shot variant SHALL draw with the seed formula over every site, Miami included. | `tests/test_anchor_predictive.py::test_the_all_blasts_variant_draws_with_the_seed_formula_over_every_site_including_miami` |
| AP-025 | THE criterion SHALL be pinned by its digest and say it was declared after the exploration. | `tests/test_anchor_predictive.py::test_the_predictive_criterion_is_pinned_by_its_digest_and_declared_after_the_exploration` |
| AP-026 | THE digest SHALL depend on every threshold. | `tests/test_anchor_predictive.py::test_the_digest_depends_on_every_threshold_of_the_predictive_criterion` |
| AP-027 | IF all three clauses hold, THEN the verdict SHALL be supported. | `tests/test_anchor_predictive.py::test_all_three_clauses_holding_is_supported` |
| AP-028 | THE verdict SHALL follow the criterion's text, at its thresholds. | `tests/test_anchor_predictive.py::test_the_verdict_follows_the_text` |
| AP-029 | THE CRPS difference interval SHALL resample sites as the other difference intervals do. | `tests/test_anchor_predictive.py::test_the_crps_difference_interval_resamples_sites_as_the_other_difference_interval_does` |
| AP-030 | THE CRPS difference SHALL use only the blasts both arms answer with a distribution. | `tests/test_anchor_predictive.py::test_the_crps_difference_uses_only_blasts_both_arms_answer_with_a_distribution` |
| AP-031 | THE interval score SHALL be the width plus twenty times the miss, and its difference interval SHALL be site-resampled. | `tests/test_anchor_predictive.py::test_the_interval_score_is_the_width_plus_twenty_times_the_miss` |
| AP-032 | THE comparator SHALL be chosen by the criterion's rule from the arms of the run, and every candidate SHALL be recorded. | `tests/test_anchor_predictive.py::test_the_comparator_is_chosen_by_the_rule_and_every_candidate_is_recorded` |
| AP-033 | AN arm that abstains on one blast SHALL NOT be a candidate. | `tests/test_anchor_predictive.py::test_an_arm_that_abstains_on_one_blast_is_not_a_candidate` |
| AP-034 | THE benchmark schema SHALL move by a minor step. | `tests/test_anchor_predictive.py::test_the_schema_moves_by_a_minor_step` |
| AP-035 | THE benchmark SHALL carry the extension, the verdict and its statement. | `tests/test_anchor_predictive.py::test_the_benchmark_writes_the_extension_and_the_verdict` |
| AP-036 | THE protocol rows of the anchor arms SHALL carry the distribution scores. | `tests/test_anchor_predictive.py::test_the_anchor_protocol_rows_now_carry_the_distribution_scores` |
| AP-037 | THE portable document SHALL carry the predictive object and every earlier field. | `tests/test_anchor_predictive.py::test_the_portable_document_carries_the_predictive_object` |
| AP-038 | THE portable interval SHALL reproduce the arm's interval to 1e-9 in log on every blast, Miami included. | `tests/test_anchor_predictive.py::test_the_portable_interval_reproduces_the_arms_interval_to_1e_9_in_log_miami_included` |
| AP-039 | IF the point or the predictive object is missing, THEN the portable interval SHALL decline with a reason. | `tests/test_anchor_predictive.py::test_the_portable_interval_declines_like_the_portable_point` |
| AP-040 | THE package SHALL NOT import scipy. | `tests/test_anchor_predictive.py::test_the_package_does_not_import_scipy` |
