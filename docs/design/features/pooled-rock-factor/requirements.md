# Requirements: the partially pooled rock factor

Designed before its code (0.5.0). EARS. Method: `docs/methods/09_pooled-rock-factor.md`.

| ID | Requirement | Gate |
|---|---|---|
| PR-001 | THE marginal likelihood of the spreads SHALL equal the full Gaussian density of the site means with the line integrated out. | `tests/test_pooling.py::test_the_marginal_likelihood_is_the_full_gaussian_density` |
| PR-002 | THE predictive distribution of a site with no data SHALL equal direct Gaussian conditioning, cell by cell. | `tests/test_pooling.py::test_a_new_site_predictive_is_the_conditioned_gaussian` |
| PR-003 | THE posterior of a site seen in training SHALL equal direct Gaussian conditioning, cell by cell. | `tests/test_pooling.py::test_a_known_site_predictive_is_the_conditioned_gaussian` |
| PR-004 | THE quadrature grid SHALL be 81 by 81 log-spaced over 0.005 to 3, and a finer grid SHALL change the predictive by less than a stated tolerance. | `tests/test_pooling.py::test_a_finer_grid_changes_the_predictive_by_less_than_a_stated_tolerance` |
| PR-005 | THE marginal over the spreads SHALL match a direct numerical integral. | `tests/test_pooling.py::test_the_marginal_over_the_spreads_matches_direct_numerical_integration` |
| PR-006 | TWO fits on the same blasts SHALL be identical. | `tests/test_pooling.py::test_two_fits_are_identical` |
| PR-007 | THE prediction of a held-out site SHALL NOT depend on that site's outcomes. | `tests/test_pooling.py::test_a_held_out_site_prediction_does_not_depend_on_that_sites_outcomes` |
| PR-008 | IF a blast has no resolvable geometry, THEN THE arm SHALL abstain with the reason mechanism of the other Kuznetsov arms. | `tests/test_pooling.py::test_miami_abstains_with_the_reason` |
| PR-009 | IF fewer than three sites have resolvable geometry, THEN THE fit SHALL refuse. | `tests/test_pooling.py::test_too_few_sites_refuse_to_fit` |
| PR-010 | A site with fewer than two resolvable blasts SHALL be reported. | `tests/test_pooling.py::test_a_thin_site_is_reported` |
| PR-011 | EVERY prediction SHALL carry a 90 percent interval and a distribution. | `tests/test_pooling.py::test_predictions_carry_an_interval_and_a_distribution` |
| PR-012 | THE k-shot curve SHALL cover k of 0, 1, 2, 3 and 5 with a back-solved comparator that is the transfer arm at k of 0. | `tests/test_pooling.py::test_the_comparator_at_k_zero_is_the_transfer_arm` |
| PR-013 | A k larger than the site's blast count minus one SHALL be skipped and reported. | `tests/test_pooling.py::test_a_k_that_leaves_no_blast_to_score_is_skipped_and_reported` |
| PR-014 | THE prior sweep SHALL cover 0.25, 0.5, 1 and 2. | `tests/test_pooling.py::test_the_prior_sensitivity_covers_the_declared_values` |
| PR-015 | THE posterior predictive check SHALL have a row per site. | `tests/test_pooling.py::test_the_posterior_predictive_check_has_a_row_per_site` |
| PR-016 | THE mixture distribution SHALL invert its distribution function and score by a closed form. | `tests/test_distributions.py::test_crps_of_a_mixture_matches_direct_integration` |
| PR-017 | THE pooled arm SHALL export and a reader SHALL reproduce its factor for a site with no data. | `tests/test_export.py::test_the_pooled_rock_factor_round_trips_for_a_site_with_no_data` |
