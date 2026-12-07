# Requirements: the site-centred residual learner

Designed before its code (0.5.0). EARS. Method: `docs/methods/10_site-centred-residual.md`.

| ID | Requirement | Gate |
|---|---|---|
| SR-001 | THE learner SHALL read the six inputs other than the Young modulus. | `tests/test_residual.py::test_the_inputs_are_the_six_ratios_without_the_modulus` |
| SR-002 | THE hyperparameter grid SHALL be declared and have at most twelve points. | `tests/test_residual.py::test_the_hyperparameter_grid_is_declared_and_at_most_twelve_points` |
| SR-003 | EVERY monotone sign SHALL follow from the Kuznetsov equation by a finite difference. | `tests/test_residual.py::test_every_monotone_sign_follows_from_the_equation_by_a_finite_difference` |
| SR-004 | THE signs SHALL be the exponents of the equation. | `tests/test_residual.py::test_the_signs_are_the_exponents_of_the_equation` |
| SR-005 | THE inputs SHALL be centred by site so a site identifier cannot be rebuilt. | `tests/test_residual.py::test_the_fit_is_centred_so_a_site_identifier_cannot_be_rebuilt` |
| SR-006 | THE hyperparameters SHALL come from the grid by nested leave-one-site-out and the search SHALL be reported. | `tests/test_residual.py::test_the_selected_hyperparameters_come_from_the_grid_and_the_search_is_reported` |
| SR-007 | A held-out site's outcomes SHALL NOT reach its prediction. | `tests/test_residual.py::test_a_held_out_sites_outcomes_do_not_reach_its_prediction` |
| SR-008 | THE prediction SHALL be the anchor plus the design term plus the correction. | `tests/test_residual.py::test_the_prediction_is_anchor_plus_design_plus_correction` |
| SR-009 | THE correction SHALL be monotone in the signed inputs. | `tests/test_residual.py::test_the_correction_is_monotone_in_the_signed_inputs` |
| SR-010 | THE modulus SHALL enter only through the anchor. | `tests/test_residual.py::test_the_modulus_enters_only_through_the_anchor` |
| SR-011 | IF a blast has no resolvable geometry, THEN THE arm SHALL abstain. | `tests/test_residual.py::test_miami_abstains` |
| SR-012 | THE arm SHALL export and a reader given the site mean SHALL reproduce its factor, and decline without it. | `tests/test_export.py::test_the_site_centred_residual_round_trips_and_needs_the_site_mean` |
