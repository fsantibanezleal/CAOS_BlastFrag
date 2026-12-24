# Requirements: the mine hypotheses

Designed 2026-12-24 from the declared test of the method, for issue #68. EARS.

| ID | Requirement | Gate |
|---|---|---|
| MH-001 | THE learner SHALL give the weights, coefficients, covariance groups and spreads of the tested research code on the same blasts, within 1e-9. | `tests/test_minehypotheses.py::test_the_learner_agrees_with_the_research_code` |
| MH-002 | THE predictions SHALL have the mean and the standard deviation of the tested research code with 0, 1 and 3 measured blasts, within 1e-9. | `tests/test_minehypotheses.py::test_the_predictions_agree_with_the_research_code` |
| MH-003 | THE shipped prior SHALL be the released file, by SHA-256, and SHALL hold learned quantities and counts only, no blast of a source. | `tests/test_minehypotheses.py::test_the_shipped_prior_is_the_released_file_and_holds_no_blast` |
| MH-004 | THE shipped tables SHALL be positive weights that sum to one, with a positive definite covariance of the coefficients. | `tests/test_minehypotheses.py::test_the_shipped_prior_is_a_distribution` |
| MH-005 | WHEN a prior is written to its document and read back, THE predictions SHALL not change. | `tests/test_minehypotheses.py::test_a_prior_survives_its_document` |
| MH-006 | IF a document has another schema, grid or list of coefficients, THEN THE reader SHALL refuse it. | `tests/test_minehypotheses.py::test_a_document_of_other_hypotheses_is_refused` |
| MH-007 | THE answer SHALL carry a point, a 90 percent interval that leaves 5 percent on each side, and the distribution of ln x50. | `tests/test_minehypotheses.py::test_the_answer_holds_a_point_an_interval_and_a_distribution` |
| MH-008 | WHEN measured blasts agree, THE interval SHALL narrow and the point SHALL move to them with every blast added. | `tests/test_minehypotheses.py::test_measured_blasts_narrow_the_interval_and_move_the_point_to_them` |
| MH-009 | WHERE two mines measured the same number of blasts, THE one whose sizes differ more SHALL get the wider interval. | `tests/test_minehypotheses.py::test_a_quiet_mine_and_a_scattered_one_get_different_intervals` |
| MH-010 | WHERE the measured sizes follow the design, THE predictions SHALL follow it more than where they do not. | `tests/test_minehypotheses.py::test_a_mine_that_follows_its_design_is_allowed_to` |
| MH-011 | THE beliefs SHALL be weights over the four tables, equal to the prior's with nothing measured. | `tests/test_minehypotheses.py::test_beliefs_are_weights_over_the_four_tables` |
| MH-012 | THE prediction of a blast SHALL depend neither on the order of the measured blasts nor on the other blasts predicted with it. | `tests/test_minehypotheses.py::test_the_order_of_the_measured_blasts_and_the_company_of_a_blast_do_not_matter` |
| MH-013 | THE method SHALL never read the size of a blast it predicts. | `tests/test_minehypotheses.py::test_no_size_of_a_predicted_blast_is_read` |
| MH-014 | IF no mine of the prior has the country, or it is not given, THEN THE level SHALL not move and the variance SHALL grow by the spread of the countries. | `tests/test_minehypotheses.py::test_a_country_nobody_has_seen_adds_its_spread_and_moves_nothing` |
| MH-015 | WHERE an input is missing or named in `meta["imputed"]`, THE method SHALL treat it as unknown. | `tests/test_minehypotheses.py::test_an_input_the_blast_names_as_imputed_is_unknown` |
| MH-016 | IF the blasts are of several sites, a measured blast has no size, the family is unknown or nothing fixes the burden, THEN THE method SHALL raise and say which. | `tests/test_minehypotheses.py::test_what_is_refused` |
| MH-017 | IF the point leaves the plausible range of fragment sizes, THEN THE method SHALL abstain with the reason. | `tests/test_minehypotheses.py::test_a_size_outside_the_plausible_range_is_an_abstention` |
| MH-018 | IF there are fewer than three mines, two of one name or an unknown family, THEN THE learner SHALL refuse. | `tests/test_minehypotheses.py::test_the_learner_refuses_what_it_cannot_learn_from` |
| MH-019 | THE package SHALL carry the outcomes and the figures of the declared test as data, each comparison with its rule and whether it holds, and the figures of the released prior apart from them. | `tests/test_minehypotheses.py::test_the_outcomes_of_the_declared_test_are_the_published_ones`, `tests/test_minehypotheses.py::test_every_comparison_of_the_test_follows_its_rule`, `tests/test_minehypotheses.py::test_the_sites_of_the_test_average_to_its_errors` |
