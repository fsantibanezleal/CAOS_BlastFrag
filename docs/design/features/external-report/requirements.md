# Requirements: the external report

Designed 2026-12-23, before its code (ADR-0075), for issue #64. EARS.

| ID | Requirement | Gate |
|---|---|---|
| EX-001 | WHERE the registry has no diameter for a blast's site, THE geometry SHALL use the finite positive diameter the blast prints, and the provenance SHALL say so and name the site. | `tests/test_geometry.py::test_a_printed_diameter_gives_geometry_and_the_blasts_own_pattern` |
| EX-002 | IF the printed value is missing, not a number, not finite or not above zero, THEN THE blast SHALL have no diameter. | `tests/test_geometry.py::test_an_invalid_printed_diameter_is_no_diameter` |
| EX-003 | WHERE the registry and the blast both give a diameter, THE registry's SHALL be used. | `tests/test_geometry.py::test_the_registry_diameter_wins_over_the_printed_one` |
| EX-004 | THE diameter SHALL be resolved per blast, never per site. | `tests/test_geometry.py::test_barap_resolves_each_blast_with_its_own_diameter` |
| EX-005 | WHEN a Miami blast prints a diameter, THE geometry SHALL use it; a Miami blast that prints none SHALL still be refused with the unchanged text. | `tests/test_geometry.py::test_a_miami_blast_resolves_only_when_it_prints_a_diameter` |
| EX-006 | WHEN the blasts of a training site of the imputed anchor have several diameters, THE site's diameter SHALL be exp of the mean ln D. | `tests/test_external_report.py::test_a_training_site_with_several_diameters_weighs_one` |
| EX-007 | THE report SHALL have the `blastfrag.external/v1` layout and serialise with `allow_nan=False`. | `tests/test_external_report.py::test_the_layout` |
| EX-008 | THE report SHALL list every arm of `default_arms()` but `null` and `oracle`, in its order. | `tests/test_external_report.py::test_the_full_set_lists_every_arm_in_order` |
| EX-009 | THE scores SHALL be those of the arms on the printed and on the withheld diameters. | `tests/test_external_report.py::test_the_scores` |
| EX-010 | IF an arm abstains on a blast, THEN THE row SHALL carry no number and the reason. | `tests/test_external_report.py::test_an_abstaining_arm_reports_no_number` |
| EX-011 | THE withheld case SHALL list only the arms with a row that differs from the printed case, and `external` SHALL not be mutated. | `tests/test_external_report.py::test_the_withheld_case_holds_only_the_arms_it_changes` |
| EX-012 | THE calibration SHALL try every choice of k = 0 to 3 revealed blasts and never score a revealed one. | `tests/test_external_report.py::test_no_revealed_blast_is_scored` |
| EX-013 | IF a site has fewer than k + 1 blasts, THEN THE calibration at k SHALL name it in `skipped`. | `tests/test_external_report.py::test_a_site_too_small_for_k_is_skipped` |
| EX-014 | THE calibration at k = 0 SHALL equal the arm's rows in the arms table. | `tests/test_external_report.py::test_the_calibration_at_zero_is_the_arms_table` |
| EX-015 | THE report SHALL give the same numbers for a shuffled `external` and equal documents on two calls. | `tests/test_external_report.py::test_shuffled_and_repeated_calls_agree` |
| EX-016 | THE null SHALL be the geometric mean of the corpus sizes. | `tests/test_external_report.py::test_the_null_is_the_geometric_mean_of_the_corpus` |
