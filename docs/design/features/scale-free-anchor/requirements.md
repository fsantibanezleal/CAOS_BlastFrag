# Requirements: the scale-free Kuznetsov anchor

Specified in a brief before its code (0.7.0, 2026-12-12) and recorded here on 2026-12-13. EARS. Method:
`docs/methods/14_scale-free-anchor.md`.

| ID | Requirement | Gate |
|---|---|---|
| SF-001 | THE unit pattern SHALL be a device to evaluate the ratio-only term and SHALL NOT reconstruct a real pattern. | `tests/test_scalefree.py::test_the_unit_pattern_is_a_device_not_a_reconstruction` |
| SF-002 | ln k1 minus half ln D SHALL equal the scale-free term on every blast with geometry. | `tests/test_scalefree.py::test_ln_k1_minus_half_ln_d_is_the_scale_free_term_for_every_blast_with_geometry` |
| SF-003 | THE weight simplex SHALL be the 66 points in declared order. | `tests/test_scalefree.py::test_the_simplex_is_the_66_points_in_declared_order` |
| SF-004 | THE arm SHALL reproduce the exploration under leave-one-site-out over all 97 blasts. | `tests/test_scalefree.py::test_leave_one_site_out_reproduces_the_exploration_over_all_97_blasts` |
| SF-005 | THE arm SHALL answer the blasts without a diameter without assuming one. | `tests/test_scalefree.py::test_miami_is_answered_without_any_diameter` |
| SF-006 | THE twin-excluded run SHALL reproduce the exploration. | `tests/test_scalefree.py::test_twin_excluded_reproduces_the_exploration` |
| SF-007 | THE full-corpus fit and the field holdout SHALL reproduce their declared values. | `tests/test_scalefree.py::test_full_corpus_fit_and_the_field_holdout` |
| SF-008 | EVERY answer SHALL lie inside its interval and at most at the block size. | `tests/test_scalefree.py::test_every_answer_is_inside_its_interval_and_at_most_the_block_size` |
| SF-009 | THE interval SHALL be the calibrated log-normal band. | `tests/test_scalefree.py::test_the_interval_is_the_calibrated_lognormal_band` |
| SF-010 | THE prediction SHALL NOT read the measured size of the predicted blasts. | `tests/test_scalefree.py::test_predict_never_reads_the_measured_size` |
| SF-011 | THE held-out site SHALL never enter a fit. | `tests/test_scalefree.py::test_the_held_out_site_never_enters_a_fit` |
| SF-012 | THE module SHALL assume no diameter and SHALL never need the geometry gate. | `tests/test_scalefree.py::test_the_module_assumes_no_diameter_and_never_needs_the_geometry_gate` |
| SF-013 | IF fewer than three training sites have a published rock factor, THEN THE fit SHALL raise. | `tests/test_scalefree.py::test_fewer_than_three_factor_sites_raises` |
| SF-014 | THE verdict SHALL follow the declared criterion's table. | `tests/test_scalefree.py::test_the_scale_free_verdict_table` |
| SF-015 | THE comparator rule SHALL exclude controls, in-sample, site-constant and abstaining arms. | `tests/test_scalefree.py::test_the_comparator_rule_excludes_controls_in_sample_site_constant_and_abstaining_arms` |
| SF-016 | THE portable reader SHALL reproduce the fitted arm on every site batch. | `tests/test_scalefree.py::test_the_portable_reader_reproduces_the_fitted_arm_on_every_site_batch` |
