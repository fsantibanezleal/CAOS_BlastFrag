# Requirements: the public integrity report (BL-055) and the percentile flag (BL-056)

EARS, 0.5.0.

| ID | Requirement | Gate |
|---|---|---|
| IR-001 | THE package SHALL expose `integrity_report`, a row per printed statistic. | `tests/test_datasets.py::test_the_integrity_report_has_a_row_per_printed_statistic` |
| IR-002 | THE report SHALL carry the gate's own allowance. | `tests/test_datasets.py::test_the_integrity_report_carries_the_gates_own_allowance` |
| IR-003 | THE source-integrity gate SHALL use the report. | `tests/test_datasets.py::test_the_gate_uses_the_report` |
| IR-004 | A percentile the curve does not reach SHALL be flagged and refuse in strict mode. | `tests/test_proposed_benchmark.py::test_a_fraction_beyond_the_grid_is_flagged_and_strict_mode_refuses_it` |
| IR-005 | NO reader-facing text SHALL use the internal tier name. | `tests/test_proposed_benchmark.py::test_the_outcome_sentence_does_not_use_the_internal_tier_name` |
