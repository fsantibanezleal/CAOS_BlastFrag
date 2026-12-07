# Requirements: kill criteria as data

Designed before its code (0.5.0). EARS. Method: `docs/methods/11_kill-criteria.md`.

| ID | Requirement | Gate |
|---|---|---|
| KC-001 | THE pooled criterion SHALL be data pinned by the SHA-256 of its canonical serialisation. | `tests/test_criteria.py::test_the_pooled_criterion_has_not_been_edited_since_it_was_declared` |
| KC-002 | THE residual criterion SHALL be data pinned by the SHA-256 of its canonical serialisation. | `tests/test_criteria.py::test_the_residual_criterion_has_not_been_edited_since_it_was_declared` |
| KC-003 | THE declared thresholds SHALL be those of the dossier. | `tests/test_criteria.py::test_the_declared_thresholds_are_those_of_the_dossier` |
| KC-004 | THE digest SHALL depend on every threshold. | `tests/test_criteria.py::test_the_digest_depends_on_every_threshold` |
| KC-005 | THE existing criterion SHALL also be data beside its sentence. | `tests/test_criteria.py::test_the_existing_criterion_is_data_beside_its_sentence` |
| KC-006 | A pass of the first two pooled clauses with a failure of the third SHALL be reported as partial. | `tests/test_criteria.py::test_a_pass_at_k_zero_only_is_partial` |
| KC-007 | A tie with the best family arm SHALL be refuted and named as the finding. | `tests/test_criteria.py::test_a_tie_with_the_family_is_refuted_and_named` |
| KC-008 | WHERE the row sets disagree, THE verdict SHALL say it depends on the row set. | `tests/test_criteria.py::test_a_verdict_that_differs_by_row_set_says_so` |
| KC-009 | THE benchmark SHALL compute both verdicts and write them with the digest of the criterion applied, whatever they are. | `tests/test_proposed_benchmark.py::test_each_proposed_method_gets_a_computed_verdict_with_the_digest_of_its_criterion` |
