# Requirements: the share of the pile passing one size

Designed 2026-12-25 from the declared test of the method, for issue #79. EARS.

| ID | Requirement | Gate |
|---|---|---|
| SP-001 | THE predicted share SHALL be the one of the tested research code, on the released prior, within 1e-9. | `tests/test_passing.py::test_the_share_is_the_one_of_the_tested_code` |
| SP-002 | THE answer SHALL carry a share, a 90 percent interval of the share that leaves 5 percent on each side, the mean size it implies and the distribution of the logarithm of that size. | `tests/test_passing.py::test_the_answer_holds_a_share_an_interval_and_a_size` |
| SP-003 | THE interval SHALL be that of the mine hypotheses with the variance of the spread of the curves added, and THE share SHALL not move with it. | `tests/test_passing.py::test_the_spread_of_the_curves_widens_the_interval_and_moves_nothing` |
| SP-004 | WHERE the predicted share is far from the one at the mean size, THE added variance SHALL grow with the square of its distance on the line. | `tests/test_passing.py::test_a_share_far_from_the_mean_size_says_less_of_it` |
| SP-005 | THE chance of a share of at least p SHALL fall as p grows and agree with the interval at its ends. | `tests/test_passing.py::test_the_chance_of_a_share_agrees_with_the_interval` |
| SP-006 | WHERE a measured share is under 0.5 or over 99.5 percent, THE method SHALL read it as those ends, and THE chance of a pile without blocks SHALL be that of 99.5 percent. | `tests/test_passing.py::test_a_pile_without_blocks_counts_as_half_a_percent_of_them` |
| SP-007 | WHEN a share is turned into a size and back at the same size, THE share SHALL not change. | `tests/test_passing.py::test_a_share_becomes_a_size_and_comes_back` |
| SP-008 | WHEN the measured shares of a mine are higher, THE predicted share SHALL be higher. | `tests/test_passing.py::test_more_fine_rock_measured_is_more_predicted` |
| SP-009 | IF a share is not between 0 and 1, the size is not a positive number, or a blast to predict carries a mean size as if it were known, THEN THE method SHALL raise in the first two cases and never read the size in the third. | `tests/test_passing.py::test_what_is_refused_and_what_is_never_read` |
| SP-010 | IF the implied mean size leaves the plausible range, THEN THE method SHALL abstain with the reason. | `tests/test_passing.py::test_an_implausible_size_is_an_abstention` |
| SP-011 | THE package SHALL carry the figures and the outcomes of the declared test as data, each comparison with its rule and whether it holds, and the figures of the widened interval apart from them, named as measured after the test. | `tests/test_passing.py::test_the_outcomes_are_the_published_ones`, `tests/test_passing.py::test_every_comparison_follows_its_rule`, `tests/test_passing.py::test_the_sites_average_to_the_errors` |
| SP-012 | THE file of the mine hypotheses and their prior SHALL stay those the test was declared with, by SHA-256. | `tests/test_passing.py::test_the_method_and_the_prior_are_the_tested_files` |
