# Requirements: the whole size curve of the next blast

Designed 2026-12-25 from the declared test of the method, for issue #84. EARS.

| ID | Requirement | Gate |
|---|---|---|
| WC-001 | THE size at each percent and its interval SHALL be those of the tested research code, on the released prior, within 1e-9 of the logarithm. | `tests/test_sizecurve.py::test_the_answer_is_the_one_of_the_tested_code` |
| WC-002 | THE eight numbers of the two spreads, the usual ratios, the file of the mine hypotheses, their prior and the distributions SHALL stay those the test was declared with. | `tests/test_sizecurve.py::test_the_learned_numbers_and_the_files_are_the_tested_ones` |
| WC-003 | THE answer at half the pile SHALL be that of the mine hypotheses on the measured mean sizes. | `tests/test_sizecurve.py::test_at_half_the_pile_the_answer_is_that_of_the_mine_hypotheses` |
| WC-004 | THE predicted size SHALL grow with the share, and lie inside its interval at every share. | `tests/test_sizecurve.py::test_a_larger_share_passes_a_larger_size_at_every_level` |
| WC-005 | THE chance that a share passes a size SHALL agree with the interval at its ends, grow with the size and fall as the share grows. | `tests/test_sizecurve.py::test_the_chance_agrees_with_the_interval_and_grows_with_the_size` |
| WC-006 | WHEN a mine measures more curves, THE spreads SHALL move further towards them and THE variance left SHALL fall. | `tests/test_sizecurve.py::test_measured_curves_move_the_spreads_part_of_the_way_and_leave_less_unknown` |
| WC-007 | WHERE a curve says nothing of one side of the mean size, THE spread of that side SHALL stay at the mean of the other mines. | `tests/test_sizecurve.py::test_a_curve_that_says_nothing_of_one_side_leaves_it_at_the_other_mines` |
| WC-008 | IF a measured curve does not enclose half the pile and its blast carries no mean size, THEN THE method SHALL refuse it; WHERE the blast carries one, THE method SHALL use it. | `tests/test_sizecurve.py::test_the_size_of_half_the_pile_may_come_with_the_blast` |
| WC-009 | IF a curve has fewer than two usable points, is not increasing, or its shares or sizes are out of range, or a percent outside 10 to 90 is asked, THEN THE method SHALL raise; THE size of a blast to predict SHALL never be read. | `tests/test_sizecurve.py::test_what_is_refused_and_what_is_never_read` |
| WC-010 | IF the implied mean size leaves the plausible range, THEN THE method SHALL abstain with the reason. | `tests/test_sizecurve.py::test_an_implausible_size_is_an_abstention` |
| WC-011 | THE package SHALL carry the figures and the outcomes of the declared test as data, each comparison with its rule and whether it holds, the claim that was not met among them. | `tests/test_sizecurve.py::test_the_outcomes_are_the_published_ones`, `tests/test_sizecurve.py::test_every_comparison_follows_its_rule`, `tests/test_sizecurve.py::test_the_sites_average_to_the_scores` |
| WC-012 | WHERE a design gives its burden, spacing and bench height, THE filling SHALL leave it as it is; WHERE one is missing, THE filling SHALL give one number for the mine, that of the tested code, and name it. | `tests/test_sizecurve.py::test_a_whole_design_is_left_as_it_is`, `tests/test_sizecurve.py::test_one_number_is_filled_for_the_mine_and_named`, `tests/test_sizecurve.py::test_a_filled_design_is_the_one_of_the_tested_code` |
| WC-013 | IF a mine gives none of burden, spacing, bench height and hole diameter, THEN THE filling SHALL refuse it. | `tests/test_sizecurve.py::test_a_mine_without_one_length_is_refused` |
