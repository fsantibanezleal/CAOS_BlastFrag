"""Pin the numerical libraries to one thread before they are imported.

The histogram gradient boosting of the site-centred residual learner and the network's tiny matrices spin on a
loaded machine when each library starts its own thread pool: a fit that takes a second on one thread has taken
minutes. The README says the same for a benchmark run (2026-10-05); here it applies to the tests.
"""

import os

for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
