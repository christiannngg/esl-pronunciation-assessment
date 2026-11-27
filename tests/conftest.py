"""Test-session setup.

On macOS conda environments, torch and numpy/sklearn can load different OpenMP runtimes and the first torch op
then deadlocks (a tiny model never finishes). Single-threaded math avoids it and costs nothing for these CPU-sized tests.
This must run before torch is imported, so it lives here and uses setdefault so an explicit setting still wins.
"""

import os

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_name, "1")
