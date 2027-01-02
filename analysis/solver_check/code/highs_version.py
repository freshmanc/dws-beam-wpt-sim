"""Print the SciPy version and the version of the HiGHS library inside it."""
import scipy
from scipy.optimize._highspy import _core

h = _core._Highs()
print("scipy", scipy.__version__, "HiGHS", h.version(), h.githash())
