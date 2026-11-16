"""cu2sycl: a CUDA -> SYCL 2020 source-to-source compiler."""
__version__ = "0.1.0"

from .analysis import Options  # noqa: E402,F401
from .translate import translate_sources  # noqa: E402,F401
