"""Guard against heavy DPC++ builds on the development laptop.

Local builds (WSL on Windows, or WSL itself) are opt-in: set
CU2SYCL_LOCAL_BUILD=1 to allow them.  Plain Linux machines that are not WSL
(Modal containers, the remote build hosts) are allowed by default.

Where to run instead:
  * NVIDIA / CPU-device test suite:  python -m modal run tools/modal_tests.py
  * NVIDIA GPU programs:             python -m modal run tools/modal_gpu_programs.py
  * Intel GPU builds and runs:       the Intel Developer Cloud machine
"""
from __future__ import annotations

import os
import platform
import sys

HINT = ("local DPC++ builds are opt-in on this machine (set CU2SYCL_LOCAL_BUILD=1, "
        "and then use at most -j2). Run NVIDIA/CPU builds on Modal "
        "(python -m modal run tools/modal_tests.py) and Intel GPU builds on the "
        "Intel Developer Cloud machine.")


def _is_wsl() -> bool:
    return sys.platform.startswith("linux") and "microsoft" in platform.release().lower()


def local_build_problem() -> str | None:
    """None when heavy local builds are allowed here, else the reason they are not."""
    if os.environ.get("CU2SYCL_LOCAL_BUILD") == "1":
        return None
    if os.environ.get("MODAL_TASK_ID"):
        return None
    if sys.platform == "win32" or _is_wsl():
        return HINT
    return None


def local_jobs(requested: int) -> int:
    """Cap parallel local builds at 2 on the laptop (WSL / Windows)."""
    if sys.platform == "win32" or _is_wsl():
        return max(1, min(requested, 2))
    return requested
