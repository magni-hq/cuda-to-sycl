"""Shared pytest configuration for the cu2sycl test suite."""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from cu2sycl import Options, translate_sources  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "wsl: compiles and runs translated programs with DPC++ inside WSL "
        "(opt-in on the laptop via CU2SYCL_LOCAL_BUILD=1; normally run on Modal)",
    )


class Translation:
    """Result of translating one in-memory CUDA source."""

    def __init__(self, text: str, diags):
        self.text = text
        self.diags = diags

    @property
    def codes(self) -> list[str]:
        return [d.code for d in self.diags.items]

    def has(self, *subs: str) -> bool:
        return all(s in self.text for s in subs)

    def norm(self) -> str:
        """Output with all whitespace runs collapsed to one space."""
        return re.sub(r"\s+", " ", self.text)


def translate(src: str, name: str = "t.cu", **opts) -> Translation:
    results, diags = translate_sources({name: src}, Options(**opts))
    assert len(results) == 1
    return Translation(results[0].text, diags)


@pytest.fixture
def tr():
    return translate
