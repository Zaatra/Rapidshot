import sys
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path[:0] = [str(HERE.parents[1]), str(HERE.parents[2] / "tests")]   # this package, and test_letterbox

from _github_failures import pytest_terminal_summary  # noqa: E402,F401
