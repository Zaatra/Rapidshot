"""On GitHub, each failed test as an annotation of the run.

The log can only be read signed in; annotations are on the run's page for everybody,
and in the public API.
"""
import os


def pytest_terminal_summary(terminalreporter):
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    failed = terminalreporter.stats.get("failed", []) + terminalreporter.stats.get("error", [])
    for report in failed[:9]:       # GitHub shows ten for a step
        text = f"{report.nodeid}\n{report.longreprtext[-1500:]}"
        for character, code in (("%", "%25"), ("\r", "%0D"), ("\n", "%0A")):
            text = text.replace(character, code)
        terminalreporter.write_line(f"\n::error title=Failed test::{text}")
