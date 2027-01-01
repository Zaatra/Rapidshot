"""On GitHub, each failed test as an annotation of the run.

The log can only be read signed in; annotations are on the run's page for everybody,
and in the public API.
"""
import os


def pytest_terminal_summary(terminalreporter):
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return
    failed = terminalreporter.stats.get("failed", []) + terminalreporter.stats.get("error", [])
    # GitHub shows ten for a step: eight here, the names of the rest, and its own.
    texts = [f"{report.nodeid}\n{report.longreprtext[-1500:]}" for report in failed[:8]]
    if failed[8:]:
        names = "\n".join(report.nodeid for report in failed[8:])
        texts.append(f"And {len(failed) - 8} more\n{names[:3000]}")
    for text in texts:
        for character, code in (("%", "%25"), ("\r", "%0D"), ("\n", "%0A")):
            text = text.replace(character, code)
        terminalreporter.write_line(f"\n::error title=Failed test::{text}")
