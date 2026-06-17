"""Sandboxed-ish unit-test runner for code verifiers.

Runs candidate code + asserts in a *separate subprocess* with a wall-clock
timeout, so a buggy/looping completion can't hang the trainer. This is a
teaching-grade sandbox: it isolates by process and time, not by syscall
filtering. For untrusted code at scale use a real sandbox (nsjail, gVisor,
firejail, or a container with seccomp).
"""
from __future__ import annotations

import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass
from typing import Optional


@dataclass
class TestResult:
    passed: int
    total: int
    error: Optional[str] = None

    @property
    def all_passed(self) -> bool:
        return self.total > 0 and self.passed == self.total


_HARNESS = textwrap.dedent(
    """
    import json, sys
    _PASSED = 0
    _TOTAL = 0
    {user_code}
    _TESTS = {tests!r}
    for _t in _TESTS:
        _TOTAL += 1
        try:
            exec(_t, globals())
            _PASSED += 1
        except Exception:
            pass
    print("__RESULT__" + json.dumps({{"passed": _PASSED, "total": _TOTAL}}))
    """
)


def run_unit_tests(code: str, tests: list[str], *,
                   entry_point: Optional[str] = None,
                   timeout: float = 5.0) -> TestResult:
    """Execute `code`, then run each assert in `tests`. Count how many pass."""
    if not tests:
        return TestResult(passed=0, total=0, error="no tests")

    program = _HARNESS.format(user_code=textwrap.indent(code, ""), tests=tests)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as f:
        f.write(program)
        f.flush()
        try:
            proc = subprocess.run(
                [sys.executable, f.name],
                capture_output=True, text=True, timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return TestResult(passed=0, total=len(tests), error="timeout")

    marker = "__RESULT__"
    for line in proc.stdout.splitlines():
        if line.startswith(marker):
            import json
            payload = json.loads(line[len(marker):])
            return TestResult(passed=payload["passed"], total=payload["total"])
    return TestResult(passed=0, total=len(tests), error=proc.stderr.strip()[:500] or "no result")
