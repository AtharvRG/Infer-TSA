"""Test execution tool for running pytest in the sandbox or local workspace."""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

from infertsa.config import settings
from infertsa.sandbox.docker_runner import DockerRunner, ExecResult


@dataclass
class TestResult:
    """Outcome of running test suite."""

    passed: bool
    exit_code: int
    output: str
    passed_tests: List[str] = field(default_factory=list)
    failed_tests: List[str] = field(default_factory=list)
    duration: float = 0.0

    @property
    def total_count(self) -> int:
        return len(self.passed_tests) + len(self.failed_tests)


def parse_pytest_output(output: str) -> tuple[List[str], List[str]]:
    """Parse pytest verbose output to extract lists of passed and failed test names."""
    passed: List[str] = []
    failed: List[str] = []

    for line in output.splitlines():
        line_clean = line.strip()
        # Common pytest output patterns:
        # tests/test_foo.py::test_bar PASSED
        # tests/test_foo.py::test_bar FAILED
        # PASSED tests/test_foo.py::test_bar
        # FAILED tests/test_foo.py::test_bar
        if "PASSED" in line:
            match = re.search(r"(\S+::\S+)\s+PASSED", line_clean) or re.search(r"PASSED\s+(\S+::\S+)", line_clean)
            if match:
                passed.append(match.group(1))
            else:
                m_file = re.search(r"(\S+\.py)\s+PASSED", line_clean)
                if m_file:
                    passed.append(m_file.group(1))
        elif "FAILED" in line or "ERROR" in line:
            match = re.search(r"(\S+::\S+)\s+(?:FAILED|ERROR)", line_clean) or re.search(r"(?:FAILED|ERROR)\s+(\S+::\S+)", line_clean)
            if match:
                failed.append(match.group(1))
            else:
                m_file = re.search(r"(\S+\.py)\s+(?:FAILED|ERROR)", line_clean)
                if m_file:
                    failed.append(m_file.group(1))

    return passed, failed


def run_tests(
    workspace_path: Path,
    test_cmd: Optional[str] = None,
    test_targets: Optional[List[str]] = None,
    timeout: Optional[int] = None,
    runner: Optional[DockerRunner] = None,
) -> TestResult:
    """Execute pytest in the workspace and return parsed test results.

    Args:
        workspace_path: Working directory containing target repository/files.
        test_cmd: Custom test command string (e.g., 'pytest -v tests/test_x.py').
        test_targets: Specific test files or node IDs to execute.
        timeout: Execution timeout in seconds.
        runner: Optional DockerRunner; if omitted, creates a new runner.

    Returns:
        TestResult with pass/fail breakdown and raw console output.
    """
    effective_timeout = timeout or settings.SANDBOX_WALL_CLOCK_S
    active_runner = runner or DockerRunner(timeout=effective_timeout)

    if test_cmd:
        cmd = test_cmd
    elif test_targets:
        targets_str = " ".join(f'"{t}"' for t in test_targets)
        cmd = f"pytest -v {targets_str}"
    else:
        cmd = "pytest -v"

    result: ExecResult = active_runner.run(cmd=cmd, workspace_path=workspace_path)

    combined_output = f"{result.stdout}\n{result.stderr}".strip()
    passed, failed = parse_pytest_output(combined_output)

    # If pytest reported 0 exit code, consider passed
    is_passed = (result.exit_code == 0) and not result.timed_out

    return TestResult(
        passed=is_passed,
        exit_code=result.exit_code,
        output=combined_output,
        passed_tests=passed,
        failed_tests=failed,
        duration=result.duration,
    )
