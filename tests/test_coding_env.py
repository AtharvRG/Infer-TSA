"""Unit tests for SWE-bench CodingEnv and task loader."""

import pytest
from pathlib import Path

from infertsa.envs.coding import CodingEnv
from infertsa.envs.tasks import Task, load_swebench_lite
from infertsa.sandbox.workspace import Workspace
from infertsa.tools.schema import Action
from infertsa.tools.test import parse_pytest_output


def test_task_model() -> None:
    task = Task(
        instance_id="django__django-16139",
        repo="django/django",
        base_commit="abc1234",
        problem_statement="PasswordResetForm accesses User via model relation",
        fail_to_pass=["tests/auth_tests/test_forms.py::PasswordResetFormTest::test_custom_user"],
    )
    assert task.task_id == "django__django-16139"
    assert task.repo_url == "https://github.com/django/django.git"
    assert len(task.fail_to_pass) == 1


def test_load_swebench_lite_subset() -> None:
    tasks = load_swebench_lite(n=5, seed=42)
    assert len(tasks) == 5
    assert tasks[0].instance_id == "django__django-16139"
    assert tasks[1].instance_id == "sympy__sympy-13773"


def test_parse_pytest_output() -> None:
    sample_output = """
============================= test session starts =============================
tests/test_calc.py::test_addition PASSED                             [ 33%]
tests/test_calc.py::test_subtraction FAILED                          [ 66%]
tests/test_calc.py::test_multiplication PASSED                       [100%]
=================================== FAILURES ===================================
    """
    passed, failed = parse_pytest_output(sample_output)
    assert "tests/test_calc.py::test_addition" in passed
    assert "tests/test_calc.py::test_multiplication" in passed
    assert "tests/test_calc.py::test_subtraction" in failed


def test_coding_env_lifecycle() -> None:
    task = Task(
        instance_id="test-task-1",
        repo="test/repo",
        base_commit="HEAD",
        problem_statement="Fix bug in solve() function",
        fail_to_pass=["tests/test_solver.py::test_solve"],
    )
    ws = Workspace()
    ws.write_file("src/solver.py", "def solve():\n    return 0\n")
    ws.write_file("tests/test_solver.py", "def test_solve():\n    from src.solver import solve\n    assert solve() == 42\n")

    env = CodingEnv(task=task, workspace=ws)
    assert len(env.tools()) >= 5
    assert "read_file" in [t["function"]["name"] for t in env.tools()]

    # Test read_file action
    read_act = Action(name="read_file", args={"path": "src/solver.py"})
    env1 = env.apply(read_act)
    assert "return 0" in env1.state.last_observation

    # Test edit_file action
    edit_act = Action(
        name="edit_file",
        args={
            "path": "src/solver.py",
            "old_str": "return 0",
            "new_str": "return 42",
        },
    )
    env2 = env1.apply(edit_act)
    assert "Successfully replaced" in env2.state.last_observation

    # Check isolation: original workspace shouldn't have modified code
    assert "return 0" in ws.read_file("src/solver.py")
    assert "return 42" in env2.workspace.read_file("src/solver.py")

    # Verify state hash differs
    assert env.state_hash() != env2.state_hash()


def test_coding_env_reward_and_done() -> None:
    task = Task(
        instance_id="test-task-2",
        repo="test/repo",
        base_commit="HEAD",
        problem_statement="Fix another bug",
        fail_to_pass=["tests/test_foo.py::test_one", "tests/test_foo.py::test_two"],
    )
    env = CodingEnv(task=task)

    # Initial reward is 0.0
    assert env.reward() == 0.0
    assert not env.done()

    # Simulate one passing test
    env.state.metadata["passed_tests"] = ["tests/test_foo.py::test_one"]
    assert env.reward() == 0.5
    assert not env.done()

    # Simulate both passing
    env.state.metadata["passed_tests"] = [
        "tests/test_foo.py::test_one",
        "tests/test_foo.py::test_two",
    ]
    assert env.reward() == 1.0
    assert env.done()
