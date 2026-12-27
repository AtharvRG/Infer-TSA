"""SWE-bench coding environment implementing Environment ABC."""

import hashlib
import json
import logging
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from infertsa.envs.base import Environment, EnvState
from infertsa.envs.tasks import Task, get_task_by_id
from infertsa.sandbox.docker_runner import DockerRunner
from infertsa.sandbox.workspace import Workspace
from infertsa.tools.fs import edit_file, grep, list_dir, read_file
from infertsa.tools.schema import Action, DEFAULT_CODING_TOOLS
from infertsa.tools.test import run_tests

logger = logging.getLogger(__name__)


class CodingEnv(Environment):
    """SWE-bench coding environment executing tool actions in a sandboxed workspace."""

    def __init__(
        self,
        task: Task,
        workspace: Optional[Workspace] = None,
        runner: Optional[DockerRunner] = None,
        state: Optional[EnvState] = None,
        max_steps: int = 30,
    ) -> None:
        self.task = task
        self.workspace = workspace or Workspace()
        self.runner = runner
        self.max_steps = max_steps
        self.state = state or EnvState(
            status="in_progress",
            metadata={
                "task_id": task.instance_id,
                "passed_tests": [],
                "failed_tests": [],
                "tests_passed": False,
            },
        )

    def tools(self) -> List[Dict[str, Any]]:
        """Return available OpenAI tool schemas."""
        return DEFAULT_CODING_TOOLS

    def apply(self, action: Action) -> "CodingEnv":
        """Execute action on a cloned workspace snapshot and return updated CodingEnv."""
        new_env = self.clone()
        obs = ""

        try:
            if action.name == "read_file":
                obs = read_file(new_env.workspace, **action.args)
            elif action.name == "edit_file":
                obs = edit_file(new_env.workspace, **action.args)
            elif action.name == "list_dir":
                obs = list_dir(new_env.workspace, **action.args)
            elif action.name == "grep":
                obs = grep(new_env.workspace, **action.args)
            elif action.name == "run_tests":
                test_cmd = action.args.get("test_cmd")
                test_result = run_tests(
                    workspace_path=new_env.workspace.path,
                    test_cmd=test_cmd,
                    test_targets=self.task.fail_to_pass if not test_cmd else None,
                    runner=new_env.runner,
                )
                obs = (
                    f"Test execution completed with exit code {test_result.exit_code}.\n"
                    f"Passed: {len(test_result.passed_tests)} | Failed: {len(test_result.failed_tests)}\n"
                    f"Output:\n{test_result.output[-1500:]}"
                )
                new_env.state.metadata["passed_tests"] = test_result.passed_tests
                new_env.state.metadata["failed_tests"] = test_result.failed_tests
                new_env.state.metadata["tests_passed"] = test_result.passed
            elif action.name == "submit":
                summary = action.args.get("summary", "Task submitted.")
                obs = f"Solution submitted: {summary}"
                new_env.state.status = "submitted"
            else:
                obs = f"Error: Unknown tool action '{action.name}'"
        except Exception as e:
            obs = f"Action execution error ({action.name}): {e}"

        new_env.state.step_count += 1
        new_env.state.last_action = action
        new_env.state.last_observation = obs

        # Update status if solved
        if new_env.reward() >= 1.0:
            new_env.state.status = "solved"
        elif new_env.state.step_count >= new_env.max_steps and new_env.state.status == "in_progress":
            new_env.state.status = "failed"

        return new_env

    def reward(self, state: Optional[EnvState] = None) -> float:
        """Calculate reward in [0.0, 1.0] based on newly passing FAIL_TO_PASS tests."""
        st = state or self.state
        meta = st.metadata

        passed_tests = meta.get("passed_tests", [])
        fail_to_pass = self.task.fail_to_pass

        if not fail_to_pass:
            return 1.0 if meta.get("tests_passed", False) else 0.0

        # Match passed test names with expected fail_to_pass targets
        matched_passes = 0
        for expected in fail_to_pass:
            for actual in passed_tests:
                if expected in actual or actual in expected or Path(expected).name == Path(actual).name:
                    matched_passes += 1
                    break

        frac = matched_passes / float(len(fail_to_pass))
        if matched_passes == len(fail_to_pass):
            return 1.0
        return round(frac, 4)

    def done(self, state: Optional[EnvState] = None) -> bool:
        """Check if environment reached terminal condition."""
        st = state or self.state
        if self.reward(st) >= 1.0:
            return True
        if st.status in ("solved", "submitted", "failed"):
            return True
        if st.step_count >= self.max_steps:
            return True
        return False

    def clone(self) -> "CodingEnv":
        """Deep copy environment with cloned workspace."""
        new_ws = self.workspace.clone()
        new_state = self.state.model_copy(deep=True)
        return CodingEnv(
            task=self.task,
            workspace=new_ws,
            runner=self.runner,
            state=new_state,
            max_steps=self.max_steps,
        )

    def state_hash(self) -> str:
        """Deterministic hash representing current workspace files and test results."""
        hasher = hashlib.sha256()
        hasher.update(self.task.instance_id.encode())

        # Collect relative paths and content hashes of user files
        try:
            for p in sorted(self.workspace.path.rglob("*")):
                if p.is_file() and ".git" not in p.parts:
                    hasher.update(p.relative_to(self.workspace.path).as_posix().encode())
                    hasher.update(hashlib.md5(p.read_bytes()).digest())
        except Exception:
            pass

        # Include test pass count in hash
        passed = sorted(self.state.metadata.get("passed_tests", []))
        hasher.update(json.dumps(passed).encode())
        return hasher.hexdigest()

    def render(self) -> str:
        """Render markdown representation of environment state for LLM reasoning."""
        fail_targets = "\n".join(f"- `{t}`" for t in self.task.fail_to_pass) if self.task.fail_to_pass else "None"
        last_act = f"{self.state.last_action.name}({self.state.last_action.args})" if self.state.last_action else "None"
        last_obs = self.state.last_observation or "Initial environment state."

        return (
            f"### SWE-bench Task: `{self.task.instance_id}`\n"
            f"**Repository**: `{self.task.repo}` @ `{self.task.base_commit}`\n\n"
            f"**Problem Statement**:\n{self.task.problem_statement}\n\n"
            f"**Target Failing Tests (FAIL_TO_PASS)**:\n{fail_targets}\n\n"
            f"**Step**: {self.state.step_count}/{self.max_steps} | **Status**: {self.state.status}\n"
            f"**Last Action**: `{last_act}`\n"
            f"**Last Observation**:\n```\n{last_obs}\n```"
        )


def _apply_patch(workspace_path: Path, patch_content: str) -> bool:
    """Apply a unified diff patch inside workspace directory."""
    if not patch_content or not patch_content.strip():
        return True
    try:
        proc = subprocess.run(
            ["git", "apply", "-v"],
            input=patch_content,
            cwd=str(workspace_path),
            text=True,
            capture_output=True,
            timeout=15,
        )
        if proc.returncode == 0:
            return True
        logger.warning(f"Git apply failed: {proc.stderr}. Attempting patch command...")
    except Exception as e:
        logger.warning(f"git apply failed: {e}")

    try:
        proc = subprocess.run(
            ["patch", "-p1"],
            input=patch_content,
            cwd=str(workspace_path),
            text=True,
            capture_output=True,
            timeout=15,
        )
        return proc.returncode == 0
    except Exception as e:
        logger.warning(f"patch command failed: {e}")
        return False


def load_task(
    task_or_id: Any,
    workspace_dir: Optional[Path] = None,
    runner: Optional[DockerRunner] = None,
    max_steps: int = 30,
) -> CodingEnv:
    """Initialize CodingEnv for a benchmark task with cloned repo and applied test patch.

    Args:
        task_or_id: Task instance or instance_id string.
        workspace_dir: Optional explicit workspace path.
        runner: Optional DockerRunner sandbox runner.
        max_steps: Maximum step budget for search/react.

    Returns:
        CodingEnv: Ready-to-search coding environment.
    """
    if isinstance(task_or_id, str):
        task = get_task_by_id(task_or_id)
        if not task:
            raise ValueError(f"Task with ID '{task_or_id}' could not be loaded.")
    else:
        task = task_or_id

    ws = Workspace(path=workspace_dir)

    # Initialize workspace with repo structure
    # Try git clone if network available, or create minimal fallback structure
    try:
        proc = subprocess.run(
            ["git", "clone", "--depth", "100", task.repo_url, str(ws.path)],
            capture_output=True,
            text=True,
            timeout=60,
        )
        if proc.returncode == 0 and task.base_commit != "HEAD":
            subprocess.run(
                ["git", "checkout", task.base_commit],
                cwd=str(ws.path),
                capture_output=True,
                text=True,
                timeout=30,
            )
            # Apply test patch to expose failing tests
            if task.test_patch:
                _apply_patch(ws.path, task.test_patch)
    except Exception as e:
        logger.warning(f"Could not clone repository {task.repo_url} ({e}). Creating standalone workspace.")
        # Create problem description and mock test file if repo clone fails
        ws.write_file("PROBLEM.md", task.problem_statement)
        for t in task.fail_to_pass:
            t_path = t.split("::")[0] if "::" in t else t
            if not ws.exists(t_path):
                ws.write_file(t_path, f"# Failing test reproducing {task.instance_id}\ndef test_reproduce():\n    assert False\n")

    return CodingEnv(task=task, workspace=ws, runner=runner, max_steps=max_steps)
