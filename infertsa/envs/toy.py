"""Toy environment for fast smoke-testing of MCTS search and LLM tool calling."""

import hashlib
from typing import Any, Dict, List, Optional
from pathlib import Path

from infertsa.envs.base import Environment, EnvState
from infertsa.sandbox.workspace import Workspace
from infertsa.tools import fs
from infertsa.tools.schema import (
    Action,
    DEFAULT_CODING_TOOLS,
    LIST_DIR_SCHEMA,
    READ_FILE_SCHEMA,
    EDIT_FILE_SCHEMA,
    SUBMIT_SCHEMA,
)

WRITE_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write text content to a file in workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Relative file path."},
                "content": {"type": "string", "description": "Text content to write."},
            },
            "required": ["path", "content"],
        },
    },
}

TOY_TOOLS = [
    LIST_DIR_SCHEMA,
    READ_FILE_SCHEMA,
    EDIT_FILE_SCHEMA,
    WRITE_FILE_SCHEMA,
    SUBMIT_SCHEMA,
]


class ToyEnv(Environment):
    """Smoke test environment: discover secret code in files and write to result.txt."""

    def __init__(
        self,
        target_code: str = "4289",
        workspace: Optional[Workspace] = None,
        state: Optional[EnvState] = None,
    ) -> None:
        self.target_code = target_code
        self.workspace = workspace or Workspace()
        self.state = state or EnvState()
        self._setup_initial_files()

    def _setup_initial_files(self) -> None:
        """Seed initial directory structure if not already populated."""
        if not self.workspace.exists("secret.txt"):
            self.workspace.write_file(
                "README.md",
                "Task: Explore the directory, find the SECRET_CODE in the files, "
                "and write the exact number into result.txt, then submit.\n",
            )
            self.workspace.write_file(
                "secret.txt",
                f"# Application Credentials\nSECRET_CODE={self.target_code}\n",
            )
            self.workspace.write_file("config.json", '{"version": "1.0", "env": "production"}\n')

    def tools(self) -> List[Dict[str, Any]]:
        """Return available tool schemas for ToyEnv."""
        return TOY_TOOLS

    def apply(self, action: Action) -> "ToyEnv":
        """Execute action on a cloned environment and return the child environment."""
        new_env = self.clone()
        obs = ""

        try:
            if action.name == "list_dir":
                path = action.args.get("path", ".")
                obs = fs.list_dir(new_env.workspace, path=path)

            elif action.name == "read_file":
                path = action.args.get("path", "")
                start = action.args.get("start_line")
                end = action.args.get("end_line")
                obs = fs.read_file(new_env.workspace, path, start, end)

            elif action.name == "edit_file":
                path = action.args.get("path", "")
                old_str = action.args.get("old_str", "")
                new_str = action.args.get("new_str", "")
                obs = fs.edit_file(new_env.workspace, path, old_str, new_str)

            elif action.name == "write_file":
                path = action.args.get("path", "")
                content = action.args.get("content", "")
                obs = fs.write_file(new_env.workspace, path, content)

            elif action.name == "submit":
                summary = action.args.get("summary", "")
                obs = f"Submission received: {summary}"

            else:
                obs = f"Unknown tool: '{action.name}'"

        except Exception as e:
            obs = f"Action execution error: {e}"

        new_env.state.step_count += 1
        new_env.state.last_action = action
        new_env.state.last_observation = obs

        # Check reward and update status
        r = new_env.reward()
        if r >= 1.0:
            new_env.state.status = "solved"
        elif new_env.state.step_count >= 10:
            new_env.state.status = "failed"

        return new_env

    def reward(self, state: Optional[EnvState] = None) -> float:
        """Compute reward: 1.0 if target code written to result.txt or submitted."""
        # 1. Check if result.txt exists with target code
        if self.workspace.exists("result.txt"):
            try:
                content = self.workspace.read_file("result.txt")
                if self.target_code in content:
                    return 1.0
            except Exception:
                pass

        # 2. Check if last action was submit containing target code
        cur_state = state or self.state
        if cur_state.last_action and cur_state.last_action.name == "submit":
            summary = cur_state.last_action.args.get("summary", "")
            if self.target_code in summary:
                return 1.0

        # Partial credit: if agent read secret.txt
        if (
            cur_state.last_action
            and cur_state.last_action.name == "read_file"
            and "secret.txt" in cur_state.last_action.args.get("path", "")
        ):
            return 0.3

        return 0.0

    def done(self, state: Optional[EnvState] = None) -> bool:
        """Return True if solved or maximum steps reached."""
        cur_state = state or self.state
        return self.reward(cur_state) >= 1.0 or cur_state.step_count >= 10

    def clone(self) -> "ToyEnv":
        """Return deep copy of environment with isolated workspace."""
        new_ws = self.workspace.clone()
        new_state = EnvState(
            step_count=self.state.step_count,
            last_action=self.state.last_action,
            last_observation=self.state.last_observation,
            status=self.state.status,
            metadata=dict(self.state.metadata),
        )
        return ToyEnv(
            target_code=self.target_code,
            workspace=new_ws,
            state=new_state,
        )

    def state_hash(self) -> str:
        """Deterministic hash for cycle detection."""
        hasher = hashlib.sha256()
        # Hash files in workspace
        for p in sorted(self.workspace.path.rglob("*")):
            if p.is_file():
                rel = p.relative_to(self.workspace.path).as_posix()
                try:
                    content = p.read_bytes()
                    hasher.update(rel.encode("utf-8"))
                    hasher.update(content)
                except Exception:
                    pass
        hasher.update(str(self.state.last_observation).encode("utf-8"))
        return hasher.hexdigest()[:16]

    def render(self) -> str:
        """Render prompt context for the LLM."""
        lines = [
            "Task: You are in an environment with files. Your objective is to find the SECRET_CODE ",
            "and write it into a file named 'result.txt', or call 'submit' with the secret code.\n",
            f"Step: {self.state.step_count}",
        ]
        if self.state.last_action:
            lines.append(f"Last Action: {self.state.last_action.name}({self.state.last_action.args})")
        if self.state.last_observation:
            lines.append(f"Observation:\n{self.state.last_observation}")
        return "\n".join(lines)
