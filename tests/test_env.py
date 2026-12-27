"""Unit tests for tools and ToyEnv environment."""

import pytest
from pathlib import Path

from infertsa.envs.toy import ToyEnv
from infertsa.sandbox.workspace import Workspace
from infertsa.tools import fs
from infertsa.tools.schema import Action


def test_fs_tools(tmp_path: Path):
    ws = Workspace(tmp_path / "ws_fs")

    # Write file
    msg = fs.write_file(ws, "sample.txt", "line 1\nline 2\nline 3\nline 4\n")
    assert "Successfully wrote" in msg

    # Read file full and range
    read_full = fs.read_file(ws, "sample.txt")
    assert "line 1" in read_full
    assert "line 4" in read_full

    read_range = fs.read_file(ws, "sample.txt", start_line=2, end_line=3)
    assert "line 2" in read_range
    assert "line 3" in read_range
    assert "line 1" not in read_range

    # Edit file
    edit_msg = fs.edit_file(ws, "sample.txt", old_str="line 2", new_str="line TWO")
    assert "Successfully replaced" in edit_msg
    assert "line TWO" in ws.read_file("sample.txt")

    # List dir
    entries = fs.list_dir(ws, ".")
    assert "[FILE] sample.txt" in entries

    # Grep
    grep_res = fs.grep(ws, pattern="line TWO")
    assert "sample.txt" in grep_res
    assert "line TWO" in grep_res


def test_toy_env_workflow(tmp_path: Path):
    ws = Workspace(tmp_path / "ws_toy")
    env = ToyEnv(target_code="9988", workspace=ws)

    # Initial state
    assert not env.done()
    assert env.reward() == 0.0

    # List dir action
    env1 = env.apply(Action(name="list_dir", args={"path": "."}))
    assert "[FILE] secret.txt" in env1.state.last_observation
    assert env1.state.step_count == 1
    assert env.state.step_count == 0  # Immutability / cloning check

    # Read secret.txt
    env2 = env1.apply(Action(name="read_file", args={"path": "secret.txt"}))
    assert "SECRET_CODE=9988" in env2.state.last_observation
    assert env2.reward() == 0.3  # Partial credit

    # Write secret code to result.txt
    env3 = env2.apply(Action(name="write_file", args={"path": "result.txt", "content": "9988"}))
    assert env3.reward() == 1.0
    assert env3.done()
    assert env3.solved()

    # State hash is deterministic
    h1 = env3.state_hash()
    h2 = env3.state_hash()
    assert h1 == h2
    assert len(h1) > 0
