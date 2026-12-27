"""Tests for Docker sandbox execution, network isolation, timeouts, and workspace."""

from unittest.mock import MagicMock
import pytest
from pathlib import Path

from infertsa.sandbox.docker_runner import DockerRunner, ExecResult
from infertsa.sandbox.workspace import Workspace


def test_workspace_crud(tmp_path: Path):
    ws = Workspace(tmp_path / "ws1")
    ws.write_file("test.txt", "hello infertsa")
    assert ws.exists("test.txt")
    assert ws.read_file("test.txt") == "hello infertsa"

    # Test cloning
    clone_ws = ws.clone()
    assert clone_ws.exists("test.txt")
    assert clone_ws.read_file("test.txt") == "hello infertsa"

    # Modify clone, original untouched
    clone_ws.write_file("test.txt", "hello branch")
    assert ws.read_file("test.txt") == "hello infertsa"
    assert clone_ws.read_file("test.txt") == "hello branch"

    clone_ws.cleanup()


def test_workspace_traversal_guard(tmp_path: Path):
    ws = Workspace(tmp_path / "ws_guard")
    with pytest.raises(ValueError, match="Path traversal"):
        ws.read_file("../../outside.txt")


def test_sleep_timeout_is_killed(tmp_path: Path):
    """Assert a sleep 1000 tool call is killed by the wall-clock timeout every time."""
    import sys
    runner = DockerRunner(wall_clock_s=1, prefer_local_fallback=True)
    ws = Workspace(tmp_path / "ws_timeout")

    # Command that sleeps longer than 1s timeout
    cmd = [sys.executable, "-c", "import time; time.sleep(1000)"]
    res = runner.run(cmd, ws.path, timeout=1)

    assert res.timed_out is True
    assert res.exit_code == -1
    assert "timed out" in res.stderr.lower()


def test_docker_runner_configuration_and_isolation():
    """Verify Docker container is configured with network_mode='none' and security options."""
    mock_client = MagicMock()
    mock_container = MagicMock()
    mock_client.containers.create.return_value = mock_container
    mock_container.wait.return_value = {"StatusCode": 0}
    mock_container.logs.return_value = b"success"

    runner = DockerRunner(image="infertsa-sandbox:latest", wall_clock_s=10)
    runner._docker_checked = True
    runner._docker_client = mock_client

    ws_path = Path("/mock/workspace")
    runner.run("echo hi", ws_path)

    # Verify containers.create was called with strict isolation parameters
    mock_client.containers.create.assert_called_once()
    _, kwargs = mock_client.containers.create.call_args

    assert kwargs.get("network_mode") == "none"
    assert kwargs.get("mem_limit") == "512m"
    assert kwargs.get("cpu_period") == 100000
    assert kwargs.get("cpu_quota") == 50000
    assert kwargs.get("cap_drop") == ["ALL"]
    assert kwargs.get("security_opt") == ["no-new-privileges"]


def test_docker_runner_network_curl_failure(tmp_path: Path):
    """Test that curl command inside isolated container fails."""
    mock_client = MagicMock()
    mock_container = MagicMock()
    mock_client.containers.create.return_value = mock_container
    # curl fails when network is none with non-zero exit code
    mock_container.wait.return_value = {"StatusCode": 6}  # curl could not resolve host
    mock_container.logs.side_effect = [b"", b"curl: (6) Could not resolve host: example.com"]

    runner = DockerRunner()
    runner._docker_checked = True
    runner._docker_client = mock_client

    res = runner.run("curl https://example.com", tmp_path)
    assert res.exit_code != 0
    assert "Could not resolve" in res.stderr
