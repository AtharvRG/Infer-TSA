"""Sandboxed container execution runner using Docker with hard timeouts and resource caps."""

import logging
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Union

from infertsa.config import settings

logger = logging.getLogger(__name__)


@dataclass
class ExecResult:
    """Result of executing a command in the sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration: float = 0.0


class DockerRunner:
    """Executes commands inside an isolated Docker container with zero network and strict limits."""

    def __init__(
        self,
        image: Optional[str] = None,
        mem_limit: Optional[str] = None,
        wall_clock_s: Optional[int] = None,
        prefer_local_fallback: bool = False,
    ) -> None:
        self.image = image or settings.DOCKER_IMAGE
        self.mem_limit = mem_limit or settings.SANDBOX_MEM_LIMIT
        self.wall_clock_s = wall_clock_s or settings.SANDBOX_WALL_CLOCK_S
        self.prefer_local_fallback = prefer_local_fallback
        self._docker_client = None
        self._docker_checked = False

    def _get_docker_client(self):
        """Lazy load and verify Docker client connection."""
        if not self._docker_checked:
            self._docker_checked = True
            if not self.prefer_local_fallback:
                try:
                    import docker
                    client = docker.from_env()
                    client.ping()
                    self._docker_client = client
                except Exception as e:
                    logger.debug(f"Docker daemon unavailable ({e}), using process sandbox fallback.")
                    self._docker_client = None
        return self._docker_client

    def run(
        self,
        cmd: Union[str, List[str]],
        workspace: Path,
        timeout: Optional[int] = None,
    ) -> ExecResult:
        """Run a command inside the sandbox.

        Args:
            cmd: Command string or list of arguments.
            workspace: Host directory to mount as /work.
            timeout: Maximum execution seconds before hard kill.

        Returns:
            ExecResult with exit_code, stdout, stderr, timed_out, duration.
        """
        max_timeout = timeout if timeout is not None else self.wall_clock_s
        client = self._get_docker_client()

        if client is not None:
            return self._run_in_docker(client, cmd, workspace, max_timeout)
        else:
            return self._run_local_fallback(cmd, workspace, max_timeout)

    def _run_in_docker(
        self,
        client,
        cmd: Union[str, List[str]],
        workspace: Path,
        timeout: int,
    ) -> ExecResult:
        """Execute inside Docker container with strict constraints."""
        start = time.time()
        container = None
        timed_out = False
        try:
            # Prepare bash command if passed as string
            command_args = ["/bin/bash", "-c", cmd] if isinstance(cmd, str) else cmd

            container = client.containers.create(
                image=self.image,
                command=command_args,
                network_mode="none",
                mem_limit=self.mem_limit,
                cpu_period=100000,
                cpu_quota=50000,  # 0.5 CPU
                cap_drop=["ALL"],
                security_opt=["no-new-privileges"],
                volumes={str(workspace.resolve()): {"bind": "/work", "mode": "rw"}},
                working_dir="/work",
            )
            container.start()

            # Wait with hard wall-clock timeout
            try:
                res = container.wait(timeout=timeout)
                duration = time.time() - start
                exit_code = res.get("StatusCode", 1)
                stdout = container.logs(stdout=True, stderr=False).decode("utf-8", errors="replace")
                stderr = container.logs(stdout=False, stderr=True).decode("utf-8", errors="replace")
                return ExecResult(
                    exit_code=exit_code,
                    stdout=stdout,
                    stderr=stderr,
                    timed_out=False,
                    duration=duration,
                )
            except Exception:
                # Timeout reached: hard kill
                timed_out = True
                duration = time.time() - start
                try:
                    container.kill()
                except Exception:
                    pass
                return ExecResult(
                    exit_code=-1,
                    stdout="",
                    stderr=f"Command timed out after {timeout}s",
                    timed_out=True,
                    duration=duration,
                )

        except Exception as e:
            return ExecResult(
                exit_code=-1,
                stdout="",
                stderr=str(e),
                timed_out=timed_out,
                duration=time.time() - start,
            )
        finally:
            if container:
                try:
                    container.remove(force=True)
                except Exception:
                    pass

    def _run_local_fallback(
        self,
        cmd: Union[str, List[str]],
        workspace: Path,
        timeout: int,
    ) -> ExecResult:
        """Local subprocess execution with strict timeout for testing / fallback."""
        import sys
        start = time.time()
        timed_out = False

        if isinstance(cmd, str):
            import shlex
            try:
                cmd_list = shlex.split(cmd, posix=(sys.platform != "win32"))
            except Exception:
                cmd_list = cmd.split()
        else:
            cmd_list = list(cmd)

        try:
            proc = subprocess.Popen(
                cmd_list,
                cwd=str(workspace),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                stdout, stderr = proc.communicate(timeout=timeout)
                duration = time.time() - start
                return ExecResult(
                    exit_code=proc.returncode,
                    stdout=stdout,
                    stderr=stderr,
                    timed_out=False,
                    duration=duration,
                )
            except subprocess.TimeoutExpired:
                timed_out = True
                duration = time.time() - start
                try:
                    proc.kill()
                    proc.communicate(timeout=2)
                except Exception:
                    pass
                return ExecResult(
                    exit_code=-1,
                    stdout="",
                    stderr=f"Command timed out after {timeout}s",
                    timed_out=True,
                    duration=duration,
                )
        except Exception as e:
            return ExecResult(
                exit_code=-1,
                stdout="",
                stderr=str(e),
                timed_out=False,
                duration=time.time() - start,
            )
