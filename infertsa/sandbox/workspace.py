"""Workspace lifecycle management for isolated environment execution."""

import os
import shutil
import tempfile
from pathlib import Path
from typing import Optional


class Workspace:
    """Manages an isolated workspace filesystem directory for tool execution and branching."""

    def __init__(self, path: Optional[Path] = None, cleanup_on_exit: bool = False) -> None:
        if path is None:
            self.path = Path(tempfile.mkdtemp(prefix="infertsa_ws_"))
            self._cleanup = True
        else:
            self.path = Path(path)
            self._cleanup = cleanup_on_exit
            self.path.mkdir(parents=True, exist_ok=True)

    def write_file(self, rel_path: str, content: str) -> Path:
        """Write text content to a relative path inside workspace."""
        full_path = (self.path / rel_path).resolve()
        if not str(full_path).startswith(str(self.path.resolve())):
            raise ValueError(f"Path traversal detected: {rel_path}")
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")
        return full_path

    def read_file(self, rel_path: str) -> str:
        """Read text content from a relative path inside workspace."""
        full_path = (self.path / rel_path).resolve()
        if not str(full_path).startswith(str(self.path.resolve())):
            raise ValueError(f"Path traversal detected: {rel_path}")
        if not full_path.exists() or not full_path.is_file():
            raise FileNotFoundError(f"File not found: {rel_path}")
        return full_path.read_text(encoding="utf-8", errors="replace")

    def exists(self, rel_path: str) -> bool:
        """Check if relative path exists inside workspace."""
        full_path = (self.path / rel_path).resolve()
        return full_path.exists()

    def clone(self) -> "Workspace":
        """Create a deep copy of current workspace for MCTS branching."""
        new_ws_path = Path(tempfile.mkdtemp(prefix="infertsa_branch_"))
        if self.path.exists():
            for item in self.path.iterdir():
                dest = new_ws_path / item.name
                if item.is_dir():
                    shutil.copytree(item, dest, symlinks=True)
                else:
                    shutil.copy2(item, dest)
        return Workspace(path=new_ws_path, cleanup_on_exit=True)

    def cleanup(self) -> None:
        """Delete workspace directory and temporary files."""
        if self.path.exists():
            try:
                shutil.rmtree(self.path, ignore_errors=True)
            except Exception:
                pass

    def __del__(self) -> None:
        if getattr(self, "_cleanup", False):
            self.cleanup()
