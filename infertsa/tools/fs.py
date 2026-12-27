"""Filesystem tools executing within isolated workspace: read, edit, list, grep."""

import os
import re
from pathlib import Path
from typing import Optional

from infertsa.sandbox.workspace import Workspace


def read_file(
    workspace: Workspace,
    path: str,
    start_line: Optional[int] = None,
    end_line: Optional[int] = None,
) -> str:
    """Read content of a file within the workspace with optional line bounds."""
    try:
        content = workspace.read_file(path)
        lines = content.splitlines(keepends=True)
        total_lines = len(lines)

        s_idx = max(0, (start_line - 1)) if start_line is not None else 0
        e_idx = min(total_lines, end_line) if end_line is not None else total_lines

        if s_idx >= total_lines:
            return f"Error: start_line {start_line} exceeds file length {total_lines}."

        selected = lines[s_idx:e_idx]
        output = "".join(f"{s_idx + i + 1:4d} | {line}" for i, line in enumerate(selected))
        return output if output else "(Empty file or selection)"
    except Exception as e:
        return f"Error reading file '{path}': {e}"


def edit_file(
    workspace: Workspace,
    path: str,
    old_str: str,
    new_str: str,
) -> str:
    """Replace an exact string in a file with new text."""
    try:
        if not workspace.exists(path):
            return f"Error: file '{path}' does not exist."
        content = workspace.read_file(path)
        if old_str not in content:
            return f"Error: old_str not found in '{path}'."

        count = content.count(old_str)
        updated = content.replace(old_str, new_str, 1)
        workspace.write_file(path, updated)
        return f"Successfully replaced 1 occurrence of target string in '{path}' (previously appeared {count} times)."
    except Exception as e:
        return f"Error editing file '{path}': {e}"


def list_dir(
    workspace: Workspace,
    path: str = ".",
) -> str:
    """List directory contents up to 2 levels deep."""
    try:
        target_path = (workspace.path / path).resolve()
        if not str(target_path).startswith(str(workspace.path.resolve())):
            return "Error: Path traversal detected."
        if not target_path.exists():
            return f"Error: Directory '{path}' does not exist."
        if not target_path.is_dir():
            return f"Error: '{path}' is not a directory."

        entries = []
        for item in sorted(target_path.iterdir()):
            rel = item.relative_to(workspace.path)
            prefix = "[DIR] " if item.is_dir() else "[FILE]"
            entries.append(f"{prefix} {rel.as_posix()}")

        if not entries:
            return f"Directory '{path}' is empty."
        return "\n".join(entries)
    except Exception as e:
        return f"Error listing directory '{path}': {e}"


def grep(
    workspace: Workspace,
    pattern: str,
    path: str = ".",
) -> str:
    """Search for regex pattern across files in the workspace."""
    try:
        target_path = (workspace.path / path).resolve()
        if not str(target_path).startswith(str(workspace.path.resolve())):
            return "Error: Path traversal detected."
        if not target_path.exists():
            return f"Error: Path '{path}' does not exist."

        regex = re.compile(pattern)
        matches = []

        files_to_search = [target_path] if target_path.is_file() else [p for p in target_path.rglob("*") if p.is_file()]

        for f in files_to_search:
            # Skip hidden and git files
            if ".git" in f.parts:
                continue
            try:
                content = f.read_text(encoding="utf-8", errors="replace")
                for line_no, line in enumerate(content.splitlines(), start=1):
                    if regex.search(line):
                        rel_file = f.relative_to(workspace.path).as_posix()
                        matches.append(f"{rel_file}:{line_no}: {line}")
                        if len(matches) >= 50:
                            matches.append("... (results truncated at 50 matches)")
                            return "\n".join(matches)
            except Exception:
                continue

        if not matches:
            return f"No matches found for pattern '{pattern}'."
        return "\n".join(matches)
    except Exception as e:
        return f"Error executing grep: {e}"


def write_file(
    workspace: Workspace,
    path: str,
    content: str,
) -> str:
    """Write text content to a file in workspace."""
    try:
        workspace.write_file(path, content)
        return f"Successfully wrote {len(content)} characters to '{path}'."
    except Exception as e:
        return f"Error writing file '{path}': {e}"
