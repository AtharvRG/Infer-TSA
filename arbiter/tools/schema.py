"""OpenAI-style tool schemas and Action data structures."""

import json
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator


def extract_plain_text(item: Any) -> str:
    """Recursively extract plain string content from string, list, or nested dict blocks."""
    if item is None:
        return ""
    if isinstance(item, str):
        return item
    if isinstance(item, list):
        return " ".join(extract_plain_text(x) for x in item).strip()
    if isinstance(item, dict):
        for key in ("text", "thinking", "reasoning_content", "content", "reason"):
            if key in item and item[key] is not None:
                return extract_plain_text(item[key])
        return " ".join(extract_plain_text(v) for v in item.values()).strip()
    return str(item)


class Action(BaseModel):
    """Represents a discrete tool invocation selected during search."""

    name: str = Field(..., description="Tool name to invoke")
    args: Dict[str, Any] = Field(default_factory=dict, description="Arguments passed to the tool")
    rationale: Optional[Any] = Field(default=None, description="Optional reasoning explanation")

    @field_validator("rationale", mode="before")
    @classmethod
    def normalize_rationale(cls, v: Any) -> Optional[str]:
        if v is None:
            return None
        return extract_plain_text(v)

    def __hash__(self) -> int:
        serialized = json.dumps({"name": self.name, "args": self.args}, sort_keys=True)
        return hash(serialized)

    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Action):
            return False
        return self.name == other.name and self.args == other.args


# Standard Tool Schemas for OpenAI function calling

READ_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": "Read content from a file in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to file in workspace.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "Optional 1-based start line number.",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Optional 1-based end line number.",
                },
            },
            "required": ["path"],
        },
    },
}

EDIT_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": "Replace occurrences of old_str with new_str in a workspace file.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to file in workspace.",
                },
                "old_str": {
                    "type": "string",
                    "description": "Exact text to replace in the file.",
                },
                "new_str": {
                    "type": "string",
                    "description": "New text replacement.",
                },
            },
            "required": ["path", "old_str", "new_str"],
        },
    },
}

LIST_DIR_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_dir",
        "description": "List files and directories in a directory.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path to directory (default '.' for root).",
                    "default": ".",
                },
            },
        },
    },
}

GREP_SCHEMA = {
    "type": "function",
    "function": {
        "name": "grep",
        "description": "Search for regular expression pattern across files in the workspace.",
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {
                    "type": "string",
                    "description": "Regex pattern to search for.",
                },
                "path": {
                    "type": "string",
                    "description": "Relative path or subfolder to search within.",
                    "default": ".",
                },
            },
            "required": ["pattern"],
        },
    },
}

RUN_TESTS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "run_tests",
        "description": "Execute the test suite in the sandbox to verify current state.",
        "parameters": {
            "type": "object",
            "properties": {
                "test_cmd": {
                    "type": "string",
                    "description": "Optional specific pytest command or target file.",
                    "default": "pytest",
                },
            },
        },
    },
}

SUBMIT_SCHEMA = {
    "type": "function",
    "function": {
        "name": "submit",
        "description": "Declare the task finished and submit the solution.",
        "parameters": {
            "type": "object",
            "properties": {
                "summary": {
                    "type": "string",
                    "description": "Summary of the solution and verification.",
                },
            },
            "required": ["summary"],
        },
    },
}

DEFAULT_CODING_TOOLS: List[Dict[str, Any]] = [
    READ_FILE_SCHEMA,
    EDIT_FILE_SCHEMA,
    LIST_DIR_SCHEMA,
    GREP_SCHEMA,
    RUN_TESTS_SCHEMA,
    SUBMIT_SCHEMA,
]
