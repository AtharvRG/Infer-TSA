"""SWE-bench Lite task loader and deterministic subset selector."""

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_SUBSET_FILE = Path(__file__).resolve().parent.parent.parent / "scripts" / "swebench_subset.json"


@dataclass
class Task:
    """Represents a benchmark task in SWE-bench Lite."""

    instance_id: str
    repo: str
    base_commit: str
    problem_statement: str
    fail_to_pass: List[str] = field(default_factory=list)
    pass_to_pass: List[str] = field(default_factory=list)
    test_patch: str = ""
    gold_patch: str = ""
    hints_text: str = ""

    @property
    def task_id(self) -> str:
        """Alias for instance_id."""
        return self.instance_id

    @property
    def repo_url(self) -> str:
        """Construct full GitHub clone URL."""
        return f"https://github.com/{self.repo}.git"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "repo": self.repo,
            "base_commit": self.base_commit,
            "problem_statement": self.problem_statement,
            "fail_to_pass": self.fail_to_pass,
            "pass_to_pass": self.pass_to_pass,
            "test_patch": self.test_patch,
            "gold_patch": self.gold_patch,
            "hints_text": self.hints_text,
        }


def _parse_test_list(raw_val: Any) -> List[str]:
    """Safely parse list of tests from string, json, or list."""
    if isinstance(raw_val, list):
        return [str(x) for x in raw_val]
    if isinstance(raw_val, str):
        try:
            parsed = json.loads(raw_val)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except Exception:
            pass
        return [raw_val.strip()] if raw_val.strip() else []
    return []


def load_swebench_lite(
    n: int = 20,
    seed: int = 42,
    subset_file: Optional[Path] = None,
    split: str = "test",
) -> List[Task]:
    """Load deterministic subset of SWE-bench Lite tasks.

    Args:
        n: Number of tasks to load.
        seed: Random seed for deterministic subset selection.
        subset_file: Path to pre-generated subset json list.
        split: Dataset split ('test' or 'dev').

    Returns:
        List[Task]: Evaluated benchmark tasks.
    """
    target_ids: Optional[List[str]] = None
    sub_path = subset_file or DEFAULT_SUBSET_FILE
    if sub_path.exists():
        try:
            with open(sub_path, "r", encoding="utf-8") as f:
                target_ids = json.load(f)
                if isinstance(target_ids, list):
                    target_ids = target_ids[:n]
        except Exception as e:
            logger.warning(f"Failed to read subset file {sub_path}: {e}")

    tasks: List[Task] = []

    try:
        from datasets import load_dataset

        ds = load_dataset("princeton-nlp/SWE-bench_Lite", split=split)
        ds_map = {row["instance_id"]: row for row in ds}

        if target_ids:
            for tid in target_ids:
                if tid in ds_map:
                    row = ds_map[tid]
                    tasks.append(
                        Task(
                            instance_id=row["instance_id"],
                            repo=row["repo"],
                            base_commit=row["base_commit"],
                            problem_statement=row.get("problem_statement", ""),
                            fail_to_pass=_parse_test_list(row.get("FAIL_TO_PASS", [])),
                            pass_to_pass=_parse_test_list(row.get("PASS_TO_PASS", [])),
                            test_patch=row.get("test_patch", ""),
                            gold_patch=row.get("patch", ""),
                            hints_text=row.get("hints_text", ""),
                        )
                    )
        else:
            indices = list(range(len(ds)))
            random.Random(seed).shuffle(indices)
            for idx in indices[:n]:
                row = ds[idx]
                tasks.append(
                    Task(
                        instance_id=row["instance_id"],
                        repo=row["repo"],
                        base_commit=row["base_commit"],
                        problem_statement=row.get("problem_statement", ""),
                        fail_to_pass=_parse_test_list(row.get("FAIL_TO_PASS", [])),
                        pass_to_pass=_parse_test_list(row.get("PASS_TO_PASS", [])),
                        test_patch=row.get("test_patch", ""),
                        gold_patch=row.get("patch", ""),
                        hints_text=row.get("hints_text", ""),
                    )
                )

    except Exception as e:
        logger.warning(f"Could not load SWE-bench from Hugging Face ({e}). Generating fallback tasks.")
        # Fallback synthetic tasks based on the target subset for offline/smoke test robustness
        sample_ids = target_ids or [f"task-{i}" for i in range(n)]
        for tid in sample_ids[:n]:
            tasks.append(
                Task(
                    instance_id=tid,
                    repo="princeton-nlp/SWE-bench-test-repo",
                    base_commit="HEAD",
                    problem_statement=f"Fix issue documented in {tid}",
                    fail_to_pass=[f"tests/test_{tid.replace('-', '_')}.py::test_reproduce"],
                    pass_to_pass=[],
                    test_patch="",
                    gold_patch="",
                )
            )

    return tasks


def get_task_by_id(task_id: str, split: str = "test") -> Optional[Task]:
    """Retrieve single task by instance_id."""
    all_tasks = load_swebench_lite(n=300, split=split)
    for t in all_tasks:
        if t.instance_id == task_id or t.task_id == task_id:
            return t
    return None
