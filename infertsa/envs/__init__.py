"""Task environments for InferTSA."""

from infertsa.envs.base import Environment, EnvState
from infertsa.envs.toy import ToyEnv

__all__ = [
    "Environment",
    "EnvState",
    "ToyEnv",
]

# Lazy imports for heavy modules (coding/tasks depend on datasets, git, etc.)
def __getattr__(name: str):
    if name in ("CodingEnv", "load_task"):
        from infertsa.envs.coding import CodingEnv, load_task
        globals()["CodingEnv"] = CodingEnv
        globals()["load_task"] = load_task
        return globals()[name]
    if name in ("Task", "get_task_by_id", "load_swebench_lite"):
        from infertsa.envs.tasks import Task, get_task_by_id, load_swebench_lite
        globals()["Task"] = Task
        globals()["get_task_by_id"] = get_task_by_id
        globals()["load_swebench_lite"] = load_swebench_lite
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

