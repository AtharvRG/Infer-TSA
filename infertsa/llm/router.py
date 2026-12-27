"""Model and concurrency routing based on search phase and remaining budget."""

from typing import Tuple

from infertsa.config import settings
from infertsa.llm.budget import TokenBudget


def route_call(
    phase: str,
    budget: TokenBudget,
    default_k: int = 3,
) -> Tuple[str, int]:
    """Route LLM calls to the appropriate model and concurrency k.

    Args:
        phase: One of 'expand', 'finalize', 'critique', 'rollout'.
        budget: Current TokenBudget snapshot.
        default_k: Default expansion branch count.

    Returns:
        Tuple[str, int]: (model_name, k_concurrency).
    """
    remaining_flash = max(0, budget.max_flash_tokens - budget.total_flash_tokens)
    remaining_flagship = max(0, budget.max_flagship_tokens - budget.total_flagship_tokens)

    if phase == "expand":
        # Scale k down if flash budget is running low
        if remaining_flash < 2000:
            k = 1
        elif remaining_flash < 5000:
            k = min(2, default_k)
        else:
            k = default_k
        return settings.EXPAND_MODEL, k

    elif phase == "finalize":
        return settings.FINALIZE_MODEL, 1

    elif phase in ("critique", "rollout"):
        # Self-critique and rollouts run on cheap Flash model
        return settings.EXPAND_MODEL, 1

    else:
        # Default fallback
        return settings.EXPAND_MODEL, 1
