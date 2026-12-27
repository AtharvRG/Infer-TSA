"""Base Environment interface and state definitions."""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from infertsa.tools.schema import Action


class EnvState(BaseModel):
    """Snapshot representation of environment state at an MCTS tree node."""

    step_count: int = Field(default=0, description="Number of actions taken so far")
    last_action: Optional[Action] = Field(default=None, description="Most recent action executed")
    last_observation: str = Field(default="", description="Observation resulting from last action")
    status: str = Field(default="in_progress", description="Status: in_progress, solved, failed")
    metadata: Dict[str, Any] = Field(default_factory=dict, description="Arbitrary task metadata")


class Environment(ABC):
    """Abstract Environment interface for agent search and execution."""

    @abstractmethod
    def tools(self) -> List[Dict[str, Any]]:
        """Return OpenAI tool calling schemas available in this environment."""
        pass

    @abstractmethod
    def apply(self, action: Action) -> "Environment":
        """Execute action and return a new cloned Environment reflecting the new state."""
        pass

    @abstractmethod
    def reward(self, state: Optional[EnvState] = None) -> float:
        """Compute reward in [0.0, 1.0] for the current or specified state."""
        pass

    @abstractmethod
    def done(self, state: Optional[EnvState] = None) -> bool:
        """Return True if the task is solved or a terminal state is reached."""
        pass

    @abstractmethod
    def clone(self) -> "Environment":
        """Return an independent deep copy of the environment (including workspace)."""
        pass

    @abstractmethod
    def state_hash(self) -> str:
        """Compute a deterministic hash representing the environment state for cycle detection."""
        pass

    @abstractmethod
    def render(self) -> str:
        """Render a text prompt representation of current state for LLM context."""
        pass

    def solved(self, state: Optional[EnvState] = None) -> bool:
        """Return True if current state achieved solve threshold (reward >= 1.0)."""
        return self.reward(state) >= 1.0
