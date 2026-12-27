"""Configuration settings for InferTSA using pydantic-settings."""

from pathlib import Path
from typing import Optional
from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Global configuration settings for InferTSA.

    Reads from environment variables and an optional .env file.
    To verify accessible models via curl:
        curl -s "${ZAI_BASE_URL:-https://api.z.ai/api/paas/v4}/models" \\
             -H "Authorization: Bearer ${ZAI_API_KEY}"
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API Configuration (supports Z.ai, Mistral, or custom OpenAI-compatible endpoint)
    ZAI_API_KEY: Optional[SecretStr] = Field(default=None, description="API Key for Z.ai or OpenAI-compatible endpoint")
    MISTRAL_API_KEY: Optional[SecretStr] = Field(default=None, description="Optional Mistral API key fallback")
    LLM_API_KEY: Optional[SecretStr] = Field(default=None, description="Generic LLM API key fallback")

    ZAI_BASE_URL: str = Field(default="https://api.z.ai/api/paas/v4", description="Base URL for API calls")
    MISTRAL_BASE_URL: Optional[str] = Field(default=None, description="Mistral endpoint fallback")
    LLM_BASE_URL: Optional[str] = Field(default=None, description="Generic endpoint fallback")

    # Models
    # Flash tier: cheapest model for proposing candidate actions in MCTS expansion
    # Flagship tier: flagship model for verification, critique, and final path selection
    EXPAND_MODEL: str = Field(default="glm-4-flash", description="Cheap expansion model id")
    FINALIZE_MODEL: str = Field(default="glm-4-plus", description="Flagship finalization model id")

    # Search & Token Budget Caps
    MAX_FLASH_TOKENS: int = Field(default=150_000, description="Max token spend for expansion model")
    MAX_FLAGSHIP_TOKENS: int = Field(default=20_000, description="Max token spend for flagship model")
    MAX_TREE_NODES: int = Field(default=200, description="Max total nodes explored in MCTS tree")
    MAX_WALL_SECONDS: int = Field(default=600, description="Max wall clock runtime per search in seconds")
    EXPANSION_K: int = Field(default=3, description="Candidate actions generated per expansion step")

    # MCTS Hyperparameters
    UCB_C: float = Field(default=1.4, description="Exploration weight for UCB1 calculation")
    PROGRESSIVE_WIDENING_C: float = Field(default=1.0, description="Progressive widening coefficient C")
    ALPHA: float = Field(default=0.5, description="Progressive widening exponent alpha")
    ROLLOUT_DEPTH: int = Field(default=4, description="Max rollout steps during simulation")
    DISCOUNT_GAMMA: float = Field(default=0.95, description="Discount factor gamma for deeper node rewards")
    SIM_MODE: str = Field(default="self_critique", description="Simulation mode: self_critique or rollout")

    # Sandbox Configuration
    SANDBOX_WALL_CLOCK_S: int = Field(default=30, description="Command execution timeout in sandbox")
    SANDBOX_MEM_LIMIT: str = Field(default="512m", description="Memory limit for sandbox container")
    DOCKER_IMAGE: str = Field(default="infertsa-sandbox:latest", description="Docker image tag for sandbox")

    # Per-model token pricing ($ per token)
    FLASH_IN_RATE: float = Field(default=0.0000001, description="$ rate per input token for flash model")
    FLASH_OUT_RATE: float = Field(default=0.0000001, description="$ rate per output token for flash model")
    FLAGSHIP_IN_RATE: float = Field(default=0.000005, description="$ rate per input token for flagship model")
    FLAGSHIP_OUT_RATE: float = Field(default=0.000005, description="$ rate per output token for flagship model")

    # Database & Storage paths
    DB_PATH: Path = Field(default=Path("data/infertsa.db"), description="Path to SQLite database")
    LOG_PATH: Path = Field(default=Path("data/events.jsonl"), description="Path to events JSONL log")
    RUNS_DIR: Path = Field(default=Path("data/runs"), description="Directory where HTML trees and run artifacts are saved")

    @model_validator(mode="after")
    def resolve_api_credentials(self) -> "Settings":
        """Resolve API key and base URL from possible environment sources."""
        # Resolve API Key
        if self.ZAI_API_KEY is None or not self.ZAI_API_KEY.get_secret_value() or self.ZAI_API_KEY.get_secret_value() == "your_api_key_here":
            if self.MISTRAL_API_KEY and self.MISTRAL_API_KEY.get_secret_value():
                self.ZAI_API_KEY = self.MISTRAL_API_KEY
            elif self.LLM_API_KEY and self.LLM_API_KEY.get_secret_value():
                self.ZAI_API_KEY = self.LLM_API_KEY

        # Resolve Base URL
        if self.MISTRAL_BASE_URL:
            self.ZAI_BASE_URL = self.MISTRAL_BASE_URL
        elif self.LLM_BASE_URL:
            self.ZAI_BASE_URL = self.LLM_BASE_URL

        return self

    @property
    def api_key(self) -> str:
        """Return the secret value of the resolved API key or empty string if unset."""
        if self.ZAI_API_KEY:
            return self.ZAI_API_KEY.get_secret_value()
        return ""

    @property
    def base_url(self) -> str:
        """Return the effective base URL."""
        return self.ZAI_BASE_URL


# Global settings instance
settings = Settings()
