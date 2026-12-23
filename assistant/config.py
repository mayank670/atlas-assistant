"""Central configuration, loaded from environment variables / .env (prefix ASSISTANT_)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="ASSISTANT_", env_file=PROJECT_ROOT / ".env", extra="ignore"
    )

    # --- LLM -------------------------------------------------------------
    llm_provider: str = "ollama"  # "ollama" | "openai" (any OpenAI-compatible local server)
    llm_model: str = "qwen2.5:7b-instruct"
    llm_base_url: str = "http://localhost:11434"  # Ollama; e.g. http://localhost:1234/v1 for LM Studio
    llm_api_key: str = "not-needed"
    llm_temperature: float = 0.2
    llm_num_ctx: int = 16384  # context window (tokens) for Ollama; lower to 8192 on 8 GB machines
    llm_keep_alive: str = "30m"  # keep the model loaded between messages

    # --- Embeddings ------------------------------------------------------
    embed_provider: str = "ollama"  # "ollama" | "hash" (offline fallback, no model needed)
    embed_model: str = "nomic-embed-text"

    # --- Storage ---------------------------------------------------------
    data_dir: Path = PROJECT_ROOT / "data"
    workspace_dir: Path = PROJECT_ROOT / "workspace"  # the only folder file tools may touch
    skills_dir: Path = PROJECT_ROOT / "skills"
    mcp_config: Path = PROJECT_ROOT / "mcp_servers.json"
    mcp_connect_timeout: float = 30.0  # seconds per MCP server at startup

    # --- Agent behaviour -------------------------------------------------
    max_plan_steps: int = 6
    max_tool_iterations: int = 8  # per plan step
    max_replans: int = 1  # reflection may re-plan this many times per request
    enable_planner: bool = True
    enable_reflection: bool = True
    auto_memory: bool = True  # extract durable facts from each exchange
    memory_top_k: int = 5
    history_window: int = 40  # messages of conversation sent to the LLM
    # Tools that pause the graph and ask the user before running (human-in-the-loop)
    approval_required: list[str] = ["write_file", "create_skill", "delete_memory", "delete_document"]

    # --- Sandbox ---------------------------------------------------------
    sandbox_backend: str = "process"  # "process" | "docker"
    sandbox_timeout: int = 15
    sandbox_max_output: int = 20_000
    sandbox_memory_mb: int = 256  # enforced on POSIX; best-effort on Windows

    @property
    def db_path(self) -> Path:
        return self.data_dir / "assistant.db"

    @property
    def checkpoint_path(self) -> Path:
        return self.data_dir / "checkpoints.db"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.workspace_dir, self.skills_dir):
            d.mkdir(parents=True, exist_ok=True)


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    s.ensure_dirs()
    return s
