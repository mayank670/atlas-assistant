import shutil
from pathlib import Path
from typing import Any, Callable

import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from assistant.config import PROJECT_ROOT, Settings
from assistant.embeddings import HashEmbedder
from assistant.runtime import Runtime


class FakeLLM(BaseChatModel):
    """Chat model driven by a Python function: responder(messages) -> AIMessage | str."""

    responder: Callable[[list[BaseMessage]], Any]
    calls: list = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        self.calls.append(messages)
        out = self.responder(messages)
        msg = out if isinstance(out, AIMessage) else AIMessage(content=str(out))
        return ChatResult(generations=[ChatGeneration(message=msg)])


def kind_of(messages: list[BaseMessage]) -> str:
    first = str(messages[0].content)
    if "planning module" in first:
        return "planner"
    if "Extract durable" in first:
        return "memory"
    if "Did the assistant fully" in first:
        return "reflect"
    return "executor"


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    skills = tmp_path / "skills"
    shutil.copytree(PROJECT_ROOT / "skills", skills)
    s = Settings(data_dir=tmp_path / "data", workspace_dir=tmp_path / "workspace", skills_dir=skills,
                 mcp_config=tmp_path / "none.json", embed_provider="hash", sandbox_timeout=10)
    s.ensure_dirs()
    return s


@pytest.fixture
def runtime(settings):
    rt = Runtime.create(settings, embedder=HashEmbedder())
    yield rt
    rt.close()
