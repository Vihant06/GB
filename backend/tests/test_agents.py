"""
Tests for app.agents.base and structured JSON extraction.
"""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field

from app.agents.base import (
    build_json_template,
    compact_history,
    repair_truncated_json,
    structured_invoke,
)


class SampleModel(BaseModel):
    name: str = Field(description="Name of item")
    count: int = Field(default=1)
    tags: list[str] = Field(default_factory=list)


def test_compact_history():
    msgs = [
        HumanMessage(content="Investigate session pool"),
        AIMessage(content="<think>internal thought</think>Let me call tool"),
        ToolMessage(content="pool size is 10", tool_call_id="1", name="read_file_lines"),
    ]
    compacted = compact_history(msgs)
    assert len(compacted) == 1
    content = compacted[0].content
    assert "Investigate session pool" in content
    assert "[read_file_lines]" in content
    assert "<think>" not in content


def test_build_json_template():
    template = build_json_template(SampleModel)
    assert '"name": "Name of item"' in template
    assert '"count": 1' in template
    assert '"tags": [' in template


def test_repair_truncated_json():
    # Truncated string in key-value
    truncated = '{"name": "test", "tags": ["a", "b'
    repaired = repair_truncated_json(truncated)
    assert repaired is not None
    assert repaired.endswith("}")

    # Already valid
    valid = '{"name": "test"}'
    assert repair_truncated_json(valid) == valid


def test_structured_invoke_mocked():
    class DummyResponse:
        content = '{"name": "requests", "count": 5, "tags": ["http", "network"]}'
        additional_kwargs = {}

    class DummyModel:
        def bind(self, **kwargs):
            return self

        def invoke(self, msgs):
            return DummyResponse()

    result = structured_invoke(DummyModel(), SampleModel, [HumanMessage(content="dummy")])
    assert isinstance(result, SampleModel)
    assert result.name == "requests"
    assert result.count == 5
    assert result.tags == ["http", "network"]


def test_shared_model_backup_preserves_tools_and_stream():
    from types import SimpleNamespace
    from langchain_core.runnables import RunnableLambda
    from app.config import model_with_backup

    def unavailable(messages):
        raise RuntimeError("Endpoint degraded")

    def bind_tools(tools):
        assert tools == ["read_file"]
        return RunnableLambda(lambda messages: "read_file")

    primary = SimpleNamespace(model="first", bind_tools=lambda tools: RunnableLambda(unavailable))
    backup = SimpleNamespace(model="second", bind_tools=bind_tools)
    assert model_with_backup(primary, backup, ["read_file"]).invoke(["query"]) == "read_file"
    primary = RunnableLambda(unavailable)
    primary.model = "first"
    backup = RunnableLambda(lambda messages: "answer")
    backup.model = "second"
    assert list(model_with_backup(primary, backup).stream(["query"])) == ["answer"]
