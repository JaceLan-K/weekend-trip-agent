import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator

import pytest

import backend.agent as agent_mod


class _FakeStreamResponse:
    def __init__(self, chunks: list[Any]) -> None:
        self._chunks = chunks

    def __aiter__(self) -> AsyncIterator[Any]:
        async def _gen() -> AsyncIterator[Any]:
            for ch in self._chunks:
                yield ch

        return _gen()


class _FakeMCP:
    async def list_tools(self) -> list[dict[str, Any]]:
        return []


def _make_stream_agent(
    monkeypatch: pytest.MonkeyPatch,
    finish_reason: str,
    captured_kwargs: list[dict[str, Any]],
) -> agent_mod.TripAgent:
    agent = agent_mod.TripAgent(
        mcp_client=_FakeMCP(),  # type: ignore[arg-type]
        llm_api_key="sk-test-dummy-key",
        llm_model="test-model",
    )

    async def _fake_create(**kwargs: Any) -> _FakeStreamResponse:
        captured_kwargs.append(dict(kwargs))
        chunks = [
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=SimpleNamespace(content="### 上午 9:30 ｜ 杭州动物园\n"),
                        finish_reason=None,
                    )
                ]
            ),
            # 最后一帧 delta=None 但携带 finish_reason，测试不能因 delta is None 跳过
            SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        delta=None,
                        finish_reason=finish_reason,
                    )
                ]
            ),
        ]
        return _FakeStreamResponse(chunks)

    monkeypatch.setattr(agent._llm_client.chat.completions, "create", _fake_create)
    return agent


@pytest.mark.parametrize(
    ("finish_reason", "expected_truncated"),
    [("length", True), ("stop", False)],
)
def test_finish_reason_sets_truncated_flag(
    monkeypatch: pytest.MonkeyPatch,
    finish_reason: str,
    expected_truncated: bool,
) -> None:
    monkeypatch.setenv("LLM_MAX_TOKENS", "")

    async def _run() -> None:
        captured_kwargs: list[dict[str, Any]] = []
        events: list[dict[str, Any]] = []

        async def _on_event(evt: dict[str, Any]) -> None:
            events.append(evt)

        agent = _make_stream_agent(monkeypatch, finish_reason, captured_kwargs)
        result = await agent.run("周六带孩子杭州一日游", on_event=_on_event)
        await agent._llm_client.close()

        assert len(captured_kwargs) == 1
        assert "max_tokens" not in captured_kwargs[0]
        assert result["truncated"] is expected_truncated
        final_events = [e for e in events if e.get("type") == "final"]
        assert len(final_events) == 1
        assert final_events[0]["truncated"] is expected_truncated

    asyncio.run(_run())


def test_llm_max_tokens_env_forwarded_only_when_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LLM_MAX_TOKENS", "2048")

    async def _run() -> None:
        captured_kwargs: list[dict[str, Any]] = []
        agent = _make_stream_agent(monkeypatch, "stop", captured_kwargs)
        await agent.run("周六带孩子杭州一日游")
        await agent._llm_client.close()

        assert captured_kwargs[0]["max_tokens"] == 2048

    asyncio.run(_run())


def test_frontend_shows_warning_when_truncated() -> None:
    html = (
        Path(__file__).resolve().parent.parent / "frontend" / "index.html"
    ).read_text(encoding="utf-8")
    assert "if (evt.truncated)" in html
    assert (
        "行程内容可能被截断，不完整，请点击「按意见修改」让我补全，或精简需求后重试。"
        in html
    )
