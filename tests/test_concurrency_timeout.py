import asyncio
import json
from typing import Any, AsyncIterator

import httpx
import pytest

import backend.agent as agent_mod
import backend.main as main_mod


def _parse_sse_events(raw_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for frame in raw_text.split("\n\n"):
        data_lines = [
            line[5:].lstrip()
            for line in frame.splitlines()
            if line.startswith("data:")
        ]
        if data_lines:
            events.append(json.loads("\n".join(data_lines)))
    return events


def test_max_concurrent_plans_rejects_second_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        main_mod._ip_request_timestamps.clear()
        sem = asyncio.Semaphore(1)
        monkeypatch.setattr(main_mod, "_plan_semaphore", sem)
        monkeypatch.setattr(main_mod, "PLAN_TOTAL_TIMEOUT_SEC", 5.0)

        started = asyncio.Event()
        release = asyncio.Event()

        class BlockingAgent:
            async def __aenter__(self) -> "BlockingAgent":
                return self

            async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
                return None

            async def stream_events(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
                started.set()
                await release.wait()
                yield {"type": "final", "answer": "ok", "place_verifications": []}

        monkeypatch.setattr(main_mod, "TripAgent", BlockingAgent)

        transport = httpx.ASGITransport(app=main_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            async def _first_request() -> str:
                chunks: list[str] = []
                async with client.stream(
                    "POST",
                    "/api/plan/stream",
                    json={"query": "周六杭州西湖一日游"},
                ) as resp:
                    async for text in resp.aiter_text():
                        chunks.append(text)
                return "".join(chunks)

            task1 = asyncio.create_task(_first_request())
            await asyncio.wait_for(started.wait(), timeout=2.0)

            resp2 = await asyncio.wait_for(
                client.post(
                    "/api/plan/stream",
                    json={"query": "周日杭州公园一日游"},
                ),
                timeout=2.0,
            )
            events2 = _parse_sse_events(resp2.text)
            assert any(
                e.get("type") == "error"
                and e.get("message") == "当前使用人数较多，请 1 分钟后再试。"
                for e in events2
            )

            release.set()
            raw1 = await asyncio.wait_for(task1, timeout=2.0)
            events1 = _parse_sse_events(raw1)
            assert any(e.get("type") == "final" for e in events1)
            assert not sem.locked()

    asyncio.run(_run())


def test_plan_total_timeout_releases_semaphore(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        main_mod._ip_request_timestamps.clear()
        sem = asyncio.Semaphore(1)
        monkeypatch.setattr(main_mod, "_plan_semaphore", sem)
        monkeypatch.setattr(main_mod, "PLAN_TOTAL_TIMEOUT_SEC", 0.1)

        class SlowAgent:
            async def __aenter__(self) -> "SlowAgent":
                return self

            async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
                return None

            async def stream_events(self, *args: Any, **kwargs: Any) -> AsyncIterator[dict[str, Any]]:
                await asyncio.sleep(5.0)
                yield {"type": "final", "answer": "too late", "place_verifications": []}

        monkeypatch.setattr(main_mod, "TripAgent", SlowAgent)

        transport = httpx.ASGITransport(app=main_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await asyncio.wait_for(
                client.post(
                    "/api/plan/stream",
                    json={"query": "周六杭州西湖一日游"},
                ),
                timeout=2.0,
            )
            events = _parse_sse_events(resp.text)
            assert any(
                e.get("type") == "error"
                and e.get("message")
                == "规划超时了，请稍后重试或把需求写得更简单一点。"
                for e in events
            )
            assert not sem.locked()

            class FastAgent:
                async def __aenter__(self) -> "FastAgent":
                    return self

                async def __aexit__(
                    self, exc_type: Any, exc_val: Any, exc_tb: Any
                ) -> None:
                    return None

                async def stream_events(
                    self, *args: Any, **kwargs: Any
                ) -> AsyncIterator[dict[str, Any]]:
                    yield {"type": "final", "answer": "done", "place_verifications": []}

            monkeypatch.setattr(main_mod, "TripAgent", FastAgent)
            resp_next = await asyncio.wait_for(
                client.post(
                    "/api/plan/stream",
                    json={"query": "周日杭州公园一日游"},
                ),
                timeout=2.0,
            )
            events_next = _parse_sse_events(resp_next.text)
            assert any(e.get("type") == "final" for e in events_next)
            assert not sem.locked()

    asyncio.run(_run())


def test_agent_max_retries_close_and_global_qps_sem() -> None:
    async def _run() -> None:
        assert isinstance(agent_mod._AMAP_QPS_SEM, asyncio.Semaphore)
        agent = agent_mod.TripAgent(
            mcp_client=object(),  # type: ignore[arg-type]
            llm_api_key="sk-test-dummy-key",
            llm_model="test-model",
        )
        assert agent._llm_client.max_retries == 1

        called = False

        async def _fake_close() -> None:
            nonlocal called
            called = True
            raise RuntimeError("close error ignored")

        agent._llm_client.close = _fake_close  # type: ignore[method-assign]
        await agent.__aexit__(None, None, None)
        assert called is True

    asyncio.run(_run())
