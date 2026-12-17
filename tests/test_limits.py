import asyncio
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
import pytest

import backend.agent as agent_mod
import backend.limits as limits_mod
import backend.main as main_mod


def test_limits_constants_shared_and_consistent() -> None:
    assert limits_mod.MAX_QUERY_LENGTH == 500
    assert limits_mod.MAX_ORIGINAL_QUERY_LENGTH == 500
    assert limits_mod.MAX_PREVIOUS_PLAN_LENGTH == 12000
    assert limits_mod.MAX_PREVIOUS_PLAN_REJECT_LENGTH == 20000
    assert limits_mod.MAX_PREVIOUS_VERIFIED_PLACES_COUNT == 50
    assert limits_mod.MAX_SINGLE_PLACE_NAME_LENGTH == 80

    assert main_mod.MAX_QUERY_LENGTH == limits_mod.MAX_QUERY_LENGTH
    assert main_mod.MAX_ORIGINAL_QUERY_LENGTH == limits_mod.MAX_ORIGINAL_QUERY_LENGTH
    assert main_mod.MAX_PREVIOUS_PLAN_LENGTH == limits_mod.MAX_PREVIOUS_PLAN_LENGTH
    assert (
        main_mod.MAX_PREVIOUS_PLAN_REJECT_LENGTH
        == limits_mod.MAX_PREVIOUS_PLAN_REJECT_LENGTH
    )
    assert (
        main_mod.MAX_PREVIOUS_VERIFIED_PLACES_COUNT
        == limits_mod.MAX_PREVIOUS_VERIFIED_PLACES_COUNT
    )
    assert main_mod.MAX_SINGLE_PLACE_NAME_LENGTH == limits_mod.MAX_SINGLE_PLACE_NAME_LENGTH

    assert agent_mod.MAX_ORIGINAL_QUERY_LENGTH == limits_mod.MAX_ORIGINAL_QUERY_LENGTH
    assert agent_mod.MAX_PREVIOUS_PLAN_LENGTH == limits_mod.MAX_PREVIOUS_PLAN_LENGTH
    assert (
        agent_mod.MAX_PREVIOUS_VERIFIED_PLACES_COUNT
        == limits_mod.MAX_PREVIOUS_VERIFIED_PLACES_COUNT
    )
    assert (
        agent_mod.MAX_SINGLE_PLACE_NAME_LENGTH
        == limits_mod.MAX_SINGLE_PLACE_NAME_LENGTH
    )


def test_previous_plan_8000_chars_not_truncated_and_20001_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        main_mod._ip_request_timestamps.clear()
        monkeypatch.setattr(main_mod, "_plan_semaphore", asyncio.Semaphore(3))
        received_prev_plans: list[str | None] = []

        class RecordingAgent:
            async def __aenter__(self) -> "RecordingAgent":
                return self

            async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
                return None

            async def stream_events(
                self,
                query: str,
                previous_plan: str | None = None,
                **kwargs: Any,
            ) -> AsyncIterator[dict[str, Any]]:
                received_prev_plans.append(previous_plan)
                yield {"type": "final", "answer": "ok", "place_verifications": []}

        monkeypatch.setattr(main_mod, "TripAgent", RecordingAgent)

        long_plan = "行程" * 4000  # 8000 chars (>6000, <=12000)
        assert len(long_plan) == 8000

        transport = httpx.ASGITransport(app=main_mod.app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp_ok = await client.post(
                "/api/plan/stream",
                json={"query": "下午换个室内的", "previous_plan": long_plan},
            )
            assert resp_ok.status_code == 200
            assert received_prev_plans == [long_plan]

            resp_reject = await client.post(
                "/api/plan/stream",
                json={"query": "下午换个室内的", "previous_plan": "a" * 20001},
            )
            assert resp_reject.status_code == 400

    asyncio.run(_run())


def test_frontend_limits_and_reject_before_planning() -> None:
    html = (
        Path(__file__).resolve().parent.parent / "frontend" / "index.html"
    ).read_text(encoding="utf-8")
    assert "const MAX_PREVIOUS_PLAN_CHARS = 12000;" in html
    assert "当前行程太长，无法继续修改，请点击「重新开始」重新规划。" in html
    assert "latestPlanMarkdown.slice(0, MAX_PREVIOUS_PLAN_CHARS)" not in html
    idx_check = html.index("latestPlanMarkdown.length > MAX_PREVIOUS_PLAN_CHARS")
    idx_planning = html.index("setPlanningState(true")
    assert idx_check < idx_planning
