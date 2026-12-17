import asyncio
from typing import Any

import httpx
import pytest

import backend.agent as agent_mod
from backend.amap_mcp_client import AmapMCPClient


@pytest.mark.parametrize(
    ("exc", "expected"),
    [
        (Exception("Session terminated"), True),
        (Exception("session not found"), True),
        (Exception("Broken pipe"), True),
        (httpx.RemoteProtocolError("server disconnected"), True),
        (httpx.ReadError("read failed"), True),
        (httpx.WriteError("write failed"), True),
        (ValueError("bad args"), False),
    ],
)
def test_is_recoverable_mcp_disconnect(exc: BaseException, expected: bool) -> None:
    assert agent_mod.is_recoverable_mcp_disconnect(exc) is expected


def test_broken_mcp_connection_is_not_returned_to_warm_pool() -> None:
    async def _run() -> None:
        class BrokenAmapClient(AmapMCPClient):
            def __init__(self) -> None:
                super().__init__(api_key="dummy-test-key-for-unit-test")
                self.calls = 0

            async def __aenter__(self) -> "BrokenAmapClient":
                self._session = object()  # type: ignore[assignment]
                return self

            async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
                self._session = None

            async def call_tool(
                self,
                tool_name: str,
                arguments: dict[str, Any] | None = None,
            ) -> dict[str, Any]:
                self.calls += 1
                raise Exception("Session terminated")

        fake_client = BrokenAmapClient()
        agent = agent_mod.TripAgent(
            mcp_client=fake_client,
            llm_api_key="sk-test-dummy-key",
            llm_model="test-model",
        )

        # 覆盖 _discard_and_reopen_mcp_session 中的重建逻辑，保持返回坏客户端以便模拟重连后仍失败
        async def _reopen_broken() -> None:
            agent._mcp_session_gen += 1

        agent._discard_and_reopen_mcp_session = _reopen_broken  # type: ignore[method-assign]

        # 模拟持有热连接池槽位且持有存活中的后台 holder task
        stop_evt = asyncio.Event()

        async def _holder() -> None:
            await stop_evt.wait()

        holder_task = asyncio.create_task(_holder())
        agent._owns_warm_slot = True
        agent._mcp_holder_task = holder_task
        agent._mcp_stop_event = stop_evt
        agent._mcp_session_gen = 1

        agent_mod._WARM_MCP_CLIENT = fake_client
        agent_mod._WARM_HOLDER_TASK = holder_task
        agent_mod._WARM_STOP_EVENT = stop_evt
        agent_mod._WARM_API_KEY = fake_client._api_key
        agent_mod._WARM_CHECKED_OUT = True

        try:
            with pytest.raises(Exception, match="Session terminated"):
                await agent._call_mcp_tool_with_recovery("maps_weather", {"city": "杭州"})

            assert fake_client.calls == 2
            assert agent._mcp_broken is True

            await agent._stop_isolated_mcp_session()
            assert agent_mod._WARM_MCP_CLIENT is None
            assert agent_mod._WARM_HOLDER_TASK is None
            assert agent_mod._WARM_STOP_EVENT is None
            assert agent_mod._WARM_CHECKED_OUT is False
        finally:
            stop_evt.set()
            if not holder_task.done():
                await asyncio.wait_for(holder_task, timeout=2.0)
            agent_mod._WARM_MCP_CLIENT = None
            agent_mod._WARM_HOLDER_TASK = None
            agent_mod._WARM_STOP_EVENT = None
            agent_mod._WARM_API_KEY = ""
            agent_mod._WARM_CHECKED_OUT = False
            await agent._llm_client.close()

    asyncio.run(_run())
