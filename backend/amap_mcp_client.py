"""高德官方 Streamable HTTP MCP 客户端封装。

通过官方 `mcp` Python SDK (`mcp.client.streamable_http`) 连接高德开放平台 MCP Server：
https://mcp.amap.com/mcp?key={AMAP_API_KEY}
"""

from __future__ import annotations

import inspect
import json
import os
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any, AsyncIterator
from urllib.parse import quote

from dotenv import load_dotenv
from mcp import ClientSession

try:
    # mcp >= 1.10 / 2.x 推荐命名
    from mcp.client.streamable_http import streamable_http_client
except ImportError:  # pragma: no cover - 兼容早期 mcp 1.x 版本
    from mcp.client.streamable_http import streamablehttp_client as streamable_http_client  # type: ignore[no-redef]


AMAP_MCP_BASE_URL = "https://mcp.amap.com/mcp"
PLACEHOLDER_KEYS = {"", "your_amap_web_service_key_here", "your_api_key_here"}


class AmapMCPClient:
    """高德官方 Streamable HTTP MCP 客户端。

    既支持 `async with AmapMCPClient() as client:` 复用单次会话连接，
    也支持直接调用 `await client.list_tools()` 或 `await client.call_tool(...)`。
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str = AMAP_MCP_BASE_URL,
        read_timeout_seconds: float = 30.0,
        http_client: Any | None = None,
    ) -> None:
        load_dotenv()
        resolved_key = (api_key if api_key is not None else os.getenv("AMAP_API_KEY", "")).strip()
        if resolved_key in PLACEHOLDER_KEYS:
            raise ValueError(
                "未检测到有效的高德 API Key。请在项目根目录的 .env 文件中配置真实密钥：\n"
                "AMAP_API_KEY=你的高德Web服务API_Key"
            )

        self._api_key = resolved_key
        self._base_url = base_url.rstrip("?")
        self._read_timeout_seconds = read_timeout_seconds
        self._http_client = http_client
        self._exit_stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None

    @property
    def endpoint_url(self) -> str:
        """包含真实鉴权参数的 Streamable HTTP MCP 地址（切勿直接打印到公开日志）。"""
        encoded_key = quote(self._api_key, safe="")
        return f"{self._base_url}?key={encoded_key}"

    @property
    def masked_url(self) -> str:
        """脱敏后的端点地址，用于安全打印日志。"""
        if len(self._api_key) > 8:
            masked_key = f"{self._api_key[:4]}****{self._api_key[-4:]}"
        else:
            masked_key = "****"
        return f"{self._base_url}?key={masked_key}"

    @property
    def is_connected(self) -> bool:
        """当前是否已建立活跃的 MCP 会话连接。"""
        return self._session is not None

    def _create_managed_http_client(self) -> Any | None:
        """为高德国内 MCP 端点创建直连 HTTP 客户端（默认绕过本机海外系统代理，提升并发稳定性与速度）。"""
        if self._http_client is not None:
            return None
        use_proxy = os.getenv("AMAP_USE_PROXY", "").strip().lower() in {"1", "true", "yes"}
        if use_proxy:
            return None
        try:
            import httpx2  # mcp 2.x 底层依赖

            return httpx2.AsyncClient(
                trust_env=False,
                timeout=httpx2.Timeout(30.0, read=300.0),
            )
        except ImportError:
            try:
                import httpx  # mcp 1.x 兼容回退

                return httpx.AsyncClient(
                    trust_env=False,
                    timeout=httpx.Timeout(30.0, read=300.0),
                )
            except ImportError:
                return None

    def _open_streamable_transport(self, active_http_client: Any | None = None) -> Any:
        """构造 Streamable HTTP 传输上下文管理器（兼容 mcp 1.x 与 2.x）。"""
        kwargs: dict[str, Any] = {}
        chosen_client = active_http_client if active_http_client is not None else self._http_client
        sig_params = inspect.signature(streamable_http_client).parameters
        if chosen_client is not None and "http_client" in sig_params:
            kwargs["http_client"] = chosen_client
        # mcp 2.x 默认关闭时发送 DELETE 请求（若远端网关不响应 DELETE 会阻塞等待超时），禁用以实现秒级断开
        if "terminate_on_close" in sig_params:
            kwargs["terminate_on_close"] = False
        return streamable_http_client(self.endpoint_url, **kwargs)

    async def __aenter__(self) -> AmapMCPClient:
        if self._session is not None:
            raise RuntimeError("AmapMCPClient 已处于连接状态，请勿重复进入上下文。")

        async with AsyncExitStack() as stack:
            managed_client = self._create_managed_http_client()
            if managed_client is not None:
                await stack.enter_async_context(managed_client)
            transport_streams = await stack.enter_async_context(
                self._open_streamable_transport(active_http_client=managed_client)
            )
            # 兼容 mcp 2.x (read_stream, write_stream) 与 mcp 1.x (read_stream, write_stream, get_session_id)
            read_stream, write_stream = transport_streams[0], transport_streams[1]
            session = await stack.enter_async_context(
                ClientSession(
                    read_stream,
                    write_stream,
                    read_timeout_seconds=self._read_timeout_seconds,
                )
            )
            await session.initialize()
            self._session = session
            self._exit_stack = stack.pop_all()
            return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        if self._exit_stack is not None:
            exit_stack = self._exit_stack
            self._exit_stack = None
            self._session = None
            await exit_stack.__aexit__(exc_type, exc_val, exc_tb)

    @asynccontextmanager
    async def _acquire_session(self) -> AsyncIterator[ClientSession]:
        """复用当前活跃会话；若未通过 `async with` 打开，则自动建立临时会话。"""
        if self._session is not None:
            yield self._session
            return

        async with AsyncExitStack() as temp_stack:
            managed_client = self._create_managed_http_client()
            if managed_client is not None:
                await temp_stack.enter_async_context(managed_client)
            transport_streams = await temp_stack.enter_async_context(
                self._open_streamable_transport(active_http_client=managed_client)
            )
            read_stream, write_stream = transport_streams[0], transport_streams[1]
            session = await temp_stack.enter_async_context(
                ClientSession(
                    read_stream,
                    write_stream,
                    read_timeout_seconds=self._read_timeout_seconds,
                )
            )
            await session.initialize()
            yield session

    async def list_tools(self) -> list[dict[str, Any]]:
        """连接高德 Streamable HTTP MCP，返回所有可用工具的名称、简介与参数 Schema。"""
        async with self._acquire_session() as session:
            tools_result = await session.list_tools()

        tools_info: list[dict[str, Any]] = []
        for tool in tools_result.tools:
            input_schema = (
                getattr(tool, "input_schema", None)
                or getattr(tool, "inputSchema", None)
                or {}
            )
            tools_info.append(
                {
                    "name": tool.name,
                    "description": (tool.description or "暂无简介").strip(),
                    "input_schema": input_schema,
                }
            )
        return tools_info

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """调用指定的高德 MCP 工具，并返回兼顾文本与 JSON 的结构化结果。

        Returns:
            dict:
                - tool_name (str): 调用的工具名称
                - arguments (dict): 传入的参数
                - is_error (bool): 工具是否返回错误标记
                - text (str): MCP 返回的原始拼接文本
                - data (Any): 若返回文本为合法 JSON（或提供 structured_content），则为解析后的 Python 对象；否则为 None
        """
        payload = arguments or {}
        async with self._acquire_session() as session:
            result = await session.call_tool(tool_name, payload)

        is_error = bool(
            getattr(result, "is_error", False) or getattr(result, "isError", False)
        )
        structured_content = getattr(result, "structured_content", None)
        if structured_content is None:
            structured_content = getattr(result, "structuredContent", None)

        text_parts: list[str] = []
        for block in getattr(result, "content", []) or []:
            block_text = getattr(block, "text", None)
            if isinstance(block_text, str):
                text_parts.append(block_text)
            else:
                text_parts.append(str(block))

        combined_text = "\n".join(text_parts).strip()

        parsed_data: Any = structured_content
        if parsed_data is None and combined_text:
            try:
                parsed_data = json.loads(combined_text)
            except json.JSONDecodeError:
                parsed_data = None

        return {
            "tool_name": tool_name,
            "arguments": payload,
            "is_error": is_error,
            "text": combined_text,
            "data": parsed_data,
        }
