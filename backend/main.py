"""Weekend Trip Agent FastAPI 后端服务。

提供接口：
1. `GET /`                    : 返回单文件前端页面 `frontend/index.html`
2. `POST /api/plan/stream`    : 接收 `{"query": "..."}`，通过 SSE (`text/event-stream`) 实时推送调用链路、`map_data` 与最终行程
3. `GET /api/map-config`      : 返回前端加载高德 JS API 2.0 所需的 `amapJsKey` 与本地安全代理 `serviceHost`（绝不返回安全密钥）
4. `GET|POST /_AMapService/*` : 高德 JS API 2.0 官方推荐后端安全密钥代理转发（自动注入 `jscode`）
5. `GET /api/health`          : 服务与环境变量配置健康检查（不暴露任何密钥）

启动命令：
    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager
import json
import logging
import os
from pathlib import Path
import time
import traceback
from typing import Any, AsyncIterator
from urllib.parse import quote

from dotenv import dotenv_values, load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
import httpx
from pydantic import BaseModel, Field

from backend.agent import (
    LLM_PLACEHOLDER_KEYS,
    TripAgent,
    format_friendly_user_error,
    format_unpacked_exception_summary,
)
from backend.amap_mcp_client import PLACEHOLDER_KEYS

# 避免 httpx 在 INFO 级别将带有 jscode 的上游请求 URL 打印到终端日志
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"
FRONTEND_INDEX_PATH = PROJECT_ROOT / "frontend" / "index.html"
uvicorn_logger = logging.getLogger("uvicorn.error")

JS_PLACEHOLDER_KEYS = {
    "",
    "your_amap_js_key_here",
    "your_amap_js_api_key_here",
    "your_amap_js_security_code_here",
    "your_security_code_here",
    "your_api_key_here",
}

# 输入与限流安全配置
MAX_QUERY_LENGTH = 500
RATE_LIMIT_MAX_REQUESTS = 5
RATE_LIMIT_WINDOW_SECONDS = 60.0
_ip_request_timestamps: dict[str, deque[float]] = defaultdict(deque)
_rate_limit_lock = asyncio.Lock()

# 复用高德 JS API 安全代理的直连异步 HTTP 客户端
_amap_proxy_client: httpx.AsyncClient | None = None


def _get_proxy_client() -> httpx.AsyncClient:
    """获取或初始化用于转发高德 JS API 服务请求的异步客户端（国内域名直连，提升地图加载速度）。"""
    global _amap_proxy_client
    if _amap_proxy_client is None or _amap_proxy_client.is_closed:
        _amap_proxy_client = httpx.AsyncClient(
            trust_env=False,
            timeout=20.0,
            follow_redirects=True,
        )
    return _amap_proxy_client


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    yield
    global _amap_proxy_client
    if _amap_proxy_client is not None and not _amap_proxy_client.is_closed:
        await _amap_proxy_client.aclose()
        _amap_proxy_client = None


def _read_env_setting(key: str) -> str:
    """实时从 `.env` 读取配置项（若 `.env` 中删除了某项也能立即感知，不残留旧进程缓存）。"""
    if ENV_FILE_PATH.is_file():
        file_vals = dotenv_values(ENV_FILE_PATH)
        raw = file_vals.get(key)
        return (raw or "").strip()
    return os.getenv(key, "").strip()


def _get_amap_js_key() -> str:
    """读取高德 Web 端（JS API 2.0）Key；若未配置或为占位符则返回空字符串。"""
    val = _read_env_setting("AMAP_JS_KEY")
    return "" if val in JS_PLACEHOLDER_KEYS else val


def _get_amap_js_security_code() -> str:
    """读取高德 Web 端（JS API 2.0）安全密钥（仅限后端内部代理转发使用，绝不返回给前端）。"""
    val = _read_env_setting("AMAP_JS_SECURITY_CODE")
    return "" if val in JS_PLACEHOLDER_KEYS else val


async def _enforce_ip_rate_limit(client_ip: str) -> None:
    """滑动窗口限流：每个 IP 在 60 秒内最多允许发起 5 次规划请求。"""
    now_mono = time.monotonic()
    cutoff = now_mono - RATE_LIMIT_WINDOW_SECONDS
    async with _rate_limit_lock:
        dq = _ip_request_timestamps[client_ip]
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= RATE_LIMIT_MAX_REQUESTS:
            raise HTTPException(status_code=429, detail="请求太频繁，请稍后再试")
        dq.append(now_mono)

        if len(_ip_request_timestamps) > 512:
            stale_ips = [
                ip for ip, q in _ip_request_timestamps.items() if not q or q[-1] <= cutoff
            ]
            for ip in stale_ips:
                _ip_request_timestamps.pop(ip, None)


app = FastAPI(
    title="周末出行 AI 规划师",
    description="基于高德官方 MCP 的空间智能出行规划 Agent 服务",
    version="1.0.0",
    lifespan=_lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class PlanStreamRequest(BaseModel):
    """出行规划请求体。"""

    query: str = Field(..., description="用户的一句话周末/亲子出行需求")


def _format_sse_event(payload: dict[str, Any]) -> str:
    """将事件字典编码为标准 SSE（Server-Sent Events）文本帧。"""
    event_name = str(payload.get("type") or "message")
    json_data = json.dumps(payload, ensure_ascii=False)
    return f"event: {event_name}\ndata: {json_data}\n\n"


def _mask_any_env_secrets(text: str) -> str:
    """双重保险：确保返回给前端的任何报错文本中绝不包含 `.env` 中的任何密钥。"""
    cleaned = text
    for env_name in (
        "AMAP_API_KEY",
        "LLM_API_KEY",
        "AMAP_JS_KEY",
        "AMAP_JS_SECURITY_CODE",
    ):
        val = _read_env_setting(env_name) or os.getenv(env_name, "").strip()
        if val and len(val) >= 6 and val in cleaned:
            cleaned = cleaned.replace(val, "****")
    return cleaned


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """返回前端单页应用 `frontend/index.html`。"""
    if not FRONTEND_INDEX_PATH.is_file():
        raise HTTPException(
            status_code=404,
            detail="未找到前端页面文件 frontend/index.html，请确认文件已创建。",
        )
    return FileResponse(
        FRONTEND_INDEX_PATH,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-cache"},
    )


@app.get("/api/map-config")
async def get_map_config(http_request: Request) -> dict[str, str]:
    """返回前端初始化高德 JS API 2.0 所需的 Key 与本地代理地址（绝不包含安全密钥；异常时安全降级为空）。"""
    try:
        base_origin = str(http_request.base_url).rstrip("/")
        return {
            "AMAP_JS_KEY": _get_amap_js_key(),
            "serviceHost": f"{base_origin}/_AMapService",
        }
    except Exception as exc:
        safe_reason = _mask_any_env_secrets(format_unpacked_exception_summary(exc))
        uvicorn_logger.warning("读取地图配置异常，已安全跳过地图加载：%s", safe_reason)
        return {"AMAP_JS_KEY": "", "serviceHost": ""}


@app.api_route(
    "/_AMapService/{subpath:path}",
    methods=["GET", "POST"],
    include_in_schema=False,
)
async def proxy_amap_js_service(subpath: str, http_request: Request) -> Response:
    """高德 JS API 2.0 安全密钥代理转发：
    - `/_AMapService/v4/map/styles` -> `https://webapi.amap.com/v4/map/styles`
    - 其余 `/_AMapService/*`        -> `https://restapi.amap.com/*`
    自动在服务端追加 `jscode=AMAP_JS_SECURITY_CODE`，前端全程不接触安全密钥。
    """
    if not _get_amap_js_key():
        uvicorn_logger.warning("未配置 AMAP_JS_KEY，已安全跳过 /_AMapService 代理请求。")
        return Response(
            content='{"status":"0","info":"MAP_DISABLED"}',
            status_code=200,
            media_type="application/json",
        )

    clean_subpath = subpath.lstrip("/")
    if (
        not clean_subpath
        or ".." in clean_subpath
        or "://" in clean_subpath
        or clean_subpath.startswith("@")
    ):
        raise HTTPException(status_code=400, detail="非法的地图代理路径。")

    if clean_subpath == "v4/map/styles" or clean_subpath.startswith("v4/map/styles/"):
        upstream_base = f"https://webapi.amap.com/{clean_subpath}"
    else:
        upstream_base = f"https://restapi.amap.com/{clean_subpath}"

    raw_query = http_request.url.query
    # 过滤任何外部伪造传入的 jscode 参数，统一由服务端注入真实安全密钥
    if raw_query:
        filtered_parts = [
            part
            for part in raw_query.split("&")
            if part and not part.lower().startswith("jscode=")
        ]
    else:
        filtered_parts = []

    security_code = _get_amap_js_security_code()
    if security_code:
        filtered_parts.append(f"jscode={quote(security_code, safe='')}")

    final_query = "&".join(filtered_parts)
    upstream_url = f"{upstream_base}?{final_query}" if final_query else upstream_base

    forward_headers: dict[str, str] = {}
    for hdr in ("user-agent", "accept", "accept-language", "referer", "content-type"):
        val = http_request.headers.get(hdr)
        if val:
            forward_headers[hdr] = val

    body_bytes = await http_request.body() if http_request.method == "POST" else None

    try:
        client = _get_proxy_client()
        upstream_resp = await client.request(
            method=http_request.method,
            url=upstream_url,
            content=body_bytes if body_bytes else None,
            headers=forward_headers,
        )
        return Response(
            content=upstream_resp.content,
            status_code=upstream_resp.status_code,
            media_type=upstream_resp.headers.get("content-type"),
        )
    except Exception as proxy_exc:
        safe_reason = _mask_any_env_secrets(
            format_unpacked_exception_summary(proxy_exc)
        )
        uvicorn_logger.warning("地图安全代理转发失败（已隔离）：%s", safe_reason)
        return Response(
            content='{"status":"0","info":"AMAP_PROXY_UPSTREAM_ERROR"}',
            status_code=502,
            media_type="application/json",
        )


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """健康检查接口：仅返回服务状态与布尔配置项，绝不返回任何 API Key。"""
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    amap_ok = _read_env_setting("AMAP_API_KEY") not in PLACEHOLDER_KEYS
    llm_key_ok = _read_env_setting("LLM_API_KEY") not in LLM_PLACEHOLDER_KEYS
    llm_model = _read_env_setting("LLM_MODEL")
    raw_thinking = (_read_env_setting("LLM_THINKING") or "disabled").lower()
    thinking_mode = (
        "enabled"
        if raw_thinking in {"enabled", "true", "1", "on", "yes"}
        else "disabled"
    )
    return {
        "status": "ok",
        "service": "weekend-trip-agent",
        "amap_configured": amap_ok,
        "amap_js_map_configured": bool(_get_amap_js_key()),
        "llm_configured": bool(llm_key_ok and llm_model),
        "model": llm_model or None,
        "llm_thinking": thinking_mode,
    }


@app.post("/api/plan/stream")
async def plan_trip_stream(
    payload: PlanStreamRequest,
    http_request: Request,
) -> StreamingResponse:
    """接收用户出行需求，校验长度与限流后通过 SSE 流式推送 ReAct 每一步工具调用与最终行程。"""
    clean_query = (payload.query or "").strip()
    if not clean_query:
        raise HTTPException(status_code=400, detail="请输入您的出行需求后再开始规划。")
    if len(clean_query) > MAX_QUERY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"出行需求请控制在 {MAX_QUERY_LENGTH} 字以内（当前已输入 {len(clean_query)} 字），请精简描述后再试。",
        )

    client_ip = (
        http_request.client.host
        if http_request.client and http_request.client.host
        else "unknown"
    )
    await _enforce_ip_rate_limit(client_ip)

    async def _sse_generator() -> AsyncIterator[str]:
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
        try:
            agent = TripAgent()
        except Exception as init_exc:
            unpacked_init = _mask_any_env_secrets(
                format_unpacked_exception_summary(init_exc)
            )
            uvicorn_logger.error("初始化 TripAgent 失败：%s", unpacked_init)
            friendly_init = _mask_any_env_secrets(format_friendly_user_error(init_exc))
            yield _format_sse_event({"type": "error", "message": friendly_init})
            return

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _run_agent_worker() -> None:
            emitted_terminal = False
            try:
                async with agent:
                    async for event in agent.stream_events(clean_query):
                        if event.get("type") in {"final", "error"}:
                            emitted_terminal = True
                        await queue.put(event)
            except Exception as exc:
                unpacked_summary = _mask_any_env_secrets(
                    format_unpacked_exception_summary(exc)
                )
                masked_tb = _mask_any_env_secrets(
                    "".join(
                        traceback.format_exception(type(exc), exc, exc.__traceback__)
                    )
                )
                uvicorn_logger.error(
                    "规划流发生异常 | 拆解后的子异常原因：%s\n完整堆栈：\n%s",
                    unpacked_summary,
                    masked_tb,
                )
                if not emitted_terminal:
                    friendly_msg = _mask_any_env_secrets(
                        format_friendly_user_error(exc)
                    )
                    await queue.put({"type": "error", "message": friendly_msg})
            finally:
                await queue.put(None)

        worker_task = asyncio.create_task(_run_agent_worker())
        try:
            while True:
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=10.0)
                except asyncio.TimeoutError:
                    yield ": heartbeat\n\n"
                    continue

                if event is None:
                    break
                if event.get("type") == "final":
                    uvicorn_logger.info(
                        "行程规划完成 | 总耗时: %.2fs | 模型轮数: %s 轮 | 工具调用: %s 次 | 模型思考/生成总耗时: %.2fs | 工具总耗时: %.2fs",
                        float(event.get("total_duration_sec") or 0.0),
                        event.get("rounds_used"),
                        event.get("total_tool_calls"),
                        float(event.get("llm_duration_sec") or 0.0),
                        float(event.get("tool_duration_sec") or 0.0),
                    )
                yield _format_sse_event(event)
        finally:
            if not worker_task.done():
                worker_task.cancel()
                try:
                    await worker_task
                except asyncio.CancelledError:
                    pass

    return StreamingResponse(
        _sse_generator(),
        media_type="text/event-stream; charset=utf-8",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
