"""Weekend Trip Agent FastAPI 后端服务。

提供接口：
1. `GET /`               : 返回单文件前端页面 `frontend/index.html`
2. `POST /api/plan/stream`: 接收 `{"query": "..."}`，通过 SSE (`text/event-stream`) 实时推送 Agent 调用链路与最终行程
3. `GET /api/health`     : 服务与环境变量配置健康检查（不暴露任何密钥）

启动命令：
    uvicorn backend.main:app --reload --port 8000
"""

from __future__ import annotations

import asyncio
from collections import defaultdict, deque
import json
import logging
import os
from pathlib import Path
import time
from typing import Any, AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.agent import LLM_PLACEHOLDER_KEYS, TripAgent
from backend.amap_mcp_client import PLACEHOLDER_KEYS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE_PATH = PROJECT_ROOT / ".env"
FRONTEND_INDEX_PATH = PROJECT_ROOT / "frontend" / "index.html"
uvicorn_logger = logging.getLogger("uvicorn.error")

# 输入与限流安全配置
MAX_QUERY_LENGTH = 500
RATE_LIMIT_MAX_REQUESTS = 5
RATE_LIMIT_WINDOW_SECONDS = 60.0
_ip_request_timestamps: dict[str, deque[float]] = defaultdict(deque)
_rate_limit_lock = asyncio.Lock()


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

        # 顺带清理长期空闲 IP 记录，防止字典无限增长
        if len(_ip_request_timestamps) > 512:
            stale_ips = [ip for ip, q in _ip_request_timestamps.items() if not q or q[-1] <= cutoff]
            for ip in stale_ips:
                _ip_request_timestamps.pop(ip, None)

app = FastAPI(
    title="周末出行 AI 规划师",
    description="基于高德官方 MCP 的空间智能出行规划 Agent 服务",
    version="1.0.0",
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
    """双重保险：确保返回给前端的任何报错文本中绝不包含 `.env` 中的密钥。"""
    cleaned = text
    for env_name in ("AMAP_API_KEY", "LLM_API_KEY"):
        val = os.getenv(env_name, "").strip()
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


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """健康检查接口：仅返回服务状态与布尔配置项，绝不返回任何 API Key。"""
    load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
    amap_ok = os.getenv("AMAP_API_KEY", "").strip() not in PLACEHOLDER_KEYS
    llm_key_ok = os.getenv("LLM_API_KEY", "").strip() not in LLM_PLACEHOLDER_KEYS
    llm_model = os.getenv("LLM_MODEL", "").strip()
    raw_thinking = os.getenv("LLM_THINKING", "disabled").strip().lower()
    thinking_mode = (
        "enabled" if raw_thinking in {"enabled", "true", "1", "on", "yes"} else "disabled"
    )
    return {
        "status": "ok",
        "service": "weekend-trip-agent",
        "amap_configured": amap_ok,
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
            safe_msg = _mask_any_env_secrets(str(init_exc))
            yield _format_sse_event({"type": "error", "message": safe_msg})
            return

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _run_agent_worker() -> None:
            try:
                async with agent:
                    async for event in agent.stream_events(clean_query):
                        await queue.put(event)
            except Exception as exc:
                safe_msg = _mask_any_env_secrets(
                    f"连接高德 MCP 或大模型服务失败：{type(exc).__name__}: {exc}"
                )
                await queue.put({"type": "error", "message": safe_msg})
            finally:
                await queue.put(None)

        worker_task = asyncio.create_task(_run_agent_worker())
        try:
            while True:
                try:
                    # 每 10 秒发送一次 SSE 注释心跳，保持长连接不断开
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
