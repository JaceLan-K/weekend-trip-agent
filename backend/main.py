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
    close_warm_mcp_session,
    format_friendly_user_error,
    format_unpacked_exception_summary,
)
from backend.amap_mcp_client import PLACEHOLDER_KEYS
from backend.limits import (
    MAX_ORIGINAL_QUERY_LENGTH,
    MAX_PREVIOUS_PLAN_LENGTH,
    MAX_PREVIOUS_PLAN_REJECT_LENGTH,
    MAX_PREVIOUS_VERIFIED_PLACES_COUNT,
    MAX_QUERY_LENGTH,
    MAX_SINGLE_PLACE_NAME_LENGTH,
)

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

# 限流安全配置
RATE_LIMIT_MAX_REQUESTS = 5
AMAP_PROXY_MAX_REQUESTS = 120
RATE_LIMIT_WINDOW_SECONDS = 60.0
_ip_request_timestamps: dict[str, deque[float]] = defaultdict(deque)
_rate_limit_lock = asyncio.Lock()

# 高德 JS API 2.0 地图与路线规划实际使用的 /_AMapService/ 路径严格白名单
AMAP_PROXY_PATH_WHITELIST: frozenset[str] = frozenset(
    {
        "v4/map/styles",
        "v3/log/init",
        "v3/direction/walking",
        "v3/direction/driving",
        "v3/direction/transit/integrated",
    }
)

# 复用高德 JS API 安全代理的直连异步 HTTP 客户端
_amap_proxy_client: httpx.AsyncClient | None = None


def _get_proxy_client() -> httpx.AsyncClient:
    """获取或初始化用于转发高德 JS API 服务请求的异步客户端（国内域名直连，禁用自动重定向）。"""
    global _amap_proxy_client
    if _amap_proxy_client is None or _amap_proxy_client.is_closed:
        _amap_proxy_client = httpx.AsyncClient(
            trust_env=False,
            timeout=20.0,
            follow_redirects=False,
        )
    return _amap_proxy_client


async def _warmup_mcp_session_and_tools() -> None:
    """服务启动后在后台预热高德 MCP 热连接与工具列表缓存，消除首次请求的连接握手耗时。"""
    try:
        load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
        if _read_env_setting("AMAP_API_KEY") in PLACEHOLDER_KEYS:
            return
        if _read_env_setting("LLM_API_KEY") in LLM_PLACEHOLDER_KEYS:
            return
        if not _read_env_setting("LLM_MODEL"):
            return
        async with TripAgent() as warm_agent:
            _ = len(warm_agent.openai_tools)
    except Exception as exc:
        safe_msg = _mask_any_env_secrets(format_unpacked_exception_summary(exc))
        uvicorn_logger.warning(
            "后台预热高德 MCP 会话未完成（首次请求时将自动建立连接）：%s", safe_msg
        )


@asynccontextmanager
async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
    warmup_task = asyncio.create_task(_warmup_mcp_session_and_tools())
    try:
        yield
    finally:
        if not warmup_task.done():
            warmup_task.cancel()
            try:
                await warmup_task
            except BaseException:
                pass
        await close_warm_mcp_session()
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


def _parse_positive_env(key: str, default: int | float, caster: Any) -> Any:
    """读取正数环境变量（进程环境变量优先，其次 `.env`），非法或非正数时回退默认值。"""
    raw = os.getenv(key) or _read_env_setting(key)
    try:
        val = caster(raw)
        return val if val > 0 else default
    except (TypeError, ValueError):
        return default


PLAN_TOTAL_TIMEOUT_SEC: float = _parse_positive_env(
    "PLAN_TOTAL_TIMEOUT_SEC", 150.0, float
)
MAX_CONCURRENT_PLANS: int = _parse_positive_env("MAX_CONCURRENT_PLANS", 3, int)
_plan_semaphore = asyncio.Semaphore(MAX_CONCURRENT_PLANS)


def _get_amap_js_key() -> str:
    """读取高德 Web 端（JS API 2.0）Key；若未配置或为占位符则返回空字符串。"""
    val = _read_env_setting("AMAP_JS_KEY")
    return "" if val in JS_PLACEHOLDER_KEYS else val


def _get_amap_js_security_code() -> str:
    """读取高德 Web 端（JS API 2.0）安全密钥（仅限后端内部代理转发使用，绝不返回给前端）。"""
    val = _read_env_setting("AMAP_JS_SECURITY_CODE")
    return "" if val in JS_PLACEHOLDER_KEYS else val


async def _enforce_ip_rate_limit(
    bucket_key: str,
    max_requests: int = RATE_LIMIT_MAX_REQUESTS,
) -> None:
    """滑动窗口限流：按桶键（如规划接口 IP 或地图代理 IP）限制 60 秒内的最大请求次数。"""
    now_mono = time.monotonic()
    cutoff = now_mono - RATE_LIMIT_WINDOW_SECONDS
    async with _rate_limit_lock:
        dq = _ip_request_timestamps[bucket_key]
        while dq and dq[0] <= cutoff:
            dq.popleft()
        if len(dq) >= max_requests:
            raise HTTPException(status_code=429, detail="请求太频繁，请稍后再试")
        dq.append(now_mono)

        if len(_ip_request_timestamps) > 512:
            stale_keys = [
                k for k, q in _ip_request_timestamps.items() if not q or q[-1] <= cutoff
            ]
            for k in stale_keys:
                _ip_request_timestamps.pop(k, None)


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
    """出行规划或增量修改请求体。"""

    query: str = Field(..., description="用户的一句话周末/亲子出行需求，或继续修改意见")
    previous_plan: str | None = Field(
        default=None, description="可选：上一版完整行程文本（传入时按多轮修改处理）"
    )
    original_query: str | None = Field(
        default=None, description="可选：最初的出行需求文本"
    )
    previous_verified_places: list[str] | None = Field(
        default=None,
        description="可选：上一轮核验列表中已核实（verified=true）的地点名称列表，仅在携带 previous_plan 修改时生效",
    )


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
    """高德 JS API 2.0 安全密钥代理转发（含严格路径白名单与 IP 限流）：
    - `/_AMapService/v4/map/styles` -> `https://webapi.amap.com/v4/map/styles`
    - 其余白名单内路径              -> `https://restapi.amap.com/*`
    自动在服务端追加 `jscode=AMAP_JS_SECURITY_CODE`，前端全程不接触安全密钥。
    """
    clean_subpath = subpath.strip("/")
    if (
        not clean_subpath
        or ".." in clean_subpath
        or "://" in clean_subpath
        or clean_subpath.startswith("@")
        or clean_subpath not in AMAP_PROXY_PATH_WHITELIST
    ):
        raise HTTPException(
            status_code=403,
            detail="禁止访问：该地图代理路径不在允许的白名单内。",
        )

    client_ip = (
        http_request.client.host
        if http_request.client and http_request.client.host
        else "unknown"
    )
    await _enforce_ip_rate_limit(f"map_proxy:{client_ip}", AMAP_PROXY_MAX_REQUESTS)

    if not _get_amap_js_key():
        uvicorn_logger.warning("未配置 AMAP_JS_KEY，已安全跳过 /_AMapService 代理请求。")
        return Response(
            content='{"status":"0","info":"MAP_DISABLED"}',
            status_code=200,
            media_type="application/json",
        )

    if clean_subpath == "v4/map/styles":
        upstream_base = "https://webapi.amap.com/v4/map/styles"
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
        raise HTTPException(status_code=400, detail="请输入您的出行需求或修改意见后再提交。")
    if len(clean_query) > MAX_QUERY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"输入内容请控制在 {MAX_QUERY_LENGTH} 字以内（当前已输入 {len(clean_query)} 字），请精简描述后再试。",
        )

    raw_prev_plan = (payload.previous_plan or "").strip()
    if len(raw_prev_plan) > MAX_PREVIOUS_PLAN_REJECT_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"上一版行程内容超长（超过 {MAX_PREVIOUS_PLAN_REJECT_LENGTH} 字上限），请点击「重新开始」发起新规划。",
        )
    clean_previous_plan: str | None = None
    if raw_prev_plan:
        clean_previous_plan = (
            f"{raw_prev_plan[:MAX_PREVIOUS_PLAN_LENGTH]}\n...(上一版行程过长，后续已截断)"
            if len(raw_prev_plan) > MAX_PREVIOUS_PLAN_LENGTH
            else raw_prev_plan
        )

    raw_orig_query = (payload.original_query or "").strip()
    if len(raw_orig_query) > MAX_ORIGINAL_QUERY_LENGTH:
        raise HTTPException(
            status_code=400,
            detail=f"最初出行需求请控制在 {MAX_ORIGINAL_QUERY_LENGTH} 字以内（当前 {len(raw_orig_query)} 字）。",
        )
    clean_original_query: str | None = raw_orig_query or None

    # 仅在修改请求（带有有效 previous_plan）时接收上一轮已核实地点；全新规划一律忽略该字段
    clean_previous_verified_places: list[str] | None = None
    if clean_previous_plan and payload.previous_verified_places:
        sanitized_places: list[str] = []
        for raw_place in payload.previous_verified_places[
            :MAX_PREVIOUS_VERIFIED_PLACES_COUNT
        ]:
            if isinstance(raw_place, str):
                trimmed_place = raw_place.strip()
                if trimmed_place:
                    sanitized_places.append(
                        trimmed_place[:MAX_SINGLE_PLACE_NAME_LENGTH]
                    )
        if sanitized_places:
            clean_previous_verified_places = sanitized_places

    client_ip = (
        http_request.client.host
        if http_request.client and http_request.client.host
        else "unknown"
    )
    await _enforce_ip_rate_limit(client_ip)

    async def _sse_generator() -> AsyncIterator[str]:
        if _plan_semaphore.locked():
            yield _format_sse_event(
                {"type": "error", "message": "当前使用人数较多，请 1 分钟后再试。"}
            )
            return

        async with _plan_semaphore:
            load_dotenv(dotenv_path=ENV_FILE_PATH, override=True)
            try:
                agent = TripAgent()
            except Exception as init_exc:
                unpacked_init = _mask_any_env_secrets(
                    format_unpacked_exception_summary(init_exc)
                )
                uvicorn_logger.error("初始化 TripAgent 失败：%s", unpacked_init)
                friendly_init = _mask_any_env_secrets(
                    format_friendly_user_error(init_exc)
                )
                yield _format_sse_event({"type": "error", "message": friendly_init})
                return

            queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

            async def _run_agent_worker() -> None:
                emitted_terminal = False
                try:
                    async with asyncio.timeout(PLAN_TOTAL_TIMEOUT_SEC):
                        async with agent:
                            async for event in agent.stream_events(
                                clean_query,
                                previous_plan=clean_previous_plan,
                                original_query=clean_original_query,
                                previous_verified_places=clean_previous_verified_places,
                            ):
                                if event.get("type") in {"final", "error"}:
                                    emitted_terminal = True
                                await queue.put(event)
                except TimeoutError:
                    uvicorn_logger.warning(
                        "规划流超过总时限（%.1fs），已中止本次规划。",
                        PLAN_TOTAL_TIMEOUT_SEC,
                    )
                    if not emitted_terminal:
                        await queue.put(
                            {
                                "type": "error",
                                "message": "规划超时了，请稍后重试或把需求写得更简单一点。",
                            }
                        )
                except Exception as exc:
                    unpacked_summary = _mask_any_env_secrets(
                        format_unpacked_exception_summary(exc)
                    )
                    masked_tb = _mask_any_env_secrets(
                        "".join(
                            traceback.format_exception(
                                type(exc), exc, exc.__traceback__
                            )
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
                        pv_list = event.get("place_verifications") or []
                        pv_ok = sum(
                            1
                            for item in pv_list
                            if isinstance(item, dict) and item.get("verified")
                        )
                        uvicorn_logger.info(
                            "行程规划完成 | 总耗时: %.2fs | 模型轮数: %s 轮 | 工具调用: %s 次 | 模型思考/生成总耗时: %.2fs | 工具总耗时: %.2fs | 地点核验: %d/%d 已核实",
                            float(event.get("total_duration_sec") or 0.0),
                            event.get("rounds_used"),
                            event.get("total_tool_calls"),
                            float(event.get("llm_duration_sec") or 0.0),
                            float(event.get("tool_duration_sec") or 0.0),
                            pv_ok,
                            len(pv_list),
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
