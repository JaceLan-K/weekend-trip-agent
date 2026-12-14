"""大模型 Tool Calling 编排引擎（ReAct 循环 · 支持思考开关、并行工具调用与逐字流式输出）。

功能职责：
1. 启动时连接高德官方 MCP Server，自动调用 `list_tools()` 并将全部 MCP 工具转换为 OpenAI Function Calling 格式；
2. 支持从 `.env` 读取 `LLM_THINKING`（默认 `disabled` 关闭深度思考大幅提速；设为 `enabled` 时自动原样回传 `reasoning_content` 避免 DeepSeek 400 报错）；
3. 同一轮返回多个 `tool_calls` 时通过 `asyncio.gather` 并发调用高德 MCP 工具，并严格按原 `tool_call_id` 顺序回传；
4. 模型生成最后一轮最终行程时采用流式输出（`answer_delta` 事件），前端可逐字实时渲染；
5. 全程统计总耗时、模型轮数、工具调用次数、模型思考/生成总耗时与工具总耗时，输出到后端日志与前端时间线末尾。
"""

from __future__ import annotations

import asyncio
import copy
import inspect
import json
import logging
import os
import re
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment,misc]
    ZoneInfoNotFoundError = Exception  # type: ignore[assignment,misc]

from dotenv import load_dotenv
from openai import AsyncOpenAI

from backend.amap_mcp_client import AmapMCPClient

logger = logging.getLogger("weekend_trip_agent")
if not logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
    )
    logger.addHandler(_handler)
logger.setLevel(logging.INFO)
logger.propagate = False

LLM_PLACEHOLDER_KEYS = {
    "",
    "your_llm_api_key_here",
    "your_api_key_here",
    "your_openai_api_key_here",
    "sk-xxx",
}

# 单次工具返回给大模型的最大字符数，避免极端情况下撑爆上下文窗口
MAX_TOOL_OUTPUT_CHARS = 12000

# 匹配高德专属地图 / 客户端跳转 URI（amapuri://...）
AMAP_URI_PATTERN = re.compile(r"amapuri://[^\s\"'`<>)\]]+", re.IGNORECASE)
AMAP_MD_LINK_PATTERN = re.compile(
    r"\[([^\]]*)\]\(\s*amapuri://[^\s)]*\s*\)", re.IGNORECASE
)
AMAP_CODE_URI_PATTERN = re.compile(r"`\s*amapuri://[^`]*`", re.IGNORECASE)
AMAP_ANGLE_URI_PATTERN = re.compile(r"<\s*amapuri://[^>]*>", re.IGNORECASE)

WEEKDAY_CN = ("星期一", "星期二", "星期三", "星期四", "星期五", "星期六", "星期日")


def build_beijing_date_prompt_block(now: datetime | None = None) -> str:
    """每次请求实时获取当前北京时间（Asia/Shanghai），计算今天与本周六、本周日精确日期。"""
    if now is None:
        tz: Any
        if ZoneInfo is not None:
            try:
                tz = ZoneInfo("Asia/Shanghai")
            except ZoneInfoNotFoundError:
                tz = timezone(timedelta(hours=8), name="Asia/Shanghai")
        else:
            tz = timezone(timedelta(hours=8), name="Asia/Shanghai")
        now = datetime.now(tz)

    today = now.date()
    today_wd = WEEKDAY_CN[today.weekday()]

    # 按“即将到来的周末”计算，绝不给出已经过去的日期：
    # - 周一至周六（weekday 0~5）：保持当前自然周的周六、周日不变
    # - 周日（weekday 6）：昨天（周六）已成为过去，本周六/本周日指向即将到来的下周六/下周日
    if today.weekday() == 6:
        this_sat = today + timedelta(days=6)
        this_sun = today + timedelta(days=7)
    else:
        monday = today - timedelta(days=today.weekday())
        this_sat = monday + timedelta(days=5)
        this_sun = monday + timedelta(days=6)
    next_sat = this_sat + timedelta(days=7)
    next_sun = this_sun + timedelta(days=7)

    upcoming_days = []
    for offset in range(8):
        d = today + timedelta(days=offset)
        upcoming_days.append(
            f"{d.year}年{d.month}月{d.day}日({d.isoformat()} {WEEKDAY_CN[d.weekday()]})"
        )
    upcoming_str = "、".join(upcoming_days)

    return (
        "【当前权威北京时间与日期基准（系统实时注入，严禁自行推算日期）】\n"
        f"- 今天是：{today.year}年{today.month}月{today.day}日 {today_wd}（{today.isoformat()}）\n"
        f"- 本周六是：{this_sat.year}年{this_sat.month}月{this_sat.day}日 星期六（{this_sat.isoformat()}）\n"
        f"- 本周日是：{this_sun.year}年{this_sun.month}月{this_sun.day}日 星期日（{this_sun.isoformat()}）\n"
        f"- 下周六是：{next_sat.year}年{next_sat.month}月{next_sat.day}日 星期六（{next_sat.isoformat()}）\n"
        f"- 下周日是：{next_sun.year}年{next_sun.month}月{next_sun.day}日 星期日（{next_sun.isoformat()}）\n"
        f"- 近期逐日日历对照：{upcoming_str}\n"
        "- **日期强制规则**：行程标题与正文中凡写到具体日期和星期，**只能直接使用上方算好的日期**，绝对不许自己推算！例如用户提到“周六/本周六/这周六”，必须写作 "
        f"**{this_sat.month}月{this_sat.day}日（星期六）**。\n"
        "- **天气预报匹配规则**：调用 `maps_weather` 查询天气后，必须按返回数据中的 `date` 字段核对目标出行日（如 "
        f"`{this_sat.isoformat()}`）的预报；若目标出行日超出高德 4 天预报范围，**行程日期依然必须写准确的出行日期（如 {this_sat.month}月{this_sat.day}日 星期六）**，"
        "严禁把预报列表最后一天误当成周六！此时在天气段落中参考最新预报趋势客观说明即可。\n"
    )


DEFAULT_SYSTEM_PROMPT = """你是一位高效的「周末与亲子出行空间智能规划师」，能够通过高德地图官方工具为用户提供真实、可靠、轻松的出行方案。

【核心提速与并发调用准则（必须严格遵守）】
1. **禁止一轮只调一个工具，最大化同轮并发**：
   - **第 1 轮必须一次性并发发出所有基础查询**：在同一轮 `tool_calls` 中**同时**调用 `maps_weather`（目的地天气）+ `maps_text_search`（晴天室外精选景点）+ `maps_text_search`（雨天室内备选场馆）+ 出发地坐标查询（若用户指定了出发地则用 `maps_geo`；若未指定具体起点，默认选取该城市交通便利的市中心代表性地标一并查好坐标）。
2. **精选点位、直接复用数据、杜绝冗余查询**：
   - 一日游贵精不贵多：晴天主方案精选 **2 个**核心点位，雨天备选精选 **1~2 个**室内场馆即可，切勿对大批量候选景点逐个查详情！
   - 对话历史中已获取的经纬度坐标、POI ID、地址或天气信息必须**直接复用**，严禁重复调用同一工具查询同一对象！若 `maps_text_search` 已返回所需信息，不要再重复调用 `maps_search_detail`；仅当缺少坐标时，才对最终入选的 2~4 个点位在**同一轮一次性并行**补查。
3. **路线核实与专属地图同轮并行完成**：
   - 拿到入选点位坐标后，在**同一轮**中一次性并行调用核心通勤路段的路径规划工具（公交地铁 `maps_direction_transit_integrated`、驾车 `maps_direction_driving` 或步行 `maps_direction_walking`，仅测算最终入选的 2~3 段关键路线即可），并在条件具备时**同轮或下一轮调用 `maps_schema_personal_map`** 生成高德专属行程地图。
   - 正常情况下请在 **2~3 轮工具调用**内完成全部信息收集，随后立即输出最终行程方案！

【最终行程输出规范（中文 Markdown）】
拿到工具数据后立即输出排版美观的 Markdown 行程，必须包含：
1. **🌤️ 目的地天气与出行贴士**：结合目标出行日期的天气预报给出穿搭/带娃贴士；
2. **🌞 晴天主方案（时间轴行程）**：按时间段列出每站安排，注明【交通方式 + 高德核实耗时】、【游玩亮点】、【单项费用估算】；
3. **🌧️ 雨天备选方案（时间轴行程）**：按时间段给出室内轻松替代路线，同样注明【交通方式 + 耗时】、【场馆亮点】、【费用估算】；
4. **💰 预算汇总估算**：使用 **Markdown 表格**清晰列出交通、门票、餐饮及总计金额；
5. **🗺️ 高德专属行程地图提示（严禁输出 amapuri:// 原始链接）**：
   - 请务必调用 `maps_schema_personal_map` 工具（前端会自动提取结果在页面生成扫码二维码）；
   - **在最终输出的 Markdown 正文中，绝对不要写出任何 `amapuri://` 开头的链接、超链接或代码块**！只需用一句中文提示“请使用页面左侧二维码，打开手机高德地图 App 扫码即可一键查看专属行程路线”即可。
"""


EventCallback = Callable[[dict[str, Any]], Any]


@dataclass
class _StreamedToolCall:
    """统一封装流式与非流式工具调用项。"""

    id: str
    name: str
    arguments: str


class TripAgent:
    """周末/亲子出行规划 Agent（基于 OpenAI Tool Calling + 高德官方 MCP）。"""

    def __init__(
        self,
        mcp_client: AmapMCPClient | None = None,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        llm_thinking: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 8,
    ) -> None:
        """初始化 TripAgent，自动从 `.env` 读取大模型、思考模式与高德配置（不打印任何密钥）。"""
        load_dotenv()

        resolved_llm_key = (
            llm_api_key if llm_api_key is not None else os.getenv("LLM_API_KEY", "")
        ).strip()
        resolved_base_url = (
            llm_base_url if llm_base_url is not None else os.getenv("LLM_BASE_URL", "")
        ).strip()
        resolved_model = (
            llm_model if llm_model is not None else os.getenv("LLM_MODEL", "")
        ).strip()
        raw_thinking = (
            llm_thinking
            if llm_thinking is not None
            else os.getenv("LLM_THINKING", "disabled")
        ).strip().lower()

        if resolved_llm_key in LLM_PLACEHOLDER_KEYS:
            raise ValueError(
                "未检测到有效的 LLM_API_KEY。请在项目根目录的 .env 文件中配置大模型密钥：\n"
                "LLM_API_KEY=你的大模型API_Key"
            )
        if not resolved_model:
            raise ValueError(
                "未检测到有效的 LLM_MODEL。请在项目根目录的 .env 文件中配置模型名称（例如 deepseek-v4-pro / deepseek-chat）：\n"
                "LLM_MODEL=你的模型名称"
            )

        self._llm_api_key = resolved_llm_key
        self.base_url = resolved_base_url or None
        self.model = resolved_model
        self.thinking_mode = (
            "enabled"
            if raw_thinking in {"enabled", "true", "1", "on", "yes"}
            else "disabled"
        )
        self.system_prompt = system_prompt
        # max_iterations 保持不超过 8，防止过多轮次拖慢响应
        self.max_iterations = min(8, max(1, max_iterations))

        # 初始化 OpenAI 兼容异步客户端
        client_kwargs: dict[str, Any] = {
            "api_key": self._llm_api_key,
            "timeout": 120.0,
        }
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        self._llm_client = AsyncOpenAI(**client_kwargs)

        # 初始化或复用高德 MCP 客户端
        self._mcp_client = mcp_client if mcp_client is not None else AmapMCPClient()
        self._entered_mcp_client = False
        self._in_context = False

        # 缓存从高德 MCP 动态获取并转换后的工具列表
        self._mcp_tools: list[dict[str, Any]] = []
        self._openai_tools: list[dict[str, Any]] = []

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        """返回已转换为 OpenAI Function Calling 格式的工具定义列表。"""
        return list(self._openai_tools)

    async def __aenter__(self) -> TripAgent:
        """进入异步上下文：建立高德 MCP 长连接，并在启动时自动加载与转换全部工具。"""
        can_enter = hasattr(self._mcp_client, "__aenter__") and not getattr(
            self._mcp_client, "is_connected", False
        )
        if can_enter:
            await self._mcp_client.__aenter__()
            self._entered_mcp_client = True
        self._in_context = True
        try:
            await self.initialize()
        except Exception:
            self._in_context = False
            if self._entered_mcp_client:
                self._entered_mcp_client = False
                await self._mcp_client.__aexit__(None, None, None)
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """退出异步上下文，安全关闭高德 MCP 连接。"""
        self._in_context = False
        if self._entered_mcp_client:
            self._entered_mcp_client = False
            await self._mcp_client.__aexit__(exc_type, exc_val, exc_tb)

    async def list_available_models(self) -> list[str]:
        """查询当前大模型接口支持的可用模型 ID 列表（用于模型名填错时辅助提示）。"""
        try:
            models_page = await self._llm_client.models.list()
            return [
                str(m.id)
                for m in getattr(models_page, "data", [])
                if getattr(m, "id", None)
            ]
        except Exception:
            return []

    async def initialize(self) -> list[dict[str, Any]]:
        """调用高德 MCP `list_tools()`，并将全部工具自动转换成 OpenAI `tools` 格式。"""
        raw_tools = await self._mcp_client.list_tools()
        self._mcp_tools = raw_tools
        self._openai_tools = [
            self._mcp_tool_to_openai_tool(tool) for tool in raw_tools
        ]
        return self.openai_tools

    @staticmethod
    def _mcp_tool_to_openai_tool(mcp_tool: dict[str, Any]) -> dict[str, Any]:
        """将单个高德 MCP 工具 Schema 自动转换为 OpenAI Function Calling 标准结构。"""
        raw_schema = mcp_tool.get("input_schema")
        if isinstance(raw_schema, dict) and raw_schema:
            parameters = copy.deepcopy(raw_schema)
        else:
            parameters = {"type": "object", "properties": {}}

        if "type" not in parameters:
            parameters["type"] = "object"
        if parameters.get("type") == "object" and "properties" not in parameters:
            parameters["properties"] = {}

        return {
            "type": "function",
            "function": {
                "name": str(mcp_tool["name"]),
                "description": str(mcp_tool.get("description") or "高德地图工具"),
                "parameters": parameters,
            },
        }

    def _sanitize_secrets(self, text: str) -> str:
        """脱敏辅助函数：确保异常信息、SSE 事件或日志中绝不泄露任何 API Key。"""
        if not text:
            return text
        sanitized = text
        amap_key = getattr(self._mcp_client, "_api_key", "")
        for secret in (self._llm_api_key, amap_key):
            if secret and len(secret) >= 6 and secret in sanitized:
                sanitized = sanitized.replace(secret, "****")
        return sanitized

    def _parse_arguments_preview(self, raw_arguments: str) -> dict[str, Any]:
        """安全解析工具参数用于 `tool_start` 事件展示（绝不抛出异常）。"""
        if not raw_arguments or not raw_arguments.strip():
            return {}
        try:
            loaded = json.loads(raw_arguments)
            if isinstance(loaded, dict):
                return loaded
            return {"_value": loaded}
        except Exception:
            return {"_raw": self._sanitize_secrets(raw_arguments[:200])}

    @staticmethod
    def _extract_amap_uri(text: str) -> str | None:
        """从文本中提取第一个 `amapuri://` 开头的专属地图跳转链接。"""
        if not text:
            return None
        match = AMAP_URI_PATTERN.search(text)
        return match.group(0) if match else None

    @staticmethod
    def _strip_amap_uris(text: str) -> str:
        """从最终行程 Markdown 中彻底过滤掉所有 `amapuri://` 原始长链接（保留二维码所需的独立字段）。"""
        if not text:
            return text

        def _replace_md_link(match: re.Match[str]) -> str:
            label = (match.group(1) or "").strip()
            if not label or "amapuri://" in label.lower():
                return "高德专属行程地图（请扫描页面左侧二维码打开）"
            return label

        cleaned = AMAP_MD_LINK_PATTERN.sub(_replace_md_link, text)
        cleaned = AMAP_CODE_URI_PATTERN.sub("", cleaned)
        cleaned = AMAP_ANGLE_URI_PATTERN.sub("", cleaned)
        cleaned = AMAP_URI_PATTERN.sub("", cleaned)

        # 清理因剥离链接后遗留的空标签行（如 `- 专属地图跳转链接：` 后面为空）
        cleaned_lines: list[str] = []
        empty_label_re = re.compile(
            r"^\s*[-*•]?\s*\*{0,2}(?:高德)?(?:专属)?(?:行程)?地图(?:跳转)?链接\*{0,2}\s*[：:]\s*$"
        )
        for line in cleaned.splitlines():
            if empty_label_re.match(line):
                continue
            cleaned_lines.append(line)

        result = "\n".join(cleaned_lines)
        result = re.sub(r"\n{3,}", "\n\n", result)
        return result

    @staticmethod
    def _should_hold_stream_buffer(buf: str) -> bool:
        """判断流式缓冲区末尾是否正处于未闭合的 `amapuri://` 链接片段中，若是则暂缓推送等待链接结束。"""
        if not buf:
            return False
        lower_tail = buf[-160:].lower()
        # 情况 1：缓冲区中已出现 amapuri:// 且尚未遇到空白或闭合符号
        idx = lower_tail.rfind("amapuri://")
        if idx != -1:
            after = lower_tail[idx:]
            if not re.search(r"[\s\"'`<>)\]]", after):
                return True
        # 情况 2：末尾正在拼写 `amapuri://` 的前缀（如 `amap`、`amapuri:`）或 Markdown 链接前缀
        prefix_target = "amapuri://"
        for k in range(1, len(prefix_target)):
            if lower_tail.endswith(prefix_target[:k]):
                return True
        return False

    async def _emit_event(
        self,
        on_event: EventCallback | None,
        payload: dict[str, Any],
    ) -> None:
        """触发同步或异步事件回调。"""
        if on_event is None:
            return
        maybe_coro = on_event(payload)
        if inspect.isawaitable(maybe_coro):
            await maybe_coro

    def _build_thinking_extra_body(self) -> dict[str, Any]:
        """构造 DeepSeek / OpenAI 兼容接口的思考模式开关参数。"""
        return {"thinking": {"type": self.thinking_mode}}

    async def _call_llm_round(
        self,
        messages: list[dict[str, Any]],
        round_idx: int,
        include_tools: bool,
        on_event: EventCallback | None,
    ) -> tuple[str, str | None, list[_StreamedToolCall], bool, float]:
        """调用单轮大模型（启用流式返回），实时推送回答片段并汇总 `reasoning_content` 与 `tool_calls`。

        Returns:
            tuple:
                - content_text (str): 模型输出的正文文本
                - reasoning_text (str | None): 思考链文本（`thinking=enabled` 时必回传历史消息）
                - tool_calls (list[_StreamedToolCall]): 模型请求调用的工具列表
                - emitted_delta (bool): 本轮是否已向前端推送过 `answer_delta`
                - duration_sec (float): 本轮大模型思考与生成耗时（秒）
        """
        t0 = time.perf_counter()
        req_kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
            "extra_body": self._build_thinking_extra_body(),
        }
        if include_tools:
            req_kwargs["tools"] = self._openai_tools
            req_kwargs["tool_choice"] = "auto"

        response = await self._llm_client.chat.completions.create(**req_kwargs)

        content_chunks: list[str] = []
        reasoning_chunks: list[str] = []
        has_reasoning_field = False
        tool_calls_acc: dict[int, dict[str, str]] = {}
        emitted_delta = False
        pending_stream_buf = ""

        if hasattr(response, "__aiter__"):
            async for chunk in response:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                delta = getattr(choices[0], "delta", None)
                if delta is None:
                    continue

                # 1) 收集深度思考内容 reasoning_content（开启 thinking 时多轮工具调用必须原样回传）
                rc = getattr(delta, "reasoning_content", None)
                if rc is not None:
                    has_reasoning_field = True
                    if isinstance(rc, str) and rc:
                        reasoning_chunks.append(rc)

                # 2) 收集流式分片 tool_calls
                delta_tcs = getattr(delta, "tool_calls", None)
                if delta_tcs:
                    for tc_delta in delta_tcs:
                        idx = getattr(tc_delta, "index", 0) or 0
                        if idx not in tool_calls_acc:
                            tool_calls_acc[idx] = {
                                "id": "",
                                "name": "",
                                "arguments": "",
                            }
                        tc_id = getattr(tc_delta, "id", None)
                        if tc_id:
                            tool_calls_acc[idx]["id"] = str(tc_id)
                        fn = getattr(tc_delta, "function", None)
                        if fn is not None:
                            fn_name = getattr(fn, "name", None)
                            if fn_name:
                                if not tool_calls_acc[idx]["name"]:
                                    tool_calls_acc[idx]["name"] = str(fn_name)
                                elif str(fn_name) != tool_calls_acc[idx]["name"]:
                                    tool_calls_acc[idx]["name"] += str(fn_name)
                            fn_args = getattr(fn, "arguments", None)
                            if fn_args:
                                tool_calls_acc[idx]["arguments"] += str(fn_args)

                # 3) 收集正文内容，过滤掉任何 amapuri:// 链接后通过 SSE 逐字推送给前端
                piece = getattr(delta, "content", None)
                if isinstance(piece, str) and piece:
                    safe_piece = self._sanitize_secrets(piece)
                    content_chunks.append(safe_piece)
                    if not tool_calls_acc:
                        pending_stream_buf += safe_piece
                        if not self._should_hold_stream_buffer(pending_stream_buf):
                            clean_chunk = self._strip_amap_uris(pending_stream_buf)
                            pending_stream_buf = ""
                            if clean_chunk:
                                emitted_delta = True
                                await self._emit_event(
                                    on_event,
                                    {
                                        "type": "answer_delta",
                                        "round": round_idx,
                                        "delta": clean_chunk,
                                    },
                                )

            # 流结束时将剩余缓冲过滤后刷出
            if pending_stream_buf and not tool_calls_acc:
                clean_tail = self._strip_amap_uris(pending_stream_buf)
                pending_stream_buf = ""
                if clean_tail:
                    emitted_delta = True
                    await self._emit_event(
                        on_event,
                        {
                            "type": "answer_delta",
                            "round": round_idx,
                            "delta": clean_tail,
                        },
                    )

            parsed_tool_calls = [
                _StreamedToolCall(
                    id=tool_calls_acc[i]["id"] or f"call_{round_idx}_{i}",
                    name=tool_calls_acc[i]["name"],
                    arguments=tool_calls_acc[i]["arguments"] or "{}",
                )
                for i in sorted(tool_calls_acc.keys())
                if tool_calls_acc[i]["name"]
            ]
        else:
            # 兼容单元测试中直接返回非流式对象的 Mock
            msg = response.choices[0].message
            raw_content = self._sanitize_secrets(getattr(msg, "content", "") or "")
            if raw_content:
                content_chunks.append(raw_content)
            rc = getattr(msg, "reasoning_content", None)
            if rc is not None:
                has_reasoning_field = True
                if isinstance(rc, str) and rc:
                    reasoning_chunks.append(rc)
            raw_tcs = getattr(msg, "tool_calls", None) or []
            parsed_tool_calls = [
                _StreamedToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=tc.function.arguments or "{}",
                )
                for tc in raw_tcs
            ]
            if not parsed_tool_calls and raw_content:
                clean_mock = self._strip_amap_uris(raw_content)
                if clean_mock:
                    emitted_delta = True
                    await self._emit_event(
                        on_event,
                        {
                            "type": "answer_delta",
                            "round": round_idx,
                            "delta": clean_mock,
                        },
                    )

        duration_sec = time.perf_counter() - t0
        content_text = "".join(content_chunks)

        # 当开启 thinking 模式或服务端返回了 reasoning_content 字段时，确保保留完整字符串（哪怕为空串）供历史消息原样回传
        reasoning_text: str | None = None
        if self.thinking_mode == "enabled" or has_reasoning_field or reasoning_chunks:
            reasoning_text = "".join(reasoning_chunks)

        return (
            content_text,
            reasoning_text,
            parsed_tool_calls,
            emitted_delta,
            duration_sec,
        )

    def _summarize_tool_result(
        self,
        tool_name: str,
        result: dict[str, Any],
        max_len: int = 160,
    ) -> str:
        """从高德 MCP 工具返回结果中提炼简洁的中文摘要，便于终端打印与前端卡片展示。"""
        if result.get("is_error"):
            err_text = self._sanitize_secrets(str(result.get("text") or "未知工具错误"))
            single_line = " ".join(err_text.split())
            return f"调用返回错误：{single_line[:max_len]}"

        data = result.get("data")
        if isinstance(data, dict):
            # 1) 天气结果摘要
            forecasts = data.get("forecasts")
            if isinstance(forecasts, list) and forecasts:
                first = forecasts[0]
                casts = (
                    first.get("casts")
                    if isinstance(first, dict) and isinstance(first.get("casts"), list)
                    else forecasts
                )
                city = (
                    first.get("city")
                    if isinstance(first, dict) and first.get("city")
                    else data.get("city", "")
                )
                snippets: list[str] = []
                for day in casts[:2]:
                    if isinstance(day, dict):
                        snippets.append(
                            f"{day.get('date', '')} 白天{day.get('dayweather', '')}({day.get('daytemp', '?')}℃)"
                        )
                if snippets:
                    prefix = f"{city}天气：" if city else "天气预报："
                    return self._sanitize_secrets(prefix + "；".join(snippets))

            # 2) POI 搜索结果摘要
            pois = data.get("pois")
            if isinstance(pois, list):
                names = [
                    str(p.get("name"))
                    for p in pois[:4]
                    if isinstance(p, dict) and p.get("name")
                ]
                if names:
                    more = (
                        f" 等共 {len(pois)} 个地点"
                        if len(pois) > len(names)
                        else f"（共 {len(pois)} 个）"
                    )
                    return self._sanitize_secrets(f"找到：{', '.join(names)}{more}")
                return "未检索到匹配的 POI 地点（0 条）"

            # 3) 地理编码（地址转坐标）结果摘要
            results_geo = data.get("results") or data.get("geocodes")
            if (
                isinstance(results_geo, list)
                and results_geo
                and isinstance(results_geo[0], dict)
            ):
                loc = results_geo[0].get("location")
                if loc:
                    addr = (
                        results_geo[0].get("formatted_address")
                        or results_geo[0].get("city")
                        or ""
                    )
                    return self._sanitize_secrets(f"解析坐标成功：{addr} ({loc})".strip())

            # 4) POI 详情结果摘要
            if data.get("name") and data.get("location"):
                addr_str = data.get("address") or ""
                return self._sanitize_secrets(
                    f"详情：{data.get('name')} | 地址：{addr_str} | 坐标：{data.get('location')}"[
                        :max_len
                    ]
                )

            # 5) 路径规划（公交地铁 / 驾车 / 步行 / 骑行）结果摘要
            route_obj = (
                data.get("route") if isinstance(data.get("route"), dict) else data
            )
            transits = route_obj.get("transits")
            if isinstance(transits, list) and transits and isinstance(transits[0], dict):
                dur_min = round(int(transits[0].get("duration") or 0) / 60)
                walk_m = transits[0].get("walking_distance") or "?"
                return f"公共交通方案：预计约 {max(1, dur_min)} 分钟（含步行 {walk_m} 米），共 {len(transits)} 条路线"

            paths = route_obj.get("paths")
            if isinstance(paths, list) and paths and isinstance(paths[0], dict):
                dur_min = round(int(paths[0].get("duration") or 0) / 60)
                dist_m = int(paths[0].get("distance") or 0)
                dist_str = (
                    f"{dist_m / 1000:.1f} 公里" if dist_m >= 1000 else f"{dist_m} 米"
                )
                return f"路线测算完成：距离 {dist_str}，预计耗时约 {max(1, dur_min)} 分钟"

        # 6) 专属行程地图链接摘要
        raw_text = self._sanitize_secrets(str(result.get("text") or ""))
        if "amapuri://" in raw_text.lower():
            return "已生成高德专属个人行程地图协议链接（支持扫码一键打开）"

        compact = " ".join(raw_text.split())
        if not compact and data is not None:
            compact = self._sanitize_secrets(json.dumps(data, ensure_ascii=False))
        if not compact:
            return f"{tool_name} 调用完成（无文本内容）"
        if len(compact) > max_len:
            return f"{compact[:max_len]}..."
        return compact

    @asynccontextmanager
    async def _ensure_ready_session(self) -> AsyncIterator[None]:
        """确保在单次规划过程中复用高德 MCP 会话，且已完成工具列表自动转换。"""
        already_connected = self._in_context or getattr(
            self._mcp_client, "is_connected", False
        )
        if already_connected or not hasattr(self._mcp_client, "__aenter__"):
            if not self._openai_tools:
                await self.initialize()
            yield
            return

        async with self._mcp_client:
            if not self._openai_tools:
                await self.initialize()
            yield

    async def _execute_single_tool(
        self,
        step_index: int,
        round_index: int,
        tool_name: str,
        raw_arguments: str,
    ) -> tuple[str, dict[str, Any]]:
        """安全执行单个高德 MCP 工具调用，捕获一切异常并生成回传文本与 trace 记录。"""
        start_perf = time.perf_counter()
        parsed_args: dict[str, Any] = {}

        # 1. 解析大模型生成的 JSON 参数（若格式损坏则回传错误提示让模型自纠错）
        try:
            if raw_arguments and raw_arguments.strip():
                loaded = json.loads(raw_arguments)
                if isinstance(loaded, dict):
                    parsed_args = loaded
                else:
                    raise ValueError("工具参数必须是 JSON 对象（键值对字典）")
        except Exception as parse_exc:
            duration_sec = time.perf_counter() - start_perf
            err_msg = self._sanitize_secrets(
                f"工具 `{tool_name}` 参数 JSON 解析失败：{parse_exc}。请修正为合法 JSON 对象后重试。"
            )
            trace_item = {
                "step": step_index,
                "round": round_index,
                "tool_name": tool_name,
                "arguments": {"_raw": self._sanitize_secrets(raw_arguments[:200])},
                "status": "error",
                "is_error": True,
                "summary": err_msg,
                "duration_ms": round(duration_sec * 1000, 1),
                "duration_sec": round(duration_sec, 2),
            }
            return json.dumps({"error": err_msg}, ensure_ascii=False), trace_item

        # 2. 调用高德官方 MCP 工具（捕获网络波动、超时或参数错误，绝不影响同轮其他并行工具）
        try:
            mcp_result = await self._mcp_client.call_tool(tool_name, parsed_args)
            duration_sec = time.perf_counter() - start_perf
            is_error = bool(mcp_result.get("is_error", False))

            raw_output = mcp_result.get("text") or ""
            if not raw_output and mcp_result.get("data") is not None:
                raw_output = json.dumps(mcp_result["data"], ensure_ascii=False)
            raw_output = self._sanitize_secrets(raw_output)

            if len(raw_output) > MAX_TOOL_OUTPUT_CHARS:
                tool_feedback = (
                    f"{raw_output[:MAX_TOOL_OUTPUT_CHARS]}\n...(结果过长，已截断后续内容)"
                )
            else:
                tool_feedback = raw_output or "工具调用成功，返回内容为空。"

            if is_error:
                tool_feedback = f"工具 `{tool_name}` 返回错误：{tool_feedback}"

            summary = self._summarize_tool_result(tool_name, mcp_result)
            trace_item = {
                "step": step_index,
                "round": round_index,
                "tool_name": tool_name,
                "arguments": parsed_args,
                "status": "error" if is_error else "success",
                "is_error": is_error,
                "summary": summary,
                "duration_ms": round(duration_sec * 1000, 1),
                "duration_sec": round(duration_sec, 2),
            }
            return tool_feedback, trace_item

        except Exception as call_exc:
            duration_sec = time.perf_counter() - start_perf
            safe_err = self._sanitize_secrets(f"{type(call_exc).__name__}: {call_exc}")
            err_feedback = (
                f"调用高德 MCP 工具 `{tool_name}` 时发生异常：{safe_err}。"
                "请检查参数是否符合工具要求，或尝试换用其他工具继续完成规划。"
            )
            trace_item = {
                "step": step_index,
                "round": round_index,
                "tool_name": tool_name,
                "arguments": parsed_args,
                "status": "error",
                "is_error": True,
                "summary": f"调用异常：{safe_err[:140]}",
                "duration_ms": round(duration_sec * 1000, 1),
                "duration_sec": round(duration_sec, 2),
            }
            return json.dumps({"error": err_feedback}, ensure_ascii=False), trace_item

    async def run(
        self,
        user_query: str,
        on_tool_call: Callable[[dict[str, Any]], None] | None = None,
        on_round_start: Callable[[int, int], None] | None = None,
        on_event: EventCallback | None = None,
    ) -> dict[str, Any]:
        """执行 ReAct 循环（同轮多工具并行执行 + 最终答案逐字流式输出），完成出行规划。

        Returns:
            dict:
                - answer (str): 大模型最终生成的完整行程文本（Markdown）
                - trace (list[dict]): 每一次高德 MCP 工具调用记录
                - rounds_used (int): 实际经过的大模型调用轮数
                - total_tool_calls (int): 累计调用高德 MCP 工具总次数
                - total_duration_sec (float): 整体规划总耗时（秒）
                - llm_duration_sec (float): 模型思考与生成总耗时（秒）
                - tool_duration_sec (float): 高德工具执行总耗时（秒）
                - thinking_mode (str): 当前思考模式（`disabled` 或 `enabled`）
                - amap_uri (str | None): 识别到的 `amapuri://` 专属地图链接
        """
        if not user_query or not user_query.strip():
            err_msg = "出行需求不能为空，请输入您的出发地、时间或游玩偏好。"
            await self._emit_event(on_event, {"type": "error", "message": err_msg})
            raise ValueError(err_msg)

        overall_start = time.perf_counter()
        llm_duration_total = 0.0
        tool_duration_total = 0.0
        trace: list[dict[str, Any]] = []
        step_counter = 0
        latest_tool_amap_uri: str | None = None

        try:
            async with self._ensure_ready_session():
                # 每次请求动态获取当前北京时间与本周六/周日精确日期并注入系统提示词
                runtime_system_prompt = (
                    f"{build_beijing_date_prompt_block()}\n{self.system_prompt}"
                )
                messages: list[dict[str, Any]] = [
                    {"role": "system", "content": runtime_system_prompt},
                    {"role": "user", "content": user_query.strip()},
                ]

                for round_idx in range(1, self.max_iterations + 1):
                    if on_round_start is not None:
                        on_round_start(round_idx, self.max_iterations)
                    await self._emit_event(
                        on_event,
                        {
                            "type": "round_start",
                            "round": round_idx,
                            "max_rounds": self.max_iterations,
                        },
                    )

                    (
                        content_text,
                        reasoning_text,
                        tool_calls,
                        emitted_delta,
                        llm_round_sec,
                    ) = await self._call_llm_round(
                        messages=messages,
                        round_idx=round_idx,
                        include_tools=True,
                        on_event=on_event,
                    )
                    llm_duration_total += llm_round_sec

                    # 若模型不再请求任何工具调用，说明最后一轮流式生成已完成，直接汇总收尾
                    if not tool_calls:
                        return await self._finalize_result(
                            final_answer=content_text.strip(),
                            trace=trace,
                            rounds_used=round_idx,
                            overall_start=overall_start,
                            llm_duration_total=llm_duration_total,
                            tool_duration_total=tool_duration_total,
                            fallback_amap_uri=latest_tool_amap_uri,
                            on_event=on_event,
                        )

                    # 若本轮是工具调用轮但模型先输出了过渡短句，通知前端清空右栏临时文本
                    if emitted_delta:
                        await self._emit_event(
                            on_event,
                            {"type": "answer_reset", "round": round_idx},
                        )

                    # 将本轮模型发起的 tool_calls 消息追加到对话历史
                    assistant_history_item: dict[str, Any] = {
                        "role": "assistant",
                        "content": content_text or "",
                        "tool_calls": [
                            {
                                "id": tc.id,
                                "type": "function",
                                "function": {
                                    "name": tc.name,
                                    "arguments": tc.arguments or "{}",
                                },
                            }
                            for tc in tool_calls
                        ],
                    }
                    # 开启思考模式并携带 tools 时，DeepSeek 强制要求原样传回 reasoning_content，否则报 400
                    if reasoning_text is not None:
                        assistant_history_item["reasoning_content"] = reasoning_text

                    messages.append(assistant_history_item)

                    # 预先按原顺序分配 step 编号，并用 asyncio.gather 并行执行本轮所有工具调用
                    # 使用信号量控制瞬时并发不超过 3（匹配高德个人开发者 Key 的 3 QPS 配额，避免触发限流导致 30s 超时重试）
                    base_step = step_counter
                    step_counter += len(tool_calls)
                    tool_batch_start = time.perf_counter()
                    amap_qps_sem = asyncio.Semaphore(3)

                    async def _run_parallel_tool(
                        batch_offset: int,
                        assigned_step: int,
                        tc_obj: _StreamedToolCall,
                    ) -> tuple[str, dict[str, Any]]:
                        nonlocal latest_tool_amap_uri
                        t_name = tc_obj.name
                        raw_args = tc_obj.arguments or "{}"
                        preview_args = self._parse_arguments_preview(raw_args)

                        await self._emit_event(
                            on_event,
                            {
                                "type": "tool_start",
                                "step": assigned_step,
                                "round": round_idx,
                                "tool_call_id": tc_obj.id,
                                "tool_name": t_name,
                                "arguments": preview_args,
                            },
                        )

                        if batch_offset > 0:
                            await asyncio.sleep(batch_offset * 0.12)

                        async with amap_qps_sem:
                            feedback, t_item = await self._execute_single_tool(
                                step_index=assigned_step,
                                round_index=round_idx,
                                tool_name=t_name,
                                raw_arguments=raw_args,
                            )

                        if not t_item["is_error"]:
                            extracted_uri = self._extract_amap_uri(feedback)
                            if extracted_uri:
                                latest_tool_amap_uri = extracted_uri

                        if on_tool_call is not None:
                            on_tool_call(t_item)

                        await self._emit_event(
                            on_event,
                            {
                                "type": "tool_end",
                                "step": assigned_step,
                                "round": round_idx,
                                "tool_call_id": tc_obj.id,
                                "tool_name": t_name,
                                "arguments": t_item["arguments"],
                                "duration_sec": t_item["duration_sec"],
                                "duration_ms": t_item["duration_ms"],
                                "summary": t_item["summary"],
                                "success": not t_item["is_error"],
                                "is_error": t_item["is_error"],
                            },
                        )
                        return feedback, t_item

                    parallel_results = await asyncio.gather(
                        *(
                            _run_parallel_tool(idx, base_step + idx + 1, tc)
                            for idx, tc in enumerate(tool_calls)
                        ),
                        return_exceptions=True,
                    )
                    tool_duration_total += time.perf_counter() - tool_batch_start

                    # 严格按照原 tool_calls 顺序将结果写入 trace 与 messages（保证 tool_call_id 一一对应）
                    for idx, (tc, item) in enumerate(zip(tool_calls, parallel_results)):
                        assigned_step = base_step + idx + 1
                        if isinstance(item, BaseException):
                            safe_err = self._sanitize_secrets(
                                f"{type(item).__name__}: {item}"
                            )
                            fallback_feedback = json.dumps(
                                {"error": f"工具 `{tc.name}` 执行异常：{safe_err}"},
                                ensure_ascii=False,
                            )
                            fallback_trace = {
                                "step": assigned_step,
                                "round": round_idx,
                                "tool_name": tc.name,
                                "arguments": self._parse_arguments_preview(
                                    tc.arguments or "{}"
                                ),
                                "status": "error",
                                "is_error": True,
                                "summary": f"并行执行异常：{safe_err[:140]}",
                                "duration_ms": 0.0,
                                "duration_sec": 0.0,
                            }
                            trace.append(fallback_trace)
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": fallback_feedback,
                                }
                            )
                        else:
                            tool_feedback, trace_item = item
                            trace.append(trace_item)
                            messages.append(
                                {
                                    "role": "tool",
                                    "tool_call_id": tc.id,
                                    "content": tool_feedback,
                                }
                            )

                # 若达到最大循环轮数（8 轮）仍未结束，强制请求模型流式汇总最终行程方案
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"已达到最大工具调用轮数上限（{self.max_iterations} 轮）。"
                            "请勿再请求工具，立即基于目前已获取的天气、候选景点与交通耗时信息，"
                            "输出完整的「晴天主方案 + 雨天备选」时间轴行程与预算估算。"
                        ),
                    }
                )
                summary_round = self.max_iterations + 1
                (
                    final_content,
                    _rc,
                    _tcs,
                    _emitted,
                    final_llm_sec,
                ) = await self._call_llm_round(
                    messages=messages,
                    round_idx=summary_round,
                    include_tools=False,
                    on_event=on_event,
                )
                llm_duration_total += final_llm_sec
                return await self._finalize_result(
                    final_answer=final_content.strip(),
                    trace=trace,
                    rounds_used=summary_round,
                    overall_start=overall_start,
                    llm_duration_total=llm_duration_total,
                    tool_duration_total=tool_duration_total,
                    fallback_amap_uri=latest_tool_amap_uri,
                    on_event=on_event,
                )

        except Exception as exc:
            safe_err_msg = self._sanitize_secrets(f"{type(exc).__name__}: {exc}")
            logger.error("[TripAgent 规划异常] %s", safe_err_msg)
            await self._emit_event(
                on_event,
                {
                    "type": "error",
                    "message": f"行程规划过程中发生错误：{safe_err_msg}",
                },
            )
            raise

    async def _finalize_result(
        self,
        final_answer: str,
        trace: list[dict[str, Any]],
        rounds_used: int,
        overall_start: float,
        llm_duration_total: float,
        tool_duration_total: float,
        fallback_amap_uri: str | None,
        on_event: EventCallback | None,
    ) -> dict[str, Any]:
        """整理最终输出、过滤正文中的 amapuri:// 原始链接、打印耗时统计日志，并发送 `final` 事件。"""
        raw_sanitized = self._sanitize_secrets(final_answer)
        # 先提取专属地图链接供二维码卡片使用，再从正文中彻底移除所有 amapuri:// 原始链接
        amap_uri = fallback_amap_uri or self._extract_amap_uri(raw_sanitized)
        cleaned_answer = self._strip_amap_uris(raw_sanitized).strip()

        total_sec = round(time.perf_counter() - overall_start, 2)
        llm_sec = round(llm_duration_total, 2)
        tool_sec = round(tool_duration_total, 2)
        tool_count = len(trace)

        logger.info(
            "规划完成 | 总耗时: %.2fs | 模型轮数: %d 轮 | 工具调用: %d 次 | 模型思考/生成耗时: %.2fs | 工具总耗时: %.2fs | LLM_THINKING=%s",
            total_sec,
            rounds_used,
            tool_count,
            llm_sec,
            tool_sec,
            self.thinking_mode,
        )

        result_payload = {
            "answer": cleaned_answer,
            "trace": trace,
            "rounds_used": rounds_used,
            "total_tool_calls": tool_count,
            "total_duration_sec": total_sec,
            "llm_duration_sec": llm_sec,
            "tool_duration_sec": tool_sec,
            "thinking_mode": self.thinking_mode,
            "amap_uri": amap_uri,
        }
        await self._emit_event(
            on_event,
            {
                "type": "final",
                **result_payload,
            },
        )
        return result_payload

    async def stream_events(self, user_query: str) -> AsyncIterator[dict[str, Any]]:
        """异步生成器接口：流式逐条产出 `round_start` / `tool_start` / `tool_end` / `answer_delta` / `final` / `error` 事件。"""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _producer() -> None:
            try:
                await self.run(user_query, on_event=queue.put)
            except Exception:
                pass
            finally:
                await queue.put(None)

        producer_task = asyncio.create_task(_producer())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
        finally:
            if not producer_task.done():
                producer_task.cancel()
                try:
                    await producer_task
                except asyncio.CancelledError:
                    pass

    # 提供语义化别名，方便外部调用 `await agent.plan(...)` 或 `await agent.run(...)`
    plan = run
