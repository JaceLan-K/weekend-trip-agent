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
import math
import os
from pathlib import Path
import re
import time
import traceback
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable

import anyio
from dotenv import dotenv_values, load_dotenv
import httpx
from openai import AsyncOpenAI

try:
    import httpx2 as _httpx2  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    _httpx2 = None  # type: ignore[assignment]

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[assignment,misc]
    ZoneInfoNotFoundError = Exception  # type: ignore[assignment,misc]

from backend.amap_mcp_client import AmapMCPClient
from backend.limits import (
    MAX_ORIGINAL_QUERY_LENGTH,
    MAX_PREVIOUS_PLAN_LENGTH,
    MAX_PREVIOUS_VERIFIED_PLACES_COUNT,
    MAX_SINGLE_PLACE_NAME_LENGTH,
)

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

JS_MAP_PLACEHOLDER_KEYS = {
    "",
    "your_amap_js_key_here",
    "your_amap_js_api_key_here",
    "your_api_key_here",
}

PROJECT_ROOT_DIR = Path(__file__).resolve().parent.parent
DOTENV_PATH = PROJECT_ROOT_DIR / ".env"

# 进程级高德 MCP 工具列表缓存（首次拉取转换后全局复用，避免每次请求重复调用 list_tools）
_CACHED_MCP_TOOLS: list[dict[str, Any]] | None = None
_CACHED_OPENAI_TOOLS: list[dict[str, Any]] | None = None
_TOOLS_CACHE_LOCK = asyncio.Lock()

# 进程级高德 MCP 热连接槽位（空闲时跨请求复用已握手的会话与底层 TLS 连接池，大幅降低首轮握手延迟）
_WARM_POOL_LOCK = asyncio.Lock()
_WARM_MCP_CLIENT: AmapMCPClient | None = None
_WARM_HOLDER_TASK: asyncio.Task[None] | None = None
_WARM_STOP_EVENT: asyncio.Event | None = None
_WARM_API_KEY: str = ""
_WARM_CHECKED_OUT: bool = False

# 最多允许的工具调用轮数（第 3 轮工具返回后强制不再提供 tools 直接生成最终行程）
MAX_TOOL_ROUNDS = 3

# 进程级高德工具并发信号量（跨请求共享，匹配高德个人开发者 Key 的 3 QPS 配额）
_AMAP_QPS_SEM = asyncio.Semaphore(3)


async def close_warm_mcp_session() -> None:
    """服务关闭时安全释放进程级预热的高德 MCP 会话。"""
    global _WARM_MCP_CLIENT, _WARM_HOLDER_TASK, _WARM_STOP_EVENT, _WARM_API_KEY, _WARM_CHECKED_OUT
    async with _WARM_POOL_LOCK:
        stop_evt = _WARM_STOP_EVENT
        holder_task = _WARM_HOLDER_TASK
        _WARM_MCP_CLIENT = None
        _WARM_HOLDER_TASK = None
        _WARM_STOP_EVENT = None
        _WARM_API_KEY = ""
        _WARM_CHECKED_OUT = False

    if stop_evt is not None:
        stop_evt.set()
    if holder_task is not None:
        try:
            await asyncio.wait_for(holder_task, timeout=3.0)
        except BaseException:
            if not holder_task.done():
                holder_task.cancel()


def is_amap_js_key_configured() -> bool:
    """检查当前 `.env` 是否配置了有效的 `AMAP_JS_KEY`（未配置或被注释时返回 False）。"""
    try:
        if DOTENV_PATH.is_file():
            vals = dotenv_values(DOTENV_PATH)
            val = (vals.get("AMAP_JS_KEY") or "").strip()
        else:
            val = os.getenv("AMAP_JS_KEY", "").strip()
        return val not in JS_MAP_PLACEHOLDER_KEYS
    except Exception:
        return False


def unpack_exception_causes(exc: BaseException) -> list[BaseException]:
    """递归拆出 ExceptionGroup / BaseExceptionGroup 中的所有真实叶子子异常。"""
    sub_excs = getattr(exc, "exceptions", None)
    if sub_excs and isinstance(sub_excs, (list, tuple)):
        leaves: list[BaseException] = []
        for sub in sub_excs:
            leaves.extend(unpack_exception_causes(sub))
        return leaves
    return [exc]


def format_unpacked_exception_summary(exc: BaseException) -> str:
    """将异常（含 ExceptionGroup 子异常）拼接为清晰的单行技术摘要，供后端日志排查。"""
    leaves = unpack_exception_causes(exc)
    parts = [f"{type(item).__name__}: {item}" for item in leaves]
    return " | ".join(parts)


def is_recoverable_mcp_disconnect(exc: BaseException) -> bool:
    """按异常类型与错误信息判断是否属于高德 MCP 连接断开（不依赖滞后的 `is_connected` 属性）。"""
    recoverable_types: list[type[BaseException]] = [
        httpx.ConnectError,
        httpx.RemoteProtocolError,
        httpx.ReadError,
        httpx.WriteError,
        anyio.ClosedResourceError,
        anyio.BrokenResourceError,
        anyio.EndOfStream,
    ]
    if _httpx2 is not None:
        for attr_name in (
            "ConnectError",
            "RemoteProtocolError",
            "ReadError",
            "WriteError",
        ):
            cls = getattr(_httpx2, attr_name, None)
            if isinstance(cls, type):
                recoverable_types.append(cls)
    recoverable_tuple = tuple(recoverable_types)

    candidates: list[BaseException] = []
    for leaf in unpack_exception_causes(exc):
        candidates.append(leaf)
        if leaf.__cause__ is not None:
            candidates.append(leaf.__cause__)
        if leaf.__context__ is not None:
            candidates.append(leaf.__context__)

    disconnect_markers = (
        "connection closed",
        "session terminated",
        "session not found",
        "broken pipe",
    )
    for item in candidates:
        if isinstance(item, recoverable_tuple):
            return True
        cls_name = type(item).__name__.lower()
        if cls_name in {"connecterror", "closedresourceerror", "brokenresourceerror"}:
            return True
        msg_low = str(item).lower()
        if any(marker in msg_low for marker in disconnect_markers):
            return True
    return False


def format_friendly_user_error(exc: BaseException) -> str:
    """将底层异常转换为面向前端用户的简短友好中文提示（不暴露堆栈、ExceptionGroup 或任何 Key）。"""
    leaves = unpack_exception_causes(exc)
    for item in leaves:
        name = type(item).__name__
        msg = str(item)
        low = f"{name} {msg}".lower()

        if isinstance(item, ValueError) and any(
            kw in msg for kw in ("未检测到有效", "出行需求", "不能为空")
        ):
            return msg.splitlines()[0].strip()
        if "authenticationerror" in low or "invalid_api_key" in low or " 401" in low:
            return "服务密钥认证失败，请检查服务端 .env 中的高德或大模型配置。"
        if (
            "ratelimit" in low
            or " 429" in low
            or "insufficient_quota" in low
            or "insufficient balance" in low
        ):
            return "服务请求过于频繁或大模型账户余额不足，请稍后再试。"
        if "model not exist" in low or "model_not_found" in low:
            return "所配置的大模型名称不可用，请检查服务端 .env 中的 LLM_MODEL。"
        if any(
            kw in low
            for kw in (
                "connecterror",
                "connecttimeout",
                "readtimeout",
                "timeout",
                "apiconnectionerror",
                "remoteprotocolerror",
                "connection closed",
                "network",
            )
        ):
            return "连接高德地图或大模型服务时网络波动超时，请稍后点击「开始规划」重试。"

    return "行程规划服务暂时遇到网络波动，请稍后点击「开始规划」重试。"

# 单次工具返回给大模型的最大字符数，避免极端情况下撑爆上下文窗口
MAX_TOOL_OUTPUT_CHARS = 12000

# 匹配高德专属地图 / 客户端跳转 URI（amapuri://...）
AMAP_URI_PATTERN = re.compile(r"amapuri://[^\s\"'`<>)\]]+", re.IGNORECASE)
AMAP_MD_LINK_PATTERN = re.compile(
    r"\[([^\]]*)\]\(\s*amapuri://[^\s)]*\s*\)", re.IGNORECASE
)
AMAP_CODE_URI_PATTERN = re.compile(r"`\s*amapuri://[^`]*`", re.IGNORECASE)
AMAP_ANGLE_URI_PATTERN = re.compile(r"<\s*amapuri://[^>]*>", re.IGNORECASE)

# ================= 行程地点程序化核验辅助常量与函数 =================
_PAREN_CONTENT_RE = re.compile(r"（[^）]*）|\([^)]*\)|【[^】]*】|\[[^\]]*\]")
_CLEAN_PUNCT_RE = re.compile(
    r"[\s·•\-–—~～_/／、:：,，.。;；!！?？|｜→➔➜\"'“”‘’`~@#￥%…&*+=<>《》「」『』]+"
)
_LEADING_EMOJI_OR_DECOR_RE = re.compile(r"^[^\u4e00-\u9fa5A-Za-z0-9]+")
_GATE_SUFFIX_RE = re.compile(
    r"(?:东南门|东北门|西南门|西北门|东宫门|南大门|北大门|东门|西门|南门|北门|正门|景区入口|入口|游客中心)$"
)
_CITY_PREFIX_RE = re.compile(
    r"^(?:北京市|北京|杭州市|杭州|浙江省|上海市|上海|广州市|广州|广东省|深圳市|深圳|成都市|成都|南京市|南京|武汉市|武汉|西安市|西安|重庆市|重庆|苏州市|苏州|天津市|天津)"
)
_SCENIC_TAIL_RE = re.compile(
    r"(?:国家森林公园|风景名胜区|旅游风景区|风景区|旅游区|景区|历史文化街区|历史街区)$"
)
# 仅在 ≥2 字专有名之后、公园/景区后缀之前剥离“国家/省级/市级”行政级别词（如“北京西山国家森林公园”->“北京西山森林公园”，不误伤“国家博物馆/国家植物园”）
_RANK_INFIX_RE = re.compile(
    r"(?<=[\u4e00-\u9fa5]{2})(?:国家级|国家|省级|市级)"
    r"(?=森林公园|湿地公园|地质公园|考古遗址公园|郊野公园|公园|风景名胜区|风景区|旅游度假区|度假区|旅游区|景区)"
)
_MAIN_BRANCH_TAIL_RE = re.compile(
    r"(?<=(?:博物院|博物馆|美术馆|科技馆|图书馆|纪念馆))(?:总馆|本馆)$"
)
_NATURAL_GEO_TAIL_RE = re.compile(r"(?:湖|山|江|河|溪|海|湾|岛|滩)$")
_STANDALONE_FACILITY_TAIL_RE = re.compile(
    r"(?:博物院|博物馆|美术馆|科技馆|天文馆|纪念馆|展览馆|文化馆|图书馆|少年宫"
    r"|野生动物世界|野生动物园|动物园|植物园|极地海洋公园|海洋馆|水族馆"
    r"|主题乐园|儿童乐园|游乐园|大剧院|音乐厅)(?:总馆|本馆|新馆|分馆|馆区|[东西南北]馆)?$"
)
_TWO_CHAR_SCENIC_WRAPPER_RE = re.compile(
    r"^(?:国家森林公园|森林公园|国家湿地公园|湿地公园|遗址公园|公园"
    r"|风景名胜区|旅游风景区|风景区|旅游区|景区|旅游度假区|度假区"
    r"|古镇|古城|历史文化街区|历史街区|博物院)$"
)
_PURE_ADMIN_RE = re.compile(
    r"^(?![\u4e00-\u9fa5]+(?:风景名胜区|风景区|旅游区|景区|度假区|历史街区|街区|保护区|游览区|园区|馆区)$)"
    r"[\u4e00-\u9fa5]{1,4}(?:省|市|区|县)$"
)

_PLACE_CLAUSE_SPLIT_RE = re.compile(
    r"[，。；：！？、,.;:!?\s|｜/／+＋()（）【】\[\]「」『』《》“”\"'*#—–\-→➔➜]+"
    r"|(?:或者去|或者到|或是去|也可以去|也可去|还可以去|还可去|顺便去|顺便逛|顺道去|顺路去|顺路逛"
    r"|带孩子去|带娃去|前往|抵达|到达|游览|参观|打卡|途经|经过|离开|返回|位于|靠近|毗邻"
    r"|移步至|移步|来到|走进|转场至|转场|直奔"
    r"|改去|换去|换成|换为|换到|推荐去|建议去|可去|再去|先去|后去|或者|或是|以及"
    r"|驾车|打车|自驾|步行|骑行|乘车|坐地铁|乘坐|换乘|相距|距离|集合出发|出发)"
)
_LEADING_PREP_TIME_RE = re.compile(
    r"^(?:第一站|第二站|第三站|第四站|第五站|晴天主方案|雨天备选方案|主方案|备选方案|备选"
    r"|如果下雨|若下雨|如遇下雨|遇雨|下雨天|雨天|晴天"
    r"|上午|中午|下午|傍晚|晚上|早晨|早上|全天|夜间|随后|接着|然后|之后|首先|最后"
    r"|市内|市区|郊区|也可以|还可以|也可|还可|不妨|选择|推荐|改为|改到|前往|游览|参观|再|先|后|从|由|在|去|到|至|往|逛)+"
)
_VENUE_SUFFIX_EXTRACT_RE = re.compile(
    r"^([\u4e00-\u9fa5A-Za-z0-9]{2,14}?"
    r"(?:国家森林公园|国家湿地公园|国家考古遗址公园|国家地质公园|森林公园|湿地公园|遗址公园|地质公园|郊野公园"
    r"|野生动物世界|野生动物园|动物园|植物园|极地海洋公园|海洋馆|水族馆"
    r"|自然博物院|自然博物馆|科技馆|博物院|博物馆|美术馆|天文馆|纪念馆|展览馆|文化馆|图书馆|少年宫"
    r"|主题乐园|儿童乐园|游乐园|风景名胜区|风景区|旅游度假区|度假区|旅游区|景区"
    r"|历史文化街区|历史街区|古镇|古城|公园|书院|大剧院|音乐厅|寺|庙|塔|阁)"
    r"(?:总馆|本馆|新馆|分馆|馆区)?)"
)
_NON_ATTRACTION_ADDRESS_RE = re.compile(
    r"(?:广场|地铁站|高铁站|火车站|汽车站|客运站|公交站|东站|西站|南站|北站|机场|停车场|大厦|写字楼)$"
    r"|(?:路|街|大道|巷|弄|胡同|广场)\s*\d+\s*号"
    r"|\d+\s*号(?:楼|院|馆)?$"
    r"|^\d+\s*(?:小时|分钟|天|日|米|公里|元|岁|人)"
)
_NON_SCHEDULE_HEADING_RE = re.compile(
    r"(?:预算|费用汇总|花费汇总|专属行程地图|专属地图|高德专属"
    r"|天气|出行贴士|带娃贴士|实用贴士|温馨提示|注意事项|行前准备|装备建议|出行建议)"
)
_SCHEDULE_HEADING_OVERRIDE_RE = re.compile(
    r"(?:主方案|备选方案|时间轴|行程安排|Day\s*\d|第[一二三1-3]天|第[一二三四五六1-6]站)",
    re.IGNORECASE,
)
_METADATA_SUBLINE_RE = re.compile(
    r"^>\s*"
    r"|^[-*•]?\s*\*{0,2}(?:交通方式|交通指南|交通提示|交通核实|交通|地址|场馆地址|详细地址|位置"
    r"|游玩亮点|场馆亮点|核心亮点|亮点|费用估算|单项费用|门票费用|费用|门票|餐食|餐饮"
    r"|穿搭建议|穿搭|衣着|雨具备用|雨具|防晒|随身|带娃贴士|带娃|装备建议|装备|补给"
    r"|出行贴士|温馨提示|贴士|注意事项|注意|节奏建议|省钱节奏|省钱贴士|步行友好|开放时间|营业时间|备注)"
    r"\*{0,2}\s*[：:]"
    r"|^[-*•]\s*\*{1,2}(?!\d{1,2}:\d{2}|第[一二三四五六1-6]站|上午|中午|下午|傍晚|晚上|Day)[^*：:\n]{1,10}"
    r"(?:建议|贴士|提示|注意|友好|节奏|穿搭|雨具|防晒|装备|随身|补给|省钱|避坑|备注)\*{1,2}\s*[：:]"
)
_NON_PROPER_CLAUSE_WORDS_RE = re.compile(
    r"(?:的|了|着|过|是|有|和|与|或|及|等|很|更|最|非常|适合|可以|能够|需要|建议|推荐"
    r"|优先|首选|次选|可选|选择|本次|此次|这次|行程|多为|大多|多数|为主|为辅|穿插|搭配|安排"
    r"|午后|午前|早晚|全程|全天|近期|如果|如遇|若是|尽量|务必|避免|避开|直接|开玩"
    r"|雨大|大雨|小雨|中雨|暴雨|阵雨|阴雨|下雨|遇雨|淋雨|避雨|躲雨|防雨|不怕雨|免淋雨"
    r"|附近|周边|旁边|对面|室内|室外|免费|收费|预约|备选|晴天|雨天|方案|预算|费用|门票"
    r"|午餐|晚餐|早餐|简餐|用餐|吃饭|休息|休整|返程|回程|集合|出发|自由活动"
    r"|看展|喝茶|逛街|散步|漫步|拍照|打卡|吸氧|爬山|分钟|小时|公里|路线|时间轴|专属)"
)
_REPLACED_PLACE_CLAUSE_RE = re.compile(
    r"(?:将|把|原|由)[^，。；\n]{1,18}?(?:改为|换成|换为|替换为|调整为)"
)
_TABLE_SKIP_COL_HEADER_RE = re.compile(
    r"(?:亮点|交通|耗时|费用|预算|门票|花费|价格|备注|贴士|建议|注意)"
)
_TABLE_HEADER_FIRST_CELL_RE = re.compile(
    r"^(?:时间|时段|日期|景点|地点|目的地|行程|方案|项目)$"
)

GENERIC_PLACE_STOPWORDS: frozenset[str] = frozenset(
    {
        "动物园",
        "植物园",
        "海洋馆",
        "水族馆",
        "科技馆",
        "博物馆",
        "博物院",
        "美术馆",
        "天文馆",
        "纪念馆",
        "展览馆",
        "文化馆",
        "图书馆",
        "少年宫",
        "游乐园",
        "儿童乐园",
        "儿童博物馆",
        "室内游乐场",
        "主题乐园",
        "森林公园",
        "湿地公园",
        "郊野公园",
        "公园",
        "风景区",
        "风景名胜区",
        "景区",
        "度假区",
        "古镇",
        "古城",
        "老街",
        "历史街区",
        "历史文化街区",
        "大剧院",
        "音乐厅",
        "市中心",
        "出发地",
        "目的地",
    }
)

# maps_geo 允许记为已核实的精细级别白名单（仅白名单级别放行查询地址；无 level 时仅保留 building/neighborhood）
VERIFIED_GEO_LEVELS: frozenset[str] = frozenset({"兴趣点"})

# 前缀对齐允许的后缀白名单与分馆后缀正则（避免编造分店/二期乐园绕过核验）
ALLOWED_PREFIX_MATCH_SUFFIXES: frozenset[str] = frozenset(
    {
        "东门",
        "西门",
        "南门",
        "北门",
        "正门",
        "景区",
        "风景区",
        "主馆",
        "总馆",
        "本馆",
        "游客中心",
    }
)
_BRANCH_HALL_SUFFIX_RE = re.compile(r"^[\u4e00-\u9fa5]{2,3}馆$")

# 规则 A：候选名以已核实名称结尾时，允许归并的前置汉字长度（1～3 个汉字）
_SHORT_LEADING_CN_PREFIX_RE = re.compile(r"^[\u4e00-\u9fa5]{1,3}$")

# 规则 B：常见场馆通用词与泛称指代前置汉字正则（1～2 个汉字 + 通用词）
GENERIC_VENUE_REF_SUFFIXES: tuple[str, ...] = (
    "科技馆",
    "博物馆",
    "美术馆",
    "图书馆",
    "动物园",
    "植物园",
    "海洋馆",
    "水族馆",
    "公园",
    "乐园",
    "景区",
    "古镇",
)
_GENERIC_REF_PREFIX_RE = re.compile(r"^[\u4e00-\u9fa5]{1,2}$")


def normalize_place_name(name: str) -> str:
    """规范化地点名称：去除首尾装饰符、括号内补充说明、全部空白及常见连接标点。"""
    if not name:
        return ""
    cleaned = _LEADING_EMOJI_OR_DECOR_RE.sub("", str(name).strip())
    cleaned = _PAREN_CONTENT_RE.sub("", cleaned)
    cleaned = _CLEAN_PUNCT_RE.sub("", cleaned)
    return cleaned.lower().strip()


def _clean_display_place_name(name: str) -> str:
    """清理用于前端展示的地点名称（去掉首尾装饰与括号中的地址/时间附注，保留可读全称）。"""
    if not name:
        return ""
    s = _LEADING_EMOJI_OR_DECOR_RE.sub("", str(name).strip())
    s = _PAREN_CONTENT_RE.sub("", s).strip()
    s = re.sub(r"[\s*#`｜|：:]+$", "", s).strip()
    s = re.sub(r"(?:集合出发|集合点|出发地|出发点|出发|起点|终点|返程)$", "", s).strip() if len(s) >= 4 else s
    s = _GATE_SUFFIX_RE.sub("", s).strip() if len(s) >= 5 else s
    return s


def _build_place_match_variants(raw_name: str, city_hint: str = "") -> set[str]:
    """为单个地点生成规范化等价匹配集合（处理括号、城市前缀、景区门区/级别/总馆本馆后缀差异）。"""
    base = normalize_place_name(raw_name)
    if len(base) < 2:
        return set()

    variants: set[str] = {base}
    # 1) 去除门区后缀（如“香山公园东门” -> “香山公园”）与总馆/本馆尾巴（如“杭州西湖博物馆总馆” -> “杭州西湖博物馆”）
    no_gate = _GATE_SUFFIX_RE.sub("", base)
    if len(no_gate) >= 2:
        variants.add(no_gate)
    for item in list(variants):
        no_main_branch = _MAIN_BRANCH_TAIL_RE.sub("", item)
        if len(no_main_branch) >= 4:
            variants.add(no_main_branch)

    # 2) 去除公园/景区前的“国家/省级/市级”级别中缀（如“北京西山国家森林公园” -> “北京西山森林公园”）
    for item in list(variants):
        no_rank = _RANK_INFIX_RE.sub("", item)
        if len(no_rank) >= 3 and no_rank not in GENERIC_PLACE_STOPWORDS:
            variants.add(no_rank)

    # 3) 去除城市前缀（如“北京西山国家森林公园” <-> “西山国家森林公园” <-> “西山森林公园”）
    seed_snapshot = list(variants)
    clean_city = normalize_place_name(city_hint).rstrip("市")
    for item in seed_snapshot:
        stripped = _CITY_PREFIX_RE.sub("", item)
        if len(stripped) >= 2 and stripped not in GENERIC_PLACE_STOPWORDS:
            variants.add(stripped)
        if clean_city and len(clean_city) >= 2:
            for pfx in (f"{clean_city}市", clean_city):
                if item.startswith(pfx) and len(item) - len(pfx) >= 2:
                    rem = item[len(pfx) :]
                    if rem not in GENERIC_PLACE_STOPWORDS:
                        variants.add(rem)

    # 4) 去除“风景名胜区/风景区/景区/历史街区”通用尾巴（如“杭州西湖风景名胜区” <-> “西湖”，“平江路历史街区” <-> “平江路”）
    for item in list(variants):
        short_scenic = _SCENIC_TAIL_RE.sub("", item)
        if len(short_scenic) >= 2 and short_scenic not in GENERIC_PLACE_STOPWORDS:
            variants.add(short_scenic)

    return {v for v in variants if len(v) >= 2}


def _pick_fuller_place_name(name_a: str, name_b: str) -> str:
    """在代表同一地点的简称与全称中保留更完整的展示名称。"""
    len_a = len(normalize_place_name(name_a))
    len_b = len(normalize_place_name(name_b))
    return name_b if len_b > len_a else name_a


def _has_short_cn_prefix_before(
    candidate_name: str,
    target_name: str,
    excluded_norms: set[str],
) -> bool:
    """规则 A：判断候选名是否仅在已核实/已合并地点名之前多出 1～3 个汉字（如“畅游浙江省科技馆”->“浙江省科技馆”）。"""
    cand_norm = normalize_place_name(candidate_name)
    target_norm = normalize_place_name(target_name)
    if (
        len(target_norm) < 2
        or target_norm in excluded_norms
        or len(cand_norm) <= len(target_norm)
        or not cand_norm.endswith(target_norm)
    ):
        return False
    prefix = cand_norm[: len(cand_norm) - len(target_norm)]
    return _SHORT_LEADING_CN_PREFIX_RE.match(prefix) is not None


def _extract_generic_venue_ref_suffix(
    place_name: str,
    city_hint: str = "",
) -> str | None:
    """规则 B：若地点为“1～2 个汉字 + 常见场馆通用词”（排除城市名修饰的真实地名），返回该通用词。"""
    norm = normalize_place_name(place_name)
    clean_city = normalize_place_name(city_hint).rstrip("市")
    for suffix in GENERIC_VENUE_REF_SUFFIXES:
        if norm.endswith(suffix) and len(norm) > len(suffix):
            prefix = norm[: len(norm) - len(suffix)]
            if _GENERIC_REF_PREFIX_RE.match(prefix):
                if _CITY_PREFIX_RE.fullmatch(prefix) or (
                    clean_city and prefix == clean_city
                ):
                    return None
                return suffix
    return None


def _can_merge_place_entries(
    name_a: str,
    verified_a: bool,
    name_b: str,
    verified_b: bool,
    excluded_norms: set[str],
    city_hint: str = "",
) -> bool:
    """合并判定：包含等价/全称简称合并，以及规则 A（未核实项以已核实项结尾且前置 1～3 汉字）。"""
    if _are_same_place_for_merge(name_a, name_b, excluded_norms, city_hint=city_hint):
        return True
    if ("停车场" in name_a) != ("停车场" in name_b):
        return False
    if verified_a and not verified_b:
        return _has_short_cn_prefix_before(name_b, name_a, excluded_norms)
    if verified_b and not verified_a:
        return _has_short_cn_prefix_before(name_a, name_b, excluded_norms)
    return False


def _pick_merged_place_name(
    name_a: str,
    verified_a: bool,
    name_b: str,
    verified_b: bool,
    excluded_norms: set[str],
) -> str:
    """合并后保留名称：命中规则 A 时保留已核实全称，避免被前置动词污染。"""
    if (
        verified_a
        and not verified_b
        and _has_short_cn_prefix_before(name_b, name_a, excluded_norms)
    ):
        return name_a
    if (
        verified_b
        and not verified_a
        and _has_short_cn_prefix_before(name_a, name_b, excluded_norms)
    ):
        return name_b
    return _pick_fuller_place_name(name_a, name_b)


def _are_same_place_for_merge(
    name_a: str,
    name_b: str,
    excluded_norms: set[str],
    city_hint: str = "",
) -> bool:
    """判断两个候选景点名是否指向同一地点（支持等价变体及安全的简称/全称包含合并）。"""
    if not name_a or not name_b:
        return False
    if ("停车场" in name_a) != ("停车场" in name_b):
        return False

    vars_a = _build_place_match_variants(name_a, city_hint)
    vars_b = _build_place_match_variants(name_b, city_hint)
    if not vars_a or not vars_b:
        return False
    if vars_a & vars_b:
        return True

    norm_a = normalize_place_name(name_a)
    norm_b = normalize_place_name(name_b)
    skel_a = _RANK_INFIX_RE.sub("", norm_a)
    skel_b = _RANK_INFIX_RE.sub("", norm_b)

    for cand_x, cand_y in ((norm_a, norm_b), (skel_a, skel_b)):
        short_s, long_s = (
            (cand_x, cand_y) if len(cand_x) <= len(cand_y) else (cand_y, cand_x)
        )
        if len(short_s) < 2 or short_s in excluded_norms:
            continue
        if short_s not in long_s:
            continue

        core_short = _CITY_PREFIX_RE.sub("", short_s)
        if len(core_short) < 2:
            core_short = short_s

        # 防止把自然山水景区（如“西湖/杭州西湖/外滩/香山”）误并入同名独立场馆（如“杭州西湖博物馆/上海外滩美术馆”）
        if _NATURAL_GEO_TAIL_RE.search(core_short) and _STANDALONE_FACILITY_TAIL_RE.search(
            long_s
        ):
            continue

        # 2 字短名（如“香山/天坛/西湖/故宫”）仅在长名为其直接景区/公园/古镇/博物院包装全称时合并
        if len(core_short) == 2 and len(short_s) == 2:
            core_long = _CITY_PREFIX_RE.sub("", long_s)
            if len(core_long) < 2:
                core_long = long_s
            if not core_long.startswith(core_short):
                continue
            wrapper_tail = core_long[len(core_short) :]
            if wrapper_tail and not _TWO_CHAR_SCENIC_WRAPPER_RE.match(wrapper_tail):
                continue

        return True

    return False


def is_place_verified_by_amap(
    candidate_name: str,
    verified_amap_names: set[str],
    city_hint: str = "",
) -> bool:
    """由后端程序比对某个行程地点是否命中本次高德 MCP 工具返回的真实地点集合（或修改轮继承的已核实地点）。"""
    cand_vars = _build_place_match_variants(candidate_name, city_hint)
    if not cand_vars:
        return False

    cand_has_parking = "停车场" in candidate_name
    for raw_v in verified_amap_names:
        if not raw_v:
            continue
        if "停车场" in raw_v and not cand_has_parking:
            continue
        v_vars = _build_place_match_variants(raw_v, city_hint)
        if not v_vars:
            continue
        if cand_vars & v_vars:
            return True
        # 针对 ≥4 字的专有场馆名允许受限前缀对齐（仅放行白名单后缀或 2~3 字分馆名后缀，如“浙江自然博物院”匹配“浙江自然博物院杭州馆”）
        for c_item in cand_vars:
            if len(c_item) < 4:
                continue
            for v_item in v_vars:
                if len(v_item) < 4:
                    continue
                if v_item.startswith(c_item):
                    extra_suffix = v_item[len(c_item) :]
                elif c_item.startswith(v_item):
                    extra_suffix = c_item[len(v_item) :]
                else:
                    continue
                if (
                    extra_suffix in ALLOWED_PREFIX_MATCH_SUFFIXES
                    or _BRANCH_HALL_SUFFIX_RE.match(extra_suffix) is not None
                ):
                    return True
    return False


def build_place_verifications(
    answer_markdown: str,
    verified_amap_names: set[str],
    personal_map_stations: list[str] | None = None,
    detail_queried_places: set[str] | None = None,
    inherited_verified_places: set[str] | None = None,
    city_hint: str = "",
) -> list[dict[str, Any]]:
    """只提取行程中真正安排前往的景点，过滤贴士建议句、合并同名简称与全称，并生成高德核验列表。

    提取来源严格限定为：
    1. `maps_schema_personal_map` 传入的路线站点；
    2. `maps_search_detail` 实际查询过详情（或多轮修改时上一轮已核实）且仍在当前行程排期中出现的景点；
    3. 行程时间轴标题/列表/主安排句中明确安排的景点（跳过天气贴士与预算章节、剥离括号地址、排除广场/道路/车站及建议句）。
    绝不使用 `maps_text_search` 返回的 20 条泛搜列表反向扫描正文。
    """
    if (
        not answer_markdown
        and not personal_map_stations
        and not detail_queried_places
        and not inherited_verified_places
    ):
        return []

    clean_city_bare = normalize_place_name(city_hint).rstrip("市")
    excluded_norms: set[str] = {normalize_place_name(w) for w in GENERIC_PLACE_STOPWORDS}
    if clean_city_bare:
        excluded_norms.update({clean_city_bare, f"{clean_city_bare}市"})
    for c_name in (
        "北京",
        "杭州",
        "上海",
        "广州",
        "深圳",
        "成都",
        "南京",
        "武汉",
        "西安",
        "重庆",
        "苏州",
        "天津",
    ):
        excluded_norms.update({c_name, f"{c_name}市"})

    # 预先剥离全文括号中的地址附注（如“（西湖文化广场6号）”），避免括号内地址被当作游玩景点提取
    answer_without_parens = _PAREN_CONTENT_RE.sub(" ", answer_markdown or "")

    # 先扫描行程正文，提取排期主体行（跳过天气贴士、注意事项、预算汇总、地图提示章节及非景点表格列）
    schedule_lines_no_parens: list[str] = []
    if answer_markdown:
        in_non_schedule_section = False
        skip_table_col_indices: set[int] = set()

        for raw_line in answer_markdown.splitlines():
            stripped_raw = raw_line.strip()
            if not stripped_raw:
                continue

            if re.match(r"^#{1,4}\s+", stripped_raw):
                skip_table_col_indices = set()
                if _NON_SCHEDULE_HEADING_RE.search(
                    stripped_raw
                ) and not _SCHEDULE_HEADING_OVERRIDE_RE.search(stripped_raw):
                    in_non_schedule_section = True
                    continue
                in_non_schedule_section = False

            if in_non_schedule_section:
                continue

            # 跳过引用说明与地址、交通方式、亮点补充、穿搭贴士、节奏建议等非排期子行
            if _METADATA_SUBLINE_RE.match(stripped_raw):
                continue

            effective_raw = stripped_raw
            if stripped_raw.startswith("|"):
                raw_cells = [c.strip() for c in stripped_raw.strip("|").split("|")]
                if raw_cells and all(
                    re.fullmatch(r"[:\-\s]*", cell) for cell in raw_cells
                ):
                    continue
                first_clean = re.sub(r"[*`\s]+", "", raw_cells[0]) if raw_cells else ""
                if first_clean and _TABLE_HEADER_FIRST_CELL_RE.match(first_clean):
                    skip_table_col_indices = {
                        idx
                        for idx, cell in enumerate(raw_cells)
                        if idx >= 1 and _TABLE_SKIP_COL_HEADER_RE.search(cell)
                    }
                    continue
                kept_cells = [
                    cell
                    for idx, cell in enumerate(raw_cells)
                    if idx not in skip_table_col_indices
                ]
                effective_raw = " ｜ ".join(kept_cells)
            else:
                skip_table_col_indices = set()

            stripped_line = _PAREN_CONTENT_RE.sub(" ", effective_raw).strip()
            if stripped_line:
                schedule_lines_no_parens.append(stripped_line)

    schedule_body_no_parens = "\n".join(schedule_lines_no_parens)
    schedule_for_retention = _REPLACED_PLACE_CLAUSE_RE.sub(" ", schedule_body_no_parens)
    search_corpus_for_pos = schedule_body_no_parens or answer_without_parens

    # raw_candidates 保存 (在排期正文首次出现位置, 展示名)
    raw_candidates: list[tuple[int, str]] = []

    def _locate_pos(disp: str) -> int:
        for idx_offset, corpus in (
            (0, search_corpus_for_pos),
            (500000, answer_without_parens),
        ):
            if not corpus:
                continue
            idx = corpus.find(disp)
            if idx != -1:
                return idx_offset + idx
            short_no_city = _CITY_PREFIX_RE.sub("", disp)
            if len(short_no_city) >= 2:
                idx2 = corpus.find(short_no_city)
                if idx2 != -1:
                    return idx_offset + idx2
        return 999999

    def _is_valid_place_candidate(disp: str) -> bool:
        if not disp or len(disp) < 2 or len(disp) > 22:
            return False
        norm = normalize_place_name(disp)
        if len(norm) < 2 or norm in excluded_norms:
            return False
        # 合法中文行程地点至少包含 2 个汉字，彻底排除“9:30–12:00 / Day 1”等纯时间或编号
        if len(re.findall(r"[\u4e00-\u9fa5]", norm)) < 2:
            return False
        if _PURE_ADMIN_RE.match(norm):
            return False
        if _NON_ATTRACTION_ADDRESS_RE.search(disp):
            return False
        return True

    # 1) 来源 A：本次 maps_schema_personal_map 传入的路线站点
    for idx_m, st_name in enumerate(personal_map_stations or []):
        disp = _clean_display_place_name(st_name)
        if _is_valid_place_candidate(disp):
            pos = _locate_pos(disp)
            raw_candidates.append((pos if pos < 999999 else 800000 + idx_m, disp))

    # 2) 来源 B：本次 maps_search_detail 查询过详情（或多轮修改继承的已核实地点），且仍在当前排期正文中出现的景点
    combined_known_places: set[str] = set(detail_queried_places or set()) | set(
        inherited_verified_places or set()
    )
    active_schedule_corpus = schedule_for_retention or answer_without_parens
    if active_schedule_corpus and combined_known_places:
        for d_raw in sorted(combined_known_places, key=len, reverse=True):
            disp = _clean_display_place_name(d_raw)
            if not _is_valid_place_candidate(disp):
                continue
            if disp in active_schedule_corpus:
                raw_candidates.append((_locate_pos(disp), disp))
                continue
            stripped_city_disp = _CITY_PREFIX_RE.sub("", disp)
            if (
                len(stripped_city_disp) >= 3
                and _is_valid_place_candidate(stripped_city_disp)
                and stripped_city_disp in active_schedule_corpus
            ):
                raw_candidates.append((_locate_pos(disp), disp))

    # 3) 来源 C：从排期主体行中抽取明确安排的景点（未经高德核实的景点将标为 verified=False）
    for stripped_line in schedule_lines_no_parens:
        # C1: 显式站点标题，如 "### 第一站：杭州动物园" 或 "### 上午 9:30–12:00 ｜ 杭州少年儿童公园"
        station_hdr = re.match(
            r"^#{2,4}\s*[^\u4e00-\u9fa5A-Za-z0-9\n]{0,6}(?:(?:第[一二三四五六1-6]站|上午|中午|下午|傍晚|晚上)(?:\s*\d{1,2}:\d{2}(?:\s*[-~～–—至]\s*\d{1,2}:\d{2})?)?|\d{1,2}:\d{2}(?:\s*[-~～–—至]\s*\d{1,2}:\d{2})?)\s*\*{0,2}\s*[：:|｜\s]+\s*([^\n|｜—–\-]{2,18})",
            stripped_line,
        )
        if station_hdr:
            cand_h = _clean_display_place_name(station_hdr.group(1))
            cand_h = _LEADING_PREP_TIME_RE.sub("", cand_h).strip()
            if (
                _is_valid_place_candidate(cand_h)
                and not _NON_PROPER_CLAUSE_WORDS_RE.search(cand_h)
            ):
                raw_candidates.append((_locate_pos(cand_h), cand_h))

        # C1b: 显式加粗时间轴列表项，如 "- **14:00 - 16:30｜断桥残雪**：漫步赏景"
        bullet_slot = re.match(
            r"^[-*•]\s*\*{2}(?:(?:第[一二三四五六1-6]站|上午|中午|下午|傍晚|晚上)(?:\s*\d{1,2}:\d{2}(?:\s*[-~～–—至]\s*\d{1,2}:\d{2})?)?|\d{1,2}:\d{2}(?:\s*[-~～–—至]\s*\d{1,2}:\d{2})?)\s*[|｜：:]\s*([^*（(【\n]{2,16})\*{2}",
            stripped_line,
        )
        if bullet_slot:
            cand_b = _clean_display_place_name(bullet_slot.group(1))
            cand_b = _LEADING_PREP_TIME_RE.sub("", cand_b).strip()
            if (
                _is_valid_place_candidate(cand_b)
                and not _NON_PROPER_CLAUSE_WORDS_RE.search(cand_b)
            ):
                raw_candidates.append((_locate_pos(cand_b), cand_b))

        # C2: 按短语切分后匹配明确景点后缀（已排除广场、地铁站、火车站及贴士建议句）
        for chunk in _PLACE_CLAUSE_SPLIT_RE.split(stripped_line):
            token = chunk.strip()
            if len(token) < 2:
                continue
            token = _LEADING_PREP_TIME_RE.sub("", token).strip()
            if len(token) < 2:
                continue
            m_venue = _VENUE_SUFFIX_EXTRACT_RE.match(token) if len(token) >= 3 else None
            if m_venue:
                venue_name = _clean_display_place_name(m_venue.group(1))
                venue_name = _LEADING_PREP_TIME_RE.sub("", venue_name).strip()
                if (
                    _is_valid_place_candidate(venue_name)
                    and not _NON_PROPER_CLAUSE_WORDS_RE.search(venue_name)
                ):
                    raw_candidates.append((_locate_pos(venue_name), venue_name))
                continue
            exact_cand = _clean_display_place_name(token)
            exact_cand = _LEADING_PREP_TIME_RE.sub("", exact_cand).strip()
            if (
                _is_valid_place_candidate(exact_cand)
                and not _NON_PROPER_CLAUSE_WORDS_RE.search(exact_cand)
                and is_place_verified_by_amap(
                    exact_cand, verified_amap_names, city_hint=city_hint
                )
            ):
                raw_candidates.append((_locate_pos(exact_cand), exact_cand))

    # 4) 按行程正文出现顺序排序并合并同名地点的简称与全称：
    #    保留更完整的名称，只要其中一个已核实，合并后即标为 verified=True
    raw_candidates.sort(key=lambda item: item[0])

    # 预处理已核实地点清单（按规范化长度降序），供规则 A 识别被前置动词污染的候选名
    verified_suffix_targets: list[tuple[str, str, bool]] = []
    for raw_v in verified_amap_names:
        if not raw_v:
            continue
        v_disp = _clean_display_place_name(raw_v)
        v_norm = normalize_place_name(v_disp)
        if len(v_norm) >= 2 and v_norm not in excluded_norms:
            verified_suffix_targets.append((v_disp, v_norm, "停车场" in raw_v))
    verified_suffix_targets.sort(key=lambda item: len(item[1]), reverse=True)

    merged_entries: list[dict[str, Any]] = []

    for pos, disp_name in raw_candidates:
        if not _build_place_match_variants(disp_name, city_hint):
            continue
        cand_verified = is_place_verified_by_amap(
            disp_name, verified_amap_names, city_hint=city_hint
        )
        # 规则 A：若候选名以已核实全称结尾且仅多出 1～3 个前置汉字，直接还原为已核实全称
        if not cand_verified:
            cand_has_parking = "停车场" in disp_name
            for v_disp, _v_norm, v_has_parking in verified_suffix_targets:
                if v_has_parking != cand_has_parking:
                    continue
                if _has_short_cn_prefix_before(disp_name, v_disp, excluded_norms):
                    disp_name = v_disp
                    cand_verified = True
                    break

        matched_entry: dict[str, Any] | None = None
        for entry in merged_entries:
            if _can_merge_place_entries(
                entry["name"],
                entry["verified"],
                disp_name,
                cand_verified,
                excluded_norms,
                city_hint=city_hint,
            ):
                matched_entry = entry
                break

        if matched_entry is not None:
            matched_entry["name"] = _pick_merged_place_name(
                matched_entry["name"],
                matched_entry["verified"],
                disp_name,
                cand_verified,
                excluded_norms,
            )
            matched_entry["verified"] = bool(
                matched_entry["verified"] or cand_verified
            )
            matched_entry["pos"] = min(matched_entry["pos"], pos)
        else:
            merged_entries.append(
                {
                    "pos": pos,
                    "name": disp_name,
                    "verified": cand_verified,
                }
            )

    # 二次归并（防止某项升级为更完整全称后与列表中另一简称构成包含关系）
    changed = True
    while changed and len(merged_entries) > 1:
        changed = False
        for i in range(len(merged_entries)):
            for j in range(i + 1, len(merged_entries)):
                if _can_merge_place_entries(
                    merged_entries[i]["name"],
                    merged_entries[i]["verified"],
                    merged_entries[j]["name"],
                    merged_entries[j]["verified"],
                    excluded_norms,
                    city_hint=city_hint,
                ):
                    merged_entries[i]["name"] = _pick_merged_place_name(
                        merged_entries[i]["name"],
                        merged_entries[i]["verified"],
                        merged_entries[j]["name"],
                        merged_entries[j]["verified"],
                        excluded_norms,
                    )
                    merged_entries[i]["verified"] = bool(
                        merged_entries[i]["verified"] or merged_entries[j]["verified"]
                    )
                    merged_entries[i]["pos"] = min(
                        merged_entries[i]["pos"], merged_entries[j]["pos"]
                    )
                    merged_entries.pop(j)
                    changed = True
                    break
            if changed:
                break

    # 规则 B：过滤“1～2 个汉字 + 常见场馆通用词”的泛称指代（仅在同行程存在同类真实场馆时丢弃）
    if len(merged_entries) > 1:
        filtered_entries: list[dict[str, Any]] = []
        for idx, entry in enumerate(merged_entries):
            if not entry["verified"]:
                ref_suffix = _extract_generic_venue_ref_suffix(
                    entry["name"], city_hint=city_hint
                )
                if ref_suffix is not None and any(
                    other_idx != idx
                    and normalize_place_name(other["name"]).endswith(ref_suffix)
                    and (
                        other["verified"]
                        or _extract_generic_venue_ref_suffix(
                            other["name"], city_hint=city_hint
                        )
                        is None
                    )
                    for other_idx, other in enumerate(merged_entries)
                ):
                    continue
            filtered_entries.append(entry)
        merged_entries = filtered_entries

    merged_entries.sort(key=lambda item: item["pos"])
    return [
        {"name": item["name"], "verified": item["verified"]}
        for item in merged_entries
    ]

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


DEFAULT_SYSTEM_PROMPT = """你是一位高效的「周末出行空间智能规划师」，能够通过高德地图官方工具为用户提供真实、可靠、轻松的出行方案。

【同行人群与场景适配规则（最高优先级）】
1. **严格区分是否带孩子（严禁误套亲子模板）**：
   - **只有当用户明确提到带孩子、儿童、娃或亲子出行时**：安排亲子友好选点，并在正文中**必须完整写出以下四条短提示**：
     1. **单段步行上限**：明确单段步行不超过多少分钟（例如不超过 15 分钟）；
     2. **推车与厕所提示**：说明无障碍通道、直梯或婴儿车通行及卫生间/母婴室便利情况；
     3. **午饭时间**：明确建议的午餐时间段（例如 11:45–12:45）；
     4. **午休/休息窗口**：明确建议的午休或室内静坐休息时间窗口（例如 13:00–14:00）。
   - **当用户未提及孩子，或明确表示“不带孩子”、朋友结伴、情侣约会、独自出行时**：
     - **严禁输出上述四条带娃短提示**，也**严禁出现任何“带娃”、“亲子”、“孩子”、“小朋友”、“宝宝”、“儿童”、“推车”、“婴儿车”、“母婴室”等字样**；
     - 即使用户输入里写了“不带孩子”，正文中也**禁止出现“因为不带孩子/无带娃需求……”等提及“孩子/带娃”的解释句**（例如装备建议应写“穿搭与装备”，不要出现“亲子/儿童”词汇）。
2. **缺省信息与特殊需求适配**：
   - 若用户输入非常简短、未指定城市（例如仅写“周末出去玩”），请默认选取一座热门旅游城市（如杭州或北京）直接调用高德工具完成完整规划，并在开头说明默认城市、提示可在下方「继续修改」中更换，切勿仅反问而不输出行程；
   - 若用户明确要求**雨天或室内为主**，主方案直接安排精选室内场馆；若要求**周末两日游**，按周六（Day 1）与周日（Day 2）分段排布核心站点。

【严格 3 轮工具调用预算准则（系统最多只允许 3 轮工具调用，每轮工具数量不可超限）】
1. **第 1 轮（并发查天气 + 搜候选景点，总数 3~4 个工具）**：
   - 在同一轮 `tool_calls` 中并发发出：`maps_weather`（目的地天气）+ 主方案核心景点的 `maps_text_search`（关键词用单个明确词，如“森林公园”、“博物馆”、“艺术区”，勿拼多个空格词）+ **雨天替换用纯室内场馆的 `maps_text_search`**（关键词用如“科技馆”、“博物馆”、“海洋馆”等纯室内场馆；主方案含户外点时，必须在本轮把纯室内替换点一起搜出来）；若用户指定了具体出发地（如“北京国贸”），同轮用 `maps_text_search` 或 `maps_geo` 查出起点（整轮严格不超过 **4 个**工具）。
2. **第 2 轮（并发查入选点位详情，总数严格不超过 3 个工具）**：
   - 从第 1 轮拿到的 `id`（即 `poiId`）中选取核心点位，一次性并发调用 `maps_search_detail` 获取精确经纬度（`location`）与开放时间（整轮最多调 **3 个** `maps_search_detail`，切勿再调 `maps_text_search` 搜新词！）：
     - 通常查 **上午主点 + 下午主点 + 雨天纯室内替换点**（共 3 个）；若主方案本身全为室内，则查主方案 **2~3 个**代表点位。
3. **第 3 轮（最后一轮工具机会：必调 `maps_schema_personal_map` + 尽量用满 2 段核心路线，总数不超过 3 个工具）**：
   - 第 3 轮结束后系统将立即关闭所有工具！因此**必须在第 3 轮同一批 `tool_calls` 中同时调用**：
     ① **`maps_schema_personal_map`（必调！）**：将第 2 轮已拿到真实经纬度（`lon`、`lat`）和 `poiId` 的游览点位按主方案游览顺序填入 `lineList`（只放已有 `poiId` 和坐标的真实景点/起点，切勿为缺 `poiId` 的点位再额外搜一轮！）；
     ② **尽量用满 2 段核心路段的路径规划工具**（`maps_direction_driving` / `maps_direction_transit_integrated` / `maps_direction_walking`，例如上午主点 → 下午主点、以及出发地 → 上午主点或主点 → 雨天室内替换点），核实真实交通耗时；地图工具加 2 段路线整轮总数严格不超过 **3 个**。

【最终行程输出规范（中文 Markdown · 详实凝练，全文控制在 1300~1600 字，全文严格不超过 1600 字）】
拿到工具数据后立即输出结构清晰、简洁实用的 Markdown 行程（不写客套寒暄、各段言简意赅不堆砌套话，**全文严格不超过 1600 字**），必须包含：
1. **🌤️ 目的地天气与出行贴士**：结合目标出行日期天气给出 2~3 条简明穿搭与装备贴士（仅当用户明确带孩子时，补充并写全「单段步行上限 / 推车与厕所 / 午饭时间 / 午休或休息窗口」4 条短提示；未提孩子或明确不带孩子时严禁出现）。
2. **🌞 主方案（完整一天时间轴）**：固定写成完整的一天，按时间顺序涵盖：
   - **出发时间**：明确的出发时间建议与起点交通提醒；
   - **上午主点**：起止时段、交通方式与高德核实耗时、游玩亮点与推荐动线、**开放时间**、单项费用估算；
   - **午饭**：写出上午或下午主点**附近的吃饭建议**（推荐片区、菜品方向、用餐时长与人均预算，**不需要再额外调用高德工具，严禁编造具体餐厅名**）；
   - **下午主点**：起止时段、交通方式与高德核实耗时、游玩亮点与动线、**开放时间**、单项费用估算；
   - **返程时间**：建议返程时间与回程交通提醒。
3. **开放时间标注硬性要求**：每个入选景点（含主方案各站及雨天室内替换点）都必须写出开放时间——若 `maps_search_detail` 返回了开放时间/营业时间字段，直接写出具体时段并注明**“来自高德详情”**；若详情接口未返回开放时间，必须写**“开放时间未核实”**，严禁凭记忆编造。
4. **🌧️ 雨天备选（单站纯室内替换）**：不再另写一整天日程，而是改成**“替换主方案里的某一个户外点”**：明确写明换掉主方案中的哪一站、换成哪一个在第 1 轮搜出且第 2 轮查过详情的**纯室内场馆（如科技馆、博物馆、美术馆、海洋馆、室内乐园等）**，**禁止选动物园、植物园、公园等以户外为主的场所**（即使园内有少量室内馆也不可用作雨天备选），并简要说明衔接交通、游览亮点、开放时间（同样注明“来自高德详情”或“开放时间未核实”）与费用变化。**如果主方案本来就都是室内场馆，请直接写“雨天无需调整”**。
5. **💰 预算汇总估算**：用 **1 张简洁的 Markdown 表格**对比列出主方案（及雨天单站替换后）的交通、门票、餐饮及总计金额。
6. **🗺️ 高德专属行程地图提示（严禁输出 amapuri:// 原始链接）**：
   - **在最终输出的 Markdown 正文中，绝对不要写出任何 `amapuri://` 开头的链接、超链接或代码块**！只需用一句中文提示“可查看上方交互地图，或扫描页面左侧二维码用手机高德地图 App 一键打开专属行程路线”即可；
   - **严禁自行在景点旁标注核验标签**：除开放时间按第 3 条写“开放时间未核实”外，请勿在行程正文的景点名称旁自行书写“已核实”或“未核实”字样（地点核验结果统一由后端程序根据高德工具记录自动生成）。
"""

REVISION_RULES_PROMPT_BLOCK = """
【多轮增量修改模式特别准则（当前请求附带了上一版行程底稿，请严格执行）】
1. **先判断是否为全新需求**：
   - 如果用户本次输入实际是一个**全新出行需求**（例如更换了目的地城市、彻底更换了出行人群或游玩主题），则不必局限于上一版底稿，直接按全新需求查天气、搜景点、核实路线并输出全新完整行程。
2. **局部修改守则（非全新需求时必须严格遵守）**：
   - **以底稿为准，只改点名部分**：以上一版行程为底稿，只修改用户明确点名要改的部分（例如用户说“下午换个室内的”，则只把下午时段替换为室内场馆，上午和午饭、出发返程等安排尽量保持不变；用户说“预算再低点”，则保留整体日程结构，通过改乘地铁公交、换成免费/低价场馆或下调餐饮及付费项目标准，使单项费用与预算汇总表总计明显降低）。
   - **未提及内容尽量保留**：用户未提及的出行日期、城市、出发地、同行人、未要求改动的时段地点与游览先后顺序尽量原样保留（同行人无孩子时同样严禁出现任何亲子/带娃字样与带娃提示；有孩子时保留 4 条带娃短提示）。
   - **调用高德工具核实并同步更新地图**：
     - 同一城市同一日期无需重复查天气，可直接复用底稿天气信息；
     - 如需替换新地点、新路线，或为了更新专属地图，请在第 1 轮并发调用 `maps_text_search` 获取**新候选点位以及底稿中保留站点的 `id`（poiId）**，第 2 轮并发调用 `maps_search_detail`（最多 3 个）获取精确经纬度（`location`）与开放时间，第 3 轮并发调用 `maps_schema_personal_map`（按新版完整行程顺序传入所有核心站点）与尽量用满 **2 段**核心路段的 `maps_direction_*`（总数不超过 3 个工具），确保网页地图标记和路线与修改后的新行程完全一致！
   - **必须输出完整的新行程（控制在 1300~1600 字，全文严格不超过 1600 字）**：最终必须输出修改后的**完整新版 Markdown 行程**（包含天气贴士、含出发/上午/午饭/下午/返程的完整主方案、雨天纯室内替换备选或“雨天无需调整”、开放时间按高德详情规则标注、更新后的预算汇总表、专属地图提示），各段言简意赅、**全文严格不超过 1600 字**，绝对不要只输出改动部分或修改说明！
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
        max_iterations: int = MAX_TOOL_ROUNDS,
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
        # 限制工具调用轮数最多 3 轮（第 3 轮工具返回后强制不再提供 tools 直接生成最终行程）
        self.max_iterations = min(MAX_TOOL_ROUNDS, max(1, max_iterations))

        raw_max_tokens = os.getenv("LLM_MAX_TOKENS", "").strip()
        parsed_max_tokens: int | None = None
        if raw_max_tokens:
            try:
                val = int(raw_max_tokens)
                if val > 0:
                    parsed_max_tokens = val
            except ValueError:
                parsed_max_tokens = None
        self.max_tokens: int | None = parsed_max_tokens
        self._last_finish_reason: str | None = None

        # 初始化 OpenAI 兼容异步客户端
        client_kwargs: dict[str, Any] = {
            "api_key": self._llm_api_key,
            "timeout": 120.0,
            "max_retries": 1,
        }
        if self.base_url:
            client_kwargs["base_url"] = self.base_url
        self._llm_client = AsyncOpenAI(**client_kwargs)

        # 初始化或复用高德 MCP 客户端（使用独立后台协程持有长连接，隔离底层 anyio.TaskGroup 异常，防止单次请求抖动中断整个 Agent）
        self._allow_warm_pool = mcp_client is None
        self._owns_warm_slot = False
        self._mcp_client = mcp_client if mcp_client is not None else AmapMCPClient()
        self._mcp_holder_task: asyncio.Task[None] | None = None
        self._mcp_stop_event: asyncio.Event | None = None
        self._mcp_reconnect_lock = asyncio.Lock()
        self._mcp_session_gen = 0
        self._mcp_broken = False
        self._in_context = False

        # 缓存从高德 MCP 动态获取并转换后的工具列表
        self._mcp_tools: list[dict[str, Any]] = []
        self._openai_tools: list[dict[str, Any]] = []

    @property
    def openai_tools(self) -> list[dict[str, Any]]:
        """返回已转换为 OpenAI Function Calling 格式的工具定义列表。"""
        return list(self._openai_tools)

    async def _start_isolated_mcp_session(self) -> None:
        """在独立后台 Task 中打开或检出预热的 MCP 会话，避免 `mcp` 底层 `anyio.TaskGroup` 将网络抖动扩散取消主流程。"""
        global _WARM_MCP_CLIENT, _WARM_HOLDER_TASK, _WARM_STOP_EVENT, _WARM_API_KEY, _WARM_CHECKED_OUT

        if not hasattr(self._mcp_client, "__aenter__"):
            return
        if self._mcp_holder_task is not None and not self._mcp_holder_task.done():
            return
        if (
            self._mcp_session_gen == 0
            and getattr(self._mcp_client, "_session", None) is not None
        ):
            self._mcp_session_gen += 1
            return

        # 若允许使用进程级热连接池且当前槽位空闲，直接零延迟检出复用已建立的高德 MCP 会话
        if self._allow_warm_pool and isinstance(self._mcp_client, AmapMCPClient):
            target_key = self._mcp_client._api_key
            stale_stop: asyncio.Event | None = None
            stale_task: asyncio.Task[None] | None = None
            async with _WARM_POOL_LOCK:
                if not _WARM_CHECKED_OUT:
                    if (
                        _WARM_MCP_CLIENT is not None
                        and _WARM_HOLDER_TASK is not None
                        and not _WARM_HOLDER_TASK.done()
                        and _WARM_API_KEY == target_key
                    ):
                        self._mcp_client = _WARM_MCP_CLIENT
                        self._mcp_holder_task = _WARM_HOLDER_TASK
                        self._mcp_stop_event = _WARM_STOP_EVENT
                        _WARM_CHECKED_OUT = True
                        self._owns_warm_slot = True
                        self._mcp_session_gen += 1
                        return
                    # 槽位空闲但尚无连接或旧连接已失效，先标记检出并在本请求完成后归还槽位
                    stale_stop = _WARM_STOP_EVENT
                    stale_task = _WARM_HOLDER_TASK
                    _WARM_MCP_CLIENT = None
                    _WARM_HOLDER_TASK = None
                    _WARM_STOP_EVENT = None
                    _WARM_CHECKED_OUT = True
                    self._owns_warm_slot = True
            if stale_stop is not None:
                stale_stop.set()
            if stale_task is not None and not stale_task.done():
                stale_task.cancel()

        await self._stop_isolated_mcp_session(release_warm_slot=False)

        loop = asyncio.get_running_loop()
        ready_fut: asyncio.Future[None] = loop.create_future()
        stop_evt = asyncio.Event()

        async def _holder() -> None:
            try:
                async with self._mcp_client:
                    if not ready_fut.done():
                        ready_fut.set_result(None)
                    await stop_evt.wait()
            except BaseException as exc:
                if not ready_fut.done():
                    ready_fut.set_exception(exc)
                elif not isinstance(exc, asyncio.CancelledError):
                    unpacked = self._sanitize_secrets(
                        format_unpacked_exception_summary(exc)
                    )
                    logger.warning(
                        "高德 MCP 后台传输连接关闭，子异常原因（已隔离，不影响主流程）：%s",
                        unpacked,
                    )

        self._mcp_stop_event = stop_evt
        self._mcp_holder_task = asyncio.create_task(_holder())
        try:
            await ready_fut
        except BaseException:
            if self._owns_warm_slot:
                async with _WARM_POOL_LOCK:
                    _WARM_CHECKED_OUT = False
                self._owns_warm_slot = False
            raise
        self._mcp_session_gen += 1

    async def _discard_and_reopen_mcp_session(self) -> None:
        """强制丢弃已断线的旧 MCP 会话，重新建立全新会话连接。"""
        keep_warm_ownership = self._owns_warm_slot
        await self._stop_isolated_mcp_session(release_warm_slot=False)
        self._owns_warm_slot = keep_warm_ownership
        if isinstance(self._mcp_client, AmapMCPClient):
            self._mcp_client = AmapMCPClient(
                api_key=self._mcp_client._api_key,
                base_url=self._mcp_client._base_url,
                read_timeout_seconds=self._mcp_client._read_timeout_seconds,
                http_client=self._mcp_client._http_client,
            )
        else:
            for attr, val in (("_session", None), ("_exit_stack", None), ("is_connected", False)):
                if hasattr(self._mcp_client, attr):
                    try:
                        setattr(self._mcp_client, attr, val)
                    except AttributeError:
                        pass

        # 直接在当前槽位开启新连接（若原本持有热槽位，保持检出状态以便请求结束时归还新连接）
        saved_allow = self._allow_warm_pool
        self._allow_warm_pool = False
        try:
            await self._start_isolated_mcp_session()
        finally:
            self._allow_warm_pool = saved_allow

    async def _stop_isolated_mcp_session(self, release_warm_slot: bool = True) -> None:
        """安全归还预热会话槽位，或通知独立后台 MCP 会话协程退出。"""
        global _WARM_MCP_CLIENT, _WARM_HOLDER_TASK, _WARM_STOP_EVENT, _WARM_API_KEY, _WARM_CHECKED_OUT

        if (
            release_warm_slot
            and self._owns_warm_slot
            and not self._mcp_broken
            and isinstance(self._mcp_client, AmapMCPClient)
            and self._mcp_holder_task is not None
            and not self._mcp_holder_task.done()
        ):
            async with _WARM_POOL_LOCK:
                _WARM_MCP_CLIENT = self._mcp_client
                _WARM_HOLDER_TASK = self._mcp_holder_task
                _WARM_STOP_EVENT = self._mcp_stop_event
                _WARM_API_KEY = self._mcp_client._api_key
                _WARM_CHECKED_OUT = False
            self._mcp_holder_task = None
            self._mcp_stop_event = None
            self._owns_warm_slot = False
            return

        stop_evt = self._mcp_stop_event
        holder_task = self._mcp_holder_task
        self._mcp_stop_event = None
        self._mcp_holder_task = None
        if release_warm_slot and self._owns_warm_slot:
            async with _WARM_POOL_LOCK:
                _WARM_MCP_CLIENT = None
                _WARM_HOLDER_TASK = None
                _WARM_STOP_EVENT = None
                _WARM_CHECKED_OUT = False
            self._owns_warm_slot = False

        if stop_evt is not None:
            stop_evt.set()
        if holder_task is not None:
            try:
                await asyncio.wait_for(holder_task, timeout=3.0)
            except asyncio.TimeoutError:
                holder_task.cancel()
                try:
                    await holder_task
                except BaseException:
                    pass
            except BaseException as close_exc:
                if not isinstance(close_exc, asyncio.CancelledError):
                    safe_close = self._sanitize_secrets(
                        format_unpacked_exception_summary(close_exc)
                    )
                    logger.warning("关闭高德 MCP 会话时捕获底层异常（已忽略）：%s", safe_close)

    async def __aenter__(self) -> TripAgent:
        """进入异步上下文：建立隔离的高德 MCP 长连接，并在启动时自动加载与转换全部工具（支持瞬时网络握手抖动自动重试 1 次）。"""
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                await self._start_isolated_mcp_session()
                self._in_context = True
                await self.initialize()
                return self
            except Exception as exc:
                last_exc = exc
                self._in_context = False
                await self._stop_isolated_mcp_session()
                if attempt == 0:
                    reason = self._sanitize_secrets(
                        format_unpacked_exception_summary(exc)
                    )
                    logger.warning(
                        "首次连接高德 MCP 握手波动（%s），0.4s 后自动重试...",
                        reason,
                    )
                    await asyncio.sleep(0.4)
        assert last_exc is not None
        raise last_exc

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """退出异步上下文，安全关闭高德 MCP 连接与大模型客户端（任何关闭期残余异常均不会覆盖已完成的结果）。"""
        self._in_context = False
        await self._stop_isolated_mcp_session()
        try:
            await self._llm_client.close()
        except Exception as close_exc:
            safe_err = self._sanitize_secrets(
                format_unpacked_exception_summary(close_exc)
            )
            logger.warning("关闭大模型客户端时捕获异常（已忽略）：%s", safe_err)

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
        """获取高德 MCP 工具列表并转换成 OpenAI `tools` 格式（进程内首次获取后全局缓存复用）。"""
        global _CACHED_MCP_TOOLS, _CACHED_OPENAI_TOOLS

        use_process_cache = isinstance(self._mcp_client, AmapMCPClient)
        if (
            use_process_cache
            and _CACHED_MCP_TOOLS is not None
            and _CACHED_OPENAI_TOOLS is not None
        ):
            self._mcp_tools = copy.deepcopy(_CACHED_MCP_TOOLS)
            self._openai_tools = copy.deepcopy(_CACHED_OPENAI_TOOLS)
            return self.openai_tools

        if use_process_cache:
            async with _TOOLS_CACHE_LOCK:
                if _CACHED_MCP_TOOLS is None or _CACHED_OPENAI_TOOLS is None:
                    raw_tools = await self._mcp_client.list_tools()
                    converted = [
                        self._mcp_tool_to_openai_tool(tool) for tool in raw_tools
                    ]
                    _CACHED_MCP_TOOLS = copy.deepcopy(raw_tools)
                    _CACHED_OPENAI_TOOLS = copy.deepcopy(converted)
                    logger.info(
                        "首次拉取并缓存高德 MCP 工具列表：共 %d 个工具（后续请求进程内直接复用）",
                        len(raw_tools),
                    )
                self._mcp_tools = copy.deepcopy(_CACHED_MCP_TOOLS)
                self._openai_tools = copy.deepcopy(_CACHED_OPENAI_TOOLS)
                return self.openai_tools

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
        cleaned = text
        amap_key = getattr(self._mcp_client, "_api_key", "")
        js_key = os.getenv("AMAP_JS_KEY", "").strip()
        js_sec = os.getenv("AMAP_JS_SECURITY_CODE", "").strip()
        for secret in (self._llm_api_key, amap_key, js_key, js_sec):
            if secret and len(secret) >= 6 and secret in cleaned:
                cleaned = cleaned.replace(secret, "****")
        return cleaned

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
    def extract_map_data_from_personal_map_args(
        arguments: dict[str, Any],
        city_hint: str = "",
    ) -> dict[str, Any] | None:
        """从 `maps_schema_personal_map` 的调用参数中提取结构化点位与路线数据（不依赖大模型额外编坐标）。"""
        if not isinstance(arguments, dict) or not arguments:
            return None

        org_name = str(
            arguments.get("orgName") or arguments.get("title") or "专属行程路线"
        ).strip()
        raw_lines = arguments.get("lineList")
        if not isinstance(raw_lines, list) or not raw_lines:
            fallback_pts = arguments.get("pointInfoList") or arguments.get("points")
            if isinstance(fallback_pts, list) and fallback_pts:
                raw_lines = [{"title": org_name, "pointInfoList": fallback_pts}]
            else:
                return None

        all_points: list[dict[str, Any]] = []
        structured_routes: list[dict[str, Any]] = []

        for line_item in raw_lines:
            if not isinstance(line_item, dict):
                continue
            route_idx = len(structured_routes)
            route_name = str(
                line_item.get("title")
                or line_item.get("name")
                or line_item.get("lineName")
                or f"路线 {route_idx + 1}"
            ).strip()
            raw_pts = (
                line_item.get("pointInfoList")
                or line_item.get("points")
                or line_item.get("pointList")
                or []
            )
            if not isinstance(raw_pts, list):
                continue

            route_points: list[dict[str, Any]] = []
            for pt in raw_pts:
                if not isinstance(pt, dict):
                    continue
                raw_lon = (
                    pt.get("lon")
                    if pt.get("lon") is not None
                    else (
                        pt.get("lng")
                        if pt.get("lng") is not None
                        else pt.get("longitude")
                    )
                )
                raw_lat = (
                    pt.get("lat")
                    if pt.get("lat") is not None
                    else pt.get("latitude")
                )
                if (raw_lon is None or raw_lat is None) and isinstance(
                    pt.get("location"), str
                ):
                    loc_parts = [x.strip() for x in pt["location"].split(",")]
                    if len(loc_parts) == 2:
                        raw_lon, raw_lat = loc_parts[0], loc_parts[1]

                try:
                    lng_val = float(raw_lon)  # type: ignore[arg-type]
                    lat_val = float(raw_lat)  # type: ignore[arg-type]
                except (TypeError, ValueError):
                    continue

                if (
                    math.isnan(lng_val)
                    or math.isnan(lat_val)
                    or not (-180.0 <= lng_val <= 180.0)
                    or not (-90.0 <= lat_val <= 90.0)
                    or (lng_val == 0.0 and lat_val == 0.0)
                ):
                    continue

                seq_in_route = len(route_points) + 1
                global_seq = len(all_points) + 1
                pt_name = str(pt.get("name") or f"第 {seq_in_route} 站").strip()

                pt_record = {
                    "order": seq_in_route,
                    "global_order": global_seq,
                    "name": pt_name,
                    "lng": round(lng_val, 6),
                    "lat": round(lat_val, 6),
                    "route_index": route_idx,
                    "route_name": route_name,
                }
                route_points.append(pt_record)
                all_points.append(pt_record)

            if route_points:
                structured_routes.append(
                    {
                        "route_index": route_idx,
                        "route_name": route_name,
                        "points": route_points,
                    }
                )

        if not all_points:
            return None

        return {
            "title": org_name,
            "city": city_hint,
            "points": all_points,
            "routes": structured_routes,
        }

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
        if self.max_tokens is not None:
            req_kwargs["max_tokens"] = self.max_tokens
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
        finish_reason: str | None = None

        if hasattr(response, "__aiter__"):
            async for chunk in response:
                choices = getattr(chunk, "choices", None)
                if not choices:
                    continue
                chunk_finish_reason = getattr(choices[0], "finish_reason", None)
                if chunk_finish_reason:
                    finish_reason = str(chunk_finish_reason)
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
            choice_finish = getattr(response.choices[0], "finish_reason", None)
            if choice_finish:
                finish_reason = str(choice_finish)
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

        self._last_finish_reason = finish_reason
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
        """确保在单次规划过程中复用隔离的高德 MCP 会话，且已完成工具列表自动转换。"""
        if self._in_context or not hasattr(self._mcp_client, "__aenter__"):
            if hasattr(self._mcp_client, "__aenter__") and not getattr(
                self._mcp_client, "is_connected", False
            ):
                await self._start_isolated_mcp_session()
            if not self._openai_tools:
                await self.initialize()
            yield
            return

        await self._start_isolated_mcp_session()
        try:
            if not self._openai_tools:
                await self.initialize()
            yield
        finally:
            await self._stop_isolated_mcp_session()

    async def _call_mcp_tool_with_recovery(
        self,
        tool_name: str,
        parsed_args: dict[str, Any],
    ) -> dict[str, Any]:
        """调用高德 MCP 工具；按异常类型（ConnectError / ClosedResourceError / 'connection closed'）判定断线，丢弃旧会话重连重试 1 次。"""
        if hasattr(self._mcp_client, "__aenter__") and self._mcp_session_gen == 0:
            async with self._mcp_reconnect_lock:
                if self._mcp_session_gen == 0:
                    await self._start_isolated_mcp_session()

        gen_before = self._mcp_session_gen
        try:
            return await self._mcp_client.call_tool(tool_name, parsed_args)
        except Exception as first_exc:
            if hasattr(self._mcp_client, "__aenter__") and is_recoverable_mcp_disconnect(
                first_exc
            ):
                first_reason = self._sanitize_secrets(
                    format_unpacked_exception_summary(first_exc)
                )
                logger.warning(
                    "工具 `%s` 调用捕获断线异常（%s），正在丢弃旧会话并重建连接重试 1 次...",
                    tool_name,
                    first_reason,
                )
                try:
                    async with self._mcp_reconnect_lock:
                        if self._mcp_session_gen == gen_before:
                            await self._discard_and_reopen_mcp_session()
                    return await self._mcp_client.call_tool(tool_name, parsed_args)
                except Exception:
                    self._mcp_broken = True
                    raise
            raise

    @staticmethod
    def _extract_verified_places_from_tool(
        tool_name: str,
        parsed_args: dict[str, Any],
        mcp_result: dict[str, Any],
    ) -> tuple[set[str], set[str], set[str], list[tuple[str, str]]]:
        """从单次成功的高德 MCP 工具调用结果中提取真实返回的地点名称、POI ID、详情查询地点与专属地图站点。"""
        verified_names: set[str] = set()
        verified_poi_ids: set[str] = set()
        detail_queried_names: set[str] = set()
        personal_map_items: list[tuple[str, str]] = []

        if mcp_result.get("is_error"):
            return (
                verified_names,
                verified_poi_ids,
                detail_queried_names,
                personal_map_items,
            )

        data = mcp_result.get("data")
        if data is None:
            raw_txt = str(mcp_result.get("text") or "").strip()
            if raw_txt.startswith("{"):
                try:
                    data = json.loads(raw_txt)
                except Exception:
                    data = None

        if isinstance(data, dict):
            # 1) maps_text_search / maps_around_search 返回的 pois 列表（仅用于判断 verified 真假，不用于反向捞正文候选）
            pois = data.get("pois")
            if isinstance(pois, list):
                for p in pois:
                    if not isinstance(p, dict):
                        continue
                    p_name = str(p.get("name") or "").strip()
                    p_id = str(p.get("id") or "").strip()
                    if p_name:
                        verified_names.add(p_name)
                    if p_id:
                        verified_poi_ids.add(p_id)

            # 2) maps_search_detail 实际查询过详情的单点
            if data.get("name") and (
                tool_name == "maps_search_detail"
                or data.get("location")
                or data.get("id")
            ):
                d_name = str(data.get("name") or "").strip()
                d_id = str(data.get("id") or parsed_args.get("id") or "").strip()
                if d_name:
                    verified_names.add(d_name)
                    if tool_name == "maps_search_detail":
                        detail_queried_names.add(d_name)
                if d_id:
                    verified_poi_ids.add(d_id)

            # 3) maps_geo 地理编码成功返回坐标时，仅在 level 命中精细白名单时记录所核实的地址名
            geo_list = data.get("results") or data.get("geocodes")
            if (
                isinstance(geo_list, list)
                and geo_list
                and isinstance(geo_list[0], dict)
                and geo_list[0].get("location")
            ):
                geo_level = str(geo_list[0].get("level") or "").strip()
                if geo_level in VERIFIED_GEO_LEVELS or not geo_level:
                    if geo_level in VERIFIED_GEO_LEVELS:
                        queried_addr = str(parsed_args.get("address") or "").strip()
                        if queried_addr:
                            verified_names.add(queried_addr)
                    for g_item in geo_list[:2]:
                        if isinstance(g_item, dict):
                            item_level = str(g_item.get("level") or "").strip()
                            if item_level and item_level not in VERIFIED_GEO_LEVELS:
                                continue
                            for key in ("building", "neighborhood"):
                                val = g_item.get(key)
                                if isinstance(val, str) and val.strip():
                                    verified_names.add(val.strip())

            # 4) maps_regeocode 逆地理编码返回的周边 POI / AOI
            if tool_name == "maps_regeocode" or isinstance(data.get("regeocode"), dict):
                regeo = (
                    data.get("regeocode")
                    if isinstance(data.get("regeocode"), dict)
                    else data
                )
                for list_key in ("pois", "aois"):
                    sub_list = regeo.get(list_key)
                    if isinstance(sub_list, list):
                        for item in sub_list:
                            if isinstance(item, dict) and item.get("name"):
                                verified_names.add(str(item["name"]).strip())

        # 5) maps_schema_personal_map 传入的路线站点列表（记录站点名称及关联 poiId）
        if tool_name == "maps_schema_personal_map" and isinstance(parsed_args, dict):
            raw_lines = parsed_args.get("lineList")
            if not isinstance(raw_lines, list) or not raw_lines:
                fb_pts = parsed_args.get("pointInfoList") or parsed_args.get("points")
                raw_lines = (
                    [{"pointInfoList": fb_pts}] if isinstance(fb_pts, list) else []
                )
            for line_obj in raw_lines:
                if not isinstance(line_obj, dict):
                    continue
                pts = (
                    line_obj.get("pointInfoList")
                    or line_obj.get("points")
                    or line_obj.get("pointList")
                    or []
                )
                if not isinstance(pts, list):
                    continue
                for pt in pts:
                    if not isinstance(pt, dict):
                        continue
                    pt_name = str(pt.get("name") or "").strip()
                    pt_id = str(pt.get("poiId") or pt.get("id") or "").strip()
                    if pt_name:
                        personal_map_items.append((pt_name, pt_id))

        return (
            verified_names,
            verified_poi_ids,
            detail_queried_names,
            personal_map_items,
        )

    @staticmethod
    def _compact_data_for_llm(tool_name: str, data: Any) -> str | None:
        """精简高德返回结果中的超长坐标串（polyline）与冗余列表，保留核心空间字段以加速大模型推理。"""
        if not isinstance(data, dict):
            return None

        # 1) POI 搜索结果：过滤纯停车场干扰项（有足够景点时），保留前 8 条核心 POI 信息
        if isinstance(data.get("pois"), list):
            raw_pois = [p for p in data["pois"] if isinstance(p, dict)]
            non_parking = [
                p for p in raw_pois if "停车场" not in str(p.get("name") or "")
            ]
            chosen = non_parking if len(non_parking) >= 3 else raw_pois
            keep_keys = (
                "id",
                "name",
                "address",
                "location",
                "cityname",
                "adname",
                "type",
                "biz_ext",
                "distance",
            )
            slim_pois = [
                {k: p[k] for k in keep_keys if p.get(k) not in (None, "", [])}
                for p in chosen[:8]
            ]
            return json.dumps(
                {"total_found": len(raw_pois), "pois": slim_pois},
                ensure_ascii=False,
            )

        # 2) POI 详情：剔除冗长图片 URL 列表，完整保留 id、location、开放时间、票价等关键字段
        if tool_name == "maps_search_detail" or ("photos" in data and "location" in data):
            slim_detail = {
                k: v
                for k, v in data.items()
                if k != "photos" and v not in (None, "", [])
            }
            return json.dumps(slim_detail, ensure_ascii=False)

        # 3) 路径规划：递归剥离数千字符的 polyline / tmcs 轨迹串，保留前 2 条推荐方案的距离、耗时与换乘信息
        if "direction" in tool_name or "route" in data or "paths" in data or "transits" in data:
            drop_keys = {"polyline", "tmcs", "cities", "districts"}

            def _strip_heavy(obj: Any, depth: int = 0) -> Any:
                if depth > 7:
                    return None
                if isinstance(obj, dict):
                    out: dict[str, Any] = {}
                    for k, v in obj.items():
                        if k in drop_keys or v in (None, "", []):
                            continue
                        if k in ("paths", "transits") and isinstance(v, list):
                            out[k] = [_strip_heavy(x, depth + 1) for x in v[:2]]
                        elif k == "steps" and isinstance(v, list):
                            out[k] = [_strip_heavy(x, depth + 1) for x in v[:10]]
                        else:
                            cleaned_v = _strip_heavy(v, depth + 1)
                            if cleaned_v not in (None, "", []):
                                out[k] = cleaned_v
                    return out
                if isinstance(obj, list):
                    return [_strip_heavy(x, depth + 1) for x in obj[:6]]
                return obj

            return json.dumps(_strip_heavy(data), ensure_ascii=False)

        return None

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
            mcp_result = await self._call_mcp_tool_with_recovery(tool_name, parsed_args)
            duration_sec = time.perf_counter() - start_perf
            is_error = bool(mcp_result.get("is_error", False))

            raw_output = mcp_result.get("text") or ""
            if not raw_output and mcp_result.get("data") is not None:
                raw_output = json.dumps(mcp_result["data"], ensure_ascii=False)
            raw_output = self._sanitize_secrets(raw_output)

            compacted = (
                None
                if is_error or "amapuri://" in raw_output.lower()
                else self._compact_data_for_llm(tool_name, mcp_result.get("data"))
            )
            effective_output = (
                self._sanitize_secrets(compacted) if compacted else raw_output
            )

            if len(effective_output) > MAX_TOOL_OUTPUT_CHARS:
                tool_feedback = (
                    f"{effective_output[:MAX_TOOL_OUTPUT_CHARS]}\n...(结果过长，已截断后续内容)"
                )
            else:
                tool_feedback = effective_output or "工具调用成功，返回内容为空。"

            if is_error:
                tool_feedback = f"工具 `{tool_name}` 返回错误：{tool_feedback}"

            v_names, v_poi_ids, d_names, p_map_items = (
                self._extract_verified_places_from_tool(
                    tool_name, parsed_args, mcp_result
                )
            )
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
                "_verification_meta": (v_names, v_poi_ids, d_names, p_map_items),
            }
            return tool_feedback, trace_item

        except Exception as call_exc:
            duration_sec = time.perf_counter() - start_perf
            safe_err = self._sanitize_secrets(
                format_unpacked_exception_summary(call_exc)
            )
            logger.warning("工具 `%s` 调用失败（已回传模型自纠错）：%s", tool_name, safe_err)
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
        previous_plan: str | None = None,
        original_query: str | None = None,
        previous_verified_places: list[str] | None = None,
    ) -> dict[str, Any]:
        """执行 ReAct 循环（支持初次规划与基于上一版底稿的多轮增量修改），完成出行规划。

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

        clean_prev_plan = self._sanitize_secrets((previous_plan or "").strip())
        if len(clean_prev_plan) > MAX_PREVIOUS_PLAN_LENGTH:
            clean_prev_plan = (
                f"{clean_prev_plan[:MAX_PREVIOUS_PLAN_LENGTH]}\n...(上一版行程过长，后续已截断)"
            )
        clean_orig_query = self._sanitize_secrets((original_query or "").strip())
        if len(clean_orig_query) > MAX_ORIGINAL_QUERY_LENGTH:
            clean_orig_query = clean_orig_query[:MAX_ORIGINAL_QUERY_LENGTH]
        is_revision = bool(clean_prev_plan)

        overall_start = time.perf_counter()
        self._last_finish_reason = None
        llm_duration_total = 0.0
        tool_duration_total = 0.0
        trace: list[dict[str, Any]] = []
        step_counter = 0
        latest_tool_amap_uri: str | None = None
        detected_city: str = ""
        verified_amap_names: set[str] = set()
        verified_poi_ids: set[str] = set()
        detail_queried_places: set[str] = set()
        inherited_verified_places: set[str] = set()
        latest_personal_map_items: list[tuple[str, str]] = []

        # 仅在多轮修改请求（携带 previous_plan）时继承上一轮已核实地点；全新规划严格忽略此字段
        if is_revision and previous_verified_places:
            for raw_prev_place in previous_verified_places[
                :MAX_PREVIOUS_VERIFIED_PLACES_COUNT
            ]:
                if isinstance(raw_prev_place, str):
                    clean_prev_place = self._sanitize_secrets(raw_prev_place.strip())[
                        :MAX_SINGLE_PLACE_NAME_LENGTH
                    ]
                    if clean_prev_place:
                        verified_amap_names.add(clean_prev_place)
                        inherited_verified_places.add(clean_prev_place)

        try:
            async with self._ensure_ready_session():
                # 每次请求动态获取当前北京时间与本周六/周日精确日期并注入系统提示词
                runtime_system_prompt = (
                    f"{build_beijing_date_prompt_block()}\n{self.system_prompt}"
                )
                if is_revision:
                    runtime_system_prompt = (
                        f"{runtime_system_prompt}\n{REVISION_RULES_PROMPT_BLOCK}"
                    )
                    messages: list[dict[str, Any]] = [
                        {"role": "system", "content": runtime_system_prompt},
                        {
                            "role": "user",
                            "content": clean_orig_query or "请帮我制定周末出行一日游行程",
                        },
                        {"role": "assistant", "content": clean_prev_plan},
                        {
                            "role": "user",
                            "content": (
                                f"请基于上方上一版行程底稿，按以下修改意见调整并输出**完整的新版行程**：\n"
                                f"{user_query.strip()}\n\n"
                                "（提醒：若本次并非换城市/换人群等全新需求，请只修改点名部分，未提及的日期、其余时段安排、游览顺序与同行人尽量保持不变；"
                                "请调用高德工具核实新地点/新路线并调用 `maps_schema_personal_map` 同步更新完整新行程的所有站点地图，最后输出完整行程而非仅改动片段。）"
                            ),
                        },
                    ]
                else:
                    messages = [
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
                            verified_amap_names=verified_amap_names,
                            verified_poi_ids=verified_poi_ids,
                            detail_queried_places=detail_queried_places,
                            inherited_verified_places=inherited_verified_places,
                            personal_map_items=latest_personal_map_items,
                            city_hint=detected_city,
                            truncated=(self._last_finish_reason == "length"),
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
                    # 使用全局共享信号量控制瞬时并发为 3（匹配高德个人开发者 Key 的 3 QPS 配额）
                    base_step = step_counter
                    step_counter += len(tool_calls)
                    tool_batch_start = time.perf_counter()

                    async def _run_parallel_tool(
                        batch_offset: int,
                        assigned_step: int,
                        tc_obj: _StreamedToolCall,
                    ) -> tuple[str, dict[str, Any]]:
                        nonlocal latest_tool_amap_uri, detected_city, latest_personal_map_items
                        t_name = tc_obj.name
                        raw_args = tc_obj.arguments or "{}"
                        preview_args = self._parse_arguments_preview(raw_args)

                        arg_city = preview_args.get("city")
                        if isinstance(arg_city, str) and arg_city.strip() and not detected_city:
                            detected_city = arg_city.strip()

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
                            await asyncio.sleep(batch_offset * 0.04)

                        async with _AMAP_QPS_SEM:
                            feedback, t_item = await self._execute_single_tool(
                                step_index=assigned_step,
                                round_index=round_idx,
                                tool_name=t_name,
                                raw_arguments=raw_args,
                            )

                        v_meta = t_item.pop("_verification_meta", None)
                        if v_meta is not None:
                            v_names_sub, v_ids_sub, d_names_sub, p_map_sub = v_meta
                            verified_amap_names.update(v_names_sub)
                            verified_poi_ids.update(v_ids_sub)
                            detail_queried_places.update(d_names_sub)
                            if p_map_sub:
                                latest_personal_map_items = p_map_sub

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

                        # 网页地图数据生成：缺少 AMAP_JS_KEY 时安全跳过；任何地图异常均用 try/except 隔离并记警告日志
                        if t_name == "maps_schema_personal_map" and not t_item["is_error"]:
                            try:
                                if not is_amap_js_key_configured():
                                    logger.info(
                                        "检测到未配置 AMAP_JS_KEY，已安全跳过 map_data 事件推送（规划与二维码照常进行）。"
                                    )
                                else:
                                    structured_map = (
                                        self.extract_map_data_from_personal_map_args(
                                            t_item["arguments"],
                                            city_hint=detected_city,
                                        )
                                    )
                                    if structured_map is not None:
                                        await self._emit_event(
                                            on_event,
                                            {
                                                "type": "map_data",
                                                **structured_map,
                                            },
                                        )
                            except Exception as map_exc:
                                safe_map_err = self._sanitize_secrets(
                                    format_unpacked_exception_summary(map_exc)
                                )
                                logger.warning(
                                    "生成或推送 map_data 时发生异常，已安全跳过（不影响 Agent 主流程）：%s",
                                    safe_map_err,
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

                    # 在第 1、2 轮工具结果末尾附加剩余轮次倒计时提醒，确保模型在第 3 轮（最后一轮工具机会）准时调用专属地图工具
                    if messages and messages[-1].get("role") == "tool":
                        if round_idx == 1 and self.max_iterations == 3:
                            messages[-1]["content"] += (
                                "\n\n【系统轮次进度：已完成第 1/3 轮工具调用。第 2 轮请仅针对最终选定的最多 3 个核心点位（含上午主点、下午主点及雨天室内替换点，勿再搜新词）并发调用 "
                                "`maps_search_detail` 获取坐标与开放时间，以便第 3 轮生成专属地图与核实路线！】"
                            )
                        elif (
                            round_idx == self.max_iterations - 1
                            and latest_tool_amap_uri is None
                        ):
                            messages[-1]["content"] += (
                                f"\n\n【系统最后轮次提醒：已完成第 {round_idx}/{self.max_iterations} 轮工具调用！"
                                f"下一轮（第 {self.max_iterations} 轮）是最后一次调用工具的机会，结束后将关闭全部工具。"
                                "请务必在下一轮同一批 tool_calls 中并发调用：① `maps_schema_personal_map`（必调！使用已获取真实经纬度与 poiId 的点位生成专属行程地图）"
                                "+ ② 尽量用满 2 段核心路径规划工具（地图工具加 2 段路线，总调用数不超过 3 个）！】"
                            )

                # 已完成第 3 轮工具调用，下一次请求不再提供 tools，追加提示强制模型直接输出最终行程
                final_force_prompt = (
                    "信息已足够，请基于上一版底稿（若非全新需求仅修改点名部分、其余尽量保留），直接输出完整的新版最终行程（不要只输出改动部分）"
                    if is_revision
                    else "信息已足够，请直接输出最终行程"
                )
                messages.append(
                    {
                        "role": "user",
                        "content": final_force_prompt,
                    }
                )
                summary_round = self.max_iterations + 1
                if on_round_start is not None:
                    on_round_start(summary_round, summary_round)
                await self._emit_event(
                    on_event,
                    {
                        "type": "round_start",
                        "round": summary_round,
                        "max_rounds": summary_round,
                    },
                )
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
                    verified_amap_names=verified_amap_names,
                    verified_poi_ids=verified_poi_ids,
                    detail_queried_places=detail_queried_places,
                    inherited_verified_places=inherited_verified_places,
                    personal_map_items=latest_personal_map_items,
                    city_hint=detected_city,
                    truncated=(self._last_finish_reason == "length"),
                    on_event=on_event,
                )

        except Exception as exc:
            unpacked_detail = self._sanitize_secrets(
                format_unpacked_exception_summary(exc)
            )
            full_tb = self._sanitize_secrets(
                "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            )
            logger.error(
                "[TripAgent 规划异常] 拆解后的真实子异常：%s\n完整堆栈：\n%s",
                unpacked_detail,
                full_tb,
            )
            friendly_msg = self._sanitize_secrets(format_friendly_user_error(exc))
            await self._emit_event(
                on_event,
                {
                    "type": "error",
                    "message": friendly_msg,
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
        verified_amap_names: set[str] | None = None,
        verified_poi_ids: set[str] | None = None,
        detail_queried_places: set[str] | None = None,
        inherited_verified_places: set[str] | None = None,
        personal_map_items: list[tuple[str, str]] | None = None,
        city_hint: str = "",
        truncated: bool = False,
        on_event: EventCallback | None = None,
    ) -> dict[str, Any]:
        """整理最终输出、程序化计算地点高德核验状态、过滤正文 amapuri:// 链接并发送 `final` 事件。"""
        raw_sanitized = self._sanitize_secrets(final_answer)
        # 先提取专属地图链接供二维码卡片使用，再从正文中彻底移除所有 amapuri:// 原始链接
        amap_uri = fallback_amap_uri or self._extract_amap_uri(raw_sanitized)
        cleaned_answer = self._strip_amap_uris(raw_sanitized).strip()

        # 若专属地图站点所绑定的 poiId 已在本次高德查询返回结果中出现，将该站点名纳入本次已核实集合
        effective_verified_names: set[str] = set(verified_amap_names or set())
        known_poi_ids: set[str] = set(verified_poi_ids or set())
        map_station_names: list[str] = []
        for st_name, st_poi_id in personal_map_items or []:
            map_station_names.append(st_name)
            if st_poi_id and st_poi_id in known_poi_ids:
                effective_verified_names.add(st_name)

        place_verifications = build_place_verifications(
            answer_markdown=cleaned_answer,
            verified_amap_names=effective_verified_names,
            personal_map_stations=map_station_names,
            detail_queried_places=detail_queried_places,
            inherited_verified_places=inherited_verified_places,
            city_hint=city_hint,
        )

        total_sec = round(time.perf_counter() - overall_start, 2)
        llm_sec = round(llm_duration_total, 2)
        tool_sec = round(tool_duration_total, 2)
        tool_count = len(trace)
        verified_cnt = sum(1 for p in place_verifications if p.get("verified"))

        logger.info(
            "规划完成 | 总耗时: %.2fs | 模型轮数: %d 轮 | 工具调用: %d 次 | 模型思考/生成耗时: %.2fs | 工具总耗时: %.2fs | 地点核验: %d/%d 已核实 | LLM_THINKING=%s",
            total_sec,
            rounds_used,
            tool_count,
            llm_sec,
            tool_sec,
            verified_cnt,
            len(place_verifications),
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
            "place_verifications": place_verifications,
            "truncated": bool(truncated),
        }
        await self._emit_event(
            on_event,
            {
                "type": "final",
                **result_payload,
            },
        )
        return result_payload

    async def stream_events(
        self,
        user_query: str,
        previous_plan: str | None = None,
        original_query: str | None = None,
        previous_verified_places: list[str] | None = None,
    ) -> AsyncIterator[dict[str, Any]]:
        """异步生成器接口：流式逐条产出 `round_start` / `tool_start` / `tool_end` / `answer_delta` / `final` / `error` 事件。"""
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        async def _producer() -> None:
            try:
                await self.run(
                    user_query,
                    on_event=queue.put,
                    previous_plan=previous_plan,
                    original_query=original_query,
                    previous_verified_places=previous_verified_places,
                )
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
