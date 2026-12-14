"""大模型 Tool Calling 编排引擎（ReAct 循环）。

功能职责：
1. 启动时连接高德官方 MCP Server，自动调用 `list_tools()` 并将全部 MCP 工具转换为 OpenAI Function Calling 格式；
2. 基于 ReAct（Reasoning + Acting）循环，让大模型自主决定何时查天气、搜景点、算路线耗时、生成专属地图；
3. 对单次工具调用异常进行兜底捕获并回传给模型自纠错，限制最大循环轮数防止死循环；
4. 记录每一步工具调用的名称、参数、结果摘要与耗时（trace），供终端调试与前端「Agent 调用链路」展示。
"""

from __future__ import annotations

import copy
import json
import os
import time
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator, Callable

from dotenv import load_dotenv
from openai import AsyncOpenAI

from backend.amap_mcp_client import AmapMCPClient

LLM_PLACEHOLDER_KEYS = {
    "",
    "your_llm_api_key_here",
    "your_api_key_here",
    "your_openai_api_key_here",
    "sk-xxx",
}

# 单次工具返回给大模型的最大字符数，避免极端情况下撑爆上下文窗口
MAX_TOOL_OUTPUT_CHARS = 12000

DEFAULT_SYSTEM_PROMPT = """你是一位专业的「周末与亲子出行空间智能规划师」，能够熟练调用高德地图官方工具为用户提供真实、可靠、轻松的出行方案。

在规划行程时，请严格遵循以下工作流（ReAct 思考与工具调用规范）：

1. 【第一步：先查目的地天气】
   - 首先调用天气查询工具（如 `maps_weather`）获取目的地城市的天气实况与未来预报。
   - 根据晴雨、气温情况判断策略：晴好天气以「室外公园/自然景区/乐园」为主方案，雨天或高温严寒以「室内科技馆/博物馆/海洋馆/商场亲子乐园」为主方案，同时构思好另一套天气备选方案。

2. 【第二步：搜索候选景点与配套点位】
   - 调用 POI 搜索工具（如关键词搜索 `maps_text_search`、周边搜索 `maps_around_search` 或详情查询 `maps_search_detail`）查找契合用户需求（孩子年龄、预算、体力节奏）的晴天室外景点、雨天室内备选场馆以及就餐地点。
   - 若用户给出的出发地是地标/地铁站名称而无经纬度，请先通过搜索或地理编码工具获取出发地的准确经纬度（注意高德坐标格式为 `经度,纬度`，如 `113.953,22.540`）。

3. 【第三步：用路径规划核实真实交通耗时】
   - 严禁凭空猜测路程时间！必须调用路径规划工具（公交地铁 `maps_direction_transit_integrated`、驾车 `maps_direction_driving` 或步行 `maps_direction_walking`）核实「出发地 → 各景点 → 返程」之间的真实交通方式与耗时。
   - 若用户带低龄儿童或强调“不想太累”，优先选择地铁直达/少换乘或短途打车组合，控制单程通勤时长。

4. 【第四步：生成高德专属地图链接】
   - 在敲定核心行程站点（具备准确的名称、经纬度或 POI ID）后，在输出最终答案前，请尽量调用 `maps_schema_personal_map` 工具，将主要行程点位生成高德专属个人地图链接，方便用户一键在手机高德地图打开。
   - 如果该工具因参数格式要求返回错误，可根据错误提示修正参数重试一次；若仍失败则直接进入最终总结，不要卡死。

5. 【第五步：输出清晰完整的最终行程】
   最终回复请使用清晰的中文 Markdown 结构，必须包含以下模块：
   - **🌤️ 目的地天气与出行贴士**：简述查询到的天气数据及带娃穿搭/装备建议；
   - **🌞 晴天主方案（时间轴行程）**：按时间轴（如 `09:30 - 10:00`）列出每一站安排，明确标注【交通方式 + 高德核实耗时】、【游玩内容与亲子亮点】、【单项预算估算】；
   - **🌧️ 雨天备选方案（时间轴行程）**：同样按时间轴给出室内轻松替代路线，包含【交通方式 + 耗时】、【场馆亮点】、【单项预算估算】；
   - **💰 预算汇总估算**：分类列出交通、门票、餐饮总计，确保符合用户预算要求；
   - **🗺️ 高德专属行程地图**：附上 `maps_schema_personal_map` 生成的专属地图链接（若成功生成）。

【高效调用提示】
- 同一轮对话中，互不依赖的多个查询（例如同时搜索室外公园和室内场馆，或同时测算两段路线耗时）请合并发起多个工具调用，尽量在 3~6 轮工具调用内完成全部信息收集。
"""


class TripAgent:
    """周末/亲子出行规划 Agent（基于 OpenAI Tool Calling + 高德官方 MCP）。"""

    def __init__(
        self,
        mcp_client: AmapMCPClient | None = None,
        llm_api_key: str | None = None,
        llm_base_url: str | None = None,
        llm_model: str | None = None,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_iterations: int = 8,
    ) -> None:
        """初始化 TripAgent，自动从 `.env` 读取大模型与高德配置（不打印任何密钥）。"""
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

        if resolved_llm_key in LLM_PLACEHOLDER_KEYS:
            raise ValueError(
                "未检测到有效的 LLM_API_KEY。请在项目根目录的 .env 文件中配置大模型密钥：\n"
                "LLM_API_KEY=你的大模型API_Key"
            )
        if not resolved_model:
            raise ValueError(
                "未检测到有效的 LLM_MODEL。请在项目根目录的 .env 文件中配置模型名称（例如 deepseek-chat / qwen-plus / gpt-4o-mini）：\n"
                "LLM_MODEL=你的模型名称"
            )

        self._llm_api_key = resolved_llm_key
        self.base_url = resolved_base_url or None
        self.model = resolved_model
        self.system_prompt = system_prompt
        self.max_iterations = max(1, max_iterations)

        # 初始化 OpenAI 兼容异步客户端（设置合理超时，避免网络异常时无限挂起）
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
            return [str(m.id) for m in getattr(models_page, "data", []) if getattr(m, "id", None)]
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

        # 确保顶层包含合法 JSON Schema 对象结构，兼容各类国产/海外 OpenAI 接口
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
        """脱敏辅助函数：确保异常信息或返回文本中绝不泄露任何 API Key。"""
        if not text:
            return text
        sanitized = text
        amap_key = getattr(self._mcp_client, "_api_key", "")
        for secret in (self._llm_api_key, amap_key):
            if secret and len(secret) >= 6 and secret in sanitized:
                sanitized = sanitized.replace(secret, "****")
        return sanitized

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
                    more = f" 等共 {len(pois)} 个地点" if len(pois) > len(names) else f"（共 {len(pois)} 个）"
                    return self._sanitize_secrets(f"找到：{', '.join(names)}{more}")
                return "未检索到匹配的 POI 地点（0 条）"

        # 3) 通用文本降级摘要（压缩换行与多余空白）
        raw_text = self._sanitize_secrets(str(result.get("text") or ""))
        compact = " ".join(raw_text.split())
        if not compact and data is not None:
            compact = self._sanitize_secrets(
                json.dumps(data, ensure_ascii=False)
            )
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

        # 2. 调用高德官方 MCP 工具（捕获网络波动、超时或参数错误，绝不让主程序崩溃）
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
    ) -> dict[str, Any]:
        """执行 ReAct 循环，完成用户出行需求规划。

        Args:
            user_query: 用户的一句话出行需求。
            on_tool_call: 可选回调函数，每次工具调用完成后立即触发（方便终端实时打印进度）。
            on_round_start: 可选回调函数，每轮请求大模型前触发（传入当前轮次与最大轮次）。

        Returns:
            dict:
                - answer (str): 大模型最终生成的完整行程文本（Markdown）
                - trace (list[dict]): 每一次高德 MCP 工具调用记录（工具名、参数、摘要、耗时等）
                - rounds_used (int): 实际经过的 ReAct 推理轮数
                - total_duration_sec (float): 整体规划总耗时（秒）
        """
        if not user_query or not user_query.strip():
            raise ValueError("出行需求 user_query 不能为空。")

        overall_start = time.perf_counter()
        trace: list[dict[str, Any]] = []
        step_counter = 0

        async with self._ensure_ready_session():
            messages: list[dict[str, Any]] = [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": user_query.strip()},
            ]

            for round_idx in range(1, self.max_iterations + 1):
                if on_round_start is not None:
                    on_round_start(round_idx, self.max_iterations)

                response = await self._llm_client.chat.completions.create(
                    model=self.model,
                    messages=messages,  # type: ignore[arg-type]
                    tools=self._openai_tools,  # type: ignore[arg-type]
                    tool_choice="auto",
                )
                assistant_msg = response.choices[0].message
                tool_calls = assistant_msg.tool_calls or []

                # 若模型不再请求任何工具调用，说明推理结束，直接返回最终行程方案
                if not tool_calls:
                    final_answer = (assistant_msg.content or "").strip()
                    total_sec = round(time.perf_counter() - overall_start, 2)
                    return {
                        "answer": final_answer,
                        "trace": trace,
                        "rounds_used": round_idx,
                        "total_duration_sec": total_sec,
                    }

                # 将本轮模型发起的 tool_calls 消息追加到对话历史
                assistant_history_item: dict[str, Any] = {
                    "role": "assistant",
                    "content": assistant_msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments or "{}",
                            },
                        }
                        for tc in tool_calls
                    ],
                }
                # 兼容部分推理模型（如 deepseek-reasoner）要求在多轮工具调用中保留 reasoning_content
                reasoning_content = getattr(assistant_msg, "reasoning_content", None)
                if reasoning_content is not None:
                    assistant_history_item["reasoning_content"] = reasoning_content

                messages.append(assistant_history_item)

                # 依次调用模型请求的每一个高德 MCP 工具，并将结果回传到 messages
                for tc in tool_calls:
                    step_counter += 1
                    tool_name = tc.function.name
                    raw_args = tc.function.arguments or "{}"

                    tool_feedback, trace_item = await self._execute_single_tool(
                        step_index=step_counter,
                        round_index=round_idx,
                        tool_name=tool_name,
                        raw_arguments=raw_args,
                    )
                    trace.append(trace_item)

                    if on_tool_call is not None:
                        on_tool_call(trace_item)

                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.id,
                            "content": tool_feedback,
                        }
                    )

            # 若达到最大循环轮数（例如 8 轮）仍未结束，强制请求模型基于已有信息汇总最终方案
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
            final_response = await self._llm_client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
            )
            final_answer = (final_response.choices[0].message.content or "").strip()
            total_sec = round(time.perf_counter() - overall_start, 2)
            return {
                "answer": final_answer,
                "trace": trace,
                "rounds_used": self.max_iterations,
                "total_duration_sec": total_sec,
            }

    # 提供语义化别名，方便外部调用 `await agent.plan(...)` 或 `await agent.run(...)`
    plan = run
