r"""TripAgent 终端独立测试脚本（第 2 步验收脚本）。

用法：
1. 默认测试（深圳高新园带 6 岁娃一日游）：
   .\.venv\Scripts\python.exe scripts/test_agent.py
2. 自定义一句话需求测试：
   .\.venv\Scripts\python.exe scripts/test_agent.py "这周日我和朋友从广州珠江新城出发，预算300元，想逛文艺街区和美食，帮我规划一天"
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from dotenv import load_dotenv

# 将项目根目录加入模块搜索路径，确保直接运行 `python scripts/test_agent.py` 时能导入 backend
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.agent import LLM_PLACEHOLDER_KEYS, TripAgent  # noqa: E402
from backend.amap_mcp_client import PLACEHOLDER_KEYS, AmapMCPClient  # noqa: E402

DEFAULT_QUERY = "这周六我带 6 岁孩子从深圳高新园地铁站出发，预算 500 元以内，不想太累，帮我安排一天"


def _configure_utf8_console() -> None:
    """确保 Windows PowerShell / CMD 终端中文与 Emoji 输出不乱码。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def _print_section(title: str) -> None:
    print(f"\n{'=' * 72}")
    print(f"  {title}")
    print(f"{'=' * 72}")


def _safe_display_url(raw_url: str) -> str:
    """仅保留协议、域名与路径，剥离任何可能携带鉴权信息的查询参数。"""
    if not raw_url:
        return "（使用 OpenAI 官方默认地址）"
    parts = urlsplit(raw_url)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _sanitize_error_text(text: str, secrets: list[str]) -> str:
    """确保报错日志中不会意外打印出任何密钥。"""
    cleaned = text
    for sec in secrets:
        if sec and len(sec) >= 6 and sec in cleaned:
            cleaned = cleaned.replace(sec, "****")
    return cleaned


def _print_live_round(round_idx: int, max_rounds: int) -> None:
    """每轮请求大模型前实时刷新状态，避免用户以为程序卡死。"""
    print(
        f"🤔 [第 {round_idx}/{max_rounds} 轮] 正在请求大模型推理下一步行动，请稍候...",
        flush=True,
    )


def _print_live_tool_step(item: dict[str, Any]) -> None:
    """每完成一次高德 MCP 工具调用，实时在终端打印工具名、参数、耗时与摘要。"""
    status_icon = "✅" if not item["is_error"] else "⚠️"
    args_str = json.dumps(item["arguments"], ensure_ascii=False)
    print(
        f"  {status_icon} [Step {item['step']:02d} | 第 {item['round']} 轮] "
        f"工具：{item['tool_name']}  (耗时：{item['duration_sec']:.2f}s / {item['duration_ms']:.1f}ms)",
        flush=True,
    )
    print(f"     ├─ 参数：{args_str}", flush=True)
    print(f"     └─ 摘要：{item['summary']}\n", flush=True)


async def run_agent_test(user_query: str) -> int:
    """加载配置、启动 TripAgent 并打印完整工具调用链路与最终行程。"""
    env_path = PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=env_path)

    amap_key = os.getenv("AMAP_API_KEY", "").strip()
    llm_key = os.getenv("LLM_API_KEY", "").strip()
    llm_base_url = os.getenv("LLM_BASE_URL", "").strip()
    llm_model = os.getenv("LLM_MODEL", "").strip()

    # 1. 检查必填环境变量（全程绝不打印任何 Key 明文）
    missing_items: list[str] = []
    if amap_key in PLACEHOLDER_KEYS:
        missing_items.append("AMAP_API_KEY（高德开放平台 Web 服务 Key）")
    if llm_key in LLM_PLACEHOLDER_KEYS:
        missing_items.append("LLM_API_KEY（大模型 API Key）")
    if not llm_model:
        missing_items.append("LLM_MODEL（大模型名称，如 deepseek-chat / qwen-plus / gpt-4o-mini）")

    if missing_items:
        _print_section("配置检查未通过：请先完善 .env 文件")
        print(f"配置文件路径：{env_path}\n")
        print("以下必填项尚未配置：")
        for item in missing_items:
            print(f"  - {item}")
        print("\n配置示例（如使用 DeepSeek 或通义千问等 OpenAI 兼容接口）：")
        print("  LLM_API_KEY=你的真实密钥")
        print("  LLM_BASE_URL=https://api.deepseek.com")
        print("  LLM_MODEL=deepseek-chat")
        return 1

    mcp_client = AmapMCPClient(api_key=amap_key)

    _print_section("1. 启动 TripAgent 并自动加载高德 MCP 工具")
    print(f"🔗 高德 MCP 端点（已脱敏）：{mcp_client.masked_url}", flush=True)
    print(f"🤖 大模型接口地址        ：{_safe_display_url(llm_base_url)}", flush=True)
    print(f"🧠 使用模型名称          ：{llm_model}", flush=True)
    print("⏳ 正在建立高德 MCP 长连接并拉取工具列表...", flush=True)

    agent_instance = TripAgent(
        mcp_client=mcp_client,
        llm_api_key=llm_key,
        llm_base_url=llm_base_url,
        llm_model=llm_model,
        max_iterations=8,
    )

    try:
        async with agent_instance as agent:
            print(
                f"✅ 高德 MCP 工具已自动转换为 OpenAI tools 格式：共 {len(agent.openai_tools)} 个工具可用",
                flush=True,
            )

            _print_section("2. 发送用户需求并执行 ReAct 工具调用循环")
            print(f"💬 用户需求：「{user_query}」\n", flush=True)

            result = await agent.run(
                user_query,
                on_tool_call=_print_live_tool_step,
                on_round_start=_print_live_round,
            )

            trace = result["trace"]
            _print_section("3. Agent 调用链路统计（Trace 汇总）")
            print(
                f"📊 总耗时 {result['total_duration_sec']:.2f} 秒 | "
                f"模型轮数 {result['rounds_used']} 轮 | "
                f"工具调用 {len(trace)} 次 | "
                f"模型思考/生成耗时 {result.get('llm_duration_sec', 0):.2f} 秒 | "
                f"工具总耗时 {result.get('tool_duration_sec', 0):.2f} 秒："
            )
            for t in trace:
                args_brief = json.dumps(t["arguments"], ensure_ascii=False)
                print(
                    f"  - #{t['step']:02d} {t['tool_name']} | "
                    f"耗时 {t['duration_sec']:.2f}s | 参数 {args_brief}"
                )

            _print_section("4. 最终生成的周末亲子出行行程方案")
            print(result["answer"] or "（模型未返回正文内容）")
            print(f"\n{'=' * 72}")
            print("🎉 TripAgent 端到端测试运行完成！")
            return 0

    except Exception as exc:
        _print_section("❌ TripAgent 运行发生异常")
        safe_detail = _sanitize_error_text(str(exc), [amap_key, llm_key])
        print(f"错误类型：{type(exc).__name__}")
        print(f"错误详情：{safe_detail}")

        # 若疑似模型名称填错（如 Model Not Exist / 400 / 404），自动查询该接口下可用的真实模型名列表
        available_models = await agent_instance.list_available_models()
        if available_models:
            print(f"\n💡 当前大模型接口实际支持的 LLM_MODEL 列表：{', '.join(available_models)}")
            if llm_model not in available_models:
                print(
                    f"   👉 注意：你当前在 .env 中填写的 `{llm_model}` 不在官方可用列表中，"
                    f"请将 .env 中的 LLM_MODEL 改为上述列表中的名称后再试！"
                )

        print("\n排查建议：")
        print("  1. 请确认 .env 中的 LLM_BASE_URL、LLM_MODEL 与 LLM_API_KEY 匹配且额度充足；")
        print("  2. 请确认所选模型支持 OpenAI Function Calling（Tool Calling）能力；")
        print("  3. 请确认当前网络（含本机系统代理）可正常访问大模型接口与 https://mcp.amap.com/mcp。")
        return 2


def main() -> None:
    _configure_utf8_console()
    custom_query = " ".join(sys.argv[1:]).strip()
    query = custom_query if custom_query else DEFAULT_QUERY
    exit_code = asyncio.run(run_agent_test(query))
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
