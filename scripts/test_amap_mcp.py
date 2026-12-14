"""高德官方 MCP Server (Streamable HTTP) 独立连通性验证脚本。

验证内容：
1. 连接高德官方 MCP Server 并打印全部暴露工具名称与简介；
2. 调用天气查询工具，查询「深圳」的天气；
3. 调用 POI 搜索工具，搜索「深圳南山区 亲子公园」并打印前 3 条结果。
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

# 将项目根目录加入模块搜索路径，确保直接运行 `python scripts/test_amap_mcp.py` 时可导入 backend
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.amap_mcp_client import PLACEHOLDER_KEYS, AmapMCPClient  # noqa: E402


def _configure_utf8_console() -> None:
    """确保 Windows PowerShell / CMD 终端中文输出不乱码。"""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8")
            except Exception:
                pass


def _print_section(title: str) -> None:
    print(f"\n{'=' * 68}")
    print(f"  {title}")
    print(f"{'=' * 68}")


def _pick_tool(
    tools: list[dict[str, Any]],
    preferred_names: tuple[str, ...],
    keyword_fallbacks: tuple[str, ...],
) -> dict[str, Any]:
    """优先按高德官方标准工具名匹配，若官方改名则按关键字兜底匹配。"""
    tool_map = {t["name"]: t for t in tools}
    for name in preferred_names:
        if name in tool_map:
            return tool_map[name]
    for tool in tools:
        lowered = f"{tool['name']} {tool['description']}".lower()
        if any(kw in lowered for kw in keyword_fallbacks):
            return tool
    raise RuntimeError(
        f"未在服务端工具列表中找到匹配工具（期望名称：{preferred_names}）。"
    )


def _build_weather_args(tool_info: dict[str, Any], city: str) -> dict[str, Any]:
    """根据天气工具的 input_schema 自适应构造参数（默认 `{'city': '深圳'}`）。"""
    props: dict[str, Any] = tool_info.get("input_schema", {}).get("properties", {})
    if not props or "city" in props:
        return {"city": city}
    for candidate in ("adcode", "location", "address", "query"):
        if candidate in props:
            return {candidate: city}
    first_key = next(iter(props))
    return {first_key: city}


def _build_poi_search_args(
    tool_info: dict[str, Any],
    keywords: str,
    city: str,
) -> dict[str, Any]:
    """根据 POI 搜索工具的 input_schema 自适应构造参数。"""
    props: dict[str, Any] = tool_info.get("input_schema", {}).get("properties", {})
    if not props:
        return {"keywords": keywords, "city": city}

    args: dict[str, Any] = {}
    for kw_field in ("keywords", "keyword", "query", "text"):
        if kw_field in props:
            args[kw_field] = keywords
            break
    if not args:
        first_key = next(iter(props))
        args[first_key] = f"{city}{keywords}"

    for city_field in ("city", "region", "adcode"):
        if city_field in props and city_field not in args:
            args[city_field] = city
            break

    return args


def _format_weather_output(result: dict[str, Any]) -> None:
    """清晰打印天气查询结果。"""
    if result["is_error"]:
        print(f"[警告] 天气工具调用返回错误标记：{result['text']}")
        return

    data = result["data"]
    if isinstance(data, dict):
        city_name = data.get("city") or "深圳"
        forecasts = data.get("forecasts")
        lives = data.get("lives")

        if isinstance(lives, list) and lives:
            print(f"城市：{city_name}（实时天气）")
            for item in lives:
                if isinstance(item, dict):
                    print(
                        f"  - 天气：{item.get('weather', '未知')} | "
                        f"温度：{item.get('temperature', '?')}℃ | "
                        f"风向风力：{item.get('winddirection', '')}风 {item.get('windpower', '')}级 | "
                        f"湿度：{item.get('humidity', '?')}% | "
                        f"更新时间：{item.get('reporttime', '')}"
                    )
            return

        if isinstance(forecasts, list) and forecasts:
            # 兼容两种常见结构：forecasts 直接是每日预报列表，或 forecasts[0]['casts'] 是每日预报列表
            first = forecasts[0]
            casts = first.get("casts") if isinstance(first, dict) and "casts" in first else forecasts
            city_label = (first.get("city") if isinstance(first, dict) and first.get("city") else city_name)
            print(f"城市：{city_label}（天气预报）")
            for day in casts[:4]:
                if isinstance(day, dict):
                    print(
                        f"  - {day.get('date', '未知日期')}（周{day.get('week', '?')}）："
                        f"白天 {day.get('dayweather', '')} {day.get('daytemp', '?')}℃ / "
                        f"夜间 {day.get('nightweather', '')} {day.get('nighttemp', '?')}℃ | "
                        f"{day.get('daywind', '')}风 {day.get('daypower', '')}级"
                    )
            return

        print("天气返回 JSON 结果：")
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return

    print("天气返回文本结果：")
    print(result["text"] or "（空响应）")


def _extract_poi_list(data: Any) -> list[Any] | None:
    """从高德 MCP POI 返回数据中提取 POI 列表。"""
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        for key in ("pois", "results", "items", "data", "list"):
            val = data.get(key)
            if isinstance(val, list):
                return val
            if isinstance(val, dict):
                for sub_key in ("pois", "results", "items", "list"):
                    if isinstance(val.get(sub_key), list):
                        return val[sub_key]
    return None


def _format_poi_output(result: dict[str, Any], top_n: int = 3) -> None:
    """提取并打印前 N 条亲子景点/公园 POI 结果。"""
    if result["is_error"]:
        print(f"[警告] POI 搜索工具调用返回错误标记：{result['text']}")
        return

    data = result["data"]
    pois = _extract_poi_list(data)

    if pois is not None:
        total = len(pois)
        selected = pois[:top_n]
        print(f"共检索到 {total} 条候选地点，展示前 {len(selected)} 条：\n")
        for idx, poi in enumerate(selected, start=1):
            if isinstance(poi, dict):
                name = poi.get("name", "未知名称")
                address = poi.get("address") or "暂无详细地址"
                if isinstance(address, list):
                    address = " ".join(str(x) for x in address) if address else "暂无详细地址"
                poi_id = poi.get("id", "-")
                location = poi.get("location", "")
                cityname = poi.get("cityname", "")
                adname = poi.get("adname", "")
                poi_type = poi.get("type") or poi.get("typecode") or ""

                region = "".join(filter(None, [str(cityname), str(adname)]))
                print(f"  [{idx}] {name}")
                if region:
                    print(f"      所属区域：{region}")
                print(f"      详细地址：{address}")
                if location:
                    print(f"      经纬度  ：{location}")
                if poi_type:
                    print(f"      类别标签：{poi_type}")
                print(f"      POI ID  ：{poi_id}")
            else:
                print(f"  [{idx}] {poi}")
        return

    if data is not None:
        print("POI 搜索返回 JSON 结果：")
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return

    print("POI 搜索返回文本结果（前 3 段）：")
    lines = [line.strip() for line in result["text"].splitlines() if line.strip()]
    for line in lines[: max(top_n * 3, 10)]:
        print(f"  {line}")


async def run_verification() -> int:
    """执行高德官方 MCP 3 项连通性验证。"""
    env_path = PROJECT_ROOT / ".env"
    load_dotenv(dotenv_path=env_path)

    raw_key = os.getenv("AMAP_API_KEY", "").strip()
    if raw_key in PLACEHOLDER_KEYS:
        _print_section("配置检查未通过：缺少 AMAP_API_KEY")
        print(f"未在 {env_path} 中读取到有效的高德开放平台 API Key。")
        print("\n请按以下步骤操作后再运行本脚本：")
        print("  1. 打开项目根目录下的 .env 文件；")
        print("  2. 将高德开放平台【Web服务】类型的 Key 填入：AMAP_API_KEY=你的真实Key")
        print("  3. 重新执行：.\\.venv\\Scripts\\python.exe scripts/test_amap_mcp.py")
        return 1

    client = AmapMCPClient(api_key=raw_key)
    print("🚀 正在连接高德官方 Streamable HTTP MCP Server...")
    print(f"🔗 服务端点（已脱敏）：{client.masked_url}")

    try:
        async with client:
            # 1) 列出全部工具
            _print_section("验证 1/3：连接高德 MCP 并获取全部可用工具列表")
            tools = await client.list_tools()
            print(f"✅ 连接成功！高德 MCP Server 共暴露 {len(tools)} 个工具：\n")
            for idx, tool in enumerate(tools, start=1):
                print(f"  {idx:2d}. {tool['name']:<26} - {tool['description']}")

            # 2) 调用深圳天气查询工具
            _print_section("验证 2/3：调用天气查询工具，查询「深圳」天气")
            weather_tool = _pick_tool(
                tools,
                preferred_names=("maps_weather",),
                keyword_fallbacks=("weather", "天气"),
            )
            weather_args = _build_weather_args(weather_tool, city="深圳")
            print(f"▶ 调用工具：{weather_tool['name']} | 参数：{json.dumps(weather_args, ensure_ascii=False)}")
            weather_result = await client.call_tool(weather_tool["name"], weather_args)
            print("✅ 天气查询完成：")
            _format_weather_output(weather_result)

            # 3) 调用 POI 搜索工具查询「深圳南山区 亲子公园」
            _print_section("验证 3/3：调用 POI 搜索工具，搜索「深圳南山区 亲子公园」（前 3 条）")
            poi_tool = _pick_tool(
                tools,
                preferred_names=("maps_text_search", "maps_Keyword_Search"),
                keyword_fallbacks=("text_search", "poi", "关键词", "keyword"),
            )
            poi_args = _build_poi_search_args(
                poi_tool,
                keywords="南山区 亲子公园",
                city="深圳",
            )
            print(f"▶ 调用工具：{poi_tool['name']} | 参数：{json.dumps(poi_args, ensure_ascii=False)}")
            poi_result = await client.call_tool(poi_tool["name"], poi_args)
            print("✅ POI 搜索完成：")
            _format_poi_output(poi_result, top_n=3)

        _print_section("🎉 全部 3 项高德官方 MCP 连通性验证执行完毕！")
        return 0

    except Exception as exc:
        _print_section("❌ 高德 MCP 调用异常")
        print(f"错误类型：{type(exc).__name__}")
        print(f"错误详情：{exc}")
        sub_exceptions = getattr(exc, "exceptions", None)
        if sub_exceptions:
            for idx, sub in enumerate(sub_exceptions, start=1):
                print(f"  └─ 子异常 [{idx}] ({type(sub).__name__}): {sub}")
        print("\n排查建议：")
        print("  1. 请确认 .env 中的 AMAP_API_KEY 为高德开放平台【Web服务】类型 Key（非 Web端 JS API Key）；")
        print("  2. 请确认当前机器网络可正常访问 https://mcp.amap.com/mcp。")
        return 2


def main() -> None:
    _configure_utf8_console()
    exit_code = asyncio.run(run_verification())
    raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
