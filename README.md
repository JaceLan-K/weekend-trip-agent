# Weekend Trip Agent（高德空间智能周末亲子出行 Agent）

基于 **高德开放平台官方 MCP Server（Streamable HTTP）** 与 **OpenAI 兼容 Tool Calling 大模型** 构建的周末亲子出行空间智能 Agent 项目。当前已完成：
- **Step 1**：项目骨架搭建与高德 MCP Server 连通性验证
- **Step 2**：大模型 Tool Calling 编排引擎（`TripAgent` ReAct 循环 + 调用链路 Trace 记录）

## 目录结构

```text
weekend-trip-agent/
├── backend/
│   ├── __init__.py
│   ├── amap_mcp_client.py   # 高德官方 Streamable HTTP MCP 客户端封装
│   └── agent.py             # 大模型 Tool Calling 编排引擎（TripAgent / ReAct 循环）
├── scripts/
│   ├── test_amap_mcp.py     # 第 1 步：高德 MCP 连通性、天气查询与亲子 POI 搜索测试脚本
│   └── test_agent.py        # 第 2 步：一句话需求端到端出行规划与调用链路打印测试脚本
├── .env.example             # 环境变量模板
├── .gitignore               # Git 忽略规则
├── requirements.txt         # Python 依赖清单
└── README.md                # 项目说明文档
```

## 快速开始（Windows / Python 3.12）

### 1. 创建并激活虚拟环境

在项目根目录下打开 PowerShell 执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> 若未激活虚拟环境，也可直接使用 `.\.venv\Scripts\python.exe` 运行命令。

### 2. 安装项目依赖

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. 配置 `.env` 密钥

如果是首次克隆项目，先复制环境变量模板（当前目录已预建 `.env`，可直接编辑）：

```powershell
Copy-Item .env.example .env
```

打开 `.env` 文件，填入你在[高德开放平台](https://lbs.amap.com/)申请的 **Web 服务** 类型 API Key，以及支持 Function Calling（Tool Calling）的大模型配置（如 DeepSeek、通义千问 DashScope、OpenAI 等）：

```env
# 高德开放平台 Web 服务 API Key
AMAP_API_KEY=你的高德Web服务Key

# 大模型配置（OpenAI 兼容接口）
LLM_API_KEY=你的大模型API_Key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-chat
```

> **安全说明**：所有密钥统一从 `.env` 读取，终端日志与工具调用轨迹（Trace）均自动脱敏，不会打印任何 Key 明文。

### 4. 运行第 1 步验证：高德 MCP 连通性测试

```powershell
.\.venv\Scripts\python.exe scripts/test_amap_mcp.py
```

脚本将依次验证并输出中文日志：
1. 连接高德官方 Streamable HTTP MCP Server 并列出全部可用工具；
2. 调用天气工具查询 **深圳** 天气；
3. 调用 POI 搜索工具检索 **深圳南山区 亲子公园** 并打印前 3 条结果。

### 5. 运行第 2 步验证：大模型 Tool Calling 出行规划测试

直接运行默认一句话亲子出行测试（「这周六我带 6 岁孩子从深圳高新园地铁站出发，预算 500 元以内，不想太累，帮我安排一天」）：

```powershell
.\.venv\Scripts\python.exe scripts/test_agent.py
```

你也可以在命令后面传入任意自定义的一句话出行需求：

```powershell
.\.venv\Scripts\python.exe scripts/test_agent.py "这周日带父母从广州体育西路出发，预算600元，节奏轻松一点，帮我安排一天"
```

脚本将依次展示：
1. 启动时从高德 MCP Server 自动拉取并转换为 OpenAI `tools` 格式的工具数量；
2. ReAct 循环中每一步调用的高德工具名称、传入参数、单次耗时与结果摘要；
3. 调用链路（Trace）汇总统计；
4. 包含 **目的地天气 + 晴天主方案 + 雨天备选方案 + 真实核实交通耗时 + 预算估算 + 高德专属地图链接** 的完整时间轴行程。
