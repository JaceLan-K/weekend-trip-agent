# 周末出行 AI 规划师（Weekend Trip Agent）

基于 **高德开放平台官方 MCP Server（Streamable HTTP）** 与 **OpenAI 兼容 Tool Calling 大模型** 构建的周末亲子 / 休闲出行空间智能 Agent 项目。

当前项目进度：
- **Step 1**：项目骨架搭建与高德官方 MCP Server 连通性验证
- **Step 2**：大模型 Tool Calling 编排引擎（`TripAgent` ReAct 循环 + 调用链路 Trace 记录）
- **Step 3**：同轮多工具并行加速 + FastAPI SSE 流式后端 + 单文件实时交互网页（含高德专属地图扫码二维码）
- **体验与安全优化**：已完成**关闭思考模式提速**（`LLM_THINKING=disabled`）、**最终答案逐字流式输出**、**左右两栏响应式布局**（`≥768px` 左 1/3 + 右 2/3，手机端单栏）、**权威北京时间与即将到来周末日期注入**、**正文过滤 `amapuri://` 原始长链接**，以及 **DOMPurify 前端安全清洗**与**接口输入长度 / IP 频率限制加固**。

## 页面效果实测预览

| 左右两栏布局、日期注入与实时调用链路 | 行程时间轴表格、耗时统计与高德专属地图二维码 |
| :---: | :---: |
| ![左右两栏首页与实时调用链路](docs/screenshots/agent-trace.png) | ![行程方案与高德专属地图二维码](docs/screenshots/trip-plan-qrcode.png) |

## 目录结构

```text
weekend-trip-agent/
├── backend/
│   ├── __init__.py
│   ├── amap_mcp_client.py   # 高德官方 Streamable HTTP MCP 客户端封装
│   ├── agent.py             # 大模型 Tool Calling 编排引擎（ReAct + 并行调用 + 思考开关 + 日期注入 + 流式输出）
│   └── main.py              # FastAPI 服务（首页托管 + SSE 流式规划接口 + 500字限制与IP限流 + 健康检查）
├── frontend/
│   └── index.html           # 单文件响应式前端（Tailwind + marked.js + DOMPurify + qrcode.js，免 npm 构建）
├── docs/
│   └── screenshots/         # 网页端实测效果截图
├── scripts/
│   ├── test_amap_mcp.py     # 第 1 步：高德 MCP 连通性、天气查询与亲子 POI 搜索测试脚本
│   └── test_agent.py        # 第 2 步：终端一句话需求端到端出行规划测试脚本
├── .env.example             # 环境变量模板
├── .gitignore               # Git 忽略规则
├── requirements.txt         # Python 依赖清单
└── README.md                # 项目说明文档
```

## 快速开始（Windows / Python 3.11+，推荐 3.12）

> **环境要求**：需要 **Python 3.11 及以上版本**（后端规划总超时控制使用了 `asyncio.timeout`）。

### 1. 创建并激活虚拟环境

在项目根目录下打开 PowerShell 执行：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> 若未激活虚拟环境，也可直接使用 `.\.venv\Scripts\python.exe` 运行后续命令。

### 2. 安装项目依赖

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. 配置 `.env` 密钥

首次使用时，复制环境变量模板并填入真实密钥：

```powershell
Copy-Item .env.example .env
```

编辑项目根目录下的 `.env` 文件：

```env
# 高德开放平台 Web 服务 API Key（必填，用于高德官方 MCP Server）
AMAP_API_KEY=你的高德Web服务Key

# 高德开放平台 Web 端（JS API 2.0）Key 与安全密钥（选填，用于网页右栏内嵌交互地图，安全密钥由后端 /_AMapService 代理转发）
AMAP_JS_KEY=你的高德Web端JS_API_Key
AMAP_JS_SECURITY_CODE=你的高德Web端JS安全密钥

# 大模型配置（OpenAI 兼容接口，如 DeepSeek / 通义千问 / OpenAI 等）
LLM_API_KEY=你的大模型API_Key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL=deepseek-v4-pro
# 大模型思考模式（disabled 默认关闭以大幅提速 / enabled 开启深度思考）
LLM_THINKING=disabled
# 大模型单次回复最大 Token 数（选填，不设置时不传 max_tokens）
# LLM_MAX_TOKENS=

# 整次行程规划总超时时间（秒，默认 150）与全局最大并发规划数（默认 3）
PLAN_TOTAL_TIMEOUT_SEC=150
MAX_CONCURRENT_PLANS=3
```

> **安全说明**：所有密钥仅从 `.env` 读取，前端代码、SSE 推送事件与终端日志均自动脱敏，不会暴露任何 Key 明文。

### 4. 启动网页服务（推荐）

在项目根目录执行以下命令启动 FastAPI 服务：

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --reload --port 8000
```

（若已执行 `.\.venv\Scripts\Activate.ps1` 激活虚拟环境，可直接运行：`uvicorn backend.main:app --reload --port 8000`）

启动后在浏览器访问：
- **网页端主页**：http://localhost:8000
- **健康检查接口**：http://localhost:8000/api/health

在网页中点击任意示例需求标签或输入自定义出行需求，点击 **「开始规划」**，即可在左栏实时观看 Agent 并行调用高德工具链，在右栏查看「晴天主方案 + 雨天备选」时间轴行程，并用手机高德 App 扫描二维码一键打开专属行程地图。

### 5. 命令行独立验证脚本（可选）

- **验证高德 MCP 连通性（Step 1）**：
  ```powershell
  .\.venv\Scripts\python.exe scripts/test_amap_mcp.py
  ```
- **终端测试 Agent 编排引擎（Step 2）**：
  ```powershell
  .\.venv\Scripts\python.exe scripts/test_agent.py
  ```
