# 第09章：LangGraph 分章知识点与文档索引

本章目录汇总 **LangGraph（Python / OSS）** 官方文档中的主要章节，并为每一节列出**要点**与**直达链接**。文档体系会随版本更新，若某链接失效，请到 [Docs by LangChain 索引](https://docs.langchain.com/llms.txt) 或站内搜索「LangGraph」。

---

## 官方总入口（Python）

| 说明 | 链接 |
|------|------|
| LangGraph 总览 | [LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview) |
| 安装 | [Install LangGraph](https://docs.langchain.com/oss/python/langgraph/install) |
| v1 新特性 | [What's new in LangGraph v1](https://docs.langchain.com/oss/python/releases/langgraph-v1) |
| Graph API 概念页 | [Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api) |
| 图 API 上手教程 | [Use the graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api) |
| Graph API vs Functional API | [Choosing between Graph and Functional APIs](https://docs.langchain.com/oss/python/langgraph/choosing-apis) |
| Functional API | [Functional API](https://docs.langchain.com/oss/python/langgraph/functional-api) |
| Pregel / StateGraph 说明 | [Pregel / StateGraph](https://docs.langchain.com/oss/python/langgraph/pregel) |
| 持久化与检查点 | [Persistence](https://docs.langchain.com/oss/python/langgraph/persistence) |
| 中断与人机协作 | [Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts) |
| 流式输出 | [Streaming](https://docs.langchain.com/oss/python/langgraph/streaming) |
| 子图 | [Use subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs) |
| 工作流与 Agent 模式 | [Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents) |
| 记忆（短期/长期） | [Add memory](https://docs.langchain.com/oss/python/langgraph/add-memory) |
| 测试 | [Test](https://docs.langchain.com/oss/python/langgraph/test) |

**相关概念（LangChain 文档里常与 LangGraph 一起出现）**

| 主题 | 链接 |
|------|------|
| 记忆概念总览 | [Memory overview](https://docs.langchain.com/oss/python/concepts/memory) |
| Checkpointer 集成列表 | [Checkpointer integrations](https://docs.langchain.com/oss/python/integrations/checkpointers/index) |

**LangSmith / 平台侧（部署、本地开发、评测）**

| 主题 | 链接 |
|------|------|
| LangGraph CLI | [LangGraph CLI](https://docs.langchain.com/langsmith/cli) |
| 本地开发与测试 | [Local development & testing](https://docs.langchain.com/langsmith/local-dev-testing) |
| 应用结构（Python） | [Application structure](https://docs.langchain.com/langsmith/application-structure) |
| 图评测 | [How to evaluate a graph](https://docs.langchain.com/langsmith/evaluate-graph) |
| Agent Server 总览 | [Agent Server](https://docs.langchain.com/langsmith/agent-server) |
| 人机协作（服务端 API） | [Human-in-the-loop using server API](https://docs.langchain.com/langsmith/add-human-in-the-loop) |
| 分布式追踪（含 RemoteGraph） | [Distributed tracing with Agent Server](https://docs.langchain.com/langsmith/agent-server-distributed-tracing) |

---

## 分章知识点（由浅入深）

### 第 1 节：概览与定位

- **要学什么**：LangGraph 用**有向图**描述多步、有状态、可循环的 Agent / 工作流；与「一次性链」相比，更适合**分支、重试、持久化、人在回路**。
- **文档**：[LangGraph overview](https://docs.langchain.com/oss/python/langgraph/overview)

### 第 2 节：安装与依赖

- **要学什么**：基础包 `langgraph`；若用 LangSmith 部署再按需加 `langgraph-cli`、`langgraph-api` 等。
- **文档**：[Install LangGraph](https://docs.langchain.com/oss/python/langgraph/install)

### 第 3 节：Graph API 核心概念

- **要学什么**：`StateGraph`、`add_node`、`add_edge`、条件边、`START`/`END`；状态用 `TypedDict`（或自定义 schema）；进阶有 **Send** 做 map-reduce 等。
- **文档**：[Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)、[Use the graph API](https://docs.langchain.com/oss/python/langgraph/use-graph-api)（教程）、[Send](https://docs.langchain.com/oss/python/langgraph/graph-api#send)

### 第 4 节：Functional API（可选路径）

- **要学什么**：用 `@entrypoint` / `@task` 等函数式风格组织流程；与 Graph API 取舍见「Choosing APIs」。
- **文档**：[Functional API](https://docs.langchain.com/oss/python/langgraph/functional-api)、[Choosing between Graph and Functional APIs](https://docs.langchain.com/oss/python/langgraph/choosing-apis)

### 第 5 节：运行时与 Pregel

- **要学什么**：图如何编译、调度（Pregel 模型）、`StateGraph` 与预编译图的关系。
- **文档**：[Pregel](https://docs.langchain.com/oss/python/langgraph/pregel)

### 第 6 节：持久化与 Checkpointer

- **要学什么**：**线程（thread）**、**检查点（checkpoint）**、恢复与重放；生产可选 Postgres 等后端。
- **文档**：[Persistence](https://docs.langchain.com/oss/python/langgraph/persistence)、[Checkpointer integrations](https://docs.langchain.com/oss/python/integrations/checkpointers/index)

### 第 7 节：中断与人机协作（HITL）

- **要学什么**：`interrupt` 暂停图、外部输入后 `resume`；与 Studio / Agent Server 结合可做审批流。
- **文档**：[Interrupts](https://docs.langchain.com/oss/python/langgraph/interrupts)

### 第 8 节：流式输出

- **要学什么**：`stream` 模式、事件类型、与前端/日志对接。
- **文档**：[Streaming](https://docs.langchain.com/oss/python/langgraph/streaming)

### 第 9 节：子图

- **要学什么**：大图嵌套子图、命名空间、子图与 checkpointer 的配合。
- **文档**：[Use subgraphs](https://docs.langchain.com/oss/python/langgraph/use-subgraphs)

### 第 10 节：工作流与多 Agent 模式

- **要学什么**：编排器-工作者、监督者、工具调用循环等常见图结构。
- **文档**：[Workflows and agents](https://docs.langchain.com/oss/python/langgraph/workflows-agents)

### 第 11 节：记忆

- **要学什么**：对话内短期状态 vs 跨会话 **Store**；与 Persistence 文档交叉阅读。
- **文档**：[Add memory](https://docs.langchain.com/oss/python/langgraph/add-memory)、[Memory overview](https://docs.langchain.com/oss/python/concepts/memory)

### 第 12 节：测试

- **要学什么**：对图做单元/集成测试、与 LangSmith 评测配合。
- **文档**：[Test](https://docs.langchain.com/oss/python/langgraph/test)、[How to evaluate a graph](https://docs.langchain.com/langsmith/evaluate-graph)

### 第 13 节：平台与部署（LangSmith）

- **要学什么**：`langgraph dev`、打包、`langgraph.json`、云上部署与 Agent Server 能力。
- **文档**：[LangGraph CLI](https://docs.langchain.com/langsmith/cli)、[Local development & testing](https://docs.langchain.com/langsmith/local-dev-testing)、[Deploy your app to cloud](https://docs.langchain.com/langsmith/deployment-quickstart)、[Agent Server](https://docs.langchain.com/langsmith/agent-server)

---

## MCP 与 LangGraph（官方文档）

「MCP」在 LangChain 生态里主要有两条线：**消费 MCP 工具**（客户端）与 **把 Agent/图暴露为 MCP**（服务端）。

### 官方：在 LangChain 里使用 MCP 工具

- **内容**：`langchain-mcp-adapters`、`MultiServerMCPClient`、与 `create_agent` 组合；含拦截器、与 LangGraph **Store / State** 等运行时联动说明。
- **文档**：[Model Context Protocol (MCP) — Python](https://docs.langchain.com/oss/python/langchain/mcp)

### 官方：Agent Server 暴露 `/mcp`（LangGraph 部署）

- **内容**：使用 **Streamable HTTP**，将 **LangGraph Agent** 作为 MCP 工具对外暴露；端点一般在 Agent Server 的 `/mcp`；依赖版本见文档。
- **文档**：[MCP endpoint in Agent Server](https://docs.langchain.com/langsmith/server-mcp)

### 官方：LangSmith MCP Server（观测/平台能力）

- **内容**：通过 MCP 让客户端访问 LangSmith 等能力（与「部署图」不同侧重）。
- **文档**：[LangSmith MCP Server](https://docs.langchain.com/langsmith/langsmith-mcp-server)

### 官方：Agent Server 的 MCP API 参考（节选）

- [MCP Get](https://docs.langchain.com/langsmith/agent-server-api/mcp/mcp-get)、[MCP Post](https://docs.langchain.com/langsmith/agent-server-api/mcp/mcp-post)（与 Streamable HTTP 规范一致；具体以当前线上文档为准）

---

## 社区 / 第三方：LangGraph 相关 MCP 实现（非官方）

以下**不是** LangChain 官方维护的必选项，仅作扩展阅读；使用前请自行审阅许可证、安全与维护状态。

| 说明 | 链接 |
|------|------|
| 社区项目文档站（Mintlify） | [MCP Server with LangGraph（文档站）](https://mcp-server-langgraph.mintlify.app/) |
| 社区项目仓库（GitHub） | [vishnu2kmohan/mcp-server-langgraph](https://github.com/vishnu2kmohan/mcp-server-langgraph) |

若你只需要**标准能力**，优先以官方 **[MCP endpoint in Agent Server](https://docs.langchain.com/langsmith/server-mcp)** 与 **[langchain-mcp-adapters](https://docs.langchain.com/oss/python/langchain/mcp)** 为准。

---

## 本仓库后续可补充的代码示例

- `01_graph_minimal.py`：最小 `StateGraph`（待添加）
- `02_checkpoint_demo.py`：内存 checkpointer 与多轮对话（待添加）

（可按 `models.py` 与前面章节风格逐步补全。）
