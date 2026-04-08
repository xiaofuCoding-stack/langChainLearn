# LangChain V1.2 学习课程

跟着官网学LangChain V1.2 - 系统化学习路径

## 项目结构

本项目按照LangChain官方文档的学习顺序组织，从基础到高级，循序渐进。

### 📚 课程目录

#### 00_getting_started - 入门
- `01_quickstart.py` - LangChain快速入门，第一个示例

#### 01_models - 模型
- `models.py` - 模型配置模块（统一管理）
- `01_models_basic.py` - 模型基础使用

#### 02_prompts_messages - 提示词和消息
- `01_prompt_templates.py` - 提示词模板和消息格式

#### 03_chains - 链
- `01_chains_basic.py` - 链的基础使用
- `02_runnable_lambda.py` - RunnableLambda高级用法

#### 04_retrieval_rag - 检索增强生成
- `01_rag_basic.py` - RAG基础概念

#### 05_tools - 工具
- `01_tools_basic.py` - 工具的定义和使用

#### 06_agents - 智能体
- `01_agents_basic.py` - 智能体的创建和使用

#### 07_middleware - 中间件
- `01_middleware_basic.py` - 中间件基础概念

#### 08_structured_output - 结构化输出
- `01_structured_output.py` - 结构化输出和Schema

#### 09_langgraph - LangGraph
- `README.md` - 分章知识点、官方文档索引、MCP 相关链接（官方与社区参考）

## 学习顺序

按照以下顺序学习，每个模块都建立在前一个模块的基础上：

1. **00_getting_started** - 了解LangChain的基本使用
2. **01_models** - 学习如何配置和使用不同的模型
3. **02_prompts_messages** - 掌握提示词模板和消息格式
4. **03_chains** - 理解链式调用和Runnable接口
5. **04_retrieval_rag** - 学习RAG（检索增强生成）
6. **05_tools** - 学会定义和使用工具
7. **06_agents** - 创建智能体应用
8. **07_middleware** - 使用中间件自定义行为
9. **08_structured_output** - 实现结构化输出
10. **09_langgraph** - LangGraph 图编排、持久化、流式与人机协作；文档索引见该目录 `README.md`

## 环境配置

### 安装依赖

```bash
pip install langchain langchain-openai langchain-community
```

### 配置API Key

设置环境变量（阿里百炼平台）：

```bash
# Windows PowerShell
$env:DASHSCOPE_API_KEY="your_api_key_here"

# Linux/Mac
export DASHSCOPE_API_KEY="your_api_key_here"
```

或者在代码中直接配置（参考 `models.py`）

## 使用说明

每个模块都可以独立运行，例如：

```bash
# 运行入门示例
python 00_getting_started/01_quickstart.py

# 运行模型示例
python 01_models/01_models_basic.py

# 运行链示例
python 03_chains/01_chains_basic.py
```

## 参考资源

- [LangChain官方文档](https://docs.langchain.com/)
- [LangChain Python文档](https://python.langchain.com/)
- [LangChain API参考](https://api.python.langchain.com/)
- [LangGraph（OSS Python）](https://docs.langchain.com/oss/python/langgraph/overview)

## 注意事项

1. 所有模块都使用项目根目录的 `models.py` 进行模型配置
2. 确保已正确配置API Key
3. 某些高级功能（如RAG）可能需要额外的依赖包
