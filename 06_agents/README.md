# 第06章：智能体(Agents)

## 📚 本章学习目标

- 理解智能体的概念和工作原理
- 掌握create_agent的使用方法
- 学习智能体的决策流程
- 了解智能体的高级特性

## 🎯 什么是智能体？

**智能体(Agent)**是一个能够自主决策、使用工具、并完成复杂任务的AI系统。它结合了：
- **模型**: 提供推理能力
- **工具**: 提供执行能力
- **记忆**: 维护对话状态
- **策略**: 决定何时使用工具

### 智能体 vs 简单模型调用

```mermaid
graph LR
    A[简单模型调用] --> B[直接生成回答]
    C[智能体] --> D[分析问题]
    D --> E{需要工具?}
    E -->|是| F[调用工具]
    E -->|否| G[直接回答]
    F --> H[基于结果回答]
    
    style A fill:#FF6B6B
    style C fill:#4ECDC4
```

## 🏗️ 智能体架构

### 智能体组成

```mermaid
graph TB
    A[智能体] --> B[模型<br/>LLM]
    A --> C[工具集<br/>Tools]
    A --> D[系统提示<br/>System Prompt]
    A --> E[记忆<br/>Memory]
    A --> F[决策逻辑<br/>Decision Logic]
    
    B --> G[推理能力]
    C --> H[执行能力]
    D --> I[行为定义]
    E --> J[上下文保持]
    F --> K[工具选择]
    
    style A fill:#4A90E2
```

## 🚀 创建智能体

### 基础智能体

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    return f"{city}的天气：晴天，25°C"

# 创建智能体
agent = create_agent(
    model=llm,
    tools=[get_weather],
    system_prompt="你是一个友好的天气助手"
)
```

### create_agent参数

| 参数 | 说明 | 必需 |
|------|------|------|
| `model` | LLM模型 | ✅ |
| `tools` | 工具列表 | 可选 |
| `system_prompt` | 系统提示 | 可选 |
| `response_format` | 响应格式 | 可选 |
| `middleware` | 中间件 | 可选 |

## 🔄 智能体工作流程

### 决策循环

```mermaid
graph TD
    A[接收用户输入] --> B[分析问题]
    B --> C{需要工具?}
    C -->|是| D[选择工具]
    C -->|否| E[生成回答]
    D --> F[调用工具]
    F --> G[获取结果]
    G --> H[整合结果]
    H --> C
    E --> I[返回用户]
    
    style C fill:#4A90E2
    style D fill:#4ECDC4
    style F fill:#45B7D1
```

### 执行流程详解

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as 智能体
    participant L as LLM
    participant T as 工具
    participant M as 记忆
    
    U->>A: 提出问题
    A->>M: 获取历史
    M->>A: 返回历史
    A->>L: 分析问题+历史
    L->>A: 决定调用工具
    A->>T: 调用工具
    T->>A: 返回结果
    A->>L: 工具结果+问题
    L->>A: 生成最终回答
    A->>M: 保存对话
    A->>U: 返回答案
```

## 🛠️ 多工具智能体

### 工具选择策略

智能体需要从多个工具中选择合适的工具：

```python
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    return f"{city}的天气：晴天，25°C"

@tool
def calculator(expression: str) -> str:
    """执行数学计算"""
    return str(eval(expression))

@tool
def get_time() -> str:
    """获取当前时间"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 创建多工具智能体
agent = create_agent(
    model=llm,
    tools=[get_weather, calculator, get_time],
    system_prompt="你是一个多功能的助手"
)
```

### 工具选择流程

```mermaid
graph LR
    A[用户问题] --> B[LLM分析]
    B --> C{问题类型}
    C -->|天气| D[get_weather]
    C -->|计算| E[calculator]
    C -->|时间| F[get_time]
    C -->|其他| G[直接回答]
    
    style B fill:#4A90E2
```

## 💬 智能体对话示例

### 单轮对话

```python
result = agent.invoke({
    "messages": [{"role": "user", "content": "北京今天天气怎么样？"}]
})
print(result['messages'][-1].content)
```

### 多轮对话

```python
# 第一轮
result1 = agent.invoke({
    "messages": [{"role": "user", "content": "我的名字是张三"}]
})

# 第二轮（包含历史）
result2 = agent.invoke({
    "messages": [
        {"role": "user", "content": "我的名字是张三"},
        {"role": "assistant", "content": result1['messages'][-1].content},
        {"role": "user", "content": "你还记得我的名字吗？"}
    ]
})
```

## 🔄 流式输出

### 流式调用

智能体支持流式输出，可以实时看到生成过程：

```python
for chunk in agent.stream({
    "messages": [{"role": "user", "content": "请介绍一下你自己"}]
}, stream_mode="values"):
    if chunk.get("messages"):
        last_msg = chunk["messages"][-1]
        if hasattr(last_msg, "content") and last_msg.content:
            print(last_msg.content, end="", flush=True)
```

### 流式输出流程

```mermaid
graph LR
    A[开始调用] --> B[生成token 1]
    B --> C[生成token 2]
    C --> D[生成token 3]
    D --> E[完成]
    
    B --> F[实时输出]
    C --> F
    D --> F
    
    style A fill:#FF6B6B
    style E fill:#4ECDC4
    style F fill:#45B7D1
```

## 🎯 智能体类型

### 1. 基础智能体

最简单的智能体，只有模型和工具：

```python
agent = create_agent(
    model=llm,
    tools=[tool1, tool2]
)
```

### 2. 带系统提示的智能体

定义智能体的角色和行为：

```python
agent = create_agent(
    model=llm,
    tools=[tool1, tool2],
    system_prompt="你是一个专业的Python编程助手"
)
```

### 3. 带记忆的智能体

维护对话历史：

```python
from langchain.checkpoint.memory import MemorySaver

memory = MemorySaver()
agent = create_agent(
    model=llm,
    tools=[tool1, tool2],
    checkpointer=memory
)
```

## 🔧 高级特性

### 1. 工具调用限制

```python
# 限制工具调用次数，避免无限循环
agent = create_agent(
    model=llm,
    tools=[tool1, tool2],
    max_iterations=10  # 最多调用10次工具
)
```

### 2. 工具调用超时

```python
# 设置工具调用超时时间
agent = create_agent(
    model=llm,
    tools=[tool1, tool2],
    timeout=30  # 30秒超时
)
```

### 3. 错误处理

```python
try:
    result = agent.invoke({
        "messages": [{"role": "user", "content": "问题"}]
    })
except Exception as e:
    print(f"智能体执行失败: {e}")
```

## 📊 智能体决策过程

### 决策树

```mermaid
graph TD
    A[接收问题] --> B{问题复杂度}
    B -->|简单| C[直接回答]
    B -->|复杂| D{需要外部数据?}
    D -->|是| E[选择工具]
    D -->|否| F{需要计算?}
    F -->|是| G[使用计算工具]
    F -->|否| C
    E --> H[调用工具]
    G --> H
    H --> I[整合结果]
    I --> J[生成最终回答]
    C --> J
    
    style B fill:#4A90E2
    style D fill:#4ECDC4
    style E fill:#45B7D1
```

## 🎨 实际应用场景

### 场景1：客服助手

```python
agent = create_agent(
    model=llm,
    tools=[search_kb, get_order_info, create_ticket],
    system_prompt="你是一个专业的客服助手"
)
```

### 场景2：数据分析助手

```python
agent = create_agent(
    model=llm,
    tools=[query_database, generate_chart, export_data],
    system_prompt="你是一个数据分析专家"
)
```

### 场景3：代码助手

```python
agent = create_agent(
    model=llm,
    tools=[search_code, run_test, format_code],
    system_prompt="你是一个专业的编程助手"
)
```

## 🎓 最佳实践

### 1. 系统提示设计

- ✅ 明确角色：定义智能体的身份
- ✅ 设定约束：说明限制和规则
- ✅ 工具说明：描述可用工具的使用场景

### 2. 工具选择

- ✅ 工具描述清晰：帮助智能体正确选择
- ✅ 工具数量适中：避免选择困难
- ✅ 工具功能互补：覆盖不同场景

### 3. 错误处理

- ✅ 工具错误处理：妥善处理工具调用失败
- ✅ 超时处理：设置合理的超时时间
- ✅ 重试机制：对失败的操作进行重试

## 🎓 学习要点总结

1. **智能体概念**: 自主决策、使用工具的AI系统
2. **create_agent**: LangChain V1.2推荐的创建方式
3. **决策流程**: 分析问题→选择工具→执行→生成回答
4. **多工具使用**: 智能体可以管理多个工具
5. **流式输出**: 支持实时输出生成过程

## 🔗 下一步

完成本章后，你应该能够：
- ✅ 理解智能体的工作原理
- ✅ 创建和使用智能体
- ✅ 配置工具和系统提示
- ✅ 实现多轮对话和流式输出

下一章我们将学习**中间件(Middleware)**，这是自定义智能体行为的高级技术。

## 📚 参考资源

- [LangChain智能体文档](https://docs.langchain.com/oss/python/langchain-agents/)
- [create_agent API](https://docs.langchain.com/oss/python/langchain-agents/)
- [示例代码](../06_agents/01_agents_basic.py)
