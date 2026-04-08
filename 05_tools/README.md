# 第05章：工具(Tools)

## 📚 本章学习目标

- 理解工具(Tool)的概念和作用
- 掌握如何定义和使用工具
- 学习工具的类型和结构
- 了解工具在智能体中的应用

## 🎯 什么是工具？

**工具(Tool)**是LangChain中让AI能够调用外部功能的方式。通过工具，AI可以：
- 调用API获取实时数据
- 执行计算任务
- 访问数据库
- 操作文件系统
- 执行任何Python函数

### 工具的作用

```mermaid
graph LR
    A[LLM模型] --> B[只能生成文本]
    C[LLM + 工具] --> D[可以执行操作]
    
    D --> E[调用API]
    D --> F[查询数据库]
    D --> G[执行计算]
    D --> H[操作文件]
    
    style A fill:#FF6B6B
    style C fill:#4ECDC4
```

## 🔧 工具的定义

### 基础工具定义

使用`@tool`装饰器定义工具：

```python
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息
    
    Args:
        city: 城市名称
        
    Returns:
        天气信息字符串
    """
    return f"{city}的天气：晴天，温度25°C"
```

### 工具结构

```mermaid
classDiagram
    class Tool {
        +str name
        +str description
        +dict args_schema
        +function _run
        +function _arun
    }
    
    class BaseTool {
        +str name
        +str description
    }
    
    BaseTool <|-- Tool
    
    note for Tool "工具包含名称、描述、参数和实现"
```

### 工具组件

| 组件 | 说明 | 必需 |
|------|------|------|
| **name** | 工具名称 | ✅ |
| **description** | 工具描述（AI用此决定是否调用） | ✅ |
| **args_schema** | 参数模式 | ✅ |
| **_run** | 同步执行函数 | ✅ |
| **_arun** | 异步执行函数 | 可选 |

## 📝 工具类型

### 1. 简单工具

最简单的工具，输入输出都是字符串：

```python
@tool
def calculator(expression: str) -> str:
    """执行数学计算"""
    try:
        result = eval(expression)
        return str(result)
    except:
        return "计算错误"
```

### 2. 结构化工具

使用Pydantic定义参数结构：

```python
from pydantic import BaseModel, Field

class SearchInput(BaseModel):
    query: str = Field(description="搜索查询")
    limit: int = Field(default=10, description="结果数量")

@tool(args_schema=SearchInput)
def search_tool(query: str, limit: int = 10) -> str:
    """搜索工具"""
    # 实现搜索逻辑
    return f"搜索结果: {query}"
```

### 工具类型对比

```mermaid
graph TD
    A[工具类型] --> B[简单工具<br/>字符串输入输出]
    A --> C[结构化工具<br/>类型化参数]
    A --> D[异步工具<br/>支持异步执行]
    
    style B fill:#FF6B6B
    style C fill:#4ECDC4
    style D fill:#45B7D1
```

## 🎯 工具描述的重要性

工具的描述(description)非常重要，因为AI根据描述决定：
- 是否调用这个工具
- 如何调用这个工具
- 传递什么参数

### 好的工具描述

```python
@tool
def get_weather(city: str) -> str:
    """获取指定城市的当前天气信息。
    
    这个工具可以查询任何城市的实时天气数据，包括温度、湿度、风速等信息。
    
    Args:
        city: 城市名称，例如"北京"、"上海"、"New York"
        
    Returns:
        包含天气详情的字符串，格式为：城市名 + 天气状况 + 温度
    """
    # 实现...
```

### 描述要点

- ✅ **清晰明确**: 说明工具的作用
- ✅ **参数说明**: 详细说明每个参数
- ✅ **使用场景**: 说明何时使用
- ✅ **返回格式**: 说明返回值的格式

## 🔄 工具调用流程

### 工具调用过程

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as 智能体
    participant L as LLM
    participant T as 工具
    participant R as 结果
    
    U->>A: 提出问题
    A->>L: 分析是否需要工具
    L->>A: 决定调用工具
    A->>T: 调用工具
    T->>R: 执行并返回结果
    R->>A: 工具结果
    A->>L: 基于结果生成回答
    L->>A: 最终答案
    A->>U: 返回结果
```

## 🤖 工具在智能体中的应用

### 创建带工具的智能体

```python
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=[get_weather, calculator],
    system_prompt="你是一个有用的助手，可以使用工具来帮助用户。"
)
```

### 智能体工具使用流程

```mermaid
graph TD
    A[用户问题] --> B{需要工具?}
    B -->|是| C[选择工具]
    B -->|否| D[直接回答]
    C --> E[调用工具]
    E --> F[获取结果]
    F --> G[生成最终回答]
    D --> G
    G --> H[返回用户]
    
    style B fill:#4A90E2
    style C fill:#4ECDC4
    style E fill:#45B7D1
```

## 🛠️ 常见工具示例

### 1. 天气查询工具

```python
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    # 调用天气API
    return f"{city}的天气：晴天，25°C"
```

### 2. 计算器工具

```python
@tool
def calculator(expression: str) -> str:
    """执行数学计算"""
    try:
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"计算错误: {str(e)}"
```

### 3. 知识库搜索工具

```python
@tool
def search_knowledge(query: str) -> str:
    """搜索知识库"""
    knowledge_base = {
        "Python": "Python是一种高级编程语言",
        "LangChain": "LangChain是一个用于构建LLM应用的框架"
    }
    for key, value in knowledge_base.items():
        if key.lower() in query.lower():
            return value
    return "未找到相关信息"
```

### 4. 时间工具

```python
@tool
def get_time() -> str:
    """获取当前时间"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
```

## 🔗 多个工具的组合

### 工具组合使用

```python
# 定义多个工具
tools = [get_weather, calculator, search_knowledge, get_time]

# 创建智能体
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="你是一个多功能的助手，可以使用多种工具。"
)
```

### 工具选择策略

```mermaid
graph LR
    A[用户问题] --> B[分析问题类型]
    B --> C{问题类型}
    C -->|天气| D[天气工具]
    C -->|计算| E[计算器工具]
    C -->|知识| F[搜索工具]
    C -->|时间| G[时间工具]
    
    style B fill:#4A90E2
```

## 🎨 高级工具特性

### 1. 异步工具

```python
@tool
async def async_tool(input: str) -> str:
    """异步工具示例"""
    # 异步操作
    result = await some_async_operation(input)
    return result
```

### 2. 工具错误处理

```python
@tool
def safe_tool(input: str) -> str:
    """带错误处理的工具"""
    try:
        # 执行操作
        result = perform_operation(input)
        return result
    except Exception as e:
        return f"工具执行失败: {str(e)}"
```

### 3. 工具参数验证

```python
from pydantic import BaseModel, Field, validator

class ToolInput(BaseModel):
    value: int = Field(description="输入值")
    
    @validator('value')
    def validate_value(cls, v):
        if v < 0:
            raise ValueError('值必须大于0')
        return v

@tool(args_schema=ToolInput)
def validated_tool(value: int) -> str:
    """带参数验证的工具"""
    return f"处理值: {value}"
```

## 📊 工具性能优化

### 1. 工具缓存

```python
from functools import lru_cache

@tool
@lru_cache(maxsize=100)
def cached_tool(query: str) -> str:
    """带缓存的工具"""
    # 执行操作
    return result
```

### 2. 批量工具调用

```python
# 智能体可以并行调用多个工具
# LangChain会自动优化工具调用顺序
```

## 🎓 最佳实践

### 1. 工具设计原则

- ✅ **单一职责**: 每个工具只做一件事
- ✅ **清晰描述**: 提供详细的工具描述
- ✅ **错误处理**: 妥善处理可能的错误
- ✅ **参数验证**: 验证输入参数

### 2. 工具命名

- ✅ 使用动词开头：`get_weather`, `calculate_sum`
- ✅ 清晰表达功能：避免模糊的名称
- ✅ 遵循命名规范：使用下划线命名

### 3. 工具文档

```python
@tool
def well_documented_tool(param: str) -> str:
    """工具名称：简短描述
    
    详细描述工具的功能、使用场景和限制。
    
    Args:
        param: 参数说明，包括类型、格式、示例
        
    Returns:
        返回值说明，包括格式和示例
        
    Raises:
        Exception: 可能的异常情况
    """
    # 实现...
```

## 🎓 学习要点总结

1. **工具概念**: 让AI调用外部功能的方式
2. **工具定义**: 使用@tool装饰器
3. **工具描述**: 详细描述帮助AI正确使用
4. **工具组合**: 多个工具可以组合使用
5. **最佳实践**: 设计、命名、文档化

## 🔗 下一步

完成本章后，你应该能够：
- ✅ 理解工具的概念和作用
- ✅ 定义和使用工具
- ✅ 在智能体中使用工具
- ✅ 设计良好的工具接口

下一章我们将学习**智能体(Agents)**，这是将模型、提示词和工具组合起来的完整系统。

## 📚 参考资源

- [LangChain工具文档](https://docs.langchain.com/oss/python/how_to/tools/)
- [工具创建指南](https://docs.langchain.com/oss/python/how_to/create_tools/)
- [示例代码](../05_tools/01_tools_basic.py)
