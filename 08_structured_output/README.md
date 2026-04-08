# 第08章：结构化输出(Structured Output)

## 📚 本章学习目标

- 理解结构化输出的概念和重要性
- 掌握使用Pydantic定义数据结构
- 学习ToolStrategy和ProviderStrategy
- 实现可靠的结构化数据提取

## 🎯 什么是结构化输出？

**结构化输出**确保LLM返回的数据符合预定义的schema，便于程序化处理。相比自由文本，结构化输出具有：
- ✅ **可解析性**: 直接转换为对象
- ✅ **类型安全**: 符合预定义类型
- ✅ **验证保证**: 自动验证数据格式
- ✅ **易于集成**: 便于后续处理

### 结构化 vs 非结构化

```mermaid
graph LR
    A[非结构化输出] --> B[自由文本<br/>需要解析]
    C[结构化输出] --> D[JSON对象<br/>直接使用]
    
    style A fill:#FF6B6B
    style C fill:#4ECDC4
```

## 📊 数据结构定义

### 使用Pydantic定义Schema

```python
from pydantic import BaseModel, Field

class PersonInfo(BaseModel):
    """人员信息"""
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    email: str = Field(description="邮箱地址")
    city: str = Field(description="所在城市")
```

### Schema结构

```mermaid
classDiagram
    class BaseModel {
        +dict dict()
        +str json()
        +validate()
    }
    
    class PersonInfo {
        +str name
        +int age
        +str email
        +str city
    }
    
    BaseModel <|-- PersonInfo
```

## 🔧 实现方式

### ToolStrategy（通用方案）

适用于所有模型，通过工具调用实现：

```python
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy

agent = create_agent(
    model=llm,
    response_format=ToolStrategy(PersonInfo)
)
```

### ProviderStrategy（原生支持）

适用于支持原生结构化输出的模型（如GPT-4）：

```python
from langchain.agents.structured_output import ProviderStrategy

agent = create_agent(
    model=gpt4_model,
    response_format=ProviderStrategy(PersonInfo, strict=True)
)
```

### 策略选择

```mermaid
graph TD
    A[选择策略] --> B{模型支持?}
    B -->|是| C[ProviderStrategy<br/>更高效]
    B -->|否| D[ToolStrategy<br/>通用方案]
    
    style C fill:#4ECDC4
    style D fill:#45B7D1
```

## 💡 使用示例

### 示例1：信息提取

```python
structured_agent = create_agent(
    model=llm,
    response_format=ToolStrategy(PersonInfo)
)

result = structured_agent.invoke({
    "messages": [{"role": "user", "content": "提取信息：张三，25岁，zhangsan@example.com，北京"}]
})

person = result['structured_response']
print(person.name)  # 张三
print(person.age)   # 25
```

### 示例2：复杂结构

```python
class ArticleSummary(BaseModel):
    title: str = Field(description="文章标题")
    summary: str = Field(description="文章摘要")
    keywords: list[str] = Field(description="关键词列表")
    sentiment: str = Field(description="情感倾向")

agent = create_agent(
    model=llm,
    response_format=ToolStrategy(ArticleSummary)
)
```

## 🎓 最佳实践

1. **清晰的字段描述**: 帮助模型理解字段含义
2. **合理的类型**: 使用正确的数据类型
3. **验证规则**: 添加必要的验证
4. **错误处理**: 处理解析失败的情况

## 🎓 学习要点总结

1. **结构化输出**: 确保返回可解析的数据
2. **Pydantic Schema**: 定义数据结构
3. **策略选择**: ToolStrategy vs ProviderStrategy
4. **实际应用**: 信息提取、数据分析等

## 🔗 下一步

完成所有章节后，你已经掌握了LangChain的核心概念，可以开始构建实际的LLM应用了！

## 📚 参考资源

- [LangChain结构化输出文档](https://docs.langchain.com/oss/python/how_to/structured_output/)
- [Pydantic文档](https://docs.pydantic.dev/)
- [示例代码](../08_structured_output/01_structured_output.py)
