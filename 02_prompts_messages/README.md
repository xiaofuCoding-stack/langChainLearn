# 第02章：提示词和消息(Prompts & Messages)

## 📚 本章学习目标

- 理解提示词模板的作用
- 掌握消息类型和格式
- 学习如何构建有效的提示词
- 实现多轮对话管理

## 🎯 什么是提示词？

**提示词(Prompt)**是与LLM交互的核心。一个好的提示词能够：
- 明确任务目标
- 定义AI的角色和行为
- 提供必要的上下文
- 引导模型生成期望的输出

### 提示词的重要性

```mermaid
graph LR
    A[模糊提示词] --> B[不确定的输出]
    C[清晰提示词] --> D[精确的输出]
    
    E[无系统提示] --> F[通用回答]
    G[有系统提示] --> H[专业回答]
    
    style A fill:#FF6B6B
    style C fill:#4ECDC4
    style E fill:#FF6B6B
    style G fill:#4ECDC4
```

## 📝 提示词模板

### 基础模板

提示词模板允许你创建可复用的提示词，通过占位符动态填充内容：

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate([
    ("system", "你是一个专业的翻译助手，擅长将中文翻译为{language}"),
    ("user", "{text}")
])
```

### 模板结构

```mermaid
graph TD
    A[ChatPromptTemplate] --> B[System Message<br/>系统消息]
    A --> C[Human Message<br/>用户消息]
    A --> D[AI Message<br/>AI消息]
    A --> E[Placeholder<br/>占位符]
    
    B --> F[定义角色和行为]
    C --> G[用户输入]
    E --> H[动态变量]
    
    style A fill:#4A90E2
    style B fill:#50C878
    style C fill:#FFE66D
```

## 💬 消息类型详解

### 消息类型层次结构

```mermaid
classDiagram
    class BaseMessage {
        +str content
        +dict additional_kwargs
        +str type
    }
    
    class HumanMessage {
        +str content
        用户输入的消息
    }
    
    class AIMessage {
        +str content
        AI的回复消息
    }
    
    class SystemMessage {
        +str content
        系统提示，定义AI角色
    }
    
    class ToolMessage {
        +str content
        +str tool_call_id
        工具调用的结果
    }
    
    BaseMessage <|-- HumanMessage
    BaseMessage <|-- AIMessage
    BaseMessage <|-- SystemMessage
    BaseMessage <|-- ToolMessage
```

### 消息类型说明

| 消息类型 | 用途 | 示例 |
|---------|------|------|
| **SystemMessage** | 定义AI的角色、行为、约束 | "你是一个专业的Python编程助手" |
| **HumanMessage** | 用户的输入 | "请解释一下装饰器" |
| **AIMessage** | AI的回复 | "装饰器是..." |
| **ToolMessage** | 工具调用的结果 | 工具执行后的返回值 |

## 🔄 多轮对话管理

### 对话流程

```mermaid
sequenceDiagram
    participant U as 用户
    participant S as SystemMessage
    participant H1 as HumanMessage1
    participant A1 as AIMessage1
    participant H2 as HumanMessage2
    participant A2 as AIMessage2
    
    U->>S: 设置系统提示
    U->>H1: 第一轮问题
    H1->>A1: AI回复
    A1->>H2: 保存到历史
    U->>H2: 第二轮问题
    H2->>A2: AI回复（基于历史）
```

### 消息历史管理

```python
# 初始化对话
messages = [
    SystemMessage(content="你是一个友好的助手"),
    HumanMessage(content="我的名字是张三")
]

# 第一轮
response1 = llm.invoke(messages)
messages.append(AIMessage(content=response1.content))

# 第二轮（包含历史）
messages.append(HumanMessage(content="你还记得我的名字吗？"))
response2 = llm.invoke(messages)
```

## 🎨 提示词设计模式

### 模式1：角色定义

```python
prompt = ChatPromptTemplate([
    ("system", "你是一个{role}，你的特点是{characteristics}"),
    ("user", "{input}")
])
```

### 模式2：Few-shot示例

```python
prompt = ChatPromptTemplate([
    ("system", "你是一个翻译助手"),
    ("human", "示例1：你好 -> Hello"),
    ("ai", "我理解了"),
    ("human", "{text}")
])
```

### 模式3：任务分解

```python
prompt = ChatPromptTemplate([
    ("system", """请按以下步骤完成任务：
1. 理解用户需求
2. 分析问题
3. 提供解决方案"""),
    ("user", "{task}")
])
```

## 📊 提示词模板使用流程

### 完整流程

```mermaid
graph LR
    A[定义模板] --> B[填充变量]
    B --> C[格式化消息]
    C --> D[调用模型]
    D --> E[获取响应]
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style C fill:#45B7D1
    style D fill:#96CEB4
    style E fill:#FFE66D
```

### 代码示例

```python
# 1. 定义模板
prompt = ChatPromptTemplate([
    ("system", "把用户输入的中文翻译为{language}"),
    ("user", "{text}")
])

# 2. 填充变量
formatted = prompt.format_messages(
    language="英文",
    text="你好，世界"
)

# 3. 调用模型
response = llm.invoke(formatted)
```

## 🔧 高级特性

### 1. 占位符(Placeholder)

用于在运行时动态插入历史消息：

```python
prompt = ChatPromptTemplate([
    ("system", "你是一个友好的助手"),
    ("placeholder", "{chat_history}"),  # 历史消息占位符
    ("user", "{input}")
])
```

### 2. 消息变量

```python
# 使用变量构建消息
messages = prompt.format_messages(
    chat_history=[
        HumanMessage(content="你好"),
        AIMessage(content="你好！有什么可以帮助你的？")
    ],
    input="今天天气怎么样？"
)
```

### 3. 条件提示词

```python
def get_prompt(task_type):
    if task_type == "translation":
        return ChatPromptTemplate([
            ("system", "你是一个翻译助手"),
            ("user", "{text}")
        ])
    else:
        return ChatPromptTemplate([
            ("system", "你是一个问答助手"),
            ("user", "{text}")
        ])
```

## 💡 提示词工程技巧

### 技巧1：明确指令

❌ **不好的提示词**:
```
翻译这个
```

✅ **好的提示词**:
```
请将以下中文文本翻译为英文，保持原意和语气：
{text}
```

### 技巧2：提供示例

```
请按照以下格式提取信息：
示例：张三，25岁，北京 -> {"name": "张三", "age": 25, "city": "北京"}
现在请提取：{text}
```

### 技巧3：分步骤思考

```
请按以下步骤分析问题：
1. 理解问题核心
2. 分析相关因素
3. 提供解决方案
4. 评估方案的优缺点

问题：{question}
```

## 🎓 最佳实践

### 1. 系统提示设计

- ✅ 明确角色：定义AI的身份
- ✅ 设定约束：说明限制和规则
- ✅ 提供上下文：给出必要的背景信息

### 2. 消息组织

- ✅ 保持消息顺序：System -> Human -> AI
- ✅ 维护历史：多轮对话需要包含历史消息
- ✅ 清晰结构：使用模板保持一致性

### 3. 变量管理

- ✅ 命名清晰：使用有意义的变量名
- ✅ 类型明确：确保变量类型正确
- ✅ 验证输入：检查必需变量是否存在

## 📈 性能优化

### 1. 模板缓存

```python
# 复用模板实例，避免重复创建
prompt_template = ChatPromptTemplate([...])
```

### 2. 批量处理

```python
# 批量格式化
inputs = [
    {"text": "文本1", "language": "英文"},
    {"text": "文本2", "language": "法文"}
]
formatted_messages = [prompt.format_messages(**inp) for inp in inputs]
```

## 🎓 学习要点总结

1. **提示词模板**: 可复用的提示词结构
2. **消息类型**: System/Human/AI/Tool消息的不同作用
3. **多轮对话**: 通过消息历史维护上下文
4. **提示词工程**: 设计有效提示词的技巧

## 🔗 下一步

完成本章后，你应该能够：
- ✅ 创建和使用提示词模板
- ✅ 理解不同消息类型的作用
- ✅ 实现多轮对话
- ✅ 设计有效的提示词

下一章我们将学习**链(Chains)**，这是将多个步骤组合成完整流程的核心。

## 📚 参考资源

- [LangChain提示词文档](https://docs.langchain.com/oss/python/how_to/prompts/)
- [提示词工程指南](https://www.promptingguide.ai/)
- [示例代码](../02_prompts_messages/01_prompt_templates.py)
