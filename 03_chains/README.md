# 第03章：链(Chains)

## 📚 本章学习目标

- 理解链(Chain)的概念和作用
- 掌握LangChain Expression Language (LCEL)
- 学习使用管道操作符组合组件
- 了解RunnableLambda的使用

## 🎯 什么是链？

**链(Chain)**是将多个组件按顺序组合起来，形成一个完整的处理流程。就像工厂的流水线，每个步骤处理特定的任务，最终完成整个工作。

### 链的概念

```mermaid
graph LR
    A[输入] --> B[步骤1<br/>提示词模板]
    B --> C[步骤2<br/>模型调用]
    C --> D[步骤3<br/>输出解析]
    D --> E[输出]
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style C fill:#45B7D1
    style D fill:#96CEB4
    style E fill:#FFE66D
```

### 链的优势

- ✅ **模块化**: 每个组件职责单一
- ✅ **可复用**: 组件可以在不同链中复用
- ✅ **可组合**: 灵活组合不同的组件
- ✅ **易测试**: 每个组件可以独立测试

## 🔗 LangChain Expression Language (LCEL)

LCEL是LangChain的声明式语言，用于组合Runnable组件。

### LCEL核心概念

```mermaid
graph TB
    A[LCEL] --> B[Runnable接口]
    B --> C[所有组件都是Runnable]
    
    C --> D[PromptTemplate]
    C --> E[LLM/ChatModel]
    C --> F[OutputParser]
    C --> G[RunnableLambda]
    
    D --> H[使用管道符组合]
    E --> H
    F --> H
    G --> H
    
    style A fill:#4A90E2
    style H fill:#50C878
```

### 管道操作符 `|`

LCEL使用 `|` 操作符来组合组件：

```python
chain = prompt | model | parser
```

等价于：

```python
chain = RunnableSequence([prompt, model, parser])
```

## 📊 基础链示例

### 示例1：简单翻译链

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 创建链
chain = prompt | model | parser

# 调用链
result = chain.invoke({
    "text": "Hello, World!",
    "language": "中文"
})
```

### 执行流程

```mermaid
sequenceDiagram
    participant I as 输入
    participant P as Prompt
    participant M as Model
    participant O as OutputParser
    participant R as 结果
    
    I->>P: {"text": "...", "language": "..."}
    P->>M: 格式化后的消息
    M->>O: AIMessage对象
    O->>R: 解析后的字符串
```

## 🔄 链的执行方式

### 1. 同步调用 (invoke)

```python
result = chain.invoke({"input": "value"})
```

### 2. 异步调用 (ainvoke)

```python
result = await chain.ainvoke({"input": "value"})
```

### 3. 批量调用 (batch)

```python
results = chain.batch([
    {"input": "value1"},
    {"input": "value2"}
])
```

### 4. 流式调用 (stream)

```python
for chunk in chain.stream({"input": "value"}):
    print(chunk, end="", flush=True)
```

### 执行方式对比

```mermaid
graph TD
    A[链调用] --> B[invoke<br/>同步]
    A --> C[ainvoke<br/>异步]
    A --> D[batch<br/>批量]
    A --> E[stream<br/>流式]
    
    B --> F[等待完成]
    C --> G[不阻塞]
    D --> H[并行处理]
    E --> I[实时输出]
    
    style B fill:#FF6B6B
    style C fill:#4ECDC4
    style D fill:#45B7D1
    style E fill:#96CEB4
```

## 🧩 RunnableLambda

`RunnableLambda`允许你将任意Python函数转换为Runnable组件。

### 基础使用

```python
from langchain_core.runnables import RunnableLambda

def add_prefix(text: str) -> str:
    return f"[处理中] {text}"

# 转换为Runnable
runnable = RunnableLambda(add_prefix)

# 在链中使用
chain = prompt | model | parser | runnable
```

### RunnableLambda的作用

```mermaid
graph LR
    A[普通函数] --> B[RunnableLambda]
    B --> C[可组合的Runnable]
    C --> D[集成到链中]
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style C fill:#45B7D1
    style D fill:#96CEB4
```

## 🔀 复杂链组合

### 多步骤链

```python
# 第一步：翻译
translate_chain = translate_prompt | model | parser

# 第二步：总结
summarize_chain = summarize_prompt | model | parser

# 组合使用
text = "原始文本"
translated = translate_chain.invoke({"text": text})
summary = summarize_chain.invoke({"text": translated})
```

### 链组合流程

```mermaid
graph LR
    A[原始文本] --> B[翻译链]
    B --> C[翻译结果]
    C --> D[总结链]
    D --> E[最终结果]
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style C fill:#45B7D1
    style D fill:#4ECDC4
    style E fill:#96CEB4
```

### 并行链

```python
from langchain_core.runnables import RunnableParallel

# 并行执行多个链
parallel_chain = RunnableParallel({
    "translation": translate_chain,
    "summary": summarize_chain,
    "sentiment": sentiment_chain
})

# 同时执行，返回字典
results = parallel_chain.invoke({"text": "文本"})
# {"translation": "...", "summary": "...", "sentiment": "..."}
```

### 并行执行流程

```mermaid
graph TD
    A[输入文本] --> B[翻译链]
    A --> C[总结链]
    A --> D[情感分析链]
    
    B --> E[翻译结果]
    C --> F[总结结果]
    D --> G[情感结果]
    
    E --> H[合并结果]
    F --> H
    G --> H
    
    style A fill:#FF6B6B
    style H fill:#4ECDC4
```

## 🎨 实际应用场景

### 场景1：文档处理流水线

```python
chain = (
    load_document
    | split_text
    | embed_chunks
    | store_vectors
)
```

### 场景2：问答系统

```python
qa_chain = (
    format_question
    | retrieve_context
    | build_prompt
    | call_model
    | parse_answer
)
```

### 场景3：内容生成

```python
content_chain = (
    generate_outline
    | expand_sections
    | format_content
    | add_metadata
)
```

## 🔧 高级特性

### 1. 条件分支

```python
def route_input(input_dict):
    if input_dict["type"] == "question":
        return question_chain
    else:
        return chat_chain

routed_chain = RunnableLambda(route_input)
```

### 2. 错误处理

```python
from langchain_core.runnables import RunnableWithFallbacks

chain_with_fallback = RunnableWithFallbacks(
    primary=main_chain,
    fallbacks=[backup_chain]
)
```

### 3. 重试机制

```python
from langchain_core.runnables import RunnableRetry

retry_chain = RunnableRetry(
    chain,
    max_attempt_number=3
)
```

## 📈 性能优化

### 1. 批量处理

```python
# 批量处理提高效率
results = chain.batch([
    {"input": "value1"},
    {"input": "value2"},
    {"input": "value3"}
])
```

### 2. 异步执行

```python
# 异步执行提高并发
results = await chain.ainvoke({"input": "value"})
```

### 3. 流式输出

```python
# 流式输出提升用户体验
for chunk in chain.stream({"input": "value"}):
    print(chunk, end="", flush=True)
```

## 🎓 最佳实践

### 1. 链的设计原则

- ✅ **单一职责**: 每个组件只做一件事
- ✅ **可测试**: 组件可以独立测试
- ✅ **可复用**: 组件可以在不同链中使用
- ✅ **清晰命名**: 使用有意义的变量名

### 2. 错误处理

```python
try:
    result = chain.invoke(input)
except Exception as e:
    # 处理错误
    logger.error(f"链执行失败: {e}")
```

### 3. 日志记录

```python
# 记录链的执行过程
import logging
logging.basicConfig(level=logging.INFO)
```

## 🎓 学习要点总结

1. **链的概念**: 将多个组件组合成完整流程
2. **LCEL语法**: 使用`|`操作符组合组件
3. **执行方式**: invoke/ainvoke/batch/stream
4. **RunnableLambda**: 将函数转换为Runnable组件
5. **链组合**: 顺序、并行、条件分支等

## 🔗 下一步

完成本章后，你应该能够：
- ✅ 理解链的概念和作用
- ✅ 使用LCEL创建链
- ✅ 组合多个组件
- ✅ 使用RunnableLambda扩展功能

下一章我们将学习**检索增强生成(RAG)**，这是构建知识库问答系统的核心技术。

## 📚 参考资源

- [LangChain链文档](https://docs.langchain.com/oss/python/how_to/chains/)
- [LCEL文档](https://python.langchain.com/docs/concepts/lcel/)
- [示例代码](../03_chains/01_chains_basic.py)
- [RunnableLambda示例](../03_chains/02_runnable_lambda.py)
