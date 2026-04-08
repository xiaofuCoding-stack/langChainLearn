# 第07章：中间件(Middleware)

## 📚 本章学习目标

- 理解中间件的概念和作用
- 了解中间件的类型和钩子
- 学习如何自定义智能体行为
- 掌握中间件的实际应用

## 🎯 什么是中间件？

**中间件(Middleware)**是在智能体执行过程中插入自定义逻辑的机制。它允许你在不同的执行阶段拦截和修改行为，而无需修改核心代码。

### 中间件的作用

```mermaid
graph LR
    A[标准执行流程] --> B[固定行为]
    C[中间件增强] --> D[自定义行为]
    
    D --> E[动态模型选择]
    D --> F[消息预处理]
    D --> G[错误处理]
    D --> H[日志记录]
    D --> I[性能监控]
    
    style A fill:#FF6B6B
    style C fill:#4ECDC4
```

## 🏗️ 中间件架构

### 中间件执行流程

```mermaid
graph TD
    A[用户请求] --> B[beforeAgent]
    B --> C[beforeModel]
    C --> D[wrapModelCall]
    D --> E[模型调用]
    E --> F[afterModel]
    F --> G[wrapToolCall]
    G --> H[工具调用]
    H --> I[afterToolCall]
    I --> J[afterAgent]
    J --> K[返回结果]
    
    style B fill:#FF6B6B
    style C fill:#4ECDC4
    style D fill:#45B7D1
    style E fill:#96CEB4
    style F fill:#FFE66D
    style G fill:#95E1D3
```

### 中间件钩子

| 钩子 | 执行时机 | 用途 |
|------|---------|------|
| `beforeAgent` | 智能体开始前 | 初始化、验证输入 |
| `beforeModel` | 模型调用前 | 修改消息、调整提示词 |
| `wrapModelCall` | 包装模型调用 | 动态模型选择、重试 |
| `afterModel` | 模型调用后 | 验证输出、后处理 |
| `wrapToolCall` | 包装工具调用 | 工具过滤、错误处理 |
| `afterToolCall` | 工具调用后 | 结果处理、日志记录 |
| `afterAgent` | 智能体结束后 | 清理、最终处理 |

## 🔧 中间件类型

### 1. 模型选择中间件

根据条件动态选择不同的模型：

```python
from langchain.agents.middleware import wrap_model_call

@wrap_model_call
def dynamic_model_selection(request, handler):
    message_count = len(request.state["messages"])
    if message_count > 10:
        # 使用更强大的模型处理复杂对话
        request.model = advanced_model
    else:
        # 使用基础模型处理简单对话
        request.model = basic_model
    return handler(request)
```

### 模型选择流程

```mermaid
graph LR
    A[请求] --> B{消息数量}
    B -->|>10| C[高级模型]
    B -->|<=10| D[基础模型]
    C --> E[处理]
    D --> E
    
    style B fill:#4A90E2
    style C fill:#4ECDC4
    style D fill:#45B7D1
```

### 2. 消息预处理中间件

在模型调用前修改消息：

```python
@wrap_model_call
def message_preprocessing(request, handler):
    # 添加系统提示
    if not any(msg.type == "system" for msg in request.messages):
        request.messages.insert(0, SystemMessage(
            content="你是一个专业的助手"
        ))
    return handler(request)
```

### 3. 错误处理中间件

处理模型调用或工具调用的错误：

```python
@wrap_model_call
def error_handling(request, handler):
    try:
        return handler(request)
    except Exception as e:
        # 记录错误
        logger.error(f"模型调用失败: {e}")
        # 返回默认响应
        return ModelResponse(
            content="抱歉，处理请求时出现错误",
            model=request.model
        )
```

### 4. 日志记录中间件

记录执行过程：

```python
@wrap_model_call
def logging_middleware(request, handler):
    logger.info(f"调用模型: {request.model}")
    logger.info(f"消息数量: {len(request.messages)}")
    
    response = handler(request)
    
    logger.info(f"响应长度: {len(response.content)}")
    return response
```

### 5. 性能监控中间件

监控执行性能：

```python
import time

@wrap_model_call
def performance_monitoring(request, handler):
    start_time = time.time()
    
    response = handler(request)
    
    elapsed_time = time.time() - start_time
    logger.info(f"执行时间: {elapsed_time:.2f}秒")
    
    return response
```

## 🎯 实际应用场景

### 场景1：成本优化

根据对话复杂度选择不同成本的模型：

```mermaid
graph TD
    A[请求] --> B{复杂度分析}
    B -->|简单| C[低成本模型]
    B -->|复杂| D[高成本模型]
    
    style B fill:#4A90E2
    style C fill:#4ECDC4
    style D fill:#45B7D1
```

### 场景2：内容过滤

在模型调用前过滤不当内容：

```python
@wrap_model_call
def content_filtering(request, handler):
    # 检查消息内容
    for msg in request.messages:
        if contains_inappropriate_content(msg.content):
            return ModelResponse(
                content="抱歉，无法处理此请求",
                model=request.model
            )
    return handler(request)
```

### 场景3：自动重试

对失败的调用自动重试：

```python
@wrap_model_call
def auto_retry(request, handler, max_retries=3):
    for attempt in range(max_retries):
        try:
            return handler(request)
        except Exception as e:
            if attempt == max_retries - 1:
                raise
            logger.warning(f"重试 {attempt + 1}/{max_retries}")
            time.sleep(2 ** attempt)  # 指数退避
```

## 🔄 中间件组合

### 多个中间件组合

```python
from langchain.agents import create_agent

agent = create_agent(
    model=llm,
    tools=[tool1, tool2],
    middleware=[
        logging_middleware,
        error_handling_middleware,
        performance_monitoring_middleware
    ]
)
```

### 中间件执行顺序

```mermaid
graph LR
    A[请求] --> B[中间件1]
    B --> C[中间件2]
    C --> D[中间件3]
    D --> E[核心处理]
    E --> F[中间件3]
    F --> G[中间件2]
    G --> H[中间件1]
    H --> I[响应]
    
    style E fill:#4A90E2
```

## 🎨 高级中间件模式

### 1. 条件中间件

根据条件决定是否应用中间件：

```python
def conditional_middleware(condition):
    @wrap_model_call
    def middleware(request, handler):
        if condition(request):
            # 应用中间件逻辑
            return modified_handler(request, handler)
        else:
            return handler(request)
    return middleware
```

### 2. 状态管理中间件

在请求间维护状态：

```python
class StateMiddleware:
    def __init__(self):
        self.state = {}
    
    @wrap_model_call
    def middleware(self, request, handler):
        # 使用状态
        request.state.update(self.state)
        
        response = handler(request)
        
        # 更新状态
        self.state.update(response.state)
        return response
```

### 3. 缓存中间件

缓存模型响应：

```python
from functools import lru_cache

@wrap_model_call
def caching_middleware(request, handler):
    cache_key = hash(str(request.messages))
    
    if cache_key in cache:
        return cache[cache_key]
    
    response = handler(request)
    cache[cache_key] = response
    return response
```

## 📊 中间件性能影响

### 性能考虑

```mermaid
graph LR
    A[无中间件] --> B[最快]
    C[少量中间件] --> D[较快]
    E[大量中间件] --> F[较慢]
    
    style A fill:#4ECDC4
    style C fill:#FFE66D
    style E fill:#FF6B6B
```

### 优化建议

- ✅ **按需使用**: 只在需要时添加中间件
- ✅ **高效实现**: 避免在中间件中执行耗时操作
- ✅ **异步支持**: 使用异步中间件提高性能
- ✅ **缓存策略**: 对重复请求使用缓存

## 🎓 最佳实践

### 1. 中间件设计

- ✅ **单一职责**: 每个中间件只做一件事
- ✅ **可组合**: 中间件应该可以组合使用
- ✅ **可测试**: 中间件应该易于测试
- ✅ **文档化**: 清楚说明中间件的作用

### 2. 错误处理

```python
@wrap_model_call
def safe_middleware(request, handler):
    try:
        return handler(request)
    except Exception as e:
        # 记录错误但不中断流程
        logger.error(f"中间件错误: {e}")
        # 可以选择继续或返回默认值
        return handler(request)
```

### 3. 性能监控

```python
@wrap_model_call
def monitored_middleware(request, handler):
    start = time.time()
    response = handler(request)
    duration = time.time() - start
    
    if duration > 1.0:  # 超过1秒记录警告
        logger.warning(f"慢请求: {duration:.2f}秒")
    
    return response
```

## 🎓 学习要点总结

1. **中间件概念**: 在执行过程中插入自定义逻辑
2. **中间件钩子**: 不同阶段的钩子函数
3. **常见模式**: 模型选择、错误处理、日志记录等
4. **中间件组合**: 多个中间件可以组合使用
5. **性能考虑**: 注意中间件对性能的影响

## 🔗 下一步

完成本章后，你应该能够：
- ✅ 理解中间件的作用和机制
- ✅ 创建自定义中间件
- ✅ 在智能体中使用中间件
- ✅ 优化中间件性能

下一章我们将学习**结构化输出(Structured Output)**，这是确保AI返回可解析数据的重要技术。

## 📚 参考资源

- [LangChain中间件文档](https://docs.langchain.com/oss/python/langchain-agents/middleware/)
- [中间件API参考](https://docs.langchain.com/oss/python/langchain-agents/middleware/)
- [示例代码](../07_middleware/01_middleware_basic.py)
