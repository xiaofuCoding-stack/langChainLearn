# 第07章：中间件(Middleware) - 源码分析

## 📚 源码分析目标

- 分析中间件的接口设计
- 理解中间件的执行流程
- 掌握各种中间件钩子的实现
- 了解中间件在智能体中的应用

## 🔍 中间件接口源码分析

### 中间件基类

```python
# langchain/agents/middleware/__init__.py (简化版)
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from langchain_core.messages import BaseMessage

class AgentMiddleware(ABC):
    """智能体中间件基类"""
    
    @abstractmethod
    def before_agent(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """智能体开始前调用"""
        return state
    
    @abstractmethod
    def before_model(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """模型调用前调用"""
        return state
    
    @abstractmethod
    def after_model(self, state: Dict[str, Any], response: BaseMessage) -> BaseMessage:
        """模型调用后调用"""
        return response
    
    @abstractmethod
    def wrap_model_call(self, state: Dict[str, Any], handler: callable) -> BaseMessage:
        """包装模型调用"""
        return handler(state)
    
    @abstractmethod
    def wrap_tool_call(self, tool_name: str, tool_args: Dict, handler: callable) -> Any:
        """包装工具调用"""
        return handler(tool_name, tool_args)
```

### 装饰器实现

```python
def wrap_model_call(func: callable) -> callable:
    """模型调用包装装饰器"""
    def wrapper(self, state: Dict[str, Any], handler: callable) -> BaseMessage:
        # 执行装饰的函数
        return func(self, state, handler)
    return wrapper

def wrap_tool_call(func: callable) -> callable:
    """工具调用包装装饰器"""
    def wrapper(self, tool_name: str, tool_args: Dict, handler: callable) -> Any:
        return func(self, tool_name, tool_args, handler)
    return wrapper
```

## 🔄 中间件执行流程

### 中间件链执行

```python
# langchain/agents/executor.py (简化版)
class AgentExecutor:
    """智能体执行器，支持中间件"""
    
    def __init__(self, agent, middleware: List[AgentMiddleware] = None):
        self.agent = agent
        self.middleware = middleware or []
    
    def invoke(self, input: Dict[str, Any]) -> Dict[str, Any]:
        """执行智能体（带中间件）"""
        state = input.copy()
        
        # 1. before_agent钩子
        for mw in self.middleware:
            state = mw.before_agent(state)
        
        # 2. 执行智能体循环
        while True:
            # 2.1 before_model钩子
            for mw in self.middleware:
                state = mw.before_model(state)
            
            # 2.2 调用模型（通过wrap_model_call）
            response = self._call_model_with_middleware(state)
            
            # 2.3 after_model钩子
            for mw in self.middleware:
                response = mw.after_model(state, response)
            
            # 2.4 检查是否需要工具调用
            if not self._has_tool_calls(response):
                break
            
            # 2.5 执行工具（通过wrap_tool_call）
            tool_results = self._call_tools_with_middleware(response, state)
            state["messages"].extend(tool_results)
        
        return state
    
    def _call_model_with_middleware(self, state: Dict[str, Any]) -> BaseMessage:
        """通过中间件调用模型"""
        def model_handler(s):
            return self.agent.model.invoke(s["messages"])
        
        # 应用所有中间件的wrap_model_call
        handler = model_handler
        for mw in reversed(self.middleware):  # 反向应用
            def make_wrapper(middleware, next_handler):
                return lambda s: middleware.wrap_model_call(s, next_handler)
            handler = make_wrapper(mw, handler)
        
        return handler(state)
    
    def _call_tools_with_middleware(
        self,
        response: BaseMessage,
        state: Dict[str, Any]
    ) -> List[BaseMessage]:
        """通过中间件调用工具"""
        tool_messages = []
        
        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            def tool_handler(name, args):
                tool = self.agent.tools[name]
                return tool.invoke(args)
            
            # 应用中间件
            handler = tool_handler
            for mw in reversed(self.middleware):
                def make_wrapper(middleware, next_handler):
                    return lambda n, a: middleware.wrap_tool_call(n, a, next_handler)
                handler = make_wrapper(mw, handler)
            
            result = handler(tool_name, tool_args)
            tool_messages.append(ToolMessage(content=result, tool_call_id=tool_call["id"]))
        
        return tool_messages
```

### 流程图

```mermaid
graph TD
    A[invoke调用] --> B[before_agent]
    B --> C[智能体循环]
    C --> D[before_model]
    D --> E[wrap_model_call]
    E --> F[模型调用]
    F --> G[after_model]
    G --> H{有工具调用?}
    H -->|是| I[wrap_tool_call]
    H -->|否| J[结束]
    I --> K[工具执行]
    K --> C
    J --> L[返回结果]
    
    style A fill:#FF6B6B
    style E fill:#4ECDC4
    style I fill:#45B7D1
    style L fill:#96CEB4
```

## 💡 实际代码案例

### 案例1：日志记录中间件

```python
from langchain.agents.middleware import AgentMiddleware
import logging
from typing import Dict, Any

class LoggingMiddleware(AgentMiddleware):
    """日志记录中间件"""
    
    def __init__(self):
        self.logger = logging.getLogger("agent.middleware")
        self.call_count = 0
    
    def before_agent(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """记录智能体开始"""
        self.call_count += 1
        self.logger.info(f"智能体调用 #{self.call_count} 开始")
        return state
    
    def before_model(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """记录模型调用前"""
        message_count = len(state.get("messages", []))
        self.logger.info(f"准备调用模型，消息数: {message_count}")
        return state
    
    def after_model(self, state: Dict[str, Any], response: BaseMessage) -> BaseMessage:
        """记录模型调用后"""
        self.logger.info(f"模型响应长度: {len(response.content)}")
        if hasattr(response, "tool_calls") and response.tool_calls:
            self.logger.info(f"工具调用数: {len(response.tool_calls)}")
        return response
    
    def wrap_model_call(self, state: Dict[str, Any], handler: callable) -> BaseMessage:
        """包装模型调用"""
        import time
        start = time.time()
        response = handler(state)
        duration = time.time() - start
        self.logger.info(f"模型调用耗时: {duration:.2f}秒")
        return response
    
    def wrap_tool_call(self, tool_name: str, tool_args: Dict, handler: callable) -> Any:
        """包装工具调用"""
        self.logger.info(f"调用工具: {tool_name}, 参数: {tool_args}")
        result = handler(tool_name, tool_args)
        self.logger.info(f"工具 {tool_name} 返回: {result[:50]}")
        return result

# 使用
logging.basicConfig(level=logging.INFO)
middleware = LoggingMiddleware()

agent = create_agent(
    model=llm,
    tools=[tool1, tool2],
    middleware=[middleware]
)
```

### 案例2：动态模型选择中间件

```python
class DynamicModelMiddleware(AgentMiddleware):
    """动态模型选择中间件"""
    
    def __init__(self, models: Dict[str, BaseChatModel]):
        """
        models: {"simple": model1, "complex": model2}
        """
        self.models = models
        self.default_model = list(models.values())[0]
    
    def wrap_model_call(self, state: Dict[str, Any], handler: callable) -> BaseMessage:
        """根据状态选择模型"""
        # 选择策略：根据消息数量
        messages = state.get("messages", [])
        message_count = len(messages)
        
        if message_count > 10:
            # 复杂对话使用强大模型
            selected_model = self.models.get("complex", self.default_model)
        else:
            # 简单对话使用基础模型
            selected_model = self.models.get("simple", self.default_model)
        
        # 临时替换模型
        original_model = state.get("model")
        state["model"] = selected_model
        
        try:
            response = handler(state)
        finally:
            # 恢复原模型
            if original_model:
                state["model"] = original_model
        
        return response

# 使用
from langchain_openai import ChatOpenAI

models = {
    "simple": ChatOpenAI(model="gpt-3.5-turbo"),
    "complex": ChatOpenAI(model="gpt-4")
}

middleware = DynamicModelMiddleware(models)
agent = create_agent(
    model=models["simple"],  # 默认模型
    middleware=[middleware]
)
```

### 案例3：错误处理和重试中间件

```python
import time
from typing import Optional

class RetryMiddleware(AgentMiddleware):
    """重试中间件"""
    
    def __init__(self, max_retries: int = 3, backoff_factor: float = 1.0):
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
    
    def wrap_model_call(self, state: Dict[str, Any], handler: callable) -> BaseMessage:
        """包装模型调用，支持重试"""
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                return handler(state)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    # 指数退避
                    wait_time = self.backoff_factor * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    # 最后一次重试失败
                    raise last_exception
        
        raise last_exception
    
    def wrap_tool_call(self, tool_name: str, tool_args: Dict, handler: callable) -> Any:
        """包装工具调用，支持重试"""
        last_exception = None
        
        for attempt in range(self.max_retries):
            try:
                return handler(tool_name, tool_args)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    wait_time = self.backoff_factor * (2 ** attempt)
                    time.sleep(wait_time)
                else:
                    # 返回错误信息而不是抛出异常
                    return f"工具 {tool_name} 调用失败: {str(last_exception)}"
        
        return f"工具 {tool_name} 调用失败: {str(last_exception)}"

# 使用
middleware = RetryMiddleware(max_retries=3, backoff_factor=0.5)
agent = create_agent(
    model=llm,
    tools=[tool1, tool2],
    middleware=[middleware]
)
```

## 🎓 关键源码要点总结

1. **AgentMiddleware**: 中间件基类，定义钩子接口
2. **执行顺序**: before_agent -> before_model -> wrap_model_call -> after_model
3. **包装模式**: wrap_model_call和wrap_tool_call使用装饰器模式
4. **中间件链**: 多个中间件按顺序执行
5. **状态修改**: 中间件可以修改状态和响应

## 📚 参考源码位置

- `langchain/agents/middleware/__init__.py` - 中间件接口定义
- `langchain/agents/executor.py` - 执行器实现
- `langchain/agents/__init__.py` - create_agent中的中间件应用
