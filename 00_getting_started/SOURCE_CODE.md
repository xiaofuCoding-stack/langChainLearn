# 第00章：LangChain快速入门 - 源码分析

## 📚 源码分析目标

- 理解LangChain的核心抽象：Runnable接口
- 分析invoke方法的底层实现
- 了解消息类型的源码结构
- 掌握模型调用的执行流程

## 🔍 Runnable接口源码分析

### Runnable抽象基类

LangChain的核心是`Runnable`接口，所有组件都实现这个接口：

```python
# langchain_core/runnables/base.py (简化版)
from abc import ABC, abstractmethod
from typing import Generic, TypeVar, Iterator, AsyncIterator

Input = TypeVar('Input')
Output = TypeVar('Output')

class Runnable(ABC, Generic[Input, Output]):
    """所有可运行组件的基类"""
    
    def invoke(self, input: Input, config: dict = None, **kwargs) -> Output:
        """同步调用"""
        return self._invoke(input, config, **kwargs)
    
    async def ainvoke(self, input: Input, config: dict = None, **kwargs) -> Output:
        """异步调用"""
        return await self._ainvoke(input, config, **kwargs)
    
    def stream(self, input: Input, config: dict = None, **kwargs) -> Iterator[Output]:
        """流式输出"""
        yield self.invoke(input, config, **kwargs)
    
    def batch(self, inputs: list[Input], config: dict = None, **kwargs) -> list[Output]:
        """批量处理"""
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor() as executor:
            return list(executor.map(lambda inp: self.invoke(inp, config, **kwargs), inputs))
    
    @abstractmethod
    def _invoke(self, input: Input, config: dict, **kwargs) -> Output:
        """子类必须实现的内部方法"""
        pass
    
    async def _ainvoke(self, input: Input, config: dict, **kwargs) -> Output:
        """默认异步实现：在线程池中运行同步版本"""
        import asyncio
        return await asyncio.to_thread(self._invoke, input, config, **kwargs)
```

### 关键设计点

1. **泛型设计**: 使用`TypeVar`支持类型安全
2. **默认实现**: `batch`和`stream`提供默认实现
3. **异步支持**: 通过线程池实现异步

## 💬 消息类型源码分析

### BaseMessage基类

```python
# langchain_core/messages/base.py (简化版)
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

class BaseMessage(BaseModel):
    """消息基类"""
    content: str
    additional_kwargs: Dict[str, Any] = Field(default_factory=dict)
    type: str
    
    class Config:
        arbitrary_types_allowed = True
    
    def __init__(self, content: str, **kwargs):
        super().__init__(content=content, **kwargs)
        self.type = self.__class__.__name__.replace("Message", "").lower()

class HumanMessage(BaseMessage):
    """用户消息"""
    pass

class AIMessage(BaseMessage):
    """AI回复消息"""
    tool_calls: List[Dict] = Field(default_factory=list)

class SystemMessage(BaseMessage):
    """系统消息"""
    pass
```

### 消息类型转换

```python
# 字符串自动转换为HumanMessage
def _coerce_message(input_data):
    if isinstance(input_data, str):
        return HumanMessage(content=input_data)
    elif isinstance(input_data, dict):
        role = input_data.get("role", "user")
        content = input_data.get("content", "")
        if role == "user":
            return HumanMessage(content=content)
        elif role == "assistant":
            return AIMessage(content=content)
        elif role == "system":
            return SystemMessage(content=content)
    return input_data
```

## 🤖 ChatOpenAI源码分析

### 模型调用流程

```python
# langchain_openai/chat_models.py (简化版)
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage
import httpx

class ChatOpenAI(BaseChatModel):
    """OpenAI兼容的聊天模型"""
    
    def __init__(self, model: str, api_key: str, base_url: str, **kwargs):
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.temperature = kwargs.get("temperature", 0.7)
        self.max_tokens = kwargs.get("max_tokens")
    
    def _invoke(self, messages: List[BaseMessage], config: dict = None, **kwargs) -> AIMessage:
        """内部调用方法"""
        # 1. 转换消息格式
        api_messages = self._format_messages(messages)
        
        # 2. 准备请求
        payload = {
            "model": self.model,
            "messages": api_messages,
            "temperature": self.temperature,
        }
        if self.max_tokens:
            payload["max_tokens"] = self.max_tokens
        
        # 3. 发送HTTP请求
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        response = httpx.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=30.0
        )
        response.raise_for_status()
        
        # 4. 解析响应
        result = response.json()
        content = result["choices"][0]["message"]["content"]
        
        # 5. 返回AIMessage
        return AIMessage(content=content)
    
    def _format_messages(self, messages: List[BaseMessage]) -> List[dict]:
        """将LangChain消息转换为API格式"""
        formatted = []
        for msg in messages:
            if isinstance(msg, SystemMessage):
                formatted.append({"role": "system", "content": msg.content})
            elif isinstance(msg, HumanMessage):
                formatted.append({"role": "user", "content": msg.content})
            elif isinstance(msg, AIMessage):
                formatted.append({"role": "assistant", "content": msg.content})
        return formatted
```

## 🔄 invoke方法执行流程

### 完整调用链

```python
# 用户代码
response = llm.invoke("你好")

# 实际执行流程：
# 1. llm.invoke("你好")
#    ↓
# 2. Runnable.invoke() -> _coerce_message("你好") -> HumanMessage
#    ↓
# 3. ChatOpenAI._invoke([HumanMessage(...)])
#    ↓
# 4. _format_messages() -> [{"role": "user", "content": "你好"}]
#    ↓
# 5. HTTP POST请求
#    ↓
# 6. 解析响应 -> AIMessage(content="...")
#    ↓
# 7. 返回给用户
```

### 流程图

```mermaid
sequenceDiagram
    participant U as 用户代码
    participant R as Runnable.invoke
    participant C as ChatOpenAI._invoke
    participant F as _format_messages
    participant H as HTTP客户端
    participant A as API服务
    
    U->>R: invoke("你好")
    R->>R: _coerce_message("你好")
    R->>C: _invoke([HumanMessage])
    C->>F: _format_messages()
    F->>C: [{"role": "user", ...}]
    C->>H: POST请求
    H->>A: HTTP请求
    A->>H: JSON响应
    H->>C: 解析响应
    C->>R: AIMessage对象
    R->>U: 返回结果
```

## 💡 实际代码案例

### 案例1：自定义Runnable实现

```python
from langchain_core.runnables import Runnable
from typing import List

class CustomRunnable(Runnable[str, str]):
    """自定义Runnable实现"""
    
    def __init__(self, prefix: str = ""):
        self.prefix = prefix
    
    def _invoke(self, input: str, config: dict = None, **kwargs) -> str:
        """实现核心逻辑"""
        return f"{self.prefix}{input}"
    
    def stream(self, input: str, config: dict = None, **kwargs):
        """自定义流式输出"""
        result = self._invoke(input, config, **kwargs)
        # 逐字符输出
        for char in result:
            yield char

# 使用
custom = CustomRunnable(prefix="[处理] ")
result = custom.invoke("测试")
print(result)  # [处理] 测试

# 流式输出
for chunk in custom.stream("测试"):
    print(chunk, end="", flush=True)
```

### 案例2：模拟模型调用

```python
class MockChatModel(Runnable[str, str]):
    """模拟的聊天模型，用于测试"""
    
    def __init__(self, responses: dict = None):
        self.responses = responses or {}
        self.call_count = 0
    
    def _invoke(self, input: str, config: dict = None, **kwargs) -> str:
        """模拟API调用"""
        self.call_count += 1
        
        # 模拟延迟
        import time
        time.sleep(0.1)
        
        # 返回预设响应或默认响应
        return self.responses.get(input, f"收到: {input}")

# 使用
mock_model = MockChatModel({
    "你好": "你好！有什么可以帮助你的？",
    "再见": "再见！"
})

response = mock_model.invoke("你好")
print(response)  # 你好！有什么可以帮助你的？
print(f"调用次数: {mock_model.call_count}")  # 1
```

### 案例3：消息类型转换器

```python
def convert_to_langchain_message(data):
    """将各种格式转换为LangChain消息"""
    if isinstance(data, str):
        return HumanMessage(content=data)
    
    elif isinstance(data, dict):
        role = data.get("role", "user")
        content = data.get("content", "")
        
        if role == "system":
            return SystemMessage(content=content)
        elif role == "user":
            return HumanMessage(content=content)
        elif role == "assistant":
            return AIMessage(content=content)
        else:
            raise ValueError(f"未知角色: {role}")
    
    elif isinstance(data, BaseMessage):
        return data
    
    else:
        raise TypeError(f"不支持的类型: {type(data)}")

# 测试
msg1 = convert_to_langchain_message("你好")
msg2 = convert_to_langchain_message({"role": "system", "content": "你是一个助手"})
msg3 = convert_to_langchain_message(HumanMessage(content="测试"))

print(type(msg1).__name__)  # HumanMessage
print(type(msg2).__name__)  # SystemMessage
print(type(msg3).__name__)  # HumanMessage
```

## 🎓 关键源码要点总结

1. **Runnable接口**: 所有组件的统一抽象
2. **消息类型**: 使用Pydantic模型，支持类型验证
3. **模型调用**: 通过HTTP请求与API交互
4. **类型转换**: 自动将字符串转换为消息对象
5. **异步支持**: 通过线程池实现异步调用

## 📚 参考源码位置

- `langchain_core/runnables/base.py` - Runnable接口定义
- `langchain_core/messages/base.py` - 消息类型定义
- `langchain_openai/chat_models.py` - ChatOpenAI实现
- `langchain_core/language_models/chat_models.py` - BaseChatModel基类
