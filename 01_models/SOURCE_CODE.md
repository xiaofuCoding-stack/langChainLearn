# 第01章：模型(Models) - 源码分析

## 📚 源码分析目标

- 分析BaseChatModel的抽象设计
- 理解模型配置和参数处理
- 掌握create_agent的模型处理逻辑
- 了解动态模型选择的实现

## 🔍 BaseChatModel源码分析

### 基类结构

```python
# langchain_core/language_models/chat_models.py (简化版)
from langchain_core.runnables import Runnable
from langchain_core.messages import BaseMessage, AIMessage
from abc import abstractmethod

class BaseChatModel(Runnable[list[BaseMessage], AIMessage]):
    """聊天模型的抽象基类"""
    
    def __init__(self, temperature: float = 0.7, **kwargs):
        self.temperature = temperature
        self.max_tokens = kwargs.get("max_tokens")
        self.top_p = kwargs.get("top_p", 1.0)
    
    @abstractmethod
    def _generate(self, messages: list[BaseMessage], **kwargs) -> AIMessage:
        """子类必须实现的生成方法"""
        pass
    
    def _invoke(self, input: list[BaseMessage], config: dict = None, **kwargs) -> AIMessage:
        """实现Runnable接口"""
        return self._generate(input, **kwargs)
    
    def stream(self, input: list[BaseMessage], config: dict = None, **kwargs):
        """流式输出（默认实现）"""
        result = self._generate(input, **kwargs)
        yield result
```

### ChatOpenAI实现

```python
# langchain_openai/chat_models.py (简化版)
from langchain_core.language_models.chat_models import BaseChatModel
import httpx
import os

class ChatOpenAI(BaseChatModel):
    """OpenAI兼容的聊天模型实现"""
    
    def __init__(
        self,
        model: str,
        api_key: str = None,
        base_url: str = None,
        temperature: float = 0.7,
        **kwargs
    ):
        super().__init__(temperature=temperature, **kwargs)
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or "https://api.openai.com/v1"
        self.client = httpx.AsyncClient() if kwargs.get("async_mode") else httpx.Client()
    
    def _generate(self, messages: list[BaseMessage], **kwargs) -> AIMessage:
        """生成回复"""
        # 1. 准备请求
        payload = self._prepare_payload(messages, **kwargs)
        
        # 2. 发送请求
        response = self._make_request(payload)
        
        # 3. 解析响应
        return self._parse_response(response)
    
    def _prepare_payload(self, messages: list[BaseMessage], **kwargs) -> dict:
        """准备API请求载荷"""
        return {
            "model": self.model,
            "messages": [self._message_to_dict(msg) for msg in messages],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **kwargs
        }
    
    def _message_to_dict(self, message: BaseMessage) -> dict:
        """消息对象转字典"""
        if isinstance(message, SystemMessage):
            return {"role": "system", "content": message.content}
        elif isinstance(message, HumanMessage):
            return {"role": "user", "content": message.content}
        elif isinstance(message, AIMessage):
            return {"role": "assistant", "content": message.content}
    
    def _make_request(self, payload: dict) -> dict:
        """发送HTTP请求"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        response = self.client.post(
            f"{self.base_url}/chat/completions",
            json=payload,
            headers=headers,
            timeout=30.0
        )
        response.raise_for_status()
        return response.json()
    
    def _parse_response(self, response: dict) -> AIMessage:
        """解析API响应"""
        choice = response["choices"][0]
        content = choice["message"]["content"]
        return AIMessage(content=content)
```

## 🎯 create_agent中的模型处理

### 模型参数处理

```python
# langchain/agents/__init__.py (简化版)
from typing import Union, List
from langchain_core.language_models import BaseChatModel

def create_agent(
    model: Union[str, BaseChatModel],
    tools: List = None,
    system_prompt: str = None,
    **kwargs
):
    """创建智能体"""
    
    # 1. 处理模型参数
    if isinstance(model, str):
        # 字符串模型标识符，需要解析
        model_instance = _resolve_model(model)
    elif isinstance(model, BaseChatModel):
        # 已经是模型实例
        model_instance = model
    else:
        raise TypeError(f"不支持的模型类型: {type(model)}")
    
    # 2. 创建智能体图
    agent_graph = _build_agent_graph(
        model=model_instance,
        tools=tools or [],
        system_prompt=system_prompt,
        **kwargs
    )
    
    return agent_graph

def _resolve_model(model_str: str) -> BaseChatModel:
    """解析模型字符串"""
    # 格式: "provider:model" 或 "model"
    if ":" in model_str:
        provider, model_name = model_str.split(":", 1)
        if provider == "openai":
            from langchain_openai import ChatOpenAI
            return ChatOpenAI(model=model_name)
        elif provider == "anthropic":
            from langchain_anthropic import ChatAnthropic
            return ChatAnthropic(model=model_name)
        # ... 其他提供商
    else:
        # 默认使用OpenAI
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(model=model_str)
```

## 🔄 模型调用流程详解

### 完整调用链

```python
# 用户代码
llm = ChatOpenAI(model="qwen-plus", api_key="...", base_url="...")
response = llm.invoke("你好")

# 内部执行流程：
# 1. llm.invoke("你好")
#    ↓ Runnable.invoke()
# 2. _coerce_to_messages("你好") -> [HumanMessage("你好")]
#    ↓ BaseChatModel._invoke()
# 3. _generate([HumanMessage("你好")])
#    ↓ ChatOpenAI._generate()
# 4. _prepare_payload() -> {"model": "...", "messages": [...]}
#    ↓
# 5. _make_request() -> HTTP POST
#    ↓
# 6. _parse_response() -> AIMessage
#    ↓
# 7. 返回给用户
```

### 流程图

```mermaid
graph TD
    A[llm.invoke] --> B[Runnable.invoke]
    B --> C[_coerce_to_messages]
    C --> D[BaseChatModel._invoke]
    D --> E[ChatOpenAI._generate]
    E --> F[_prepare_payload]
    F --> G[_make_request]
    G --> H[HTTP POST]
    H --> I[_parse_response]
    I --> J[返回AIMessage]
    
    style A fill:#FF6B6B
    style E fill:#4ECDC4
    style H fill:#45B7D1
    style J fill:#96CEB4
```

## 💡 实际代码案例

### 案例1：自定义模型包装器

```python
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage, AIMessage
import time

class LoggingChatModel(BaseChatModel):
    """带日志记录的模型包装器"""
    
    def __init__(self, base_model: BaseChatModel):
        super().__init__(temperature=base_model.temperature)
        self.base_model = base_model
        self.call_history = []
    
    def _generate(self, messages: list[BaseMessage], **kwargs) -> AIMessage:
        """记录每次调用"""
        start_time = time.time()
        
        # 记录调用信息
        call_info = {
            "timestamp": start_time,
            "message_count": len(messages),
            "first_message": messages[0].content[:50] if messages else ""
        }
        
        # 调用底层模型
        result = self.base_model._generate(messages, **kwargs)
        
        # 记录结果
        call_info["duration"] = time.time() - start_time
        call_info["response_length"] = len(result.content)
        self.call_history.append(call_info)
        
        return result
    
    def get_stats(self):
        """获取统计信息"""
        if not self.call_history:
            return {}
        return {
            "total_calls": len(self.call_history),
            "avg_duration": sum(c["duration"] for c in self.call_history) / len(self.call_history),
            "total_tokens": sum(c["response_length"] for c in self.call_history)
        }

# 使用
from models import qwen
logged_model = LoggingChatModel(qwen)

response = logged_model.invoke("你好")
print(response.content)

stats = logged_model.get_stats()
print(f"统计: {stats}")
```

### 案例2：模型参数验证器

```python
class ValidatedChatModel(BaseChatModel):
    """带参数验证的模型"""
    
    def __init__(self, base_model: BaseChatModel, max_tokens_limit: int = 4096):
        super().__init__(temperature=base_model.temperature)
        self.base_model = base_model
        self.max_tokens_limit = max_tokens_limit
    
    def _generate(self, messages: list[BaseMessage], **kwargs) -> AIMessage:
        """验证参数后调用"""
        # 验证max_tokens
        max_tokens = kwargs.get("max_tokens") or self.base_model.max_tokens
        if max_tokens and max_tokens > self.max_tokens_limit:
            raise ValueError(f"max_tokens不能超过{self.max_tokens_limit}")
        
        # 验证temperature
        temperature = kwargs.get("temperature", self.base_model.temperature)
        if not 0 <= temperature <= 2:
            raise ValueError("temperature必须在0-2之间")
        
        # 调用底层模型
        return self.base_model._generate(messages, **kwargs)

# 使用
validated_model = ValidatedChatModel(qwen, max_tokens_limit=2048)
try:
    response = validated_model.invoke("测试", max_tokens=5000)  # 会抛出异常
except ValueError as e:
    print(f"验证失败: {e}")
```

### 案例3：模型选择器

```python
class ModelSelector(BaseChatModel):
    """根据条件选择不同模型"""
    
    def __init__(self, models: dict):
        """
        models: {condition: model} 字典
        """
        super().__init__()
        self.models = models
        self.default_model = list(models.values())[0] if models else None
    
    def _select_model(self, messages: list[BaseMessage]) -> BaseChatModel:
        """根据消息选择模型"""
        # 简单策略：根据消息长度选择
        total_length = sum(len(msg.content) for msg in messages)
        
        if total_length < 100:
            return self.models.get("short", self.default_model)
        elif total_length < 500:
            return self.models.get("medium", self.default_model)
        else:
            return self.models.get("long", self.default_model)
    
    def _generate(self, messages: list[BaseMessage], **kwargs) -> AIMessage:
        """使用选中的模型生成"""
        selected_model = self._select_model(messages)
        return selected_model._generate(messages, **kwargs)

# 使用
from langchain_openai import ChatOpenAI

selector = ModelSelector({
    "short": ChatOpenAI(model="gpt-3.5-turbo"),  # 简单任务用便宜模型
    "medium": ChatOpenAI(model="gpt-4"),        # 中等任务
    "long": ChatOpenAI(model="gpt-4-turbo")     # 复杂任务用强大模型
})

# 短消息 -> 使用gpt-3.5-turbo
response1 = selector.invoke("你好")

# 长消息 -> 使用gpt-4-turbo
long_message = "很长的消息..." * 100
response2 = selector.invoke(long_message)
```

## 🎓 关键源码要点总结

1. **BaseChatModel**: 所有聊天模型的抽象基类
2. **模型解析**: create_agent支持字符串和实例两种方式
3. **参数处理**: 通过kwargs传递和验证参数
4. **模型包装**: 可以包装模型添加额外功能
5. **动态选择**: 支持根据条件选择不同模型

## 📚 参考源码位置

- `langchain_core/language_models/chat_models.py` - BaseChatModel定义
- `langchain_openai/chat_models.py` - ChatOpenAI实现
- `langchain/agents/__init__.py` - create_agent实现
- `langchain_core/runnables/base.py` - Runnable接口
