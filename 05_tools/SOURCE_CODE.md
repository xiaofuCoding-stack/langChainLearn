# 第05章：工具(Tools) - 源码分析

## 📚 源码分析目标

- 分析@tool装饰器的实现原理
- 理解工具的结构化定义
- 掌握工具调用的执行流程
- 了解工具在智能体中的使用

## 🔍 @tool装饰器源码分析

### 装饰器实现

```python
# langchain/tools/__init__.py (简化版)
from typing import Callable, Any, Optional
from pydantic import BaseModel, Field
from langchain_core.tools import BaseTool
import inspect

def tool(
    func: Optional[Callable] = None,
    *,
    name: Optional[str] = None,
    description: Optional[str] = None,
    args_schema: Optional[type] = None,
    return_direct: bool = False,
    **kwargs
):
    """工具装饰器"""
    
    def decorator(f: Callable) -> BaseTool:
        # 1. 提取函数信息
        func_name = name or f.__name__
        func_doc = description or f.__doc__ or ""
        
        # 2. 解析函数签名
        sig = inspect.signature(f)
        parameters = sig.parameters
        
        # 3. 创建参数schema（如果没有提供）
        if args_schema is None:
            args_schema = _create_args_schema_from_signature(parameters)
        
        # 4. 创建工具类
        class Tool(BaseTool):
            name: str = func_name
            description: str = func_doc
            args_schema: type = args_schema
            
            def _run(self, *args, **kwargs) -> str:
                """同步执行"""
                return str(f(*args, **kwargs))
            
            async def _arun(self, *args, **kwargs) -> str:
                """异步执行"""
                if inspect.iscoroutinefunction(f):
                    return str(await f(*args, **kwargs))
                else:
                    import asyncio
                    return str(await asyncio.to_thread(f, *args, **kwargs))
        
        return Tool()
    
    if func is None:
        # 作为装饰器使用: @tool
        return decorator
    else:
        # 直接调用: tool(func)
        return decorator(func)

def _create_args_schema_from_signature(parameters) -> type:
    """从函数签名创建Pydantic模型"""
    from pydantic import create_model
    
    fields = {}
    for param_name, param in parameters.items():
        if param_name == "self":
            continue
        
        # 获取参数类型和默认值
        param_type = param.annotation if param.annotation != inspect.Parameter.empty else str
        default = param.default if param.default != inspect.Parameter.empty else ...
        
        fields[param_name] = (param_type, Field(description=f"参数 {param_name}"))
    
    return create_model("ToolArgs", **fields)
```

### BaseTool基类

```python
# langchain_core/tools.py (简化版)
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field
from typing import Dict, Any
from abc import abstractmethod

class BaseTool(Runnable[Dict[str, Any], str]):
    """工具基类"""
    
    name: str = Field(description="工具名称")
    description: str = Field(description="工具描述")
    args_schema: type = None
    
    def _invoke(self, input: Dict[str, Any], config: dict = None, **kwargs) -> str:
        """实现Runnable接口"""
        # 1. 验证参数
        if self.args_schema:
            validated = self.args_schema(**input)
            # 转换为字典
            args_dict = validated.dict()
        else:
            args_dict = input
        
        # 2. 调用工具
        return self._run(**args_dict)
    
    @abstractmethod
    def _run(self, **kwargs) -> str:
        """子类必须实现的执行方法"""
        pass
    
    async def _arun(self, **kwargs) -> str:
        """异步执行（默认实现）"""
        import asyncio
        return await asyncio.to_thread(self._run, **kwargs)
    
    def get_input_schema(self) -> type:
        """获取输入schema"""
        return self.args_schema or Dict[str, Any]
```

## 🔄 工具调用流程

### 完整流程

```python
# 用户代码
@tool
def get_weather(city: str) -> str:
    """获取天气"""
    return f"{city}的天气：晴天"

result = get_weather.invoke({"city": "北京"})

# 内部执行流程：
# 1. @tool装饰器创建Tool实例
#    ↓
# 2. get_weather.invoke({"city": "北京"})
#    ↓ BaseTool._invoke()
# 3. 验证参数（如果有args_schema）
#    ↓
# 4. 调用 _run(city="北京")
#    ↓
# 5. 执行原始函数 get_weather(city="北京")
#    ↓
# 6. 返回结果字符串
```

### 流程图

```mermaid
graph TD
    A[@tool装饰器] --> B[解析函数签名]
    B --> C[创建Tool类]
    C --> D[实现_run方法]
    D --> E[tool.invoke调用]
    E --> F[验证参数]
    F --> G[调用_run]
    G --> H[执行原始函数]
    H --> I[返回结果]
    
    style A fill:#FF6B6B
    style C fill:#4ECDC4
    style H fill:#45B7D1
    style I fill:#96CEB4
```

## 💡 实际代码案例

### 案例1：自定义工具基类

```python
from langchain_core.tools import BaseTool
from typing import Dict, Any
import logging

class LoggingTool(BaseTool):
    """带日志记录的工具基类"""
    
    def __init__(self, name: str, description: str, **kwargs):
        super().__init__(name=name, description=description, **kwargs)
        self.logger = logging.getLogger(f"tool.{name}")
        self.call_count = 0
    
    def _invoke(self, input: Dict[str, Any], config: dict = None, **kwargs) -> str:
        """带日志的调用"""
        self.call_count += 1
        self.logger.info(f"调用工具 {self.name}，参数: {input}")
        
        try:
            result = super()._invoke(input, config, **kwargs)
            self.logger.info(f"工具 {self.name} 执行成功")
            return result
        except Exception as e:
            self.logger.error(f"工具 {self.name} 执行失败: {e}")
            raise

# 使用
class WeatherTool(LoggingTool):
    def _run(self, city: str) -> str:
        return f"{city}的天气：晴天"

tool = WeatherTool(name="get_weather", description="获取天气")
result = tool.invoke({"city": "北京"})
```

### 案例2：带缓存的工具

```python
from functools import lru_cache
from langchain_core.tools import BaseTool
from typing import Dict, Any
import hashlib
import json

class CachedTool(BaseTool):
    """带缓存的工具"""
    
    def __init__(self, base_tool: BaseTool, cache_size: int = 128):
        super().__init__(
            name=base_tool.name,
            description=base_tool.description,
            args_schema=base_tool.args_schema
        )
        self.base_tool = base_tool
        self.cache = {}
        self.cache_size = cache_size
    
    def _get_cache_key(self, input: Dict[str, Any]) -> str:
        """生成缓存键"""
        key_str = json.dumps(input, sort_keys=True)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _run(self, **kwargs) -> str:
        """带缓存的执行"""
        cache_key = self._get_cache_key(kwargs)
        
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        result = self.base_tool._run(**kwargs)
        
        if len(self.cache) >= self.cache_size:
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        self.cache[cache_key] = result
        return result

# 使用
@tool
def expensive_operation(data: str) -> str:
    """耗时的操作"""
    import time
    time.sleep(1)  # 模拟耗时
    return f"处理结果: {data}"

cached_tool = CachedTool(expensive_operation)
result1 = cached_tool.invoke({"data": "test"})  # 执行并缓存
result2 = cached_tool.invoke({"data": "test"})  # 从缓存获取（快速）
```

### 案例3：工具组合器

```python
from langchain_core.tools import BaseTool
from typing import List, Dict, Any

class ToolComposer(BaseTool):
    """组合多个工具"""
    
    def __init__(self, tools: List[BaseTool], strategy: str = "sequential"):
        """
        strategy: "sequential" 或 "parallel"
        """
        super().__init__(
            name="composed_tool",
            description="组合工具"
        )
        self.tools = tools
        self.strategy = strategy
    
    def _run(self, **kwargs) -> str:
        """执行组合工具"""
        if self.strategy == "sequential":
            return self._run_sequential(**kwargs)
        else:
            return self._run_parallel(**kwargs)
    
    def _run_sequential(self, **kwargs) -> str:
        """顺序执行"""
        results = []
        for tool in self.tools:
            result = tool._run(**kwargs)
            results.append(f"{tool.name}: {result}")
        return "\n".join(results)
    
    def _run_parallel(self, **kwargs) -> str:
        """并行执行"""
        from concurrent.futures import ThreadPoolExecutor
        results = []
        
        with ThreadPoolExecutor(max_workers=len(self.tools)) as executor:
            futures = {
                tool.name: executor.submit(tool._run, **kwargs)
                for tool in self.tools
            }
            
            for name, future in futures.items():
                result = future.result()
                results.append(f"{name}: {result}")
        
        return "\n".join(results)

# 使用
@tool
def tool1(input: str) -> str:
    return f"工具1处理: {input}"

@tool
def tool2(input: str) -> str:
    return f"工具2处理: {input}"

composer = ToolComposer([tool1, tool2], strategy="parallel")
result = composer.invoke({"input": "test"})
```

## 🎓 关键源码要点总结

1. **@tool装饰器**: 自动将函数转换为Tool类
2. **BaseTool**: 所有工具的基类，实现Runnable接口
3. **参数验证**: 使用Pydantic模型验证参数
4. **异步支持**: 自动处理同步和异步函数
5. **工具描述**: 从函数文档字符串提取描述

## 📚 参考源码位置

- `langchain/tools/__init__.py` - @tool装饰器实现
- `langchain_core/tools.py` - BaseTool基类
- `langchain_core/runnables/base.py` - Runnable接口
