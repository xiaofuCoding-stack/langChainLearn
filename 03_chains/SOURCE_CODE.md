# 第03章：链(Chains) - 源码分析

## 📚 源码分析目标

- 分析RunnableSequence的实现原理
- 理解管道操作符`|`的工作原理
- 掌握RunnableParallel的并行执行机制
- 了解RunnableLambda的实现细节

## 🔍 RunnableSequence源码分析

### 序列链实现

```python
# langchain_core/runnables/sequence.py (简化版)
from langchain_core.runnables import Runnable
from typing import List, Any

class RunnableSequence(Runnable[Any, Any]):
    """顺序执行多个Runnable"""
    
    def __init__(self, first: Runnable, *middle: Runnable, last: Runnable):
        self.first = first
        self.middle = list(middle)
        self.last = last
        self.steps = [first] + list(middle) + [last]
    
    def _invoke(self, input: Any, config: dict = None, **kwargs) -> Any:
        """顺序执行"""
        current = input
        
        # 依次执行每个步骤
        for step in self.steps:
            current = step.invoke(current, config, **kwargs)
        
        return current
    
    async def _ainvoke(self, input: Any, config: dict = None, **kwargs) -> Any:
        """异步顺序执行"""
        current = input
        
        for step in self.steps:
            current = await step.ainvoke(current, config, **kwargs)
        
        return current
    
    def stream(self, input: Any, config: dict = None, **kwargs):
        """流式执行"""
        current = input
        
        for i, step in enumerate(self.steps):
            if hasattr(step, 'stream') and i == len(self.steps) - 1:
                # 最后一步支持流式，则流式输出
                yield from step.stream(current, config, **kwargs)
            else:
                # 中间步骤正常执行
                current = step.invoke(current, config, **kwargs)
        
        if not hasattr(self.steps[-1], 'stream'):
            yield current
```

### 管道操作符实现

```python
# langchain_core/runnables/base.py (简化版)
class Runnable:
    """Runnable基类，实现管道操作符"""
    
    def __or__(self, other):
        """实现 | 操作符"""
        # 如果other是函数，转换为RunnableLambda
        if callable(other) and not isinstance(other, Runnable):
            from langchain_core.runnables import RunnableLambda
            other = RunnableLambda(other)
        
        # 如果other是字典，转换为RunnableParallel
        if isinstance(other, dict):
            from langchain_core.runnables import RunnableParallel
            other = RunnableParallel(other)
        
        # 创建序列
        if isinstance(self, RunnableSequence):
            # 如果self已经是序列，追加到末尾
            return RunnableSequence(*self.steps, other)
        else:
            # 创建新序列
            return RunnableSequence(self, other)
    
    def pipe(self, other):
        """方法形式的管道"""
        return self | other
```

## 🔄 RunnableParallel源码分析

### 并行执行实现

```python
# langchain_core/runnables/parallel.py (简化版)
from langchain_core.runnables import Runnable
from typing import Dict, Any
import asyncio
from concurrent.futures import ThreadPoolExecutor

class RunnableParallel(Runnable[Any, Dict[str, Any]]):
    """并行执行多个Runnable"""
    
    def __init__(self, steps: Dict[str, Runnable]):
        """
        steps: {"key1": runnable1, "key2": runnable2, ...}
        """
        self.steps = steps
    
    def _invoke(self, input: Any, config: dict = None, **kwargs) -> Dict[str, Any]:
        """同步并行执行"""
        # 使用线程池并行执行
        with ThreadPoolExecutor(max_workers=len(self.steps)) as executor:
            futures = {
                key: executor.submit(step.invoke, input, config, **kwargs)
                for key, step in self.steps.items()
            }
            
            # 等待所有任务完成
            results = {
                key: future.result()
                for key, future in futures.items()
            }
        
        return results
    
    async def _ainvoke(self, input: Any, config: dict = None, **kwargs) -> Dict[str, Any]:
        """异步并行执行"""
        # 使用asyncio.gather并行执行
        tasks = {
            key: step.ainvoke(input, config, **kwargs)
            for key, step in self.steps.items()
        }
        
        results = await asyncio.gather(*tasks.values())
        
        return {
            key: result
            for key, result in zip(tasks.keys(), results)
        }
```

## 🔧 RunnableLambda源码分析

### Lambda包装器实现

```python
# langchain_core/runnables/lambda.py (简化版)
from langchain_core.runnables import Runnable
from typing import Callable, Any
import inspect

class RunnableLambda(Runnable[Any, Any]):
    """将Python函数包装为Runnable"""
    
    def __init__(self, func: Callable):
        self.func = func
        self._is_async = inspect.iscoroutinefunction(func)
    
    def _invoke(self, input: Any, config: dict = None, **kwargs) -> Any:
        """同步调用"""
        if self._is_async:
            # 如果是异步函数，在线程中运行
            import asyncio
            try:
                loop = asyncio.get_event_loop()
            except RuntimeError:
                loop = asyncio.new_event_loop()
            return loop.run_until_complete(self.func(input, **kwargs))
        else:
            # 同步函数直接调用
            return self.func(input, **kwargs)
    
    async def _ainvoke(self, input: Any, config: dict = None, **kwargs) -> Any:
        """异步调用"""
        if self._is_async:
            return await self.func(input, **kwargs)
        else:
            # 同步函数在线程池中运行
            import asyncio
            return await asyncio.to_thread(self.func, input, **kwargs)
    
    def bind(self, **kwargs):
        """绑定额外参数"""
        def bound_func(input):
            return self.func(input, **kwargs)
        return RunnableLambda(bound_func)
```

## 🔄 链执行流程

### 完整执行流程

```python
# 用户代码
chain = prompt | model | parser
result = chain.invoke({"input": "test"})

# 内部执行流程：
# 1. prompt | model | parser
#    ↓ 创建RunnableSequence
# 2. RunnableSequence(prompt, model, parser)
#    ↓ chain.invoke({"input": "test"})
# 3. prompt.invoke({"input": "test"}) -> [SystemMessage, HumanMessage]
#    ↓
# 4. model.invoke([SystemMessage, HumanMessage]) -> AIMessage
#    ↓
# 5. parser.invoke(AIMessage) -> str
#    ↓
# 6. 返回结果
```

### 流程图

```mermaid
graph TD
    A[chain.invoke] --> B[RunnableSequence._invoke]
    B --> C[执行第一步: prompt]
    C --> D[prompt.invoke]
    D --> E[返回消息列表]
    E --> F[执行第二步: model]
    F --> G[model.invoke]
    G --> H[返回AIMessage]
    H --> I[执行第三步: parser]
    I --> J[parser.invoke]
    J --> K[返回字符串]
    K --> L[返回最终结果]
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style L fill:#96CEB4
```

## 💡 实际代码案例

### 案例1：自定义链实现

```python
from langchain_core.runnables import Runnable
from typing import Any, List

class CustomChain(Runnable[Any, Any]):
    """自定义链，支持条件分支"""
    
    def __init__(self, steps: List[Runnable], condition: callable = None):
        self.steps = steps
        self.condition = condition
    
    def _invoke(self, input: Any, config: dict = None, **kwargs) -> Any:
        """执行链"""
        current = input
        
        for step in self.steps:
            # 检查条件
            if self.condition and not self.condition(current):
                break
            
            current = step.invoke(current, config, **kwargs)
        
        return current

# 使用
def should_continue(data):
    """条件函数：如果结果长度小于100则继续"""
    return len(str(data)) < 100

chain = CustomChain(
    steps=[step1, step2, step3],
    condition=should_continue
)
```

### 案例2：带缓存的链

```python
from functools import lru_cache
from langchain_core.runnables import RunnableSequence
import hashlib
import json

class CachedChain(RunnableSequence):
    """带缓存的链"""
    
    def __init__(self, *steps, cache_size: int = 128):
        super().__init__(*steps)
        self.cache = {}
        self.cache_size = cache_size
    
    def _get_cache_key(self, input: Any) -> str:
        """生成缓存键"""
        # 将输入转换为可哈希的字符串
        if isinstance(input, dict):
            key_str = json.dumps(input, sort_keys=True)
        else:
            key_str = str(input)
        return hashlib.md5(key_str.encode()).hexdigest()
    
    def _invoke(self, input: Any, config: dict = None, **kwargs) -> Any:
        """带缓存的调用"""
        cache_key = self._get_cache_key(input)
        
        # 检查缓存
        if cache_key in self.cache:
            return self.cache[cache_key]
        
        # 执行链
        result = super()._invoke(input, config, **kwargs)
        
        # 更新缓存
        if len(self.cache) >= self.cache_size:
            # 删除最旧的条目
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        
        self.cache[cache_key] = result
        return result

# 使用
chain = CachedChain(prompt, model, parser, cache_size=256)
result1 = chain.invoke({"input": "test"})  # 执行并缓存
result2 = chain.invoke({"input": "test"})  # 从缓存获取
```

### 案例3：性能监控链

```python
import time
from langchain_core.runnables import RunnableSequence

class MonitoredChain(RunnableSequence):
    """带性能监控的链"""
    
    def __init__(self, *steps):
        super().__init__(*steps)
        self.stats = {
            "total_calls": 0,
            "total_time": 0.0,
            "step_times": {i: [] for i in range(len(self.steps))}
        }
    
    def _invoke(self, input: Any, config: dict = None, **kwargs) -> Any:
        """带监控的调用"""
        start_time = time.time()
        self.stats["total_calls"] += 1
        
        current = input
        step_times = []
        
        # 执行每个步骤并记录时间
        for i, step in enumerate(self.steps):
            step_start = time.time()
            current = step.invoke(current, config, **kwargs)
            step_time = time.time() - step_start
            
            step_times.append(step_time)
            self.stats["step_times"][i].append(step_time)
        
        total_time = time.time() - start_time
        self.stats["total_time"] += total_time
        
        return current
    
    def get_stats(self) -> dict:
        """获取统计信息"""
        avg_total = (self.stats["total_time"] / self.stats["total_calls"] 
                    if self.stats["total_calls"] > 0 else 0)
        
        avg_step_times = {
            i: sum(times) / len(times) if times else 0
            for i, times in self.stats["step_times"].items()
        }
        
        return {
            "total_calls": self.stats["total_calls"],
            "avg_total_time": avg_total,
            "avg_step_times": avg_step_times
        }

# 使用
chain = MonitoredChain(prompt, model, parser)

# 执行多次
for _ in range(10):
    chain.invoke({"input": "test"})

# 查看统计
stats = chain.get_stats()
print(f"平均总时间: {stats['avg_total_time']:.3f}秒")
print(f"各步骤平均时间: {stats['avg_step_times']}")
```

## 🎓 关键源码要点总结

1. **RunnableSequence**: 顺序执行多个Runnable
2. **管道操作符**: `|` 操作符自动创建序列
3. **RunnableParallel**: 使用线程池或asyncio并行执行
4. **RunnableLambda**: 将函数包装为Runnable
5. **流式支持**: 最后一步支持流式则整个链支持流式

## 📚 参考源码位置

- `langchain_core/runnables/sequence.py` - RunnableSequence实现
- `langchain_core/runnables/parallel.py` - RunnableParallel实现
- `langchain_core/runnables/lambda.py` - RunnableLambda实现
- `langchain_core/runnables/base.py` - 管道操作符实现
