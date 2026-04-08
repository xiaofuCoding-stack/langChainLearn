# 第08章：结构化输出(Structured Output) - 源码分析

## 📚 源码分析目标

- 分析ToolStrategy和ProviderStrategy的实现
- 理解结构化输出的处理机制
- 掌握Pydantic模型到工具调用的转换
- 了解响应格式的验证过程

## 🔍 ToolStrategy源码分析

### ToolStrategy实现

```python
# langchain/agents/structured_output/__init__.py (简化版)
from langchain_core.tools import BaseTool
from pydantic import BaseModel
from typing import Type, Dict, Any

class ToolStrategy:
    """通过工具调用实现结构化输出"""
    
    def __init__(self, schema: Type[BaseModel]):
        self.schema = schema
        self.tool = self._create_tool()
    
    def _create_tool(self) -> BaseTool:
        """创建用于结构化输出的工具"""
        
        class StructuredOutputTool(BaseTool):
            name: str = "structured_output"
            description: str = f"返回符合 {self.schema.__name__} 格式的数据"
            args_schema: type = self.schema
            
            def _run(self, **kwargs) -> str:
                """验证并返回结构化数据"""
                # 创建模型实例（自动验证）
                instance = self.schema(**kwargs)
                # 返回JSON字符串
                return instance.json()
        
        return StructuredOutputTool()
    
    def process_response(self, response: AIMessage) -> BaseModel:
        """处理模型响应，提取结构化数据"""
        # 检查是否有工具调用
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call["name"] == "structured_output":
                    # 解析工具调用的参数
                    args = tool_call.get("args", {})
                    # 创建并验证模型实例
                    return self.schema(**args)
        
        # 如果没有工具调用，尝试从内容中解析
        try:
            import json
            content = response.content
            # 尝试解析JSON
            data = json.loads(content)
            return self.schema(**data)
        except:
            raise ValueError("无法从响应中提取结构化数据")
```

### ProviderStrategy实现

```python
class ProviderStrategy:
    """使用模型原生结构化输出支持"""
    
    def __init__(self, schema: Type[BaseModel], strict: bool = False):
        self.schema = schema
        self.strict = strict
    
    def prepare_request(self, messages: List[BaseMessage], **kwargs) -> Dict[str, Any]:
        """准备请求，添加response_format"""
        # 将Pydantic模型转换为JSON Schema
        json_schema = self.schema.schema()
        
        return {
            **kwargs,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": self.schema.__name__,
                    "schema": json_schema,
                    "strict": self.strict
                }
            }
        }
    
    def process_response(self, response: AIMessage) -> BaseModel:
        """处理响应，解析结构化数据"""
        import json
        
        # 从响应内容中解析JSON
        content = response.content
        data = json.loads(content)
        
        # 创建并验证模型实例
        return self.schema(**data)
```

## 🔄 结构化输出流程

### ToolStrategy流程

```python
# 用户代码
agent = create_agent(
    model=llm,
    response_format=ToolStrategy(PersonInfo)
)
result = agent.invoke({"messages": [...]})

# 内部执行流程：
# 1. ToolStrategy创建StructuredOutputTool
#    ↓
# 2. 工具被添加到智能体的工具列表
#    ↓
# 3. 模型调用时，模型决定调用structured_output工具
#    ↓
# 4. 工具执行，验证参数并返回JSON
#    ↓
# 5. process_response提取结构化数据
#    ↓
# 6. 返回BaseModel实例
```

### ProviderStrategy流程

```python
# 用户代码
agent = create_agent(
    model=gpt4_model,
    response_format=ProviderStrategy(PersonInfo)
)
result = agent.invoke({"messages": [...]})

# 内部执行流程：
# 1. prepare_request添加response_format到请求
#    ↓
# 2. 模型原生支持结构化输出
#    ↓
# 3. 模型直接返回JSON格式
#    ↓
# 4. process_response解析并验证
#    ↓
# 5. 返回BaseModel实例
```

### 流程图

```mermaid
graph TD
    A[定义Schema] --> B{选择策略}
    B -->|通用| C[ToolStrategy]
    B -->|原生支持| D[ProviderStrategy]
    C --> E[创建工具]
    D --> F[添加response_format]
    E --> G[模型调用工具]
    F --> H[模型原生输出JSON]
    G --> I[验证并解析]
    H --> I
    I --> J[返回BaseModel实例]
    
    style A fill:#FF6B6B
    style B fill:#4A90E2
    style I fill:#4ECDC4
    style J fill:#96CEB4
```

## 💡 实际代码案例

### 案例1：自定义结构化输出策略

```python
from langchain.agents.structured_output import ToolStrategy
from pydantic import BaseModel, Field, validator
from typing import Type

class CustomStructuredOutput:
    """自定义结构化输出处理器"""
    
    def __init__(self, schema: Type[BaseModel], validation_strict: bool = True):
        self.schema = schema
        self.validation_strict = validation_strict
    
    def create_tool(self) -> BaseTool:
        """创建工具"""
        class CustomTool(BaseTool):
            name = "custom_structured_output"
            description = f"返回 {self.schema.__name__} 格式的数据"
            args_schema = self.schema
            
            def _run(self, **kwargs) -> str:
                try:
                    # 创建并验证
                    instance = self.schema(**kwargs)
                    return instance.json()
                except Exception as e:
                    if self.validation_strict:
                        raise
                    else:
                        # 宽松模式：返回错误信息
                        return f"验证失败: {str(e)}"
        
        return CustomTool()
    
    def extract_from_response(self, response: AIMessage) -> BaseModel:
        """从响应中提取结构化数据"""
        # 尝试多种方式提取
        # 1. 从工具调用
        if hasattr(response, "tool_calls") and response.tool_calls:
            for tool_call in response.tool_calls:
                if tool_call["name"] == "custom_structured_output":
                    return self.schema(**tool_call.get("args", {}))
        
        # 2. 从内容中解析JSON
        import json
        import re
        
        content = response.content
        
        # 尝试提取JSON块
        json_match = re.search(r'\{[^{}]*\}', content, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return self.schema(**data)
            except:
                pass
        
        # 3. 尝试解析整个内容
        try:
            data = json.loads(content)
            return self.schema(**data)
        except:
            raise ValueError("无法提取结构化数据")

# 使用
class PersonInfo(BaseModel):
    name: str
    age: int

strategy = CustomStructuredOutput(PersonInfo)
tool = strategy.create_tool()
```

### 案例2：带后处理的结构化输出

```python
class PostProcessedStructuredOutput(ToolStrategy):
    """带后处理的结构化输出"""
    
    def __init__(self, schema: Type[BaseModel], post_processors: List[callable] = None):
        super().__init__(schema)
        self.post_processors = post_processors or []
    
    def process_response(self, response: AIMessage) -> BaseModel:
        """处理响应并应用后处理"""
        # 获取基础结构化数据
        instance = super().process_response(response)
        
        # 应用后处理器
        for processor in self.post_processors:
            instance = processor(instance)
        
        return instance

# 使用
def normalize_name(instance: PersonInfo) -> PersonInfo:
    """标准化姓名"""
    instance.name = instance.name.strip().title()
    return instance

def validate_age(instance: PersonInfo) -> PersonInfo:
    """验证年龄"""
    if instance.age < 0 or instance.age > 150:
        raise ValueError(f"无效年龄: {instance.age}")
    return instance

strategy = PostProcessedStructuredOutput(
    PersonInfo,
    post_processors=[normalize_name, validate_age]
)
```

### 案例3：多格式结构化输出

```python
class MultiFormatStructuredOutput:
    """支持多种输出格式"""
    
    def __init__(self, schema: Type[BaseModel]):
        self.schema = schema
    
    def extract(self, response: AIMessage, format: str = "pydantic") -> Any:
        """提取结构化数据，支持多种格式"""
        # 先获取Pydantic模型
        instance = self._extract_pydantic(response)
        
        # 转换为请求的格式
        if format == "pydantic":
            return instance
        elif format == "dict":
            return instance.dict()
        elif format == "json":
            return instance.json()
        elif format == "json_dict":
            import json
            return json.loads(instance.json())
        else:
            raise ValueError(f"不支持的格式: {format}")
    
    def _extract_pydantic(self, response: AIMessage) -> BaseModel:
        """提取Pydantic模型（简化实现）"""
        import json
        content = response.content
        data = json.loads(content)
        return self.schema(**data)

# 使用
extractor = MultiFormatStructuredOutput(PersonInfo)

# 不同格式
pydantic_obj = extractor.extract(response, "pydantic")
dict_obj = extractor.extract(response, "dict")
json_str = extractor.extract(response, "json")
```

## 🎓 关键源码要点总结

1. **ToolStrategy**: 通过工具调用实现，适用于所有模型
2. **ProviderStrategy**: 使用模型原生支持，更高效
3. **Pydantic验证**: 自动验证数据符合schema
4. **JSON转换**: 在JSON和Pydantic模型间转换
5. **错误处理**: 验证失败时的处理机制

## 📚 参考源码位置

- `langchain/agents/structured_output/__init__.py` - 策略实现
- `pydantic/__init__.py` - BaseModel定义
- `langchain_core/tools.py` - BaseTool定义
