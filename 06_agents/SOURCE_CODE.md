# 第06章：智能体(Agents) - 源码分析

## 📚 源码分析目标

- 分析create_agent的实现原理
- 理解智能体的决策循环
- 掌握工具调用的处理机制
- 了解智能体状态管理

## 🔍 create_agent源码分析

### 核心实现（简化版）

```python
# langchain/agents/__init__.py (简化版)
from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from typing import List, Dict, Any, Optional
from langgraph.graph import StateGraph, END

def create_agent(
    model: BaseChatModel,
    tools: List[BaseTool] = None,
    system_prompt: str = None,
    max_iterations: int = 15,
    **kwargs
):
    """创建智能体"""
    
    tools = tools or []
    
    # 1. 构建状态图
    graph = StateGraph(AgentState)
    
    # 2. 添加节点
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    
    # 3. 设置边
    graph.set_entry_point("agent")
    graph.add_conditional_edges(
        "agent",
        should_continue,  # 判断是否继续
        {
            "continue": "tools",
            "end": END
        }
    )
    graph.add_edge("tools", "agent")
    
    # 4. 编译图
    return graph.compile()

class AgentState:
    """智能体状态"""
    messages: List[BaseMessage]
    iterations: int = 0

def agent_node(state: AgentState) -> AgentState:
    """智能体节点：调用模型"""
    # 1. 准备消息
    messages = state.messages
    if system_prompt and not any(isinstance(m, SystemMessage) for m in messages):
        messages = [SystemMessage(content=system_prompt)] + messages
    
    # 2. 调用模型
    response = model.invoke(messages)
    
    # 3. 更新状态
    state.messages.append(response)
    state.iterations += 1
    
    return state

def tools_node(state: AgentState) -> AgentState:
    """工具节点：执行工具调用"""
    last_message = state.messages[-1]
    
    # 检查是否有工具调用
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            # 找到对应的工具
            tool = next((t for t in tools if t.name == tool_name), None)
            if tool:
                # 执行工具
                result = tool.invoke(tool_args)
                
                # 添加工具消息
                tool_message = ToolMessage(
                    content=result,
                    tool_call_id=tool_call["id"]
                )
                state.messages.append(tool_message)
    
    return state

def should_continue(state: AgentState) -> str:
    """判断是否继续执行"""
    last_message = state.messages[-1]
    
    # 检查迭代次数
    if state.iterations >= max_iterations:
        return "end"
    
    # 检查是否有工具调用
    if hasattr(last_message, "tool_calls") and last_message.tool_calls:
        return "continue"
    
    # 没有工具调用，结束
    return "end"
```

## 🔄 智能体执行流程

### 完整执行流程

```python
# 用户代码
agent = create_agent(model=llm, tools=[tool1, tool2])
result = agent.invoke({"messages": [HumanMessage("问题")]})

# 内部执行流程：
# 1. agent.invoke({"messages": [...]})
#    ↓ StateGraph执行
# 2. 进入"agent"节点
#    ↓ agent_node()
# 3. 调用model.invoke(messages)
#    ↓ 模型返回AIMessage（可能包含tool_calls）
# 4. 判断should_continue()
#    ↓ 如果有tool_calls -> "continue"
# 5. 进入"tools"节点
#    ↓ tools_node()
# 6. 执行工具调用
#    ↓ 添加ToolMessage到状态
# 7. 返回"agent"节点（循环）
#    ↓ 重复步骤2-6
# 8. 直到没有tool_calls或达到最大迭代次数
#    ↓ 返回最终状态
```

### 流程图

```mermaid
graph TD
    A[开始] --> B[agent节点]
    B --> C[调用模型]
    C --> D{有工具调用?}
    D -->|是| E[tools节点]
    D -->|否| F[结束]
    E --> G[执行工具]
    G --> H[添加ToolMessage]
    H --> I{达到最大迭代?}
    I -->|否| B
    I -->|是| F
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style E fill:#45B7D1
    style F fill:#96CEB4
```

## 💡 实际代码案例

### 案例1：简化版智能体实现

```python
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, ToolMessage
from typing import List, Dict, Any

class SimpleAgent:
    """简化版智能体实现"""
    
    def __init__(self, model, tools: List = None, max_iterations: int = 10):
        self.model = model
        self.tools = {tool.name: tool for tool in (tools or [])}
        self.max_iterations = max_iterations
    
    def invoke(self, input: Dict[str, Any]) -> Dict[str, Any]:
        """执行智能体"""
        messages = input.get("messages", [])
        iterations = 0
        
        while iterations < self.max_iterations:
            # 1. 调用模型
            response = self.model.invoke(messages)
            messages.append(response)
            iterations += 1
            
            # 2. 检查工具调用
            if hasattr(response, "tool_calls") and response.tool_calls:
                # 3. 执行工具
                for tool_call in response.tool_calls:
                    tool_name = tool_call.get("name")
                    tool_args = tool_call.get("args", {})
                    
                    if tool_name in self.tools:
                        tool = self.tools[tool_name]
                        result = tool.invoke(tool_args)
                        
                        # 4. 添加工具结果
                        tool_message = ToolMessage(
                            content=result,
                            tool_call_id=tool_call.get("id")
                        )
                        messages.append(tool_message)
            else:
                # 没有工具调用，结束
                break
        
        return {"messages": messages}

# 使用
from models import qwen
from langchain.tools import tool

@tool
def calculator(expression: str) -> str:
    return str(eval(expression))

agent = SimpleAgent(model=qwen, tools=[calculator])
result = agent.invoke({
    "messages": [HumanMessage(content="计算 2 + 2")]
})
```

### 案例2：带状态管理的智能体

```python
class StatefulAgent:
    """带状态管理的智能体"""
    
    def __init__(self, model, tools: List = None):
        self.model = model
        self.tools = {tool.name: tool for tool in (tools or [])}
        self.state = {
            "messages": [],
            "tool_call_count": {},
            "total_iterations": 0
        }
    
    def invoke(self, input: Dict[str, Any]) -> Dict[str, Any]:
        """执行智能体"""
        # 添加新消息到状态
        new_messages = input.get("messages", [])
        self.state["messages"].extend(new_messages)
        
        max_iterations = 10
        iterations = 0
        
        while iterations < max_iterations:
            # 调用模型
            response = self.model.invoke(self.state["messages"])
            self.state["messages"].append(response)
            self.state["total_iterations"] += 1
            iterations += 1
            
            # 处理工具调用
            if hasattr(response, "tool_calls") and response.tool_calls:
                for tool_call in response.tool_calls:
                    tool_name = tool_call.get("name")
                    
                    # 更新工具调用计数
                    self.state["tool_call_count"][tool_name] = \
                        self.state["tool_call_count"].get(tool_name, 0) + 1
                    
                    # 执行工具
                    if tool_name in self.tools:
                        tool = self.tools[tool_name]
                        result = tool.invoke(tool_call.get("args", {}))
                        
                        tool_message = ToolMessage(
                            content=result,
                            tool_call_id=tool_call.get("id")
                        )
                        self.state["messages"].append(tool_message)
            else:
                break
        
        return {
            "messages": self.state["messages"],
            "state": self.state
        }
    
    def get_stats(self) -> Dict:
        """获取统计信息"""
        return {
            "total_iterations": self.state["total_iterations"],
            "tool_call_count": self.state["tool_call_count"],
            "message_count": len(self.state["messages"])
        }

# 使用
agent = StatefulAgent(model=qwen, tools=[calculator])
result = agent.invoke({"messages": [HumanMessage("计算 10 * 5")]})
stats = agent.get_stats()
print(f"统计: {stats}")
```

### 案例3：带错误处理的智能体

```python
class RobustAgent:
    """带错误处理的智能体"""
    
    def __init__(self, model, tools: List = None, max_retries: int = 3):
        self.model = model
        self.tools = {tool.name: tool for tool in (tools or [])}
        self.max_retries = max_retries
    
    def invoke(self, input: Dict[str, Any]) -> Dict[str, Any]:
        """执行智能体（带错误处理）"""
        messages = input.get("messages", [])
        iterations = 0
        max_iterations = 10
        
        while iterations < max_iterations:
            try:
                # 调用模型
                response = self.model.invoke(messages)
                messages.append(response)
                iterations += 1
                
                # 处理工具调用
                if hasattr(response, "tool_calls") and response.tool_calls:
                    for tool_call in response.tool_calls:
                        tool_name = tool_call.get("name")
                        
                        if tool_name in self.tools:
                            tool = self.tools[tool_name]
                            
                            # 重试机制
                            retries = 0
                            while retries < self.max_retries:
                                try:
                                    result = tool.invoke(tool_call.get("args", {}))
                                    
                                    tool_message = ToolMessage(
                                        content=result,
                                        tool_call_id=tool_call.get("id")
                                    )
                                    messages.append(tool_message)
                                    break  # 成功，退出重试循环
                                    
                                except Exception as e:
                                    retries += 1
                                    if retries >= self.max_retries:
                                        # 重试失败，添加错误消息
                                        error_message = ToolMessage(
                                            content=f"工具调用失败: {str(e)}",
                                            tool_call_id=tool_call.get("id")
                                        )
                                        messages.append(error_message)
                else:
                    break
                    
            except Exception as e:
                # 模型调用失败
                error_msg = AIMessage(content=f"处理出错: {str(e)}")
                messages.append(error_msg)
                break
        
        return {"messages": messages}

# 使用
agent = RobustAgent(model=qwen, tools=[calculator], max_retries=3)
result = agent.invoke({"messages": [HumanMessage("测试")]})
```

## 🎓 关键源码要点总结

1. **StateGraph**: 使用LangGraph构建状态图
2. **决策循环**: agent -> tools -> agent 的循环
3. **工具调用**: 从AIMessage中提取tool_calls并执行
4. **状态管理**: 通过AgentState维护消息历史
5. **终止条件**: 无工具调用或达到最大迭代次数

## 📚 参考源码位置

- `langchain/agents/__init__.py` - create_agent实现
- `langgraph/graph.py` - StateGraph实现
- `langchain_core/messages/base.py` - 消息类型定义
