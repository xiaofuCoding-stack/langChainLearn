"""
LangChain V1.2 - 智能体（Agents）基础
学习如何创建和使用智能体

参考：https://docs.langchain.com/oss/python/langchain-agents/
"""

from langchain.agents import create_agent
from langchain.tools import tool
import sys
import os
# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from models import qwen

print("=" * 50)
print("示例1: 创建基础智能体")
print("=" * 50)

# 定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息"""
    return f"{city}的天气：晴天，温度25°C"

# 创建智能体（推荐方式）
agent = create_agent(
    model=qwen,
    tools=[get_weather],
    system_prompt="你是一个友好的天气助手"
)

# 调用智能体
result = agent.invoke({
    "messages": [{"role": "user", "content": "北京今天天气怎么样？"}]
})

print(f"用户问题: 北京今天天气怎么样？")
print(f"智能体回复: {result['messages'][-1].content}")
print()

print("=" * 50)
print("示例2: 智能体使用多个工具")
print("=" * 50)

@tool
def calculator(expression: str) -> str:
    """执行数学计算"""
    try:
        result = eval(expression)
        return str(result)
    except:
        return "计算错误"

@tool
def get_time() -> str:
    """获取当前时间"""
    from datetime import datetime
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")

# 创建多工具智能体
multi_agent = create_agent(
    model=qwen,
    tools=[get_weather, calculator, get_time],
    system_prompt="你是一个多功能的助手，可以帮助用户解决各种问题。"
)

# 测试多个工具
questions = [
    "现在几点了？",
    "计算 15 * 8 + 20",
    "上海天气如何？"
]

for question in questions:
    result = multi_agent.invoke({
        "messages": [{"role": "user", "content": question}]
    })
    print(f"问题: {question}")
    print(f"回答: {result['messages'][-1].content}")
    print()

print("=" * 50)
print("示例3: 智能体的流式输出")
print("=" * 50)

# 流式调用智能体
print("流式输出:")
for chunk in agent.stream({
    "messages": [{"role": "user", "content": "请介绍一下你自己"}]
}, stream_mode="values"):
    if chunk.get("messages"):
        last_msg = chunk["messages"][-1]
        if hasattr(last_msg, "content") and last_msg.content:
            print(last_msg.content, end="", flush=True)
print("\n")

print("=" * 50)
print("智能体基础学习完成！")
print("=" * 50)
