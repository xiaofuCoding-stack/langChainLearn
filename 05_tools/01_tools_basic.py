"""
LangChain V1.2 - 工具（Tools）基础
学习如何定义和使用工具

参考：https://docs.langchain.com/oss/python/how_to/tools/
"""

from langchain.tools import tool
from langchain.agents import create_agent
import sys
import os
# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from models import qwen

print("=" * 50)
print("示例1: 定义简单工具")
print("=" * 50)

# 使用@tool装饰器定义工具
@tool
def get_weather(city: str) -> str:
    """获取指定城市的天气信息
    
    Args:
        city: 城市名称
        
    Returns:
        天气信息字符串
    """
    # 这里只是示例，实际应该调用真实的天气API
    return f"{city}的天气：晴天，温度25°C"

# 测试工具
weather_info = get_weather.invoke({"city": "北京"})
print(f"工具调用结果: {weather_info}")
print()

print("=" * 50)
print("示例2: 定义计算器工具")
print("=" * 50)

@tool
def calculator(expression: str) -> str:
    """执行数学计算
    
    Args:
        expression: 数学表达式，如 "2 + 2"
        
    Returns:
        计算结果
    """
    try:
        result = eval(expression)  # 注意：生产环境应使用更安全的方法
        return f"计算结果: {result}"
    except Exception as e:
        return f"计算错误: {str(e)}"

calc_result = calculator.invoke({"expression": "10 * 5 + 3"})
print(f"计算器结果: {calc_result}")
print()

print("=" * 50)
print("示例3: 使用工具创建智能体")
print("=" * 50)

# 创建带有工具的智能体
agent = create_agent(
    model=qwen,
    tools=[get_weather, calculator],
    system_prompt="你是一个有用的助手，可以使用工具来帮助用户。"
)

# 测试智能体
result = agent.invoke({
    "messages": [{"role": "user", "content": "北京今天天气怎么样？"}]
})
print(f"智能体回复: {result['messages'][-1].content}")
print()

print("=" * 50)
print("示例4: 多个工具的组合使用")
print("=" * 50)

@tool
def search_knowledge(query: str) -> str:
    """搜索知识库
    
    Args:
        query: 搜索查询
        
    Returns:
        搜索结果
    """
    # 模拟知识库搜索
    knowledge_base = {
        "Python": "Python是一种高级编程语言",
        "LangChain": "LangChain是一个用于构建LLM应用的框架",
        "AI": "人工智能是计算机科学的一个分支"
    }
    for key, value in knowledge_base.items():
        if key.lower() in query.lower():
            return value
    return "未找到相关信息"

# 创建包含多个工具的智能体
multi_tool_agent = create_agent(
    model=qwen,
    tools=[get_weather, calculator, search_knowledge],
    system_prompt="你是一个多功能的助手，可以使用多种工具。"
)

result = multi_tool_agent.invoke({
    "messages": [{"role": "user", "content": "请搜索一下LangChain是什么？"}]
})
print(f"智能体回复: {result['messages'][-1].content}")
print()

print("=" * 50)
print("工具基础学习完成！")
print("=" * 50)
