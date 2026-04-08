"""
LangChain V1.2 - 模型基础
学习如何使用LangChain调用不同的模型

参考：https://docs.langchain.com/oss/python/how_to/models/
"""

import os
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

# 方式1：静态模型配置
print("=" * 50)
print("方式1: 静态模型配置")
print("=" * 50)

api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIBABA_API_KEY") or os.getenv("API_KEY")

# 创建模型实例
llm = ChatOpenAI(
    model="qwen-plus",
    api_key=api_key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0.7,
)

# 简单调用
response = llm.invoke("什么是Python？")
print(f"回复: {response.content}")
print()

# 方式2：使用消息格式
print("=" * 50)
print("方式2: 使用消息格式")
print("=" * 50)

messages = [
    SystemMessage(content="你是一个专业的Python编程助手"),
    HumanMessage(content="请解释一下Python的装饰器")
]
response = llm.invoke(messages)
print(f"回复: {response.content}")
print()

# 方式3：使用create_agent（动态模型）
print("=" * 50)
print("方式3: 使用create_agent（推荐方式）")
print("=" * 50)

from langchain.agents import create_agent

# create_agent可以直接使用模型字符串或模型实例
agent = create_agent(
    model=llm,  # 或者使用字符串 "qwen-plus"
    system_prompt="你是一个友好的助手"
)

result = agent.invoke({
    "messages": [{"role": "user", "content": "请告诉我中国有多少个省"}]
})
print(f"回复: {result['messages'][-1].content}")
print()

print("=" * 50)
print("模型基础学习完成！")
print("=" * 50)
