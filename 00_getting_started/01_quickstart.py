"""
LangChain V1.2 入门案例
跟着官网学LangChain - 第一个示例

本示例展示如何使用LangChain调用阿里百炼平台的Qwen模型
"""

import os
from langchain_openai import ChatOpenAI

# 从环境变量读取API Key（阿里百炼平台）
# 如果环境变量名为 DASHSCOPE_API_KEY，则使用该值
# 如果没有设置，可以尝试其他常见的环境变量名
api_key = os.getenv("DASHSCOPE_API_KEY")
print(api_key)
# 初始化Qwen模型（阿里百炼平台）
# 使用OpenAI兼容接口
llm = ChatOpenAI(
    model="qwen-plus",  # 使用qwen-plus模型
    api_key=api_key,  # 从环境变量读取
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",  # 阿里百炼的OpenAI兼容接口
    temperature=0.7,  # 控制输出的随机性
)

# 第一个示例：简单调用
print("=" * 50)
print("示例1: 简单调用LLM")
print("=" * 50)

# 直接调用模型
response = llm.invoke("你好，请用一句话介绍一下你自己")
print(f"AI回复: {response.content}")
print()

# 第二个示例：使用消息格式
print("=" * 50)
print("示例2: 使用消息格式调用")
print("=" * 50)

from langchain_core.messages import HumanMessage

# 使用HumanMessage格式
messages = [HumanMessage(content="请告诉我Python有哪些特点？")]
response = llm.invoke(messages)
print(f"AI回复: {response.content}")
print()

# 第三个示例：多轮对话
print("=" * 50)
print("示例3: 多轮对话")
print("=" * 50)

from langchain_core.messages import HumanMessage, AIMessage

# 第一轮对话
messages = [HumanMessage(content="我的名字是张三")]
response1 = llm.invoke(messages)
print(f"用户: 我的名字是张三")
print(f"AI: {response1.content}")
print()

# 第二轮对话（包含历史消息）
messages.append(AIMessage(content=response1.content))
messages.append(HumanMessage(content="你还记得我的名字吗？"))
response2 = llm.invoke(messages)
print(f"用户: 你还记得我的名字吗？")
print(f"AI: {response2.content}")
print()

print("=" * 50)
print("入门案例完成！")
print("=" * 50)
