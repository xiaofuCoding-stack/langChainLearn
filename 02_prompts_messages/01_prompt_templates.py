# """
# LangChain V1.2 - 提示词模板
# 学习如何使用提示词模板和消息格式
#
# 参考：https://docs.langchain.com/oss/python/how_to/prompts/
# """
#
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
import sys
import os
# # 添加项目根目录到路径
# project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# if project_root not in sys.path:
#     sys.path.insert(0, project_root)
from models import qwen
#
# print("=" * 50)
# print("示例1: 基础提示词模板")
# print("=" * 50)
#
# # 创建提示词模板
# prompt = ChatPromptTemplate([
#     ("system", "你是一个专业的翻译助手，擅长将中文翻译为{language}"),
#     ("user", "{text}")
# ])
#
# # 格式化提示词
# formatted_prompt = prompt.format_messages(
#     language="英文",
#     text="你好，世界"
# )
# print("格式化后的提示词:")
# for msg in formatted_prompt:
#     print(f"  {msg.__class__.__name__}: {msg.content}")
# print()
#
# print("=" * 50)
# print("示例2: 使用提示词模板调用模型")
# print("=" * 50)
#
# # 直接使用模板调用模型
# messages = prompt.format_messages(
#     language="英文",
#     text="Python是一门优秀的编程语言"
# )
# response = qwen.invoke(messages)
# print(f"翻译结果: {response.content}")
# print()
#
# print("=" * 50)
# print("示例3: 消息类型")
# print("=" * 50)
#
# # SystemMessage - 系统消息，设置AI的角色和行为
# system_msg = SystemMessage(content="你是一个专业的Python编程导师")
#
# # HumanMessage - 用户消息
# human_msg = HumanMessage(content="请解释一下列表推导式")
#
# # AIMessage - AI的回复消息
# messages = [system_msg, human_msg]
# response = qwen.invoke(messages)
# ai_msg = AIMessage(content=response.content)
#
# print(f"系统消息: {system_msg.content}")
# print(f"用户消息: {human_msg.content}")
# print(f"AI回复: {ai_msg.content}")
# print()

print("=" * 50)
print("示例4: 多轮对话模板")
print("=" * 50)

# 创建支持多轮对话的模板
conversation_prompt = ChatPromptTemplate([
    ("system", "你是一个友好的对话助手"),
    ("placeholder", "{chat_history}"),  # 占位符用于历史消息
    ("user", "{input}")
])

# 模拟多轮对话
chat_history = []
user_input = "我的名字是张三"
messages = conversation_prompt.format_messages(
    chat_history=chat_history,
    input=user_input
)
response = qwen.invoke(messages)
chat_history.append(HumanMessage(content=user_input))
chat_history.append(AIMessage(content=response.content))

print(f"第一轮 - 用户: {user_input}")
print(f"第一轮 - AI: {response.content}")
print()

# 第二轮
user_input2 = "你还记得我的名字吗？"
messages = conversation_prompt.format_messages(
    chat_history=chat_history,
    input=user_input2
)
response2 = qwen.invoke(messages)
print(f"第二轮 - 用户: {user_input2}")
print(f"第二轮 - AI: {response2.content}")
print()

print("=" * 50)
print("提示词模板学习完成！")
print("=" * 50)
