"""
LangChain V1.2 - 链（Chains）基础
学习如何使用LangChain的链式调用

参考：https://docs.langchain.com/oss/python/how_to/chains/
"""

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import sys
import os
# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from models import qwen

print("=" * 50)
print("示例1: 基础链 - 使用管道操作符 |")
print("=" * 50)

# 创建提示词模板
prompt = ChatPromptTemplate([
    ("system", "把用户输入的中文翻译为{language}"),
    ("user", "{text}")
])

# 输出解析器
parser = StrOutputParser()

# 创建链：prompt -> model -> parser
chain = prompt | qwen | parser

# 调用链
result = chain.invoke({
    "text": "请帮我翻译这句话：I love programming.",
    "language": "英文"
})
print(f"翻译结果: {result}")
print()

print("=" * 50)
print("示例2: 链的流式输出")
print("=" * 50)

# 流式调用链
print("流式输出:")
for chunk in chain.stream({
    "text": "Python是一门优秀的编程语言",
    "language": "英文"
}):
    print(chunk, end="", flush=True)
print("\n")

print("=" * 50)
print("示例3: 多步骤链")
print("=" * 50)

# 第一步：翻译
translate_prompt = ChatPromptTemplate([
    ("system", "你是一个专业的翻译助手"),
    ("user", "将以下文本翻译为英文：{text}")
])
translate_chain = translate_prompt | qwen | StrOutputParser()

# 第二步：总结
summarize_prompt = ChatPromptTemplate([
    ("system", "你是一个专业的总结助手"),
    ("user", "请用一句话总结以下内容：{text}")
])
summarize_chain = summarize_prompt | qwen | StrOutputParser()

# 组合链
text = "Python是一种高级编程语言，具有简洁的语法和强大的功能。"
translated = translate_chain.invoke({"text": text})
print(f"原文: {text}")
print(f"翻译: {translated}")

summary = summarize_chain.invoke({"text": translated})
print(f"总结: {summary}")
print()

print("=" * 50)
print("链基础学习完成！")
print("=" * 50)
