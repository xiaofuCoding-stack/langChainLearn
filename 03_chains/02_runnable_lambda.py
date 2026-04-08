"""
LangChain V1.2 - RunnableLambda
学习如何使用RunnableLambda创建自定义的可运行组件

参考：https://docs.langchain.com/oss/python/how_to/runnable_lambda/
"""

from langchain_core.runnables import RunnableLambda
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
print("示例1: 基础RunnableLambda")
print("=" * 50)

# 创建一个简单的转换函数
def add_prefix(text: str) -> str:
    """在文本前添加前缀"""
    return f"[处理中] {text}"

# 将函数转换为Runnable
add_prefix_runnable = RunnableLambda(add_prefix)

# 使用Runnable
result = add_prefix_runnable.invoke("Hello, World!")
print(f"结果: {result}")
print()

print("=" * 50)
print("示例2: RunnableLambda在链中使用")
print("=" * 50)

# 创建一个处理函数
def extract_keywords(text: str) -> str:
    """提取关键词（简单示例）"""
    # 这里只是示例，实际可以使用更复杂的NLP方法
    words = text.split()
    keywords = [w for w in words if len(w) > 4]  # 提取长度大于4的词
    return ", ".join(keywords[:5])  # 返回前5个关键词

# 创建链：提示词 -> 模型 -> 解析 -> 提取关键词
prompt = ChatPromptTemplate([
    ("system", "你是一个专业的文本分析助手"),
    ("user", "请分析以下文本：{text}")
])

chain = (
    prompt 
    | qwen 
    | StrOutputParser() 
    | RunnableLambda(extract_keywords)
)

result = chain.invoke({
    "text": "Python是一种高级编程语言，具有简洁的语法和强大的功能，广泛应用于数据科学、Web开发和人工智能等领域。"
})
print(f"提取的关键词: {result}")
print()

print("=" * 50)
print("示例3: 带参数的RunnableLambda")
print("=" * 50)

# 创建一个带配置的函数
def format_output(text: str, prefix: str = "", suffix: str = "") -> str:
    """格式化输出"""
    return f"{prefix}{text}{suffix}"

# 使用bind方法传递额外参数
format_runnable = RunnableLambda(format_output)

# 在链中使用
prompt2 = ChatPromptTemplate([
    ("user", "请用一句话介绍{topic}")
])

chain2 = (
    prompt2 
    | qwen 
    | StrOutputParser()
    | format_runnable.bind(prefix="【AI回答】", suffix="【结束】")
)

result = chain2.invoke({"topic": "机器学习"})
print(f"格式化结果: {result}")
print()

print("=" * 50)
print("示例4: 条件处理RunnableLambda")
print("=" * 50)

def check_length(text: str) -> str:
    """检查文本长度并返回相应处理"""
    if len(text) > 100:
        return f"文本较长（{len(text)}字符），建议分段处理"
    else:
        return f"文本长度适中（{len(text)}字符），可以直接处理"

check_runnable = RunnableLambda(check_length)

# 测试
test_text = "这是一个测试文本" * 10  # 创建一个较长的文本
result = check_runnable.invoke(test_text)
print(f"检查结果: {result}")
print()

print("=" * 50)
print("RunnableLambda学习完成！")
print("=" * 50)
