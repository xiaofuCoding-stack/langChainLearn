"""
LangChain V1.2 - 结构化输出
学习如何让LLM返回结构化的数据

参考：https://docs.langchain.com/oss/python/how_to/structured_output/
"""

from pydantic import BaseModel, Field
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy, ProviderStrategy
import sys
import os
# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from models import qwen

print("=" * 50)
print("示例1: 定义结构化输出模式")
print("=" * 50)

# 使用Pydantic定义数据结构
class PersonInfo(BaseModel):
    """人员信息"""
    name: str = Field(description="姓名")
    age: int = Field(description="年龄")
    email: str = Field(description="邮箱地址")
    city: str = Field(description="所在城市")

print("定义的数据结构:")
print(f"  - name: {PersonInfo.__fields__['name'].description}")
print(f"  - age: {PersonInfo.__fields__['age'].description}")
print(f"  - email: {PersonInfo.__fields__['email'].description}")
print(f"  - city: {PersonInfo.__fields__['city'].description}")
print()

print("=" * 50)
print("示例2: 使用ToolStrategy进行结构化输出")
print("=" * 50)

# 创建支持结构化输出的智能体
# ToolStrategy适用于不支持原生结构化输出的模型
structured_agent = create_agent(
    model=qwen,
    system_prompt="你是一个信息提取助手，可以从文本中提取结构化信息。",
    response_format=ToolStrategy(PersonInfo)
)

# 测试结构化输出
test_text = "张三，25岁，邮箱是zhangsan@example.com，住在北京"
result = structured_agent.invoke({
    "messages": [{"role": "user", "content": f"请从以下文本中提取人员信息：{test_text}"}]
})

print(f"输入文本: {test_text}")
print(f"结构化输出: {result.get('structured_response', '未获取到结构化数据')}")
print()

print("=" * 50)
print("示例3: 复杂结构化输出")
print("=" * 50)

class ArticleSummary(BaseModel):
    """文章摘要"""
    title: str = Field(description="文章标题")
    summary: str = Field(description="文章摘要")
    keywords: list[str] = Field(description="关键词列表")
    sentiment: str = Field(description="情感倾向：正面/负面/中性")

# 创建文章摘要智能体
article_agent = create_agent(
    model=qwen,
    system_prompt="你是一个专业的文章分析助手。",
    response_format=ToolStrategy(ArticleSummary)
)

article_text = """
Python是一种高级编程语言，由Guido van Rossum创建。
它具有简洁的语法和强大的功能，广泛应用于Web开发、数据科学和人工智能等领域。
Python的生态系统非常丰富，拥有大量的第三方库和框架。
"""

result = article_agent.invoke({
    "messages": [{"role": "user", "content": f"请分析以下文章：{article_text}"}]
})

print(f"文章内容: {article_text[:50]}...")
print(f"分析结果: {result.get('structured_response', '未获取到结构化数据')}")
print()

print("=" * 50)
print("结构化输出学习完成！")
print("=" * 50)
print()
print("提示：")
print("- ToolStrategy: 适用于不支持原生结构化输出的模型")
print("- ProviderStrategy: 适用于支持原生结构化输出的模型（如GPT-4）")
print("- 结构化输出确保返回的数据符合预定义的schema，便于后续处理")
