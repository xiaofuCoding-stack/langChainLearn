"""
模型配置模块
统一管理所有模型配置
"""

import os
from langchain_openai import ChatOpenAI

# 从环境变量读取API Key
api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIBABA_API_KEY") or os.getenv("API_KEY")

# 千问模型配置
qwen = ChatOpenAI(
    model="qwen-plus",
    api_key=api_key,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0.7,
    max_tokens=1024,
    top_p=0.7,
)
