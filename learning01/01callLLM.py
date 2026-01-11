from http.client import responses

from langchain_openai import ChatOpenAI


llm = ChatOpenAI(
    model="deepseek-ai/DeepSeek-R1-Distill-Qwen-7B",
    api_key="sk-yuajuwgsjzablzhlnetlabjwjszvvjiyarufwevnwkpujkxr",
    base_url= "https://api.siliconflow.cn/v1",
)
response = llm.invoke("请告诉我中国有多少个省")
print(response)