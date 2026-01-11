from langchain.agents import create_agent
from langchain_openai import ChatOpenAI
from models import qwen  # 从 models.py 导入 qwen 配置

# Model 模型
# 静态模型

# Agent_v1 = create_agent("gpt-5")
# # 或
# model = ChatOpenAI(model="gpt-5")
# 或 （推荐）
agent_v2 = create_agent(qwen)
resourse = agent_v2.invoke({"messages": [{"role": "user", "content": "请告诉我中国有多少个省"}]})
print(resourse)
exit()
