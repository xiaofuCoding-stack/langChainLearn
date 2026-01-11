from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """获取一个城市的天气"""
    return f"{city}今天是晴天!"

agent = create_agent(
    model="claude-sonnet-4-5-20250929",
    tools=[get_weather],
    system_prompt="你是个乐于助人的助手",
)

# Run the agent
response = agent.invoke(
    {"messages": [{"role": "user", "content": "杭州今天天气怎么样"}]}
)
print(response)