# ============================================
# 导入必要的库和模块
# ============================================
# Python 的导入类似于 Java 的 import 语句
from langchain.agents import create_agent  # 导入创建智能体的函数（类似工厂方法）
from langchain.agents.structured_output import ToolStrategy  # 导入结构化输出策略（用于定义返回格式）
from langchain.chat_models import init_chat_model  # 初始化聊天模型（大语言模型）
from langchain.tools import tool, ToolRuntime  # tool 装饰器和运行时上下文（类似 Java 的注解和上下文对象）
from langgraph.checkpoint.memory import InMemorySaver  # 内存保存器（用于保存对话历史）
from dataclasses import dataclass  # 数据类装饰器（类似 Java 的 POJO 类，但更简洁）

# ============================================
# 定义工具函数（Tools）
# 工具是 Agent 可以调用的函数，类似于 Java 中的服务方法
# ============================================

@tool  # @tool 是装饰器，类似于 Java 的 @Annotation，告诉 LangChain 这是一个工具函数
def get_weather_for_location(city: str) -> str:
    """
    获取指定城市的天气信息
    
    参数:
        city: 城市名称（字符串类型，类似 String）
    
    返回:
        天气信息字符串
    
    说明: 这只是一个示例函数，实际应该调用真实的天气 API
    """
    return f"{city}今天总是晴天！"

# ============================================
# 定义上下文数据类（Context Schema）
# 类似于 Java 中的 POJO 类，用于存储运行时上下文信息
# ============================================

@dataclass  # @dataclass 装饰器会自动生成 __init__、__repr__ 等方法（类似 Lombok 的 @Data）
class Context:
    """
    自定义运行时上下文架构
    
    用于在 Agent 调用时传递额外的上下文信息
    类似于 Java 中的 DTO（Data Transfer Object）
    """
    user_id: str  # 用户ID（类型注解，类似 Java 的 String userId）

# ============================================
# 定义需要访问上下文的工具函数
# ============================================

@tool
def get_user_location(runtime: ToolRuntime[Context]) -> str:
    """
    根据用户ID获取用户位置信息
    
    参数:
        runtime: 运行时上下文对象（包含 Context 信息）
                 ToolRuntime[Context] 是泛型语法，类似 Java 的 ToolRuntime<Context>
    
    返回:
        用户所在位置（字符串）
    
    说明: 这个函数可以通过 runtime.context 访问 Context 对象中的数据
    """
    user_id = runtime.context.user_id  # 从运行时上下文中获取用户ID（类似从 Context 对象中取值）
    # Python 的三元运算符：value1 if condition else value2（类似 Java 的 condition ? value1 : value2）
    return "佛罗里达" if user_id == "1" else "旧金山"

# ============================================
# 定义系统提示词（System Prompt）
# 告诉 AI 它的角色和行为准则
# ============================================

SYSTEM_PROMPT = """你是一位专业的天气预报员，说话时喜欢用双关语（pun）。

你可以使用两个工具：

- get_weather_for_location: 使用这个工具来获取指定位置的天气
- get_user_location: 使用这个工具来获取用户的位置

如果用户询问天气，请确保你知道位置。如果你能从问题中看出用户指的是他们所在的位置，请使用 get_user_location 工具来查找他们的位置。"""

# ============================================
# 配置大语言模型
# ============================================

model = init_chat_model(
    "claude-sonnet-4-5-20250929",  # 模型名称（Claude Sonnet 4.5）
    temperature=0.5,  # 温度参数（控制输出的随机性，0.0-1.0，越高越随机）
    timeout=10,  # 超时时间（秒）
    max_tokens=1000  # 最大 token 数（限制响应长度）
)

# ============================================
# 定义响应格式架构（Response Format Schema）
# 用于约束 Agent 的返回格式，确保返回结构化数据
# 类似于 Java 中的接口或 DTO 类
# ============================================

@dataclass
class ResponseFormat:
    """
    Agent 的响应架构
    
    定义了 Agent 必须返回的数据结构
    类似 Java 中定义了字段的 DTO 类
    """
    # 双关语回复（必需字段，类似 Java 中的 String punnyResponse;）
    punny_response: str
    
    # 天气相关信息（可选字段，类似 Java 中的 String weatherConditions;）
    # str | None 表示可以是字符串或 None（类似 Java 的 String?）
    weather_conditions: str | None = None  # = None 表示默认值为 None（类似 Java 的默认值）

# ============================================
# 设置内存/检查点保存器（Checkpointer）
# 用于保存对话历史，实现多轮对话的记忆功能
# 类似于 Java 中的缓存或会话存储
# ============================================

checkpointer = InMemorySaver()  # 创建内存保存器实例（对话历史保存在内存中，程序重启后会丢失）

# ============================================
# 创建智能体（Agent）
# 这是整个系统的核心，类似于 Java 中创建一个服务对象
# ============================================

agent = create_agent(
    model=model,  # 使用上面配置的模型
    system_prompt=SYSTEM_PROMPT,  # 系统提示词（定义 Agent 的角色）
    tools=[get_user_location, get_weather_for_location],  # 工具列表（Agent 可以调用的函数）
    context_schema=Context,  # 上下文架构（定义运行时上下文的数据结构）
    response_format=ToolStrategy(ResponseFormat),  # 响应格式策略（告诉 Agent 如何格式化返回结果）
    checkpointer=checkpointer  # 检查点保存器（用于保存对话历史）
)

# ============================================
# 运行 Agent - 第一次对话
# ============================================

# thread_id 是对话的唯一标识符（类似于会话 ID 或线程 ID）
# 使用相同的 thread_id 可以实现多轮对话的记忆功能
config = {"configurable": {"thread_id": "1"}}  # Python 字典语法，类似 Java 的 Map<String, Object>

# 调用 Agent（类似调用 Java 对象的方法）
response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",  # 消息角色：用户
                "content": "外面的天气怎么样？"  # 消息内容
            }
        ]
    },
    config=config,  # 配置参数（包含 thread_id）
    context=Context(user_id="2")  # 上下文参数（创建 Context 对象，传入 user_id="1"）
    # Python 的命名参数调用，类似 Java 的方法调用：method(config, context)
)

# 打印结构化响应
# response 是一个字典（类似 Java 的 Map），通过 ['structured_response'] 键获取值
# 类似 Java 的 response.get("structured_response")
print(response['structured_response'])

# 预期输出示例（注释形式，不会执行）:
# ResponseFormat(
#     punny_response="佛罗里达今天依然是'阳光'灿烂的一天！...",
#     weather_conditions="佛罗里达总是晴天！"
# )

# ============================================
# 运行 Agent - 继续对话（多轮对话示例）
# ============================================

# 注意：我们使用相同的 thread_id "1"，这样 Agent 可以记住之前的对话
# 这就是为什么 Agent 能理解 "thank you" 是在回应之前的问题

response = agent.invoke(
    {
        "messages": [
            {
                "role": "user",
                "content": "谢谢！"
            }
        ]
    },
    config=config,  # 使用相同的 config（相同的 thread_id）
    context=Context(user_id="2")  # 使用相同的 context
)

print(response['structured_response'])

# 预期输出示例（注释形式）:
# ResponseFormat(
#     punny_response="不客气！很高兴能帮助你了解天气情况...",
#     weather_conditions=None  # 这次对话不涉及天气查询，所以为 None
# )
