# 【第一期】LangChain 快速入门 - 视频口播稿

---

## 开场白

大家好，欢迎来到《跟着官网学 LangChain》系列课程。

我是你们的主讲人。这个系列为什么存在？因为 LangChain 这个框架啊，变化实在是太快了。市面上你能找到的免费课程，大多数都是一年前甚至更早的，内容早就过时了。有些讲的是 0.x 版本，有些是 1.0 版本，但你打开官网一看，可能已经是 1.2、1.3 了。API 变了大半天，你照着视频敲代码，哐哐报错，心态直接崩掉。

所以我做这个课程的目的很简单：**跟着官网走，讲最新的内容**。每期都会根据 LangChain 最新的官方文档来更新，保证你学到的东西就是现在能用的。

今天是第一期，我们从最基础的快速入门开始。不管你是第一次接触 LangChain，还是之前被老版本坑过的同学，这期都能让你重新上手。

---

## 什么是 LangChain？

先说概念。LangChain 是什么？

一句话：**LangChain 是一个用来构建大语言模型应用（LLM 应用）的框架**。

你可能会想，我直接调 API 不就行了？为什么要用框架？

好问题。你调 API 确实能跑，但当你需要做复杂的事情时，比如：
- 连接好几种不同的模型
- 给 AI 添加记忆功能，让它记住上下文
- 把好多个步骤串成一条流水线
- 让 AI 能调用外部工具查天气、查数据库

这些事情你一个个自己写，代码会变得又臭又长，而且每个模型、每个工具的接口都不一样，换一个模型就要重写一大推。

LangChain 就是来解决这个问题的。它提供了**统一的接口和工具链**，让你可以轻松地连接各种 LLM、构建复杂的应用流程、集成外部工具、管理对话历史。

---

## LangChain 核心组件

LangChain 采用模块化设计，核心组件有这几个：

**Models**，就是各种大语言模型的抽象接口。不管你用的是 OpenAI、Anthropic、还是阿里的通义千问，接口都是一样的。

**Prompts**，提示词模板和消息格式。你跟 AI 说的每一句话，都要按照一定格式传过去，Prompts 就是管理这些格式的。

**Chains**，链。这个是 LangChain 的精髓——你可以把多个步骤组合成一条流水线。比如先检索文档，再让 AI 总结，这条流水线就是一个 Chain。

**Agents**，智能体。能自己决定用什么工具、做什么操作的 AI 助手。

**Tools**，外部工具。AI 可以调用的各种能力，比如搜索网页、执行代码、查数据库。

**Memory**，记忆。管理对话历史，让 AI 能记住之前说过什么。

**Retrieval**，检索。从大量文档里找到相关内容喂给 AI。

这几个组件配合起来，就能搭建出各种复杂的 AI 应用。

---

## 第一个示例：Hello World

好了，概念说完了，直接看代码。

我们用阿里百炼平台的通义千问来演示，因为国内用户用起来比较方便，而且它兼容 OpenAI 的接口，LangChain 能直接支持。

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="qwen-plus",
    api_key="你的API Key",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    temperature=0.7,
)

response = llm.invoke("你好，请用一句话介绍一下你自己")
print(response.content)
```

就这么简单。创建了一个模型实例，然后调用 `invoke` 方法，传入一个字符串，AI 就回复了。

`invoke` 是 LangChain 里最核心的方法，所有东西都通过它来调用。同步的、异步的、流式的，底层都基于这个接口。

---

## 消息格式

刚才我们直接传了一个字符串，但实际开发中，更规范的做法是用消息对象。

LangChain 定义了标准化的消息类型：

**HumanMessage** 是用户发的消息，**AIMessage** 是 AI 的回复，**SystemMessage** 是系统提示，用来定义 AI 的角色和行为。

看代码：

```python
from langchain_core.messages import HumanMessage

messages = [HumanMessage(content="请告诉我Python有哪些特点？")]
response = llm.invoke(messages)
print(response.content)
```

这里我们显式地创建了一个 HumanMessage，然后传给 invoke。

为什么要这么做？因为有时候你需要更精确地控制消息类型。比如你想让 AI 扮演一个特定角色，就要用 SystemMessage。想让 AI 记住之前的回复，就要用 AIMessage。

---

## 多轮对话

多轮对话是 LLM 应用里最常见的需求。

原理很简单：**每次调用都带上之前的消息历史**，AI 就能理解上下文了。

```python
from langchain_core.messages import HumanMessage, AIMessage

# 第一轮对话
messages = [HumanMessage(content="我的名字是张三")]
response1 = llm.invoke(messages)
print(f"AI: {response1.content}")

# 第二轮：把AI的回复和新的用户消息都加进去
messages.append(AIMessage(content=response1.content))
messages.append(HumanMessage(content="你还记得我的名字吗？"))
response2 = llm.invoke(messages)
print(f"AI: {response2.content}")
```

第一轮，我们问 AI "我的名字是张三"，AI 回复了。

第二轮，我们把 AI 刚才的回复 append 到消息列表里，然后再加一条新的用户消息问"你还记得我的名字吗"。这次调用把完整的历史都传进去了，所以 AI 能知道你在问什么。

这就是多轮对话的本质：**维护一个消息列表，每次调用都带上它**。

---

## 执行流程

让我们梳理一下背后发生了什么。

当你调用 `llm.invoke("你好")` 的时候，内部其实是这样的流程：

第一步，字符串 "你好" 会被自动转换成一个 HumanMessage 对象。

第二步，ChatOpenAI 的 `_invoke` 方法会把消息列表转换成 API 需要的格式，也就是 `{"role": "user", "content": "你好"}` 这种字典列表。

第三步，发起 HTTP 请求到阿里的百炼 API。

第四步，API 返回 JSON 响应。

第五步，LangChain 把响应解析成 AIMessage 对象返回给你。

整个过程对外屏蔽了所有细节，你只需要调用 invoke，传入消息，就能拿到结果。

---

## 总结

好，今天的内容就这些。来总结一下：

**第一**，LangChain 是一个 LLM 应用框架，帮你用统一的方式连接各种模型和工具。

**第二**，模型调用是基础操作，用 `invoke` 方法完成。

**第三**，消息格式标准化了与 LLM 的交互方式，常用的有 HumanMessage、AIMessage、SystemMessage。

**第四**，多轮对话通过维护消息历史来实现，每次调用都带上之前的消息。

掌握这四点，你就已经算是入门 LangChain 了。

---

## 下一步

下一期我们会深入讲 **Models 模型**，包括怎么配置不同的模型、模型参数怎么调、流式输出怎么用等等。

如果你觉得内容有用，请点赞、关注，我们下期见。

---

**参考资源**：
- LangChain 官方文档：https://docs.langchain.com/
- LangChain Python 文档：https://python.langchain.com/
- 本期代码：`00_getting_started/01_quickstart.py`
