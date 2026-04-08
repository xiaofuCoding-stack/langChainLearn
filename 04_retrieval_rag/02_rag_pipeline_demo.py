"""
LangChain RAG 最小可运行流水线（索引 → 检索 → 增强生成）

依赖（与项目其余示例一致）:
  pip install langchain-core langchain-openai

环境变量: DASHSCOPE_API_KEY（或 ALIBABA_API_KEY / API_KEY）

参考:
  https://docs.langchain.com/oss/python/langchain/retrieval
  https://docs.langchain.com/oss/python/langchain/rag
"""

from __future__ import annotations

import os
import sys

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_openai import OpenAIEmbeddings

# 项目根目录
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models import qwen


def _embeddings() -> OpenAIEmbeddings:
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("ALIBABA_API_KEY") or os.getenv("API_KEY")
    if not api_key:
        raise RuntimeError("请设置环境变量 DASHSCOPE_API_KEY（或 ALIBABA_API_KEY / API_KEY）")
    return OpenAIEmbeddings(
        model="text-embedding-v3",
        api_key=api_key,
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        check_embedding_ctx_length=False,
    )


def build_demo_vector_store() -> InMemoryVectorStore:
    """
    模拟「私有知识库」：若干条互不重叠的事实。
    实际项目里可换成 PDF/Web 加载 + TextSplitter 分块后再 add_documents。
    """
    texts = [
        "本公司 2024 年成立于杭州，主营企业知识库与智能客服 SaaS。",
        "旗舰产品「智答 Pro」支持对接钉钉、飞书，按席位计费，起步套餐含 10 万条向量索引。",
        "退款政策：签约后 7 日内未上线可全额退款；已上线后按未使用月份比例退款。",
        "技术支持 SLA：工作日 9:00–18:00 响应，P1 故障 4 小时内给出临时方案。",
    ]
    store = InMemoryVectorStore(_embeddings())
    store.add_texts(texts)
    return store


def format_docs(docs) -> str:
    return "\n\n".join(d.page_content for d in docs)


def main() -> None:
    vector_store = build_demo_vector_store()
    retriever = vector_store.as_retriever(search_kwargs={"k": 2})

    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "你是公司内部助手。请仅根据下面「上下文」回答用户问题；"
                "若上下文不足以回答，请明确说不知道，不要编造。",
            ),
            ("human", "上下文：\n{context}\n\n问题：{question}"),
        ]
    )

    # LCEL：先检索出 context，再与 question 一起喂给模型
    rag_chain = (
        RunnablePassthrough.assign(context=lambda x: format_docs(retriever.invoke(x["question"])))
        | prompt
        | qwen
        | StrOutputParser()
    )

    question = "退款怎么算？如果已经上线了还能退吗？"
    print("=" * 60)
    print("问题:", question)
    print("-" * 60)
    answer = rag_chain.invoke({"question": question})
    print("回答:\n", answer)
    print("=" * 60)

    # 展示检索到的片段，便于对照「是否真的用到了知识库」
    retrieved = retriever.invoke(question)
    print("本次检索到的片段 (k=2):")
    for i, d in enumerate(retrieved, 1):
        print(f"  [{i}] {d.page_content[:80]}...")


if __name__ == "__main__":
    main()
