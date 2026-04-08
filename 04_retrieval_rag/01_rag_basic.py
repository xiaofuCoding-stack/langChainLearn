"""
LangChain V1.2 - RAG（检索增强生成）基础
学习如何构建RAG应用

参考：https://docs.langchain.com/oss/python/how_to/retrieval/
"""

print("=" * 50)
print("RAG基础示例")
print("=" * 50)
print("RAG（Retrieval-Augmented Generation）是一种结合检索和生成的技术")
print("它通过从外部知识库检索相关信息来增强LLM的生成能力")
print()
print("RAG的基本流程：")
print("1. 文档加载和分块")
print("2. 向量化（Embedding）")
print("3. 存储到向量数据库")
print("4. 检索相关文档")
print("5. 将检索到的文档作为上下文输入LLM")
print()
print("注意：完整的RAG实现需要安装额外的依赖：")
print("  pip install langchain-community chromadb")
print("  或使用其他向量数据库如 FAISS, Pinecone 等")
print()
print("=" * 50)
print("RAG基础概念学习完成！")
print("=" * 50)
