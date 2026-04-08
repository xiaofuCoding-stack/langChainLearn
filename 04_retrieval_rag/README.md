# 第04章：检索增强生成(RAG)

## 📚 本章学习目标

- 理解RAG的核心概念和工作原理
- 了解向量存储和嵌入模型
- 学习文档加载和分块
- 掌握检索器的使用

## 🎯 什么是RAG？

**RAG (Retrieval-Augmented Generation)** 是一种结合**检索**和**生成**的技术，它通过从外部知识库检索相关信息来增强LLM的生成能力。

### RAG解决的问题

```mermaid
graph LR
    A[传统LLM] --> B[知识局限<br/>可能产生幻觉]
    C[RAG系统] --> D[基于真实文档<br/>准确可靠]
    
    style A fill:#FF6B6B
    style C fill:#4ECDC4
```

### RAG的核心优势

- ✅ **准确性**: 基于真实文档，减少幻觉
- ✅ **时效性**: 可以更新知识库，无需重新训练模型
- ✅ **可追溯**: 可以追溯到源文档
- ✅ **领域适应**: 可以针对特定领域构建知识库

## 🏗️ RAG架构

### 完整RAG流程

```mermaid
graph TB
    A[文档加载] --> B[文本分块]
    B --> C[向量化<br/>Embedding]
    C --> D[向量存储<br/>Vector Store]
    
    E[用户查询] --> F[查询向量化]
    F --> G[相似度搜索]
    D --> G
    G --> H[检索相关文档]
    H --> I[构建提示词]
    I --> J[LLM生成]
    J --> K[最终答案]
    
    style A fill:#FF6B6B
    style C fill:#4ECDC4
    style D fill:#45B7D1
    style G fill:#96CEB4
    style J fill:#FFE66D
```

## 📄 文档处理流程

### 1. 文档加载

```python
from langchain.document_loaders import TextLoader

loader = TextLoader("document.txt")
documents = loader.load()
```

### 支持的文档类型

```mermaid
graph LR
    A[文档加载器] --> B[文本文件]
    A --> C[PDF]
    A --> D[Word]
    A --> E[网页]
    A --> F[数据库]
    A --> G[API]
    
    style A fill:#4A90E2
```

### 2. 文本分块

文档需要分割成较小的块，原因：
- LLM有上下文长度限制
- 提高检索精度
- 减少计算成本

```python
from langchain.text_splitter import CharacterTextSplitter

splitter = CharacterTextSplitter(
    chunk_size=500,      # 每块500字符
    chunk_overlap=50     # 重叠50字符
)
chunks = splitter.split_documents(documents)
```

### 分块策略

```mermaid
graph TD
    A[原始文档] --> B[分块策略]
    B --> C[固定大小分块]
    B --> D[语义分块]
    B --> E[句子分块]
    
    C --> F[简单快速]
    D --> G[保持语义]
    E --> H[自然边界]
    
    style B fill:#4A90E2
```

## 🔢 向量化和嵌入

### 嵌入模型(Embedding Model)

嵌入模型将文本转换为高维向量，语义相似的文本会有相似的向量。

```python
from langchain.embeddings import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
```

### 向量化过程

```mermaid
graph LR
    A[文本] --> B[嵌入模型]
    B --> C[向量<br/>1536维]
    
    D[相似文本] --> E[嵌入模型]
    E --> F[相似向量]
    
    C --> G[向量相似度]
    F --> G
    
    style B fill:#4A90E2
    style G fill:#50C878
```

### 向量相似度

- **余弦相似度**: 最常用，衡量向量方向相似性
- **欧氏距离**: 衡量向量空间距离
- **点积**: 另一种相似度度量

## 💾 向量存储

### 向量数据库选择

```mermaid
graph TD
    A[向量存储] --> B[本地存储]
    A --> C[云存储]
    
    B --> D[FAISS<br/>快速，内存]
    B --> E[Chroma<br/>持久化，易用]
    
    C --> F[Pinecone<br/>托管，可扩展]
    C --> G[Weaviate<br/>功能丰富]
    
    style A fill:#4A90E2
```

### 存储文档

```python
from langchain.vectorstores import FAISS

vectorstore = FAISS.from_documents(
    documents=chunks,
    embedding=embeddings
)

# 持久化
vectorstore.save_local("vectorstore")
```

## 🔍 检索器(Retriever)

### 检索器类型

```mermaid
graph LR
    A[检索器] --> B[向量检索]
    A --> C[关键词检索]
    A --> D[混合检索]
    A --> E[元数据过滤]
    
    style A fill:#4A90E2
```

### 创建检索器

```python
retriever = vectorstore.as_retriever(
    search_kwargs={"k": 3}  # 返回top-3结果
)

# 检索相关文档
docs = retriever.get_relevant_documents("查询问题")
```

## 🔄 完整RAG流程

### 代码示例

```python
from langchain.chains import RetrievalQA
from langchain.llms import OpenAI

# 创建QA链
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    chain_type="stuff"  # 将所有文档放入提示词
)

# 查询
answer = qa_chain.run("什么是LangChain？")
```

### RAG执行流程

```mermaid
sequenceDiagram
    participant U as 用户
    participant Q as 查询
    participant E as 嵌入模型
    participant V as 向量存储
    participant R as 检索器
    participant P as 提示词
    participant L as LLM
    participant A as 答案
    
    U->>Q: 提出问题
    Q->>E: 向量化查询
    E->>V: 相似度搜索
    V->>R: 返回相关文档
    R->>P: 构建提示词
    P->>L: 包含上下文
    L->>A: 生成答案
    A->>U: 返回结果
```

## 🎨 RAG变体

### 1. 简单RAG (Naive RAG)

```python
# 将所有检索到的文档放入提示词
chain_type="stuff"
```

### 2. Map-Reduce RAG

```python
# 分别处理每个文档，然后合并结果
chain_type="map_reduce"
```

### 3. Refine RAG

```python
# 迭代地精炼答案
chain_type="refine"
```

### 4. Map-Rerank RAG

```python
# 对每个文档生成答案并排序
chain_type="map_rerank"
```

## 📊 RAG性能优化

### 1. 分块大小优化

```mermaid
graph LR
    A[小分块] --> B[精确检索<br/>但可能丢失上下文]
    C[大分块] --> D[保持上下文<br/>但可能包含无关信息]
    E[中等分块] --> F[平衡]
    
    style E fill:#4ECDC4
```

### 2. 检索数量优化

- **k值太小**: 可能遗漏重要信息
- **k值太大**: 增加token消耗，可能引入噪声
- **建议**: 根据文档长度和查询复杂度调整

### 3. 元数据过滤

```python
retriever = vectorstore.as_retriever(
    search_kwargs={
        "k": 3,
        "filter": {"source": "document.pdf"}  # 只从特定文档检索
    }
)
```

## 🎓 最佳实践

### 1. 文档预处理

- ✅ 清理格式：移除无关字符
- ✅ 结构化：保持文档结构
- ✅ 元数据：添加来源、时间等信息

### 2. 分块策略

- ✅ 重叠：使用chunk_overlap保持上下文
- ✅ 大小：根据模型上下文窗口调整
- ✅ 边界：尽量在句子或段落边界分割

### 3. 检索优化

- ✅ 混合检索：结合向量和关键词检索
- ✅ 重排序：对检索结果重新排序
- ✅ 元数据过滤：使用元数据提高精度

## 🚀 实际应用场景

### 场景1：企业知识库

```mermaid
graph LR
    A[企业文档] --> B[RAG系统]
    B --> C[员工问答]
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style C fill:#45B7D1
```

### 场景2：代码助手

```mermaid
graph LR
    A[代码库] --> B[RAG系统]
    B --> C[代码问答]
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style C fill:#45B7D1
```

### 场景3：客服系统

```mermaid
graph LR
    A[FAQ文档] --> B[RAG系统]
    B --> C[自动客服]
    
    style A fill:#FF6B6B
    style B fill:#4ECDC4
    style C fill:#45B7D1
```

## 🎓 学习要点总结

1. **RAG概念**: 检索+生成，提高准确性
2. **文档处理**: 加载、分块、向量化
3. **向量存储**: 选择合适的向量数据库
4. **检索策略**: 优化检索精度和效率
5. **应用场景**: 知识库、代码助手、客服等

## 🔗 下一步

完成本章后，你应该能够：
- ✅ 理解RAG的工作原理
- ✅ 处理文档和创建向量存储
- ✅ 使用检索器查找相关信息
- ✅ 构建简单的RAG应用

下一章我们将学习**工具(Tools)**，这是让AI能够调用外部功能的关键。

## 📚 参考资源

- [LangChain RAG文档](https://docs.langchain.com/oss/python/how_to/retrieval/)
- [向量存储文档](https://docs.langchain.com/oss/python/integrations/vectorstores/)
- [嵌入模型文档](https://docs.langchain.com/oss/python/integrations/text_embedding/)
