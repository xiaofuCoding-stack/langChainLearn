# 第04章：检索增强生成(RAG) - 源码分析

## 📚 源码分析目标

- 分析向量存储的实现原理
- 理解文档加载和分块的机制
- 掌握检索器的实现细节
- 了解RAG链的构建过程

## 🔍 向量存储源码分析

### FAISS向量存储实现（简化版）

```python
# langchain_community/vectorstores/faiss.py (简化版)
import faiss
import numpy as np
from typing import List, Dict, Any
from langchain_core.embeddings import Embeddings

class FAISS:
    """FAISS向量存储实现"""
    
    def __init__(self, embedding_function: Embeddings, index: faiss.Index = None):
        self.embedding_function = embedding_function
        self.index = index
        self.docstore = {}  # 存储文档
        self.index_to_id = {}  # 索引到文档ID的映射
    
    @classmethod
    def from_documents(
        cls,
        documents: List[Document],
        embedding: Embeddings,
        **kwargs
    ):
        """从文档创建向量存储"""
        # 1. 生成嵌入向量
        texts = [doc.page_content for doc in documents]
        embeddings = embedding.embed_documents(texts)
        
        # 2. 创建FAISS索引
        dimension = len(embeddings[0])
        index = faiss.IndexFlatL2(dimension)  # L2距离
        
        # 3. 添加向量到索引
        embeddings_array = np.array(embeddings).astype('float32')
        index.add(embeddings_array)
        
        # 4. 创建实例
        instance = cls(embedding_function=embedding, index=index)
        
        # 5. 存储文档
        for i, doc in enumerate(documents):
            instance.docstore[i] = doc
            instance.index_to_id[i] = doc.metadata.get("id", i)
        
        return instance
    
    def similarity_search(self, query: str, k: int = 4) -> List[Document]:
        """相似度搜索"""
        # 1. 将查询转换为向量
        query_embedding = self.embedding_function.embed_query(query)
        query_vector = np.array([query_embedding]).astype('float32')
        
        # 2. 搜索最相似的k个向量
        distances, indices = self.index.search(query_vector, k)
        
        # 3. 获取对应的文档
        results = []
        for idx in indices[0]:
            if idx in self.docstore:
                results.append(self.docstore[idx])
        
        return results
```

## 📄 文档处理源码分析

### 文本分块器实现

```python
# langchain_text_splitters/character.py (简化版)
from typing import List
from langchain_core.documents import Document

class CharacterTextSplitter:
    """字符级文本分块器"""
    
    def __init__(
        self,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
        separator: str = "\n\n"
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.separator = separator
    
    def split_documents(self, documents: List[Document]) -> List[Document]:
        """分割文档列表"""
        all_chunks = []
        for doc in documents:
            chunks = self.split_text(doc.page_content)
            for chunk in chunks:
                chunk_doc = Document(
                    page_content=chunk,
                    metadata=doc.metadata.copy()
                )
                all_chunks.append(chunk_doc)
        return all_chunks
    
    def split_text(self, text: str) -> List[str]:
        """分割文本"""
        # 1. 按分隔符分割
        splits = text.split(self.separator)
        
        # 2. 合并小片段
        chunks = []
        current_chunk = ""
        
        for split in splits:
            # 如果当前块加上新片段超过大小
            if len(current_chunk) + len(split) > self.chunk_size:
                if current_chunk:
                    chunks.append(current_chunk)
                
                # 如果单个片段就超过大小，需要进一步分割
                if len(split) > self.chunk_size:
                    sub_chunks = self._split_long_text(split)
                    chunks.extend(sub_chunks[:-1])  # 除了最后一个
                    current_chunk = sub_chunks[-1]
                else:
                    current_chunk = split
            else:
                current_chunk += self.separator + split if current_chunk else split
        
        if current_chunk:
            chunks.append(current_chunk)
        
        # 3. 添加重叠
        if self.chunk_overlap > 0:
            chunks = self._add_overlap(chunks)
        
        return chunks
    
    def _split_long_text(self, text: str) -> List[str]:
        """分割超长文本"""
        chunks = []
        for i in range(0, len(text), self.chunk_size - self.chunk_overlap):
            chunk = text[i:i + self.chunk_size]
            chunks.append(chunk)
        return chunks
    
    def _add_overlap(self, chunks: List[str]) -> List[str]:
        """添加重叠"""
        if len(chunks) <= 1:
            return chunks
        
        overlapped = [chunks[0]]
        for i in range(1, len(chunks)):
            prev_chunk = chunks[i-1]
            current_chunk = chunks[i]
            
            # 从前一个块的末尾提取重叠部分
            overlap_text = prev_chunk[-self.chunk_overlap:]
            overlapped.append(overlap_text + current_chunk)
        
        return overlapped
```

## 🔍 检索器实现

### 向量检索器

```python
# langchain_core/retrievers.py (简化版)
from langchain_core.vectorstores import VectorStore
from langchain_core.documents import Document
from typing import List

class VectorStoreRetriever:
    """向量存储检索器"""
    
    def __init__(
        self,
        vectorstore: VectorStore,
        search_kwargs: Dict = None
    ):
        self.vectorstore = vectorstore
        self.search_kwargs = search_kwargs or {"k": 4}
    
    def get_relevant_documents(self, query: str) -> List[Document]:
        """获取相关文档"""
        k = self.search_kwargs.get("k", 4)
        
        # 调用向量存储的搜索方法
        docs = self.vectorstore.similarity_search(query, k=k)
        
        return docs
    
    def get_relevant_documents_with_score(
        self,
        query: str
    ) -> List[tuple[Document, float]]:
        """获取相关文档及相似度分数"""
        k = self.search_kwargs.get("k", 4)
        
        # 如果向量存储支持带分数的搜索
        if hasattr(self.vectorstore, "similarity_search_with_score"):
            return self.vectorstore.similarity_search_with_score(query, k=k)
        else:
            # 降级到普通搜索
            docs = self.get_relevant_documents(query)
            return [(doc, 1.0) for doc in docs]
```

## 🔄 RAG链实现

### RetrievalQA链

```python
# langchain/chains/retrieval.py (简化版)
from langchain_core.chains import Chain
from langchain_core.retrievers import BaseRetriever
from langchain_core.prompts import ChatPromptTemplate

class RetrievalQA(Chain):
    """RAG问答链"""
    
    def __init__(
        self,
        llm: BaseChatModel,
        retriever: BaseRetriever,
        chain_type: str = "stuff"
    ):
        self.llm = llm
        self.retriever = retriever
        self.chain_type = chain_type
        
        # 创建提示词模板
        self.prompt = ChatPromptTemplate([
            ("system", """基于以下上下文回答问题。如果上下文中没有相关信息，请说"我不知道"。
            
上下文：
{context}"""),
            ("user", "问题：{question}")
        ])
    
    def _invoke(self, input: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        """执行RAG链"""
        question = input["question"]
        
        # 1. 检索相关文档
        docs = self.retriever.get_relevant_documents(question)
        
        # 2. 格式化上下文
        context = self._format_context(docs)
        
        # 3. 构建提示词
        messages = self.prompt.format_messages(
            context=context,
            question=question
        )
        
        # 4. 调用LLM
        response = self.llm.invoke(messages)
        
        return {
            "answer": response.content,
            "source_documents": docs
        }
    
    def _format_context(self, docs: List[Document]) -> str:
        """格式化上下文"""
        if self.chain_type == "stuff":
            # 简单拼接所有文档
            return "\n\n".join([doc.page_content for doc in docs])
        elif self.chain_type == "map_reduce":
            # Map-Reduce方式（简化实现）
            summaries = []
            for doc in docs:
                summary = self._summarize_doc(doc.page_content)
                summaries.append(summary)
            return "\n\n".join(summaries)
        # ... 其他chain_type
    
    def _summarize_doc(self, text: str) -> str:
        """总结文档（简化实现）"""
        # 实际应该调用LLM进行总结
        return text[:200] + "..." if len(text) > 200 else text
```

## 💡 实际代码案例

### 案例1：简化版RAG实现

```python
from langchain_core.embeddings import Embeddings
from langchain_core.documents import Document
import numpy as np
from typing import List

class SimpleRAG:
    """简化版RAG实现"""
    
    def __init__(self, embedding_model: Embeddings, llm):
        self.embedding_model = embedding_model
        self.llm = llm
        self.documents = []
        self.embeddings = []
    
    def add_documents(self, documents: List[Document]):
        """添加文档"""
        texts = [doc.page_content for doc in documents]
        embeddings = self.embedding_model.embed_documents(texts)
        
        self.documents.extend(documents)
        self.embeddings.extend(embeddings)
    
    def retrieve(self, query: str, k: int = 3) -> List[Document]:
        """检索相关文档"""
        # 1. 查询向量化
        query_embedding = self.embedding_model.embed_query(query)
        
        # 2. 计算相似度
        similarities = []
        for emb in self.embeddings:
            # 余弦相似度
            similarity = np.dot(query_embedding, emb) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(emb)
            )
            similarities.append(similarity)
        
        # 3. 获取top-k
        top_indices = np.argsort(similarities)[-k:][::-1]
        
        return [self.documents[i] for i in top_indices]
    
    def query(self, question: str) -> str:
        """查询"""
        # 1. 检索
        docs = self.retrieve(question, k=3)
        
        # 2. 构建上下文
        context = "\n\n".join([doc.page_content for doc in docs])
        
        # 3. 构建提示词
        prompt = f"""基于以下上下文回答问题：

上下文：
{context}

问题：{question}

回答："""
        
        # 4. 调用LLM
        response = self.llm.invoke(prompt)
        return response.content

# 使用
from models import qwen
from langchain_openai import OpenAIEmbeddings

rag = SimpleRAG(
    embedding_model=OpenAIEmbeddings(),
    llm=qwen
)

# 添加文档
docs = [
    Document(page_content="Python是一种编程语言"),
    Document(page_content="LangChain是LLM应用框架")
]
rag.add_documents(docs)

# 查询
answer = rag.query("什么是Python？")
print(answer)
```

### 案例2：带重排序的RAG

```python
class RerankedRAG(SimpleRAG):
    """带重排序的RAG"""
    
    def retrieve(self, query: str, k: int = 3, rerank_k: int = 10) -> List[Document]:
        """检索并重排序"""
        # 1. 先获取更多候选（rerank_k）
        candidates = super().retrieve(query, k=rerank_k)
        
        # 2. 使用交叉编码器重排序（简化：使用LLM评分）
        scored = []
        for doc in candidates:
            # 计算相关性分数（简化实现）
            score = self._score_relevance(query, doc.page_content)
            scored.append((doc, score))
        
        # 3. 按分数排序
        scored.sort(key=lambda x: x[1], reverse=True)
        
        # 4. 返回top-k
        return [doc for doc, score in scored[:k]]
    
    def _score_relevance(self, query: str, text: str) -> float:
        """评分相关性（简化实现）"""
        # 实际应该使用交叉编码器或LLM
        # 这里使用简单的关键词匹配
        query_words = set(query.lower().split())
        text_words = set(text.lower().split())
        overlap = len(query_words & text_words)
        return overlap / len(query_words) if query_words else 0.0
```

## 🎓 关键源码要点总结

1. **向量存储**: 使用FAISS等库存储和搜索向量
2. **文档分块**: 按大小和重叠分割文档
3. **相似度搜索**: 使用余弦相似度或L2距离
4. **检索器**: 封装向量存储的搜索功能
5. **RAG链**: 检索+提示词+LLM生成

## 📚 参考源码位置

- `langchain_community/vectorstores/faiss.py` - FAISS实现
- `langchain_text_splitters/character.py` - 文本分块器
- `langchain_core/retrievers.py` - 检索器基类
- `langchain/chains/retrieval.py` - RAG链实现
