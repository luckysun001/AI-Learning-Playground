# 向量检索与 RAG 流水线

## 1. 核心概念

RAG（Retrieval-Augmented Generation，检索增强生成）把「知识」与「模型参数」解耦：先从外部知识库检索相关片段，再把它们作为上下文交给 LLM 生成答案。这样无需重训模型就能更新知识、给出可追溯的来源，并显著缓解幻觉。

完整链路分两段：**离线索引**（文档 → 分块 → 向量化 → 存库）与**在线查询**（问题 → 向量化 → 检索 → 拼上下文 → 生成）。

```
离线：文档 → 分块 → Embedding → 向量库
在线：问题 → Embedding → 近邻检索 → 上下文 + 问题 → LLM → 答案 + 来源
```

## 2. 数学原理

检索用向量相似度：把文本映射到 $d$ 维向量，常用**余弦相似度**：

$$\cos(q, v) = \frac{q \cdot v}{\|q\|\|v\|}$$

它只比较方向、不受长度影响。工业系统用 ANN（近似最近邻，如 HNSW/IVF）在亿级向量里快速召回，牺牲极小精度换几个数量级的速度。

## 3. 伪代码实现

参见 [`pseudocode/rag/pipeline.md`](../../pseudocode/rag/pipeline.md)。

实战代码：[`code/06-rag/mini_rag_from_scratch.py`](../../code/06-rag/mini_rag_from_scratch.py)（numpy 从零实现检索 + 抽取式回答，零 Key）。

## 4. 关键细节与调优

- **检索质量决定上限**：LLM 再强也答不出没检索到的内容，优化优先级应是「检索 > 提示词 > 模型」。
- **Top-k 权衡**：k 太小漏信息，太大引入噪声且增加 token 成本，一般从 3-5 起调。
- **混合检索**：向量（语义）+ BM25（关键词）互补，用 RRF 融合，对专有名词/数字尤其有效。
- **元数据过滤**：按时间、部门、文档类型先过滤再检索，能显著提升精度。
- **上下文顺序**：把最相关的放最前/最后（LLM 对首尾更敏感，中间易被忽略）。

## 5. 实战案例

- [`mini_rag_from_scratch.py`](../../code/06-rag/mini_rag_from_scratch.py)：完整离线 RAG 流水线，含 BM25 + 向量混合检索与抽取式回答。

## 6. 扩展阅读

- Lewis et al., *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* (2020) — RAG 原论文。
- Pinecone / Weaviate 官方文档的 ANN 索引章节。
