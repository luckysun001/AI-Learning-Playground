# RAG 检索增强生成

> 状态：✅ 已完成（向量检索 / 分块策略 / 评估体系三篇 + 配套伪代码与零 Key NumPy 实战）

## 文档索引

| 文档 | 核心内容 | 对应伪代码 / 实战 |
|---|---|---|
| [vector-retrieval.md](vector-retrieval.md) | RAG 流水线、余弦相似度、混合检索、调优 | [伪代码](../../pseudocode/rag/pipeline.md) · [实战](../../code/06-rag/mini_rag_from_scratch.py) |
| [chunking-strategies.md](chunking-strategies.md) | 重叠窗口、语义边界、Parent-Child 检索 | [伪代码](../../pseudocode/rag/chunking.md) · [实战](../../code/06-rag/mini_rag_from_scratch.py) |
| [evaluation.md](evaluation.md) | 召回/精确/相关性/忠实度、LLM-as-judge | [伪代码](../../pseudocode/rag/evaluation.md) · [实战](../../code/06-rag/mini_rag_from_scratch.py) |

## 推荐阅读顺序

1. 向量检索与 RAG 流水线（建立整体链路认知）
2. 文档分块策略（理解检索质量的上游）
3. RAG 评估体系（学会用数据驱动优化）

## 尚未覆盖（后续扩展）

- 查询改写 / HyDE / 多跳检索
- 高级 RAG：Graph RAG / Self-RAG
