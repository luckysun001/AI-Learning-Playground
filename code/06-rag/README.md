# RAG 检索增强生成 · 实战代码

> 状态：✅ 已完成（1 个 NumPy 从零实现案例；零 API Key、无需重依赖）

## 已实现案例

| 脚本 | 内容 | 对应文档 |
|---|---|---|
| `mini_rag_from_scratch.py` | 完整 RAG 链路：分块 → 哈希向量 + BM25 混合检索 → RRF 融合 → 抽取式回答 → 离线评估 | [向量检索](../../docs/rag/vector-retrieval.md) · [分块](../../docs/rag/chunking-strategies.md) · [评估](../../docs/rag/evaluation.md) |

## 运行方式

```bash
cd code/06-rag
pip install -r ../../requirements-base.txt   # 只需 numpy
python mini_rag_from_scratch.py
```

> 该脚本用确定性哈希向量和抽取式回答做教学占位，目的是**无需 Key 跑通整条链路**。生产环境请把 `embed()` 换成真实 Embedding（如 sentence-transformers）、把 `answer()` 换成 LLM 生成。

## 后续扩展（规划中）

- 基于 LangChain 的基础 RAG（真实 Embedding + LLM）
- 带 Reranker 的进阶 RAG / 本地知识库（全离线）
