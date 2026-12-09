"""
迷你 RAG 流水线：从零实现（NumPy，零 API Key）
---------------------------------------------
对应文档：docs/rag/vector-retrieval.md、chunking-strategies.md、evaluation.md
对应伪代码：pseudocode/rag/pipeline.md、chunking.md、evaluation.md

运行：python mini_rag_from_scratch.py
依赖：numpy（requirements-base.txt）

说明：用「确定性哈希向量」代替真实 Embedding、用抽取式回答代替 LLM，
      目的是完整跑通 RAG 的索引→检索→生成→评估链路，无需任何 Key 或重依赖。
      生产环境请把 embed() 换成真实 Embedding、extractive_answer() 换成 LLM 生成。
"""

import math
import re
from collections import Counter
from typing import Any, Dict, List, Tuple

import numpy as np

DIM = 64  # 哈希向量维度


def tokenize(text: str) -> List[str]:
    """中英文混合分词：英文词 + 中文单字与相邻 bigram。"""
    text = str(text).lower()
    tokens: List[str] = re.findall(r"[a-z0-9]+", text)
    for seg in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(seg)
        tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
    return tokens


def embed(text: str, dim: int = DIM) -> np.ndarray:
    """确定性哈希向量：把 token 哈希到固定维度并累加，L2 归一化。

    这只是教学用的占位 Embedding（无语义），真实场景应换成模型输出。
    """
    vec = np.zeros(dim)
    for token in tokenize(text):
        vec[hash(token) % dim] += 1.0
    norm = np.linalg.norm(vec)
    return vec / norm if norm else vec


def split_text(text: str, chunk_size: int = 60, overlap: int = 10) -> List[str]:
    """带重叠的固定窗口分块。"""
    chunks: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = end - overlap
    return chunks


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    if not np.linalg.norm(a) or not np.linalg.norm(b):
        return 0.0
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def bm25_scores(
    query: str, docs: List[str], k1: float = 1.5, b: float = 0.75
) -> List[float]:
    """轻量 BM25 打分（零依赖）。"""
    tokenized = [tokenize(d) for d in docs]
    lengths = [len(t) for t in tokenized]
    avgdl = sum(lengths) / len(lengths) if lengths else 0.0
    df: Counter = Counter()
    for tokens in tokenized:
        df.update(set(tokens))
    scores = [0.0] * len(docs)
    n = len(docs)
    for term in tokenize(query):
        if not df[term]:
            continue
        idf = math.log(1 + (n - df[term] + 0.5) / (df[term] + 0.5))
        for i, tokens in enumerate(tokenized):
            tf = tokens.count(term)
            if tf:
                denom = tf + k1 * (1 - b + b * lengths[i] / (avgdl or 1))
                scores[i] += idf * tf * (k1 + 1) / denom
    return scores


def rrf_fuse(rankings: List[List[int]]) -> List[int]:
    """RRF 融合多个排名（文档索引列表），返回去重后的融合排名。"""
    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (60 + rank)
    return sorted(scores, key=lambda i: scores[i], reverse=True)


class MiniRAG:
    """离线迷你 RAG：索引 → 混合检索 → 抽取式回答。"""

    def __init__(self):
        self.chunks: List[str] = []
        self.vectors: List[np.ndarray] = []

    def index(
        self, documents: List[str], chunk_size: int = 60, overlap: int = 10
    ) -> None:
        for doc in documents:
            for chunk in split_text(doc, chunk_size, overlap):
                self.chunks.append(chunk)
                self.vectors.append(embed(chunk))

    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        if not self.chunks:
            return []
        q_vec = embed(query)
        vec_ranking = sorted(
            range(len(self.chunks)),
            key=lambda i: cosine(q_vec, self.vectors[i]),
            reverse=True,
        )
        bm25 = bm25_scores(query, self.chunks)
        bm25_ranking = sorted(
            range(len(self.chunks)), key=lambda i: bm25[i], reverse=True
        )
        fused = rrf_fuse([vec_ranking, bm25_ranking])
        return [(self.chunks[i], cosine(q_vec, self.vectors[i])) for i in fused[:top_k]]

    def answer(self, query: str, top_k: int = 3) -> Dict[str, Any]:
        """抽取式回答：返回最相关片段中最像答案的一句（教学占位，生产用 LLM）。"""
        retrieved = self.retrieve(query, top_k)
        if not retrieved:
            return {"answer": "（知识库为空）", "sources": []}
        context = "\n".join(chunk for chunk, _ in retrieved)
        # 取检索片段里与问题词重叠最多的句子作为回答
        sentences = re.split(r"[。！？\n]", context)
        q_tokens = set(tokenize(query))
        best = max(sentences, key=lambda s: len(q_tokens & set(tokenize(s))))
        return {
            "answer": best.strip(),
            "sources": [c for c, _ in retrieved],
            "context": context,
        }


def evaluate(rag: MiniRAG, samples: List[Dict[str, str]]) -> Dict[str, float]:
    """离线启发式评估：上下文召回 / 回答相关性。"""
    recalls, relevances = [], []
    for sample in samples:
        result = rag.answer(sample["question"])
        context_tokens = set(tokenize(result.get("context", "")))
        gt_tokens = set(tokenize(sample["ground_truth"]))
        q_tokens = set(tokenize(sample["question"]))
        ans_tokens = set(tokenize(result["answer"]))
        recalls.append(
            len(gt_tokens & context_tokens) / len(gt_tokens) if gt_tokens else 0.0
        )
        relevances.append(
            len(q_tokens & ans_tokens) / len(q_tokens) if q_tokens else 0.0
        )
    return {
        "context_recall": round(sum(recalls) / len(recalls), 4) if recalls else 0.0,
        "answer_relevance": (
            round(sum(relevances) / len(relevances), 4) if relevances else 0.0
        ),
    }


DOCS = [
    "RAG 是检索增强生成。它先从知识库检索相关文档，再把文档作为上下文交给大模型生成答案。",
    "分块是把长文档切成小段的技术。常用重叠窗口避免语义被切断，chunk_size 通常取 300 到 800 字符。",
    "向量检索用余弦相似度比较问题和文档的向量。混合检索结合 BM25 关键词与向量语义，用 RRF 融合排名。",
    "RAG 评估包括上下文召回率和回答忠实度。检索质量决定系统上限，应优先优化检索再优化提示词。",
]

SAMPLES = [
    {
        "question": "什么是 RAG 检索增强生成",
        "ground_truth": "从知识库检索相关文档作为上下文交给大模型生成答案",
    },
    {"question": "分块重叠窗口的作用", "ground_truth": "避免语义被切断"},
]


def demo() -> None:
    rag = MiniRAG()
    rag.index(DOCS, chunk_size=50, overlap=10)
    print(f"已索引 {len(rag.chunks)} 个文本块")

    query = "混合检索如何融合关键词和向量"
    result = rag.answer(query)
    print(f"\n问题: {query}")
    print(f"回答: {result['answer']}")
    print(f"检索到 {len(result['sources'])} 个片段")

    metrics = evaluate(rag, SAMPLES)
    print("\n评估结果:")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")


if __name__ == "__main__":
    demo()
