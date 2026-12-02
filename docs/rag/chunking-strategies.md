# 文档分块策略（Chunking）

## 1. 核心概念

Embedding 模型有输入长度上限，且整篇文档塞进一个向量会稀释主题。分块就是把长文档切成语义相对完整的小段，每段单独向量化。分块质量直接决定检索上限——切得太碎丢上下文，切得太粗混噪声。

## 2. 数学原理

分块本身无复杂数学，核心是**重叠窗口（overlap）**：

```
块1: [=========chunk_size=========]
块2:              [=========chunk_size=========]
                   ↑ overlap（回退重叠区）
```

步长 = chunk_size − overlap。重叠保证跨边界的句子至少在一个块里完整出现。

## 3. 伪代码实现

参见 [`pseudocode/rag/chunking.md`](../../pseudocode/rag/chunking.md)。

实战代码：[`code/06-rag/mini_rag_from_scratch.py`](../../code/06-rag/mini_rag_from_scratch.py) 中的 `split_text()`。

## 4. 关键细节与调优

- **尺寸经验值**：中文 300-800 字符、英文 200-500 token；先从 500 字符 / 50 重叠起调。
- **按语义边界切**：优先在段落、句号、标题处切，而非硬切固定字符数（避免把词/句切一半）。
- **保留元数据**：每块带上来源文档、页码、章节标题，便于溯源和过滤。
- **Parent-Child 检索**：用小 chunk 做精确匹配，命中后返回其所属的大 chunk 给 LLM，兼顾精度与上下文完整。
- **表格/代码特殊处理**：结构化内容硬切会破坏语义，应按行/单元格切并保留表头。
- **避免过度重叠**：overlap 太大导致库膨胀、重复结果增多，一般 10%-20%。

## 5. 实战案例

- [`mini_rag_from_scratch.py`](../../code/06-rag/mini_rag_from_scratch.py)：带重叠的固定窗口分块实现与演示。

## 6. 扩展阅读

- LangChain 官方文档 Text Splitters 章节（RecursiveCharacterTextSplitter 等）。
- *Parent Document Retriever* 文档（LangChain / LlamaIndex）。
