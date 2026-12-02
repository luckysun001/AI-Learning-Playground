# RAG 评估体系

## 1. 核心概念

RAG 系统「看起来能跑」和「真的好用」之间差一套评估。没有评估，改了分块/检索/提示词后无法判断变好还是变坏。RAG 评估通常拆成检索端与生成端：

- **检索端**：该找的找到了吗？（上下文召回）、找到的相关吗？（精确度）
- **生成端**：回答扣题吗？（相关性）、有没有编造？（忠实度）

## 2. 数学原理

离线启发式用**词/字符重叠**做近似（零成本）：

$$\text{recall} = \frac{|Tokens(gt) \cap Tokens(ctx)|}{|Tokens(gt)|}$$
$$\text{faithfulness} = \frac{|Tokens(answer) \cap Tokens(ctx)|}{|Tokens(answer)|}$$

精确评估用 **LLM-as-judge**：让 LLM 判断回答中每句话能否被上下文支撑（RAGAS 的 faithfulness），或回答是否切题（answer relevancy）。

## 3. 伪代码实现

参见 [`pseudocode/rag/evaluation.md`](../../pseudocode/rag/evaluation.md)。

实战代码：[`code/06-rag/mini_rag_from_scratch.py`](../../code/06-rag/mini_rag_from_scratch.py) 中的 `evaluate()`。

## 4. 关键细节与调优

- **先建基线再优化**：任何检索/提示词改动都先跑同一评估集，用数据说话。
- **评估集要覆盖真实分布**：合成样本只能测流程通不通，需补真实高频问题。
- **指标各有局限**：词重叠会把「同义替换」误判为不相关；忠实度高也可能是「照抄但答非所问」，需组合看。
- **分开报检索与生成指标**：回答差时先定位是「没检索到」还是「检索到了但没用好」。
- **CI 集成**：把评估作为回归门禁，指标跌破阈值就报警。

## 5. 实战案例

- [`mini_rag_from_scratch.py`](../../code/06-rag/mini_rag_from_scratch.py)：内置 3 条样本，跑出 recall / relevance / faithfulness 报告。

## 6. 扩展阅读

- RAGAS 文档（RAG Assessment）— LLM 驱动的评估框架。
- *Lost in the Middle* (Liu et al., 2023) — 上下文位置对生成质量的影响。
