# RAG 评估（离线启发式指标）

## 输入
- samples：样本集，每条含 question / ground_truth / context
- answer：系统回答（可选）

## 输出
- metrics：各指标均值

## 伪代码
1. FOR EACH sample IN samples:
2.     q_tokens = Tokenize(sample.question)
3.     gt_tokens = Tokenize(sample.ground_truth)
4.     ctx_tokens = Tokenize(sample.context)
5.     recall = |gt_tokens ∩ ctx_tokens| / |gt_tokens|    # 上下文召回
6.     IF answer 存在:
7.         relevance = |q_tokens ∩ answer_tokens| / |q_tokens|    # 回答相关性
8.         faithfulness = |answer_tokens ∩ ctx_tokens| / |answer_tokens|    # 忠实度
9. 汇总各指标的均值

## 说明
- 这是零成本的词重叠近似，适合 CI 回归检测；
- 精确评估需 LLM-as-judge（RAGAS 的 faithfulness / answer relevancy 等）；
- 建立基线后，任何检索/提示词改动都应先跑评估再合并。
