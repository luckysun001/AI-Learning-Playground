# 辩论与共识（Debate → Weighted Vote → Judge → Fallback）

## 输入
- question：待决问题
- members：k 个角色（首轮互不可见）
- rounds：辩论轮数（通常 1~2）
- τ_agree：直接采纳的一致性阈值（如 0.7）
- τ_judge：裁决者置信度阈值（如 0.6）

## 输出
- decision：最终答案
- agree：一致性得分 ∈ [0,1]
- dissent：少数派意见摘要
- status：resolved / judged / needs_human

## 伪代码
1. # 第一轮：独立作答，互不可见（保多样性）
2. FOR EACH m IN members (并行):
3.     p[m] = m.ANSWER(question)                  # {answer, confidence, reason}
4.
5. FOR round = 1 TO rounds:
6.     FOR EACH m IN members (并行):
7.         others = {j: p[j] | j ≠ m}             # 只看别人，不看自己旧答案
8.         p[m] = m.REVISE(question, p[m], others) # 允许坚持
9.     IF AGREEMENT(p) ≥ τ_agree THEN BREAK
10.
11. # 置信度加权投票
12. total = SUM(p[i].confidence)
13. FOR EACH distinct answer a: weight[a] = SUM(p[i].confidence WHERE p[i].answer = a)
14. best = ARGMAX(weight)
15. agree = weight[best] / total
16.
17. IF agree ≥ τ_agree THEN
18.     RETURN (best, agree, DISSENT(p, best), "resolved")
19.
20. # 分歧过大 → 裁决者（只看对照表，不看全文）
21. verdict = JUDGE(question, table=COMPARE(p))
22. IF verdict.confidence ≥ τ_judge THEN
23.     RETURN (verdict.answer, agree, DISSENT(p, verdict.answer), "judged")
24.
25. RETURN (best, agree, DISSENT(p, best), "needs_human")

## 复杂度分析
- 调用次数：k（首轮）+ k·rounds（辩论）+ 0/1（裁决）
- 成本增长：O(k·rounds)，辩论每轮每人要读 k-1 份他人答案，输入 token 也随 k 增长

## 说明
- 首轮必须独立作答，否则锚定效应会让多样性瞬间消失；
- 自报置信度普遍过度自信，生产环境用可验证信号（有引用/过单测/满足 schema）校准；
- 无法收敛时必须显式返回 needs_human 并附分歧摘要，不能随机选一个答案冒充共识；
- 投票只适用于有客观对错的任务，开放式创作会退化为最平庸版本。
