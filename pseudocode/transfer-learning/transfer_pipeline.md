# 迁移学习通用流程（源任务 → 目标任务）

## 输入
- $\mathcal{D}_S$：源域数据（有标签，量大）
- $\mathcal{D}_T^{\text{tr}}$：目标域训练数据（可能极少或无标签）
- $\mathcal{D}_T^{\text{val}}$：目标域验证集（**必须有标签**，否则无法判断迁移成败）
- Strategy：策略族（linear_probe / partial / full / adapt）
- Budget：目标域上的训练预算（步数 / 时间）

## 输出
- $h$：适配后的模型
- Report：各策略在 $\mathcal{D}_T^{\text{val}}$ 上的指标 + 负对照结果

## 伪代码
```
1. // ---------- 第 0 步：判断该不该迁移 ----------
2. 记录 n_T = |D_T^tr|，估计域差异 Δ = Distance(D_S, D_T)
3. IF n_T 很少 AND Δ 很小 THEN 策略候选 = {linear_probe, partial}
4. ELIF n_T 很少 AND Δ 很大 THEN 策略候选 = {domain_adapt, 目标域自监督}   // 迁移风险最高
5. ELIF n_T 充足 AND Δ 很小 THEN 策略候选 = {full_finetune}
6. ELSE 策略候选 = {from_scratch, domain_adapt}                          // 从头训练也要入列
7.
8. // ---------- 第 1 步：定义四个对照 ----------
9. baselines = [
10.     from_scratch(D_T^tr),                 // 目标域从零训练
11.     source_zero_shot(D_S),                // 源模型直接推理
12.     random_source_backbone(D_S),          // ★ 负对照：源标签打乱后同样流程训练
13. ]
14.
15. // ---------- 第 2 步：逐个策略训练 ----------
16. FOR strategy IN 策略候选:
17.     model = init_from(D_S)
18.     冻结可训练集合 θ_train ← freeze_policy(strategy)
19.     FOR step = 1 TO Budget:
20.         batch = sample(D_T^tr)            // 或 (D_S batch, D_T batch) 混合
21.         loss  = task_loss(model, batch)   // 有目标标签才可用
22.         IF strategy == domain_adapt THEN
23.             loss += λ · align_loss(features(D_S), features(D_T))   // 无需目标标签
24.         grads = backward(loss)
25.         grads[θ_frozen] = 0               // 冻结用梯度掩码实现，前向照常走
26.         update(θ_train, grads)
27.     记录每一步的 val_loss（用于早停）
28.
29. // ---------- 第 3 步：评估与裁决 ----------
30. FOR 每个候选模型 m:
31.     acc_T = evaluate(m, D_T^val)
32.     acc_S = evaluate(m, D_S^val)          // 检查灾难性遗忘
33.     记录 (acc_T, acc_S, 训练成本)
34.
35. best = argmax acc_T
36. IF best.acc_T < from_scratch.acc_T THEN
37.     RETURN from_scratch                   // ★ 负迁移：迁移不如不迁移
38. IF acc_T(random_source_backbone) ≈ acc_T(real_source) THEN
39.     WARN "收益可能来自更多参数/训练量，而非知识迁移"
40. RETURN best, Report
```

## 复杂度分析
- 训练：$\mathcal{O}(\text{Budget}\cdot(\text{前向}+\text{反向}))$，与普通训练同阶
- 额外成本：负对照需要重复训练一遍（成本 ×2），对齐类方法额外 $\mathcal{O}(n_S n_T)$（MMD）或 $\mathcal{O}(d^3)$（协方差求逆）
- 空间：每个候选模型需独立保存 checkpoint，$k$ 个策略即 $k$ 倍模型体积

## 实现要点
1. **第 0 步的象限判断比调参重要**：数据少 + 域差异大是最危险的一格，此处应当先做对齐或自监督，而不是硬微调。
2. **负对照（随机标签源）不可省**：它是唯一能区分「迁移了知识」与「只是多了训练」的实验设计。
3. **冻结用梯度掩码，不用「跳过前向」**：跳过会改变 BN 统计与 dropout 行为，导致训练/推理不一致。
4. **验证集口径必须全程固定**：迁移前后的划分、指标、早停规则必须完全一致，否则容易把调参收益误记为迁移收益。
5. **同时记录源域指标**：只看目标域会漏掉灾难性遗忘。
6. **成本也要入表**：训练时间、显存、推理延迟与准确率一起看，否则无法做工程决策。
