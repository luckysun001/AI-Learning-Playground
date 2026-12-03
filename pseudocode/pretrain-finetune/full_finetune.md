# 全参数微调（Full Fine-tuning）

## 输入
- $\theta_0$：预训练权重
- $\mathcal{D}_{\text{task}}$：下游任务数据
- $\eta_{\text{top}}$：顶层学习率（默认 $2\times10^{-5}$）
- $\gamma$：分层衰减因子（默认 0.9）
- $\lambda_{\text{wd}}$：权重衰减（默认 0.01）
- $K$：早停耐心（默认 2 个 epoch）
- $\lambda_{\text{sp}}$：L2-SP 锚定强度（0 = 关闭）

## 输出
- $\theta^\star$：微调后的权重
- $\Delta_{\text{forget}}$：通用能力退化幅度

## 伪代码
```
1. θ ← θ0                                     // 全部参数 requires_grad = True
2. 记录 Score_pre = 在通用基准上的得分
3.
4. // ---- 分层学习率：底层小、顶层大 ----
5. FOR 第 l 层 IN [0, L):
6.     η_l = η_top · γ^(L - l)
7.     加入参数组 (θ 的第 l 层, lr = η_l, weight_decay = λ_wd)
8. 对 LayerNorm 与所有 bias：weight_decay = 0
9.
10. best_score = -∞，patience_counter = 0
11. FOR epoch FROM 1 TO max_epochs:
12.     FOR 每个 batch (x, y) IN D_task:
13.         // 混合精度：bf16 前向/反向，fp32 master 权重更新
14.         with autocast(dtype=bf16):
15.             loss = CrossEntropy(f_θ(x), y)
16.             IF λ_sp > 0 THEN
17.                 loss = loss + λ_sp · ‖θ - θ0‖²        // L2-SP 锚定
18.
19.         g = ∇θ loss
20.         g = clip_global_norm(g, max_norm=1.0)          // 防止尖峰打坏权重
21.         按参数组用各自的 η_l 更新 θ（AdamW）
22.
23.     Score_val = 在验证集上的得分
24.     IF Score_val > best_score THEN
25.         best_score = Score_val；保存 checkpoint；patience_counter = 0
26.     ELSE
27.         patience_counter += 1
28.         IF patience_counter ≥ K THEN BREAK
29.
30. θ* ← 最优 checkpoint
31. Score_post = 在通用基准上的得分
32. Δ_forget = Score_pre - Score_post
33.
34. RETURN θ*, Δ_forget
```

## 复杂度分析
- 时间：$\mathcal{O}(\text{epochs}\cdot|\mathcal{D}|\cdot N)$，$N$ 为参数量
- 显存：$\approx 16N$ 字节（bf16 权重 2 + bf16 梯度 2 + fp32 动量 4 + fp32 方差 4 + fp32 master 4）+ 激活值
  - 7B 模型约 112 GB（不含激活），单卡不可行 → 需 ZeRO / FSDP 分片
- 对比推理：仅 $2N$ 字节（14 GB），差 8 倍

## 实现要点
1. **学习率必须比预训练小 1~2 个量级**：用预训练 lr 会把权重打飞，前几百步 loss 先暴涨。
2. **$\gamma$ 取 0.8~0.95**：$\gamma=1$ 退化为统一 lr；过小则底层几乎冻死，失去全参微调的意义。
3. **bf16 优先于 fp16**：fp16 动态范围窄，需 loss scaling；bf16 与 fp32 同指数范围，几乎免调。
4. **必须监控 $\Delta_{\text{forget}}$**：只看任务指标会错过通用能力退化，这是全参微调最大的隐性代价。
5. **数据量 <1 万条时优先 PEFT**：全参微调在小数据上既容易过拟合，遗忘也更严重。
