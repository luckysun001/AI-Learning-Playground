# 微调策略：冻结、差分学习率与逐层解冻

## 输入
- $\theta_0$：预训练参数，按层组织 $\{\theta^{(1)},\dots,\theta^{(L)}\}$
- $\mathcal{D}_T$：目标域训练集（规模 $n_T$）
- $K$：解冻的层数（从输出端往回数）
- $\gamma$：差分学习率的衰减因子（0.2~0.5）
- $\eta_{\text{head}}$：输出层学习率（1e-3 量级）
- $\lambda_{\text{SP}}$：L2-SP 正则强度（0 表示不用）
- $\text{unfreeze\_schedule}$：逐层解冻的时间表

## 输出
- $\theta$：微调后的参数
- 训练轨迹（每层梯度范数、源/目标验证集指标）

## 伪代码
```
1. // ---------- 冻结策略 ----------
2. FUNCTION freeze_policy(K):
3.     FOR l = 1 TO L:
4.         θ^(l).requires_grad = (l > L - K)      // 只解冻最后 K 层
5.     // BN 例外：要么整层 eval()，要么显式只更新 running stats
6.     IF 目标域数据充足 AND 域差异中等 THEN
7.         BN.running_stats.update = True          // BN 适配，常见有效技巧
8.     ELSE
9.         BN.eval()                               // 完全冻结
10.
11. // ---------- 差分学习率 ----------
12. FUNCTION lr_of_layer(l):
13.     RETURN η_head · γ^(L - l)                   // 越靠输出越大
14.
15. // ---------- 训练主循环 ----------
16. θ = θ_0；θ_ref = θ_0                           // θ_ref 用于 L2-SP
17. FOR epoch = 1 TO E_max:
18.     IF epoch IN unfreeze_schedule THEN          // 逐层解冻
19.         解冻下一层（从输出端向前推进一层）
20.     FOR batch IN shuffle(D_T):
21.         loss = CE(f_θ(batch.x), batch.y)
22.         IF λ_SP > 0 THEN
23.             loss += (λ_SP / 2) · ‖θ - θ_ref‖²    // 把参数拉回预训练值
24.         grads = backward(loss)
25.         FOR l = 1 TO L:
26.             IF NOT θ^(l).requires_grad THEN CONTINUE
27.             θ^(l) = θ^(l) - lr_of_layer(l) · grads[l]
28.         // 可选：全局梯度裁剪 ‖g‖ ≤ 1.0，抑制少样本下的尖峰
29.     记录 (target_val_loss, source_val_acc)       // 双指标早停
30. IF 连续 patience 轮 target_val_loss 未改善 THEN BREAK
31. RETURN 最优 checkpoint（不是最后一个 epoch）
```

## 复杂度分析
- 前向/反向：与全参微调**完全一样**（冻结不省前向计算，只省优化器状态与梯度存储）
- 显存：可训练参数为 $P_{\text{train}}$，优化器状态约 $16 P_{\text{train}}$；全参时为 $16P$
- 线性探针：$P_{\text{train}}$ 通常 < 1% 总参数，显存与时间都大幅下降

## 实现要点
1. **冻结不省前向计算**：想真正省时间要用「预计算冻结层特征并缓存」，但那会让数据增强失效——小数据下更推荐照常前向。
2. **BN 统计量是隐形开关**：只冻结 $\gamma,\beta$ 而让 running stats 更新，等价于让统计量偷偷适配新域。必须显式决策，不能让它随机发生。
3. **差分学习率的层号方向容易写反**：$\gamma^{L-l}$ 中 $l=L$（输出层）时指数为 0、学习率最大，这是正确的方向。
4. **微调 epoch 数是个位数**：3~5 轮足够，靠早停取最优；用最后 epoch 是常见失误。
5. **L2-SP 与权重衰减不等价**：前者拉向 $\theta_0$（预训练值），后者拉向 0。混用会互相抵消。
6. **逐层解冻的收益依赖任务**：ULMFiT 在文本分类上显著，但在域差异很小、数据充足时可能不如直接全参微调。
