# 掩码语言模型预训练（MLM Pre-training）

## 输入
- $\mathcal{D}$：无标注语料，文档集合
- $V$：词表（含 `[MASK]`、`[PAD]`、`[CLS]`、`[SEP]`）
- $L$：序列长度
- $p_{\text{mask}}$：掩码比例（默认 0.15）
- $p_{\text{keep}}$：选中后保持原词的概率（0.10）
- $p_{\text{rand}}$：选中后替换为随机词的概率（0.10）

## 输出
- $\theta$：预训练后的编码器参数
- 训练日志：每步 loss（只统计被遮位置）、困惑度

## 伪代码
```
1. 初始化编码器 θ（Transformer encoder，双向注意力，无因果掩码）
2. FOR epoch FROM 1 TO max_epochs:
3.     FOR 每个 batch B = {x_1, ..., x_n}（每条已切分到长度 L、padding）:
4.         labels = 全 PAD 标记（-100）
5.
6.         // ---- 动态掩码：每个 epoch 重新采样位置 ----
7.         FOR 每条序列 x IN B:
8.             候选位置 = {i | x_i 不是特殊 token 且 x_i 不是 PAD}
9.             选中集合 M = 从候选中无放回采样 ⌈p_mask · |候选|⌉ 个下标
10.            FOR 每个位置 i IN M:
11.                labels[i] = x_i                    // 记住原词作为监督信号
12.                r = 均匀随机数 ∈ [0, 1)
13.                IF r < 0.8        THEN x[i] = [MASK]
14.                ELSE IF r < 0.9   THEN x[i] = 从 V 均匀采样的随机词
15.                ELSE                   x[i] 保持不变
16.
17.        // ---- 前向：双向编码，位置 i 能看到全序列（除自身被替换）----
18.        H = Encoder(Embedding(x) + PositionalEncoding)
19.        logits = H · W_vocabᵀ                       // (n, L, |V|)
20.
21.        // ---- 损失：只在被遮位置计算 ----
22.        loss = CrossEntropy(logits[labels ≠ -100], labels[labels ≠ -100])
23.
24.        θ = θ - η · ∇θ loss                          // AdamW + 线性 warmup + 线性衰减
25.        IF 需要记录 THEN
26.            ppl = exp(loss)                          // 只对被遮 token 平均后的困惑度
27.
28. RETURN θ
```

## 复杂度分析
- 时间复杂度：$\mathcal{O}(\text{epochs}\cdot|\mathcal{D}|\cdot L^2 d)$，其中 $d$ 为隐层维度；$L^2$ 来自双向自注意力
- 空间复杂度：$\mathcal{O}(L^2 + Ld)$ 单条序列；训练时随 batch 与层数线性增长（激活可用梯度检查点降至 $\mathcal{O}(\sqrt{L})$ 量级）
- 监督效率：每序列仅 $0.15L$ 个监督信号，是 CLM（$L$ 个）的 15%

## 实现要点
1. **候选位置必须排除特殊 token**：遮住 `[CLS]` / `[SEP]` 会破坏序列结构，且这些 token 的"正确预测"毫无信息量。
2. **80/10/10 的目的**：10% 随机替换迫使模型不信任输入，10% 保持原词缓解「只有见到 `[MASK]` 才预测」的预训练-微调不一致。
3. **labels 的默认值要与框架对齐**：PyTorch 用 `-100` 作为 `ignore_index`，用 0 会把 padding 当成"预测 `[PAD]`"参与训练。
4. **动态掩码优于静态掩码**：每 epoch 重采样位置，等效于数据增强；静态掩码训练多轮后模型会记住固定的填空模式。
5. **无法生成连贯长文本**：MLM 的条件独立假设使被遮位置之间互不建模，这是结构性限制，不是训练不足。
