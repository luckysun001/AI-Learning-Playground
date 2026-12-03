# 全参数微调（Full Fine-tuning）

## 1. 核心概念

全参数微调就是：拿预训练权重当初始化，**把所有权重都放开训练**，在下游数据上继续优化。

它和「从头训练」只差一个初始化，但效果天差地别，原因是预训练权重已经落在了一个**好的盆地**里（loss landscape 上低而平的区域），微调只是在这个盆地内部微调位置，不需要重新找。

三条经验规律：

1. **学习率要比预训练小 1~2 个数量级**（预训练 1e-4 ~ 3e-4，微调 1e-5 ~ 2e-5）。用预训练的学习率会把权重打飞，前几百步 loss 先暴涨。
2. **epoch 数很少**：1~3 个 epoch 通常就够，超过 5 个基本必然过拟合。SFT 场景甚至常见「1 epoch + 早停」。
3. **灾难性遗忘真实存在**：在下游任务上训久了，通用能力会退化——这就是为什么需要 PEFT、数据回放或分层学习率。

## 2. 数学原理

### 2.1 目标

$$\theta^\star=\arg\min_\theta\ \mathbb{E}_{(x,y)\sim\mathcal{D}_{\text{task}}}\left[\mathcal{L}\left(f_\theta(x),y\right)\right]+\lambda\Omega(\theta-\theta_0)$$

$\Omega$ 是可选的**锚定项**：$\Omega=\|\theta-\theta_0\|^2$ 就是 L2-SP（L2 正则化到预训练权重，防止跑太远）。$\lambda=0$ 时就是标准全参微调。

### 2.2 灾难性遗忘为什么会发生

微调梯度只由任务数据决定，它不包含「保持通用能力」的任何约束。参数更新的方向与任务损失下降最快的方向一致，而这个方向几乎必然破坏预训练学到的其他特征。

可以把它看成**在多任务空间里的一步投影**：任务 A 的最优解与任务 B 的最优解不同，交替优化时参数会来回拉扯（continual learning 里的稳定性-可塑性困境）。

度量方式：在微调前后各跑一次通用基准（如 MMLU 子集、通用困惑度），记退化幅度

$$\Delta_{\text{forget}}=\text{Score}_{\text{pre}}-\text{Score}_{\text{post}}$$

经验值：小数据集（几千条）微调 3 epoch，通用能力退化 2~8 个点；同数据做 LoRA 通常只退化 0~3 个点（可训练参数少 → 扰动小，是 PEFT 的隐性好处）。

### 2.3 显存构成：为什么全参微调这么贵

训练（而非推理）的显存由五部分组成，按参数量 $N$ 计：

| 项目 | 精度 | 每参数字节 |
|---|---|---|
| 权重（bf16） | 2B | 2 |
| 梯度（bf16） | 2B | 2 |
| Adam 一阶动量 $m$ | fp32 | 4 |
| Adam 二阶动量 $v$ | fp32 | 4 |
| fp32 master 权重（混合精度必需） | fp32 | 4 |
| **小计** | | **16 B/param** |

$$M_{\text{opt}}\approx 16N\ \text{bytes}$$

7B 模型：$16\times7\times10^9\approx112$ GB，**这还只是优化器状态，没算激活值**。激活值随 batch × 序列长度线性增长，长上下文时往往是主要开销（可用梯度检查点把激活压到 $O(\sqrt{L})$ 量级，代价是 30% 左右的重算时间）。

对照：同一模型**推理**只要 14 GB（bf16 权重）。这就是 PEFT 出现的最直接动因——不是效果问题，是显存问题。

### 2.4 分层学习率（discriminative fine-tuning）

不同层对任务的敏感度不同：底层学的是词法/句法这类通用特征，不该大改；顶层靠近输出，最该适配任务。ULMFiT 提出的做法是**逐层衰减**：

$$\eta_l=\eta_{L}\cdot\gamma^{\,L-l},\qquad \gamma\approx0.8\sim0.95$$

（$L$ 为总层数，$l$ 从 0 开始。）这样底层只做微调、顶层大幅调整，既快又稳。工程实现上等价于给每个参数组设不同 lr，优化器支持 `param_groups` 就能做。

## 3. 伪代码实现

参见 [`pseudocode/pretrain-finetune/full_finetune.md`](../../pseudocode/pretrain-finetune/full_finetune.md)（分层 lr → 混合精度训练 → 梯度裁剪 → 早停与遗忘评估）。

实战代码：[`code/04-pretrain-finetune/lora_from_scratch.py`](../../code/04-pretrain-finetune/lora_from_scratch.py) 里提供了**全参微调 vs LoRA 的对照组**，用同一个 NumPy 小模型、同一份数据，对比两者的可训练参数量、最终效果与「对原始权重的扰动范数」——后者正是遗忘程度的代理指标。

## 4. 关键细节与调优

- **混合精度用 bf16 而不是 fp16**：fp16 动态范围窄（max 65504），大模型梯度容易溢出需要 loss scaling；bf16 指数位与 fp32 相同，几乎不用调，是当前默认。
- **梯度裁剪必须开**：`max_norm=1.0`。微调早期偶发的尖峰梯度会把权重打坏，裁剪是最便宜的保险。
- **warmup 占比 3%~10%**：微调步数少，warmup 太长会浪费大量更新；太短则前几步不稳。
- **weight decay 只作用于线性层权重**：LayerNorm 的 `weight/bias`、所有 `bias` 都设为 0。
- **别冻结 embedding 又给它 weight decay**：embedding 通常是稀疏更新的，decay 会把它整体往 0 拉。
- **数据量决定策略**：<1 万条 → 优先 PEFT；10 万~100 万 → 全参微调可行但要监控遗忘；>100 万且分布差异大 → 全参微调才明显优于 PEFT。
- **多任务混合微调时要注意任务采样比例**：按样本数自然混合会让大任务淹没小任务，通常按 $\sqrt{n_i}$ 或固定步数配比。
- **保存 checkpoint 要含 optimizer state 吗**：断点续训需要，纯交付不需要（能省 2/3 空间）。

## 5. 实战案例

- [`lora_from_scratch.py`](../../code/04-pretrain-finetune/lora_from_scratch.py)：同一个 2 层 MLP、同一份回归/分类数据，
  - 全参微调：可训练参数 100%，训练后 $\|\theta-\theta_0\|_F$ 显著；
  - LoRA（r=2）：可训练参数 ~4%，$\|\theta-\theta_0\|_F$ 小一个量级，但任务指标几乎持平。
- [`sft_loss_masking_demo.py`](../../code/04-pretrain-finetune/sft_loss_masking_demo.py)：微调时的 loss 计算范围（是否 mask 掉 prompt）对指令跟随能力的影响。

## 6. 扩展阅读

- Howard & Ruder, *Universal Language Model Fine-tuning for Text Classification* (ULMFiT, 2018) — 分层学习率与逐步解冻的出处。
- Kirkpatrick et al., *Overcoming Catastrophic Forgetting in Neural Networks* (EWC, 2017) — 遗忘问题的经典分析。
- Xuhong et al., *Explicit Inductive Bias for Transfer Learning with Convolutional Networks* (L2-SP, 2018) — 向预训练权重做 L2 锚定。
- Micikevicius et al., *Mixed Precision Training* (2017) — fp32 master weights 与 loss scaling 的原理。
- Dettmers et al., *QLoRA* (2023) 第 3 节 — 对「全参微调显存构成」的清晰拆解。
