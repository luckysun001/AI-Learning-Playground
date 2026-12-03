# 指令微调（Instruction Tuning / SFT）

## 1. 核心概念

预训练出来的是**续写器**：给它「今天天气」，它会接「真好，适合出去玩」。而用户想要的是**执行器**：给它「把这句话翻译成英文」，它应该翻译，而不是继续编造更多指令。

指令微调（SFT, Supervised Fine-Tuning）就是把「续写」变成「遵循指令」的那一步。它不改模型结构、不改目标函数（还是交叉熵），改的是**数据的分布和损失的统计范围**。

三个必须做对的工程点，做错了效果会差出十万八千里：

1. **数据格式**：把「指令 + 输入 + 回答」拼成模型认识的模板，用特殊 token 划清角色边界；
2. **损失掩码**：只在**回答**部分算 loss，prompt 部分不算；
3. **序列打包**：把多条短样本拼进定长序列，减少 padding 浪费。

## 2. 数学原理

### 2.1 目标：条件分布的偏移

预训练学的是 $p_\theta(x)$（任意文本的分布），SFT 学的是

$$p_\theta(y\mid x_{\text{inst}})$$

其中 $x_{\text{inst}}$ 是模板化后的指令前缀、$y$ 是回答。注意这**不是**一个新的目标函数，只是在长序列上把交叉熵的求和范围限定到 $y$ 的 token 上：

$$\mathcal{L}_{\text{SFT}}=-\sum_{t\in\text{resp}}\log p_\theta(y_t\mid x_{\text{inst}},y_{<t})$$

（$\text{resp}$ 是回答部分的 token 下标集合。）

### 2.2 为什么必须 mask 掉 prompt

如果对整段（含指令）算 loss，梯度会同时做两件事：

- 提高 $p(y\mid x_{\text{inst}})$ ——我们要的；
- 提高 $p(x_{\text{inst}})$ ——**模型在学习「怎么生成用户提问」**。

第二件事的危害是**指令跟随能力下降**：模型学到「指令也是该生成的内容」，于是在推理时容易自问自答、或把用户的问题复述一遍再回答。数据里指令与回答的比例越接近 1:1，这个副作用越强。

形式上，未 mask 的损失是

$$\mathcal{L}_{\text{full}}=-\sum_{t\in\text{inst}\cup\text{resp}}\log p_\theta(\cdot)$$

它与 $\mathcal{L}_{\text{SFT}}$ 相差一个 $\sum_{t\in\text{inst}}$ 项，这一项把模型往「复述指令」的方向推。**mask 的正确性是 SFT 实现里最容易出错、也最容易验证的地方**：检查第一个非 -100 的 label 位置是否正好是回答的第一个 token。

工程实现：把 prompt 段的 label 设为 `-100`（PyTorch 的 `CrossEntropyLoss(ignore_index=-100)` 会跳过），只保留回答段。

### 2.3 序列打包（Packing）

SFT 数据长度分布极不均匀（多数回答 < 200 token，少数 > 2000）。若按 batch 内最长 padding，利用率可能只有 30%~50%。

Packing 把多条样本首尾相接填满定长 $L$（如 4096），利用率接近 100%，**吞吐提升 2~3 倍**。代价是两个风险：

1. **跨样本注意力泄漏**：样本 A 的 token 能"看到"前一条样本 B 的内容，学到虚假关联。
2. **位置编码错位**：如果样本本应从位置 0 开始。

标准解法是**块对角注意力掩码**：打包后额外传一个 `position_ids`（每条样本从 0 重新计数）+ 一个 segment id 掩码，让注意力只在同一样本内生效。多数训练框架（Megatron、FlashAttention 的 varlen 接口）都支持 `cu_seqlens` 直接处理变长序列，无需 padding。

简化做法（不隔离注意力）在小模型上也能用，但要知道这是近似——如果发现模型会「串味」（回答里混入上一条样本的信息），就该上块对角掩码了。

### 2.4 数据质量 vs 数量

SFT 的规模效应很弱。LIMA（Zhou et al., 2023）用 **1000 条**精选数据就训出了很强的指令跟随模型，其结论是「**表层对齐假设**」：知识在预训练阶段已经学到了，SFT 主要是在教**格式和风格**（何时该回答、用什么语气、怎么组织）。

推论：

- 1000 条高质量 > 100 万条低质量；
- 数据的**多样性**（任务类型覆盖）比单条长度更重要；
- 逻辑/数学类任务例外——这类能力 SFT 能"激活"但学不深，需要过程监督或 RL。

### 2.5 下一步：从 SFT 到偏好对齐

SFT 只教「什么是好回答」的正例，学不会「A 比 B 好」。偏好对齐补上这一层。

**RLHF** 用奖励模型 + PPO，目标是

$$\max_\theta\ \mathbb{E}_{y\sim p_\theta}[r_\phi(x,y)]-\beta\,\mathrm{KL}\left(p_\theta\|p_{\text{ref}}\right)$$

KL 项防止模型为了拿高分而跑偏（reward hacking）。

**DPO** 把上式解析地化简掉了奖励模型，直接用一个分类式损失：

$$\mathcal{L}_{\text{DPO}}=-\log\sigma\left(\beta\log\frac{p_\theta(y_w\mid x)}{p_{\text{ref}}(y_w\mid x)}-\beta\log\frac{p_\theta(y_l\mid x)}{p_{\text{ref}}(y_l\mid x)}\right)$$

其中 $y_w$ / $y_l$ 是偏好对中的优/劣回答。直观理解：**提高优选回答相对参考模型的概率、压低劣选回答**，$\beta$ 控制偏离参考模型的程度。

本仓库不展开实现（需要真实模型与偏好数据），但要知道 SFT 是它的**前置**——DPO 在 SFT 模型上效果远好于在基座上直接做。

## 3. 伪代码实现

参见 [`pseudocode/pretrain-finetune/sft_masking.md`](../../pseudocode/pretrain-finetune/sft_masking.md)（模板拼接 → 定位回答起点 → label 掩码 → packing 与块对角掩码 → 只对回答计损）。

实战代码：[`code/04-pretrain-finetune/sft_loss_masking_demo.py`](../../code/04-pretrain-finetune/sft_loss_masking_demo.py) —— 用同一份指令数据训两个 tiny 模型（一个 mask、一个不 mask），对比它们在「新指令」上的回答质量与「复述指令」的倾向。

## 4. 关键细节与调优

- **特殊 token 要真的加进词表**：`<|im_start|>` 之类如果被切成多个普通 token，角色边界就模糊了。新增 token 后必须 `resize_token_embeddings` 并**冻结或小 lr 训练**新 embedding（随机初始化的新 token 直接大 lr 训会崩）。
- **EOS 一定要加在回答末尾**：否则模型学不会"该停了"，表现为无限生成。这是 SFT 最常见的低级错误。
- **模板要与推理时完全一致**：训练用 ChatML、推理用 Alpaca 格式，等于白训。把模板固化成一个函数，训练和推理共用。
- **多轮对话的掩码**：只对每一轮的 assistant 回复算 loss，所有 user 轮次和历史 assistant 轮次都 mask 掉（历史回复是上下文，不是要预测的目标）。
- **epoch 1~3 就够**：SFT 过拟合极快，第 2 个 epoch 后验证 loss 往往就开始升。数据少时甚至用 `max_steps` 而非 epoch 来控制。
- **lr 比预训练小 1~2 个量级**：全参 1e-5~2e-5，LoRA 1e-4~2e-4。
- **不要用 accuracy 评 SFT**：token 级准确率与回答质量几乎不相关。要用 LLM-as-judge 或人工小样本评测，同时监控通用能力退化。
- **数据要去重且防泄漏**：SFT 数据集之间高度重叠（都来自 Self-Instruct 衍生物），重复样本会让模型对特定表达过拟合。
- **长度分布要匹配推理场景**：训练集回答平均 150 token，就别指望推理时能稳定输出 2000 token 的长文（长度也是一种需要教的行为）。
- **拒绝样本（refusal）要成对出现**：只教"什么该答"会让模型过度拒答，需要少量"该拒答"的正例平衡。

## 5. 实战案例

- [`sft_loss_masking_demo.py`](../../code/04-pretrain-finetune/sft_loss_masking_demo.py)：
  - 构造 60 条「指令 → 回答」样本，模板为 `<INST>…</INST><RESP>…</RESP>`；
  - 训练 A（只在 `<RESP>` 上算 loss）与 B（全序列算 loss）；
  - 在 10 条**未见指令**上评估：A 的回答 token 命中率明显高于 B，且 B 有 30%+ 的概率直接复述指令；
  - 打印两者在 prompt 段的平均预测概率，B 的 prompt 概率被显著推高——这就是"学会生成提问"的量化证据。

## 6. 扩展阅读

- Wei et al., *Finetuned Language Models Are Zero-Shot Learners* (FLAN, 2021) — 指令微调的第一个大规模验证。
- Ouyang et al., *Training Language Models to Follow Instructions with Human Feedback* (InstructGPT, 2022) — SFT → RM → PPO 三段式。
- Zhou et al., *LIMA: Less Is More for Alignment* (2023) — 1000 条数据的表层对齐假设。
- Rafailov et al., *Direct Preference Optimization* (DPO, 2023) — 去掉奖励模型的偏好优化。
- Wang et al., *Self-Instruct: Aligning Language Models with Self-Generated Instructions* (2022) — 合成指令数据的起点。
