# 正则化训练循环（Dropout / L2 / 早停）

## 输入
- 训练集 (X_train, y_train)，验证集 (X_val, y_val)
- 保留概率 p（dropout），衰减系数 λ（L2），耐心值 patience
- epochs，batch_size，η

## 输出
- 训练好的参数
- 训练曲线（train/val loss）
- best_epoch（验证损失最小的轮次）

## 伪代码
1. best_val = ∞；best_params = 当前参数；wait = 0
2. FOR epoch = 1 TO epochs:
3.     SHUFFLE(训练集)
4.     FOR 每个 batch (xb, yb):
5.         # 训练前向：dropout 打开，按 1/p 缩放
6.         mask_l ~ Bernoulli(p) 对每个隐层激活
7.         a_l = ReLU(z_l) * mask_l / p
8.         loss, dlogits = SOFTMAX_CE(f(a_L), yb)
9.         loss += λ/2 · Σ‖W‖²          # L2（注意只加权重，不加 bias）
10.         grads = BPTT_OR_BACKPROP(loss)   # dropout 的 mask 参与反向（被置零处梯度也置零）
11.         grads = CLIP(grads)
12.         θ = OPTIMIZER_STEP(θ, grads)
13.     # 每轮末在验证集上评估：dropout 关闭
14.     val = EVALUATE(θ, X_val, y_val, training=False)
15.     IF val < best_val THEN best_val = val；best_params = θ；wait = 0
16.     ELSE wait += 1
17.     IF wait >= patience THEN BREAK        # 早停
18. RETURN best_params, history, best_epoch

## 复杂度分析
- 时间：O(epochs · 训练集大小)，早停可剪掉后段无效轮次
- 空间：存 best_params 一份副本（模型大小），换来回滚能力

## 说明
- dropout 训练时缩放 1/p（inverted dropout），推理时不做任何缩放，保证期望一致；
- 推理阶段必须显式关闭 dropout，否则预测随机；
- 早停要回滚到 best_params，而不是直接停在最后一轮；
- 正则强度调参方向：train 与 val 都低 → 欠拟合，降正则；train 低 val 高 → 过拟合，加正则/加数据。
