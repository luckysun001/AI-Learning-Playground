# 数学基础 & Python 编程

> 状态：🚧 进行中（3/4 已完成：矩阵与特征分解、概率与信息论、梯度与凸性）

本模块不是「算法」，而是后面所有模块的**前置工具**。它的作用是：当你在 Transformer 里看到 $QK^\top/\sqrt{d}$、在 LoRA 里看到 $\Delta W=BA$、在域适应里看到 $C^{-1/2}$ 时，知道这些符号背后在做什么，以及数值上会在哪里翻车。

## 规划覆盖的知识点

| # | 主题 | 状态 | 解决的问题 |
|---|---|---|---|
| 1 | 矩阵与特征分解 | ✅ | 谱分解 / SVD / 低秩近似 / 条件数，PCA 与 LoRA 的数学基础 |
| 2 | 概率与信息论 | ✅ | 分布、期望与方差、贝叶斯、交叉熵与 KL 散度 |
| 3 | 梯度与凸性 | ✅ | 方向导数、Jacobian / Hessian、链式法则、凸性判据、鞍点、收敛率 |
| 4 | Python 工程化 | 📅 | NumPy 向量化、类型标注、测试与可复现性 |

## 文档索引

| 文档 | 核心问题 | 关键结论 |
|---|---|---|
| [`linear-algebra-matrix-decomposition.md`](linear-algebra-matrix-decomposition.md) | 矩阵到底做了什么？什么时候特征分解不够用？ | 特征分解要求可对角化，SVD 永远存在；低秩误差有闭式解；$\kappa(X^\top X)=\kappa(X)^2$ 只在低精度下致命；主成分可信度由谱间隔 vs $\sqrt{d/n}$ 决定 |
| [`probability-and-bayes.md`](probability-and-bayes.md) | 先验到底从哪来？「平滑」「正则化」和贝叶斯是什么关系？ | 共轭更新与解析解逐点一致；后验均值 = 先验均值与 MLE 的加权平均；加性平滑就是 Dirichlet 先验的后验预测；最优收缩量 $\lambda^*=\sigma^2/\theta^2$ 与 $n$ 无关 |
| [`information-theory.md`](information-theory.md) | 训练 loss 到底在优化什么？为什么 loss 降不到 0？ | 交叉熵 = 熵 + KL，熵是数据固有、KL 才是模型代价；有限样本让交叉熵虚高 $(K-1)/2n$；标签平滑的最优损失 $=H(q^*)\ne0$；KL 两个方向给出定性不同的解 |
| [`gradient-and-convexity.md`](gradient-and-convexity.md) | 梯度、Jacobian、Hessian 各管什么？为什么「凸」这么重要？ | 梯度给方向、Hessian 给形状；方向导数最大值为 $\|\nabla f\|$；二阶条件在退化点不充分（$x^3$ 在 0 处）；高维驻点全正定的概率 $\approx2^{-n}$，鞍点才是主要障碍；梯度消失是 $(1/4)^L$ 的连乘 |
| [`optimization-dynamics.md`](optimization-dynamics.md) | 学习率能设多大？为什么病态问题训不动？ | 收敛因子精确为 $(\kappa-1)/(\kappa+1)$（实测误差 <0.2%）；上限 $2/L$ 是相变不是渐变；步数 $\approx\kappa\log(1/\varepsilon)$，$\kappa$ 翻 10 倍步数也翻 10 倍；动量把 $\kappa$ 换成 $\sqrt\kappa$；Newton 二次收敛但负曲率区会把步长放大成灾难；SGD 稳态方差 $\propto1/\lambda$ |

每篇遵循 [`../traditional-ml/_template.md`](../traditional-ml/_template.md) 六段模板。

## 学习路径建议

1. 先读 `linear-algebra-matrix-decomposition` 的 §1~§2，把「矩阵 = 线性变换」和「谱 = 结构」这两件事建立起来；
2. §4 的十条工程细节建议逐条对照代码验证，尤其是 §4.5（低秩 ≠ 数值小）与 §4.9（各向异性的两种成因）——这两条在后面 Transformer、RAG、微调的模块里会反复出现；
3. 再读 `information-theory` 的 §2.2（最大似然 = 最小交叉熵）：这一条把「模型训练」和「分数评估」接在同一根轴上，后面所有模块的 loss 都能挂上去；
4. 然后读 `probability-and-bayes` §2.3~§2.4：把「平滑」「正则化」「先验」认成同一件事，能省掉很多「调参玄学」；
5. 接着读 `gradient-and-convexity` §2.4~§2.6：凸性三判据、二阶条件的局限、高维鞍点——这三条决定了你对「训练卡住」的解释是否正确；
6. 最后读 `optimization-dynamics` §2.1~§2.2：把「学习率上限」从经验变成 $2/L$，再回头看任何一篇论文里的 lr 设置，都能估出它对应多大的曲率；
7. 后面读 PCA / 域适应 / LoRA 时回到第一篇 §2.3 与 §2.6，读蒸馏 / 标签平滑 / VAE 时回到第三篇 §2.4~§2.5。

## 实战代码

| 脚本 | 演示什么 | 零依赖 |
|---|---|---|
| [`matrix_decomposition_demo.py`](../../code/00-fundamentals/matrix_decomposition_demo.py) | SVD 几何、三类矩阵谱对比、幂迭代收敛、Eckart-Young、条件数与精度、LoRA 秩 | ✅ NumPy |
| [`pca_from_scratch.py`](../../code/00-fundamentals/pca_from_scratch.py) | 三条 PCA 路线、解释方差、标准化陷阱、主成分稳定性、白化与各向异性 | ✅ NumPy |
| [`information_theory_demo.py`](../../code/00-fundamentals/information_theory_demo.py) | 熵的上界、MLE 与交叉熵、有限样本偏差、温度与困惑度、标签平滑最优解、两个方向的 KL、log-sum-exp | ✅ NumPy |
| [`bayes_estimation_demo.py`](../../code/00-fundamentals/bayes_estimation_demo.py) | 共轭更新、先验强度、加性平滑、偏差-方差、蒙特卡洛收敛率、概率下溢 | ✅ NumPy |
| [`gradient_convexity_demo.py`](../../code/00-fundamentals/gradient_convexity_demo.py) | 数值微分步长扫描、方向导数与最速下降、Jacobian/Hessian 主曲率、凸性三判据、高维鞍点概率、梯度消失 | ✅ NumPy |
| [`optimization_dynamics_demo.py`](../../code/00-fundamentals/optimization_dynamics_demo.py) | 收敛率闭式解、临界步长 2/L、条件数与步数、动量、Newton 与阻尼线搜索、SGD 稳态噪声 | ✅ NumPy |

## 常见误区速查

- ❌ 「SVD 是特征分解的特例」→ 反过来：对称半正定矩阵的 SVD 才是特征分解的特例，一般矩阵只能用 SVD。
- ❌ 「特征值都是实数」→ 只有对称矩阵保证；旋转矩阵的特征值是 $e^{\pm i\theta}$。
- ❌ 「有 $n$ 个特征值就有 $n$ 个特征向量」→ 重根可能对应缺陷矩阵，Jordan 块只有 1 个。
- ❌ 「低秩就是数值小」→ 低秩是谱上只有少数非零值；元素量级 $10^{-2}$ 的稠密矩阵仍然满秩。
- ❌ 「永远不要用正规方程」→ float64 + $\kappa<10^8$ 时它和 `lstsq` 没区别；真正致命的是 float32 / bf16。
- ❌ 「Rayleigh 商收敛了就收敛了」→ 谱间隔小时它会骗人，必须看向量残差。
- ❌ 「PCA 前标准化总是更好」→ 会放大近似恒定的噪声维度，是否标准化取决于量纲是否有意义。
- ❌ 「主成分就是最重要的方向」→ 谱间隔小于采样噪声时，它只是抽签的结果。
- ❌ 「白化总能消除各向异性」→ 均值偏移它管不了；样本量不足时它还会制造假的各向异性。
- ❌ 「交叉熵能降到 0」→ 只有 one-hot 标签时下界才是 0；标签平滑后最优损失是 $H(q^*)$，$\varepsilon=0.1$ 时约 0.50。
- ❌ 「困惑度越低模型越好」→ 词表不同则下界 $\log K$ 不同，跨模型比较要用 bits/byte。
- ❌ 「温度和 top-p 是一回事」→ 温度改分布形状，top-p 改支撑集；截断后再归一化，熵的下降是不连续的。
- ❌ 「KL 是距离」→ 它不对称、不满足三角不等式；前向 KL 覆盖所有峰，反向 KL 只锁一个峰。
- ❌ 「先验无信息」→ 只要先验不是均匀的，它就有等效样本量；$\mathrm{Beta}(20,20)$ 等于已经看过 40 个样本。
- ❌ 「平滑系数用 1 就行」→ 词表 1000、4000 token 时最优 $k\approx0.02$，add-1 让困惑度劣化 71%。
- ❌ 「句子概率就是各词概率连乘」→ $p=0.01$ 时 162 个词就下溢成 0，只能用 log 域相加。
- ❌ 「梯度就是导数」→ 标量对向量是梯度（向量），向量对向量是 Jacobian（矩阵），别把形状搞混。
- ❌ 「数值梯度的步长越小越准」→ 误差是 U 形：前向最优 $h\approx2\sqrt{\epsilon}$，中心 $h\approx(6\epsilon)^{1/3}$；再小就被舍入误差吃掉。
- ❌ 「梯度为零 + Hessian 半正定 = 极小」→ $x^3$ 在 0 处 $f'=f''=0$ 却是拐点；二阶信息不足时要看更高阶。
- ❌ 「训练卡住是因为陷入局部极小」→ $n$ 维下随机驻点成为极小的概率 $\approx2^{-n}$；更可能是鞍点、病态或数据问题。
- ❌ 「用随机采样能验证凸性」→ 只能否证；$x^2y^2$ 的 Hessian 处处不定，随机线段只抓到 14%~24%，查谱才是一步到位。
- ❌ 「学习率是个经验值」→ 上限严格是 $2/L$；$=2/L$ 原地振荡，$>2/L$ 指数发散，这是相变不是渐变。
- ❌ 「动量靠惯性冲过窄谷」→ 它把条件数从 $\kappa$ 变成 $\sqrt{\kappa}$，这是可计算的谱变换。
- ❌ 「Newton 法总是更好」→ 二次收敛是真的，但每步 $O(n^3)$；且负曲率区 $H^{-1}g$ 会把步长放大成灾难（实测 $f$ 从 $-0.15$ 到 $+198$）。
- ❌ 「加阻尼就不用线搜索」→ 阻尼只保证方向下降，步长仍可能过大；$\lambda=0.1$ 时整步把 $f$ 从 $-0.15$ 推到 $+10.2$。
- ❌ 「减小学习率等于减小噪声」→ SGD 稳态方差 $\propto\sigma^2/2\lambda$，$\eta$ 在分子分母里约掉了；改噪声要改 batch size 或梯度噪声尺度。
