# 概率与信息论：熵、交叉熵与 KL 散度

## 1. 核心概念

信息论里只有一个原始量：**惊讶度**（surprisal）。事件 $x$ 以概率 $p(x)$ 发生，那么它带来的惊讶度定义为

$$I(x)=-\log p(x).$$

概率 1 的事件惊讶度为 0，概率 $10^{-3}$ 的事件惊讶度是 6.9 nat（即 10 bit）——很意外。这不是比喻，而是**编码长度**：香农的信源编码定理说，用最优码本传输服从 $p$ 的数据，每个符号平均需要 $H(p)$ nat，一个都少不了。

在这个前提下，三个量都变得很具体：

| 量 | 公式 | 用一句话说 |
|---|---|---|
| 熵 $H(p)$ | $-\sum_k p_k\log p_k$ | 数据本身有多大不确定性 = 最优码长 = 交叉熵的下界 |
| 交叉熵 $H(p,q)$ | $-\sum_k p_k\log q_k$ | 用 $q$ 的码本去编 $p$ 的数据，平均码长 |
| KL 散度 $D(p\Vert q)$ | $\sum_k p_k\log\frac{p_k}{q_k}$ | 用错码本多付的那部分，$=H(p,q)-H(p)$ |

一句话：**交叉熵 = 熵 + KL**。熵是数据固有的、模型再强也降不下去的部分；KL 才是模型「不对」的代价。这也解释了为什么训练损失永远大于 0——它不是模型在犯错，而是数据本身有不确定性。

这三个量就是深度学习损失函数的全部语言：

- 分类的 `cross_entropy` 就是 $H(p,q)$，$p$ 是标签；
- 语言模型的 `loss` 就是每个 token 的平均 NLL，也就是经验交叉熵；
- 困惑度 $\text{ppl}=e^{H}$ 是把熵换回「等效候选词个数」的单位；
- VAE 的 ELBO 里的 KL 项衡量后验偏离先验多少；
- 蒸馏、对比学习、互信息最大化、标签平滑——全都是在这三个量上做加减法。

所以这一篇的立场是：**看到任何损失函数，先把它翻译成「熵 + KL」，再看它在惩罚什么。**

## 2. 数学原理

### 2.1 熵的性质与 Gibbs 不等式

离散分布 $p\in\Delta^{K-1}$ 的熵满足 $0\le H(p)\le\log K$：下界在确定性分布取到，上界在均匀分布取到。上界由 Jensen 不等式给出（$\log$ 是凹函数）：

$$H(p)=-\sum p_k\log p_k=\sum p_k\log\frac{1}{p_k}\le\log\sum p_k\cdot\frac{1}{p_k}=\log K.$$

同样的技巧直接给出 **KL 非负**（Gibbs 不等式）：

$$-D(p\Vert q)=\sum_k p_k\log\frac{q_k}{p_k}\le\log\sum_k p_k\frac{q_k}{p_k}=\log 1=0.$$

等号成立当且仅当 $p=q$。这条不等式是整套「最大似然估计」的地基：既然 $H(p,q)\ge H(p)$ 恒成立，那么最小化交叉熵就是在把 $H(p,q)$ 往它的下界 $H(p)$ 压。

> 实测（`information_theory_demo.py` 的 [A] 段）：$K=2,4,8,16,256,65536$ 时 $H(\text{uniform})$ 与 $\log K$ 的差都在浮点精度内为 0；$H(p,q)-H(p)-D(p\Vert q)$ 的最大残差也是 0——恒等式不是近似。

### 2.2 最大似然就是最小交叉熵

这是整个监督学习最重要的一次等价变换。设数据集 $\{x_i\}_{i=1}^n$，经验分布 $\hat p=\frac1n\sum_i\delta_{x_i}$，模型 $q_\theta$。

$$\arg\min_\theta H(\hat p,q_\theta)=\arg\min_\theta\left[-\sum_k \hat p_k\log q_\theta(k)\right]=\arg\min_\theta\left[-\frac1n\sum_{i=1}^n\log q_\theta(x_i)\right].$$

右边正是负对数似然。所以**训练时打印的那个 loss，就是经验交叉熵**；batch 里的 one-hot 标签，就是 $\hat p$ 的一次抽样。

但这个等价有个代价：$\hat p$ 是从有限样本估出来的，它自己就带误差。设 $K$ 为类别数，经典结果（Miller-Madow 修正）给出

$$\mathbb{E}\big[D(\hat p\Vert p)\big]=\frac{K-1}{2n}+O(n^{-2}).$$

推导只要两步：插件熵 $\hat H=-\sum\hat p\log\hat p$ 是有偏的，$\mathbb{E}[\hat H]=H-\frac{K-1}{2n}$；而 $\mathbb{E}[\sum_k\hat p_k\log p_k]=\sum_k p_k\log p_k=-H$。两式相减，$-H$ 全部抵消，只剩 $\frac{K-1}{2n}$。

> 实测（[B] 段，$K=8$，2000 次重复）：$n=10$ 时 $\mathbb{E}[D]=3.62\times10^{-1}$（理论 $3.5\times10^{-1}$），$n=10000$ 时 $3.57\times10^{-4}$（理论 $3.5\times10^{-4}$），比值落在 1.006~1.034。

这条结论在工程上有直接后果：**类别数 $K$ 越大、验证集越小，验证集交叉熵就越是天然偏高**。词表 5 万的 LM 在 1 万 token 的验证集上，光这个偏差就有 $\frac{5\times10^4}{2\times10^4}\approx2.5$ nat。拿它和训练集 loss 直接相减来「判断过拟合」，会把估计偏差算成过拟合。

### 2.3 温度缩放与困惑度

给定 logits $z$，温度 $T>0$ 下的分布是 $q_T=\mathrm{softmax}(z/T)$。它的性质全部来自一个事实：**除以 $T$ 只改变 logit 之间的相对差距，不改变它们的顺序**。于是

- $\arg\max_k q_T(k)$ 与 $T$ 无关——这就是「温度不影响 accuracy」的原因；
- $T\to0$ 时差距被放大到无穷，$q_T\to$ one-hot，$H\to0$，$\text{ppl}\to1$；
- $T\to\infty$ 时差距被压平，$q_T\to$ 均匀，$H\to\log K$，$\text{ppl}\to K$。

困惑度的定义是 $\text{ppl}=e^{H}$，其中 $H$ 是每 token 的平均交叉熵。它的意义是「模型平均在每个位置犹豫于多少个候选」：$\text{ppl}=20$ 就是平均在 20 个词之间拿不准。

> 实测（[C] 段，$K=8$，logits 跨度 6）：$T=0.1$ 时 $p_{\max}=1.0000$、$\text{ppl}=1.0000$；$T=1$ 时 $H=0.7826$、$\text{ppl}=2.1871$；$T=200$ 时 $H=2.079403$（$\ln 8=2.079442$）、$\text{ppl}=7.9997$。整张表 argmax 恒为 0。

注意 $H$ 和 $\text{ppl}$ 是同一个量的两种单位，但**换算不是线性的**：$H$ 翻倍，ppl 是平方。所以在论文里比较困惑度时，「降低 1 个点」在不同量级下含金量完全不同。

### 2.4 标签平滑的最优解

标签平滑把 one-hot 目标换成 $t_k=(1-\varepsilon)\mathbb{1}\{k=y\}+\varepsilon/K$，损失变成

$$L(q)=-\sum_k t_k\log q_k=(1-\varepsilon)\big(-\log q_y\big)+\frac{\varepsilon}{K}\sum_k\big(-\log q_k\big).$$

对 $q$ 在单纯形上求导置零（或用 Lagrange 乘子），最优解是 $q^*=t$ 本身：

$$q^*_y=1-\varepsilon+\frac{\varepsilon}{K},\qquad q^*_k=\frac{\varepsilon}{K}\ (k\ne y).$$

代回去得到最优损失

$$L^*=H(q^*)=-(1-\varepsilon+\tfrac{\varepsilon}{K})\log(1-\varepsilon+\tfrac{\varepsilon}{K})-\varepsilon\log\tfrac{\varepsilon}{K}.$$

这个结论有两个很少被讲清楚但很实用的推论：

1. **模型置信度被硬性封顶**在 $1-\varepsilon+\varepsilon/K$。要突破它，需要 logit gap 超过 $\log\frac{1-\varepsilon+\varepsilon/K}{\varepsilon/K}$，$\varepsilon=0.1,K=10$ 时是 4.51。梯度会在这个 gap 附近变成零——这就是标签平滑「防止过度自信」的确切机制。
2. **最优损失不是 0**。$\varepsilon=0.1,K=10$ 时 $L^*=0.5003$。所以看到 loss 卡在 0.5 附近不再下降，第一件要确认的事是「是不是开了标签平滑」，而不是「模型容量不够」。

> 实测（[D] 段）：从全零 logits 做梯度下降（梯度恰好是 $q-t$，因此是精确的不动点迭代），400 步后与解析 $q^*$ 的最大偏差 $1.11\times10^{-16}$；最优损失 $0.500288$，与 $H(q^*)$ 逐位相同，而均匀分布时损失是 $2.3026$。沿固定方向放大 logit，平滑损失在 scale$=4.06$ 触底后回升到 8.0（scale$=80$），未平滑损失则单调降到 0。

### 2.5 KL 的两个方向

$D(p\Vert q)\ne D(q\Vert p)$，而且两个方向给出的最优解在定性上完全不同。这一点在变分推断里是决定性的。

$$\min_q D(p\Vert q)=\mathbb{E}_p[\log p-\log q]\quad\Longrightarrow\quad \text{$p$ 有密度的地方 $q$ 必须有密度}.$$

因为 $p$ 权重在期望外面：$p$ 大的区域如果 $q$ 很小，$\log q\to-\infty$ 会被狠狠惩罚；反过来 $q$ 覆盖了 $p$ 没有的地方不受罚。这叫 **mass-covering**。

$$\min_q D(q\Vert p)=\mathbb{E}_q[\log q-\log p]\quad\Longrightarrow\quad \text{$q$ 有密度的地方 $p$ 必须有密度}.$$

现在权重在 $q$ 上：$q$ 放到 $p$ 的「空档」会被惩罚，所以它宁愿缩到一个峰里。这叫 **mode-seeking**。

> 实测（[E] 段）：目标 $p=0.5\,\mathcal N(-2,0.5^2)+0.5\,\mathcal N(2,0.5^2)$，用单个高斯去拟合。
> - 前向 $D(p\Vert q)$：$\mu=0.00$、$\sigma=2.07$、$D=0.7236$——正好是矩匹配（$\sigma^2=0.25+4=4.25$），均值落在两峰正中间，而那里 $p$ 的密度几乎是 0；
> - 反向 $D(q\Vert p)$：$\mu=-2.00$、$\sigma=0.50$、$D=0.6931$——恰好等于 $\ln2$，即「完全放弃另一个峰」的理论代价。

VAE 和变分推断最小化的是 $D(q_\phi\Vert p)$（反向），所以后验容易「塌」到单个模式；这个现象不是训练不充分，而是目标函数本身的选择。

### 2.6 log-sum-exp：为什么必须先减最大值

$\mathrm{softmax}(z)_k=e^{z_k}/\sum_j e^{z_j}$ 在 $z_k>709.8$ 时 $e^{z_k}$ 溢出成 `inf`，接着 `inf/inf` 得到 `nan`。这跟 logit 的绝对大小有关，而绝对大小是没有意义的（softmax 对整体平移不变）。所以标准做法是先把最大值减掉：

$$\mathrm{logsumexp}(z)=m+\log\sum_j e^{z_j-m},\qquad m=\max_j z_j.$$

减完之后所有指数都 $\le0$，最大的那项恰好是 $e^0=1$，和不会溢出，也不会全部下溢成 0。

> 实测（[F] 段）：$z=[1000,1001,999]$，朴素实现 $e^{z_{\max}}$ 上溢成 `inf`，概率算出 `[nan,nan,nan]`；减最大值后得到 `[0.2447,0.6652,0.0900]`，与解析值一致。

### 2.7 互信息

互信息衡量两个变量共享多少信息：

$$I(X;Y)=H(X)+H(Y)-H(X,Y)=D\big(p(x,y)\Vert p(x)p(y)\big).$$

它等于联合分布与「独立假设」之间的 KL，所以 $I=0$ 当且仅当独立。工程上常用来做特征筛选、表示解耦、对比学习的下界（InfoNCE 就是 $I$ 的一个变分下界）。

但要注意：**有限的离散样本上，互信息的插件估计同样有 $(K_X-1)(K_Y-1)/(2n)$ 的正偏差**——机制与 §2.2 完全一样。所以「互信息大的特征」在小样本上很可能是噪声，这也是为什么做 MI 特征选择时要做置换检验。

## 3. 伪代码实现

- 熵 / 交叉熵 / KL / 温度 / 标签平滑 / log-sum-exp / 两个方向的 KL → [`pseudocode/fundamentals/information-theory.md`](../../pseudocode/fundamentals/information-theory.md)

伪代码里刻意标出了三个「不要」：不要先 `softmax` 再 `log`（小概率下溢成 0）、不要 `exp` 总 NLL（几百个 token 就溢出）、不要把 KL 当距离用（它不对称、不满足三角不等式）。

## 4. 关键细节与调优

### 4.1 训练 loss 就是经验交叉熵，别把它当「模型质量」

$H(\hat p,q)=H(\hat p)+D(\hat p\Vert q)$。第一项由数据决定，第二项才是模型。所以：

- 不同数据集上的 loss 不能直接比，因为 $H(\hat p)$ 不同；
- 不同词表上的困惑度不能直接比，因为 $K$ 不同（下界 $\log K$ 不同）。要比就用 bits/byte，它把词表差异归一化掉了。

### 4.2 困惑度必须「先平均再 exp」

$\text{ppl}=\exp(\frac1T\sum_t\text{NLL}_t)$，不是 $\exp(\sum_t\text{NLL}_t)$。后者在 200 个 token、每 token 4.6 nat 时是 $e^{921}$，直接 `inf`。这是新手最常犯的一个错，而它不会报错，只会让日志里出现一个 `inf`。

### 4.3 标签平滑的真实副作用

除了封顶置信度，它还会让**模型输出的概率不再可解释为「正确率」**：训练过的模型在分布内数据的平均置信度会系统性低于 accuracy，做阈值决策时要把这个偏移算进去。另外，如果下游要用 logits 做蒸馏，平滑过的教师会给出更软的分布，学生不一定更好——这是一个真实的经验分歧点，不能一概而论。

### 4.4 温度是用来「校准」的，不是用来「提升」的

温度缩放（$\beta$、$T$ 或在 logits 上乘一个标量）在验证集上拟合，能显著降低 NLL 和 ECE，但对 accuracy **完全无效**——因为 argmax 不变。如果某项工作报告「温度调优提升了 1 个点」，那 1 个点一定不是来自温度，要么是集成、要么是别的改动混进去了。

### 4.5 top-k / top-p 采样与温度是两件事

温度改的是分布形状，top-k/top-p 改的是**支撑集**（把一部分概率直接截成 0）。两者都会降低熵，但截断后再归一化，熵的下降不是连续的：$p$ 稍微变一点，可能就有一个词被踢出候选集。所以把温度调到 0.7 再叠加 top-p=0.9，实际效果往往比两个参数单独看起来更「保守」。

### 4.6 KL 的方向决定解的形状，这不是调参能修的

§2.5 的实测说明了：用单高斯拟合双峰，前向 KL 给 $\sigma=2.07$（覆盖），反向 KL 给 $\sigma=0.50$（塌陷）。如果你在 VAE 里发现后验塌了，换初始化、加容量、调学习率都不会改变这个定性结论——只能换目标（比如 $\beta$-VAE 的 free bits、或者改用前向 KL 的变体）。

### 4.7 「交叉熵不能小于熵」有一个例外

当 $p$ 是 one-hot（单标签分类）时，$H(p)=0$，此时交叉熵的下界是 0，所以 loss 确实可以到 0。但只要标签被平滑过，$H(t)>0$，下界就抬起来了（§2.4）。所以「这个任务的 loss 理论上能到多少」要按标签的实际分布算，不能默认 0。

### 4.8 熵的单位会差 1.44 倍

自然对数 → nat，$\text{ppl}=e^H$；以 2 为底 → bit，$\text{ppl}=2^H$。同一份分布，用 nat 算出的 $H=4.6$，用 bit 算是 $6.6$。混用不会报错，只会让「困惑度 100」变成「困惑度 147」。看论文时先确认底数。

### 4.9 数值稳定要一路做到最后

`log_softmax` 用 `z - logsumexp(z)` 算；算 KL 时用 `exp(logp - logq)` 而不是 `p/q`；算序列概率时全部换成 log 相加。这三条是同一个理由：**概率域只能承载 $10^{\pm308}$ 的范围，而这远远不够**。

## 5. 实战案例

两个脚本，纯 NumPy、零 API Key、合计约 2 秒。

| 脚本 | 演示什么 | 关键数字 |
|---|---|---|
| [`information_theory_demo.py`](../../code/00-fundamentals/information_theory_demo.py) | 熵的上界 / MLE 与交叉熵 / 有限样本偏差 / 温度与困惑度 / 标签平滑最优解 / 两个方向的 KL / log-sum-exp | 标签平滑最优损失 $0.5003$（非 0）；反向 KL 拟合双峰得 $\sigma=0.50$、$D=\ln2$ |
| [`bayes_estimation_demo.py`](../../code/00-fundamentals/bayes_estimation_demo.py) | 共轭更新 / 先验强度 / 加性平滑 / 偏差-方差 / 蒙特卡洛 / 下溢 | 词表 1000 时最优 $k\approx0.02$，默认 add-1 让困惑度劣化 71% |

跑法：

```bash
python code/00-fundamentals/information_theory_demo.py   # 约 0.5 秒
python code/00-fundamentals/bayes_estimation_demo.py     # 约 1.5 秒
```

两个脚本都是「先打印结论、再打印数字」，每个数字都能在代码里找到对应的那行计算。

## 6. 扩展阅读

- Cover & Thomas,《Elements of Information Theory》：标准教材，第 2 章（熵、相对熵、互信息）与第 11 章（信息论与统计）直接对应本篇；
- MacKay,《Information Theory, Inference, and Learning Algorithms》：免费电子版，把信息论和贝叶斯推断放在一起讲，第 1~2 章值得反复读；
- Kullback & Leibler (1951), *On Information and Sufficiency*：KL 散度的原始论文；
- Miller (1955) / Madow (1965)：插件熵估计的偏差修正，本篇 §2.2 那个 $(K-1)/2n$ 的来源；
- Szegedy et al. (2016), *Rethinking the Inception Architecture*：标签平滑在深度网络里的引入，注意论文里的理由（防止过度自信）与后来的实证结论有出入；
- Müller, Kornblith & Hinton (2019), *When Does Label Smoothing Help?*：系统性地说明标签平滑什么时候有用、什么时候有害，比原始论文更值得读；
- Guo et al. (2017), *On Calibration of Modern Neural Networks*：温度缩放作为校准手段的出处；
- Bishop,《Pattern Recognition and Machine Learning》第 1.6 节与第 10 章：KL 两个方向在变分推断里的作用，配图很直观。
