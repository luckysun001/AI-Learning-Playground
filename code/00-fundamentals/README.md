# 数学基础 · 实战代码

> 状态：🚧 进行中（矩阵与特征分解 ✅ / 概率与信息论 ✅，4 个纯 NumPy 脚本 + 83 项测试，零 API Key）

## 脚本一览

| 脚本 | 演示什么 | 关键数字 |
|---|---|---|
| [`matrix_decomposition_demo.py`](matrix_decomposition_demo.py) | SVD 几何 / 三类矩阵谱 / 幂迭代 / Eckart-Young / 条件数 / LoRA 秩 | $\lambda_2/\lambda_1=0.999$ 时 20 步后仍差 44.4°；float32 正规方程误差 64.18% |
| [`pca_from_scratch.py`](pca_from_scratch.py) | 三条 PCA 路线 / 解释方差 / 标准化陷阱 / 主成分稳定性 / 白化 | 大量纲列让 PC1 解释 99.998%；各向同性数据的 PC1 跨样本差 60.5° |
| [`information_theory_demo.py`](information_theory_demo.py) | 熵的上界 / MLE 与交叉熵 / 有限样本偏差 / 温度与困惑度 / 标签平滑 / 两个方向的 KL / log-sum-exp | 标签平滑最优损失 0.5003（非 0）；反向 KL 拟合双峰得 $\sigma=0.50$、$D=\ln2$ |
| [`bayes_estimation_demo.py`](bayes_estimation_demo.py) | 共轭更新 / 先验强度 / 加性平滑 / 偏差-方差 / 蒙特卡洛 / 下溢 | 词表 1000 时最优 $k\approx0.02$，add-1 让困惑度劣化 71%；收缩最优 $\lambda^*=1$ |

## 运行方式

```bash
cd code/00-fundamentals
python matrix_decomposition_demo.py   # 约 0.4 秒
python pca_from_scratch.py            # 约 0.6 秒
python information_theory_demo.py     # 约 0.5 秒
python bayes_estimation_demo.py       # 约 1.5 秒
```

只依赖 NumPy，无需 GPU、无需网络。也可以从仓库根目录直接跑：
`python code/00-fundamentals/matrix_decomposition_demo.py`。

## 几个刻意保留的"反直觉结果"

这些不是 bug，而是教学重点：

### 线性代数

1. **float64 下正规方程并不比 `lstsq` 差** —— $\kappa(X)=2.2\times10^4$、$\kappa(X^\top X)=4.9\times10^8$ 时，两者误差都是 $1.0\times10^{-5}$。教科书里「绝不要用正规方程」的结论，在双精度、中等条件数下被夸大了。真正崩掉的是 float32：同一份数据误差变成 **64.18%**。
2. **Rayleigh 商会在谱间隔小时骗人** —— $\lambda_2/\lambda_1=0.999$ 时，20 步后 $|\hat\lambda-\lambda|=4.9\times10^{-4}$ 看着像收敛，实际特征向量还差 44.4°。收敛判据必须用 $\|Av-\hat\lambda v\|$。
3. **幂迭代慢的代价是步数，不是每步开销** —— 谱间隔 $10^{-3}$ 时要约 1.4 万步才能到 $10^{-6}$ 弧度；每步只是一次矩阵-向量乘，所以单步成本从来不是瓶颈。
4. **同样秩的随机子空间差 2 倍** —— $50\times40$、真实秩 5 的矩阵，rank-3 截断 SVD 误差 51.9，随机子空间投影 96.7~98.4。Eckart-Young 说的是「最优」，不是「随便截断都行」。
5. **各向同性数据的 PCA 主成分是随机的** —— 20 次重采样的 PC1 夹角 60.5° ± 17.9°；真实谱间隔 $\delta=0.5$ 时才降到 8.7°。
6. **白化会制造假各向异性** —— $n=1000,d=128$ 的各向同性数据，Marchenko-Pastur 上界给出的样本协方差条件数是 4.47（不是 1）；白化后两两余弦的 95 分位从 0.145 被压到 0.135。

### 概率与信息论

7. **标签平滑的最优损失不是 0** —— $\varepsilon=0.1,K=10$ 时 $L^*=H(q^*)=0.5003$。梯度下降 400 步得到的最优解与解析 $q^*$ 的偏差 $1.11\times10^{-16}$。所以「loss 卡在 0.5 不降」很可能是平滑设的下界，不是模型容量不够。
8. **交叉熵天然虚高 $(K-1)/2n$** —— $K=8$、$n=10$ 时实测 $\mathbb{E}[D(\hat p\Vert p)]=3.62\times10^{-1}$，理论 $3.5\times10^{-1}$。词表越大、验证集越小，这部分越大；把它当「过拟合」是误判。
9. **KL 的两个方向给出定性不同的解** —— 单高斯拟合双峰，前向 KL 给 $\mu=0,\sigma=2.07$（矩匹配，覆盖两个峰），反向 KL 给 $\mu=-2.00,\sigma=0.50$、$D=\ln2$（放弃一个峰）。VAE 用的是反向，所以后验会塌。
10. **温度不改变 argmax** —— 所以温度缩放对 accuracy 完全无效，只能改善校准（NLL / ECE）。任何「温度提升了准确率」的报告都混进了别的改动。
11. **平滑系数的最优值与词表大小成反比** —— 固定 4000 token：$V=50$ 最优 $k=0.5$（add-1 只劣化 4.2%），$V=200$ 最优 $0.1$（劣化 58.6%），$V=1000$ 最优 $0.02$（劣化 **71.5%**）。$k$ 太大时困惑度贴住上限 $V$。
12. **共轭是精确等式，不是近似** —— 4001 点网格贝叶斯与解析 $\mathrm{Beta}(9,5)$ 的最大逐点差 $7.11\times10^{-15}$，可以直接当单元测试。
13. **最优收缩量与样本量无关** —— $\mathrm{MSE}(\lambda)=\frac{\lambda^2\theta^2+n\sigma^2}{(n+\lambda)^2}$ 求导得 $\lambda^*=\sigma^2/\theta^2$。$n=5,\theta=1,\sigma^2=1$ 时 $\lambda^*=1$，MSE 从 0.2 降到 0.1667（降 16.7%）。
14. **概率连乘在 162 个词处精确归零** —— $p=0.01$ 时 $p^{154}$ 跌破最小正规数 $2.2\times10^{-308}$（进入非正规数区、精度腐烂），$p^{162}$ 变成 0。而同一句子的对数概率 $-921.03$ 完全正常，平均 NLL 4.6052 nat/token、困惑度 100。

## 目录约定

- 所有脚本自带 `main()`，可直接运行并打印结论；
- 关键中间量（奇异值、特征向量、条件数、解释方差、后验分位数、困惑度）都以函数形式暴露，便于测试直接调用；
- 测试分两个文件：`tests/test_fundamentals.py`（线性代数，41 项）、`tests/test_probability.py`（概率与信息论，42 项）。重点校验的是脚本里用到的**等式与极值性质**（Eckart-Young、$\kappa(X^\top X)=\kappa(X)^2$、重建误差闭式解、$H(p,q)=H(p)+D(p\Vert q)$、标签平滑的闭式最优解、共轭后验、$\lambda^*=\sigma^2/\theta^2$），而不只是「函数不报错」。
