# 数学基础 · 实战代码

> 状态：🚧 进行中（矩阵与特征分解已完成，2 个纯 NumPy 脚本 + 41 项测试，零 API Key）

## 脚本一览

| 脚本 | 演示什么 | 关键数字 |
|---|---|---|
| [`matrix_decomposition_demo.py`](matrix_decomposition_demo.py) | SVD 几何 / 三类矩阵谱 / 幂迭代 / Eckart-Young / 条件数 / LoRA 秩 | $\lambda_2/\lambda_1=0.999$ 时 20 步后仍差 44.4°；float32 正规方程误差 64.18% |
| [`pca_from_scratch.py`](pca_from_scratch.py) | 三条 PCA 路线 / 解释方差 / 标准化陷阱 / 主成分稳定性 / 白化 | 大量纲列让 PC1 解释 99.998%；各向同性数据的 PC1 跨样本差 60.5° |

## 运行方式

```bash
cd code/00-fundamentals
python matrix_decomposition_demo.py   # 约 0.4 秒
python pca_from_scratch.py            # 约 0.6 秒
```

只依赖 NumPy，无需 GPU、无需网络。也可以从仓库根目录直接跑：
`python code/00-fundamentals/matrix_decomposition_demo.py`。

## 几个刻意保留的"反直觉结果"

这些不是 bug，而是教学重点：

1. **float64 下正规方程并不比 `lstsq` 差** —— $\kappa(X)=2.2\times10^4$、$\kappa(X^\top X)=4.9\times10^8$ 时，两者误差都是 $1.0\times10^{-5}$。教科书里「绝不要用正规方程」的结论，在双精度、中等条件数下被夸大了。真正崩掉的是 float32：同一份数据误差变成 **64.18%**。
2. **Rayleigh 商会在谱间隔小时骗人** —— $\lambda_2/\lambda_1=0.999$ 时，20 步后 $|\hat\lambda-\lambda|=4.9\times10^{-4}$ 看着像收敛，实际特征向量还差 44.4°。收敛判据必须用 $\|Av-\hat\lambda v\|$。
3. **幂迭代慢的代价是步数，不是每步开销** —— 谱间隔 $10^{-3}$ 时要约 1.4 万步才能到 $10^{-6}$ 弧度；每步只是一次矩阵-向量乘，所以单步成本从来不是瓶颈。
4. **同样秩的随机子空间差 2 倍** —— $50\times40$、真实秩 5 的矩阵，rank-3 截断 SVD 误差 51.9，随机子空间投影 96.7~98.4。Eckart-Young 说的是「最优」，不是「随便截断都行」。
5. **各向同性数据的 PCA 主成分是随机的** —— 20 次重采样的 PC1 夹角 60.5° ± 17.9°；真实谱间隔 $\delta=0.5$ 时才降到 8.7°。
6. **白化会制造假各向异性** —— $n=1000,d=128$ 的各向同性数据，Marchenko-Pastur 上界给出的样本协方差条件数是 4.47（不是 1）；白化后两两余弦的 95 分位从 0.145 被压到 0.135。

## 目录约定

- 所有脚本自带 `main()`，可直接运行并打印结论；
- 关键中间量（奇异值、特征向量、条件数、解释方差）都以函数形式暴露，便于测试直接调用；
- 测试在 `tests/test_fundamentals.py`，重点校验的是脚本里用到的**等式**（Eckart-Young、$\kappa(X^\top X)=\kappa(X)^2$、重建误差闭式解、白化后协方差为单位阵），而不只是「函数不报错」。
