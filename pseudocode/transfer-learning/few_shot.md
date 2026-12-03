# 小样本学习：原型网络与一阶 MAML

## 输入
- $\mathcal{C}_{\text{meta-train}}, \mathcal{C}_{\text{meta-test}}$：**不相交**的类别集合
- $N$：episode 的类别数（way）；$K$：每类 support 样本数（shot）；$Q$：每类 query 数
- $f_\phi$：嵌入网络；$d(\cdot,\cdot)$：距离函数（默认欧氏距离平方）
- $\alpha$：MAML 内层步长；$\beta$：外层步长；$k$：内层步数

## 输出
- 原型网络：$f_\phi$（配合 support 均值做最近类中心分类）
- MAML：一个「$k$ 步梯度即可适配」的初始化 $\theta$

## 伪代码
```
1. // ============ A. 原型网络 ============
2. FUNCTION sample_episode(classes, N, K, Q):
3.     C = 从 classes 随机抽 N 类
4.     support = 每类抽 K 条；query = 每类抽 Q 条（与 support 不重叠）
5.     RETURN (support, query)
6.
7. FUNCTION episode_loss(f_φ, support, query):
8.     FOR k IN 1..N:
9.         c_k = mean(f_φ(x) FOR x IN support[k])          // 类原型
10.    L = 0
11.    FOR (x, y) IN query:
12.        logits = [-d(f_φ(x), c_k) FOR k IN 1..N]         // 负距离当 logit
13.        L += CE(logits, y)
14.    RETURN L / |query|
15.
16. FOR step IN 1..steps:
17.     (support, query) = sample_episode(C_meta_train, N, K, Q)
18.     φ = φ - η · ∇_φ episode_loss(f_φ, support, query)
19.
20. // ---- 元测试：与训练完全相同的 N-way K-shot ----
21. accs = []
22. REPEAT 600 times:
23.     (support, query) = sample_episode(C_meta_test, N, K, Q)
24.     对 query 每个样本按「到 N 个原型的距离」argmin 分类
25.     accs.append(accuracy)
26. RETURN mean(accs), 95% CI over episodes
27.
28.
29. // ============ B. 一阶 MAML（FOMAML）============
30. // 任务分布：每个任务有自己的损失 L_i
31. FOR meta_step IN 1..meta_steps:
32.     batch = 采样 B 个任务 {T_i}
33.     G = 0
34.     FOR T_i IN batch:
35.         θ_i = θ                                  // 复制，内层适配
36.         FOR j IN 1..k:
37.             θ_i = θ_i - α · ∇L_i^support(θ_i)    // 内层：少量梯度步
38.         g_i = ∇L_i^query(θ_i)                    // 在「适配后」的参数处求 query 梯度
39.         G += g_i                                 // ★ 一阶近似：直接用 g_i 当外层梯度
40.     θ = θ - β · G / B
41.
42. // 完整 MAML 与 FOMAML 的唯一差别：
43. //   完整版：G += (∂θ_i/∂θ)ᵀ · ∇L_i^query(θ_i)   ← 需要 Hessian-向量积
44. //   一阶版：G += ∇L_i^query(θ_i)                 ← 忽略二阶项
45.
46. // ---- 元测试 ----
47. 对新任务：复制 θ，在 support 上走 k 步 → 在 query 上评估
```

## 复杂度分析
- 原型网络：每 episode 一次前向 + 反向，$\mathcal{O}(NKQ)$ 次嵌入计算；无额外参数
- MAML（完整）：外层梯度需 Hessian-向量积，内存 $\mathcal{O}(k\cdot|\theta|)$（要保留内层计算图）
- FOMAML：内存与普通训练相同，只需在内层结束时**丢弃**计算图，成本约等于 $k+1$ 次前向反向
- 评估：600~10000 个 episode，每个 episode 都要重新算 support 嵌入

## 实现要点
1. **训练与测试的 episode 设定必须一致**：$N$、$K$、$Q$ 及采样分布都要相同，否则「元学习」就退化成普通分类。
2. **元训练类与元测试类严格不相交**：任何重叠（含同图不同增强）都会让指标虚高。
3. **报告 episode 均值 + 置信区间**：单次 episode 方差极大（5-way 1-shot 一个样本错了就是 20%），600 个 episode 是最低要求。
4. **$K$ 的收益递减**：1→5 shot 提升显著（原型方差按 $1/K$ 下降），5→20 shot 提升很小。
5. **先试「预训练特征 + 原型」**：Chen 等人 2019 的结论是这套简单方案常打败复杂元学习方法，应作为必跑 baseline。
6. **原型法隐含各类同方差假设**：类内方差差异大时改用马氏距离或任务条件化的度量缩放。
7. **FOMAML 的近似有代价**：任务间差异极大时二阶项不可忽略，此时完整 MAML 或 Reptile 更稳，但成本更高。
