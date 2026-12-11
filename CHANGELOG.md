# 更新日志

本文件记录 AI-Learning-Playground 的重要变更。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/)。

项目采用「原理讲解（`docs/`）+ 标准伪代码（`pseudocode/`）+ 可运行实战（`code/`）」三条路径并行的结构，
每个模块的进度见 [README 模块概览](README.md#-模块概览与进度)。

---

## [未发布]

九个模块已全部完成，暂无在建模块。欢迎通过 Issue 提建议或贡献新模块。

---

## 2026-12-11 · Agent（MCP 协议）

### 新增 · Agent 模块补 MCP（6/5 → 6/6）

- `docs/agent/mcp.md`：三层架构（应用/消息/传输）、$N\times M\to N+M$ 集成税、三大原语（tools / resources / prompts）分工、initialize→tools/list→tools/call 生命周期、与 Function Calling 的关系，以及传输解耦/错误结构化/通知语义/安全边界等工程细节。
- `pseudocode/agent/mcp.md`：JSON-RPC 消息结构、服务器方法分发、客户端调用、stdio 帧四段伪代码，附复杂度分析。
- `code/07-agent/mini_mcp_from_scratch.py`（纯标准库 + 零 API Key）：`RpcRequest/RpcResponse` 消息层、`ToolServer` 应用层的握手/发现/调用与工具异常结构化降级、`run_stdio` 传输层、`MiniMcpClient` 客户端，主函数跑通「握手→发现→调用→stdio 往返」完整闭环。
- `tests/test_mini_mcp.py`：24 项测试覆盖消息解析与三类错误码、握手/工具清单/调用/未知方法/未知工具、工具异常转 `isError`、stdio 读写与通知无响应、客户端全流程与错误路径。

### 变更

- `docs/agent/README.md`、`code/07-agent/README.md`：文档索引/阅读顺序/实战脚本表补 MCP 一行，状态更新为五篇文档 + 三个脚本。
- 根 `README.md`：Agent 模块进度补 MCP，测试总数 393 → **417**。
- `.github/workflows/ci.yml`：冒烟脚本列表加入 `mini_mcp_from_scratch.py`（31 → 32 个）。
- 全仓测试 393 → **417 项**；覆盖率 70.5% → 71%。

---

## 2026-12-03 · 数学基础（Python 工程化）

### 新增 · Python 工程化（🚧 3/4 → 4/4，模块收尾）

- `docs/fundamentals/python-vectorization-and-floating-point.md`：三笔独立的账（解释器 / 内存 / 浮点）、加速比 $S(n)\to c_{\text{loop}}/c_{\text{elem}}$ 与拐点、roofline 与缓存边界、ndarray 的四元组与视图判定、广播的 $n^2$ 内存、前向误差界 $(n-1)\varepsilon\sum|a_k|$、pairwise 与 Kahan 的误差界、非结合性导致的末位漂移。
- `docs/fundamentals/python-testing-and-reproducibility.md`：测试失败的三类方式、`assert_allclose` 判据的几何意义、**`rtol` 精确等于灵敏度下限**、float32 的 $\varepsilon$ 与默认容差的冲突、结合律反例、`SeedSequence` 的熵池与 `spawn` 独立性、`Protocol` 的结构化标注、可复现性的操作化定义、实验记录的 code+env。
- `pseudocode/fundamentals/vectorization.md`：向量化决策、避免 $O(n^2)$ 累积拼接、视图/拷贝判定、广播内存预算、Kahan 补偿求和，附复杂度与误差备忘表。
- `pseudocode/fundamentals/testing-reproducibility.md`：浮点比较的判据、容差选取规则、随机流的三种写法、结构化标注、可复现检查、实验记录模板，附容差速查表。
- `code/00-fundamentals/python_engineering_demo.py`（六段实验，纯 NumPy）：向量化加速比曲线（含缓存回落）、`append` 的 $O(n^2)$、视图/拷贝判定表与别名坑、广播内存与 2 倍有序对、累加顺序对照、向量化改变末位。
- `code/00-fundamentals/testing_reproducibility_demo.py`（六段实验，纯 NumPy + 标准库）：`assert_allclose` 判据与临界 `atol`、结合律反例、`rtol` 扫描与二分临界值、种子顺序敏感与全局污染、`spawn` 子流、`Protocol` 鸭子类型、可复现性自动检查。
- `tests/test_python_engineering.py`：46 项等式级测试（拷贝量闭式解、视图/拷贝边界、广播 2 倍关系、升序 vs 降序、pairwise 上界、临界 `rtol` $=\delta$、种子性质、协议满足性、可复现性）。
- 全仓测试 347 → **393 项**；CI 冒烟脚本 29 → 31 个。

### 变更

- `docs/fundamentals/README.md`：状态改为 ✅ 完成（4/4），文档索引补两行，学习路径补两条，实战表补两个脚本，误区速查补 13 条。
- `code/00-fundamentals/README.md`：脚本表扩到 8 个，运行方式与耗时补齐，「反直觉结果」补 14 条实测数字，测试说明改为四个文件 182 项。
- 根 `README.md`：模块概览标记为 ✅ 已完成，测试总数更新为 393。

### 实测结论（非杜撰，均可在脚本中复现）

- 向量化加速比：$n=10$ 时 2.8×（固定开销 $0.8\ \mu s$ ≈ 4 次循环），$n=10^4$ 时 653×，$n=10^5$ 回落 205×（1.5 MB 超出 L2）。循环恒定 180 ns/元素，向量化最低 0.27 ns/元素。
- `append` 拷贝量：$n=2000$ 实测 2 001 000 个元素，闭式解 $n(n+1)/2$ 完全吻合；$n=4000$ 时耗时 12.6 ms vs 预分配 0.3 ms（37.8 倍）。
- 广播内存：$n=10^4$ 为 763 MB，$n=10^5$ 为 76 293.9 MB；广播值 18 055 594.115 精确是排序秩次公式（9 027 797.058）的 2 倍。
- 累加顺序（float32，$n=2\times10^4$）：升序 $1.47\times10^{-6}$、原始 $1.86\times10^{-5}$、降序 $4.01\times10^{-5}$（差 27 倍）、`np.sum` $3.32\times10^{-9}$、`fsum` 精确。
- 灾难性丢失：float32 下 $10^8$ 后跟 200 万个 1，顺序累加得 $10^8$（误差 2.0%），`np.sum` 得 101 999 984（$1.5\times10^{-7}$）。
- 末位漂移：float32 $n=2\times10^5$ 时循环与 `np.dot` 相对差 $1.5\times10^{-5}$；float64 为 $2.4\times10^{-15}$，均不逐位相等。
- 容差临界值：注入 $\delta$ 后二分得到的 critical `rtol`/$\delta=1.0000$（$\delta$ 跨 $10^{-1}\sim10^{-9}$）。
- 结合律反例：$(10^{16}-10^{16})+1=1.0$ 而 $10^{16}+(-10^{16}+1)=0.0$。
- 种子性质：同 seed 两次逐位相同；中间多抽一次则整体左移；`spawn(4)` 后再 `spawn(6)`，前 4 条子流逐位不变。

---

## 2026-12-03 · 数学基础（梯度与凸性）

### 新增 · 梯度与凸性（🚧 2/4 → 3/4）

- `docs/fundamentals/gradient-and-convexity.md`：导数/梯度/Jacobian/Hessian 的四个形状、方向导数与最速下降、链式法则与反向传播的 $\Theta(n)$ 优势、二阶泰勒与主曲率、凸性的三个等价刻画、驻点分类与**二阶条件的局限**（$x^3$ 在 0 处）、高维鞍点的 $2^{-n}$ 论证、梯度消失的连乘模型。
- `docs/fundamentals/optimization-dynamics.md`：二次函数上收敛率的**精确闭式解** $\rho=(\kappa-1)/(\kappa+1)$、临界步长 $2/L$ 的相变现象、$\kappa\log(1/\varepsilon)$ 的迭代复杂度、动量把 $\kappa$ 换成 $\sqrt\kappa$、Newton 的二次收敛与负曲率区的灾难、阻尼 + Armijo 线搜索、SGD 稳态方差 $\propto1/\lambda$。
- `pseudocode/fundamentals/gradient-convexity.md`：数值微分的最优步长、Jacobian/Hessian 构造、方向导数、三判据凸性检验、驻点分类、梯度尺度连乘。
- `pseudocode/fundamentals/optimization.md`：GD / 重球动量 / Newton / 阻尼 Newton / Armijo 回溯 / SGD 稳态，附各方法的复杂度与收敛率。
- `code/00-fundamentals/gradient_convexity_demo.py`（六段实验，纯 NumPy）：数值微分步长扫描（U 形曲线）、方向导数与随机方向统计、Jacobian/Hessian 与主曲率、凸性三判据（含采样检出率对照）、高维鞍点概率、梯度消失 vs ReLU+He。
- `code/00-fundamentals/optimization_dynamics_demo.py`（六段实验，纯 NumPy）：收敛率 vs 两个理论界、临界步长扫描、条件数与步数、动量加速、Newton 二次收敛 + 双井势上的爆炸与阻尼线搜索、SGD 稳态噪声。
- `tests/test_gradient_convexity.py`：53 项等式级测试（差分收敛阶、梯度投影极值、Hessian 对称性与主曲率、凸性判据一致性、鞍点比例、收敛率、临界步长行为、Newton 二次收敛、线搜索下降性、稳态方差）。
- 全仓测试 294 → **347 项**；CI 冒烟脚本 27 → 29 个。

---

## 2026-12-03 · 数学基础（概率与信息论）

### 新增 · 概率与信息论（🚧 1/4 → 2/4）

- `docs/fundamentals/probability-and-bayes.md`：条件概率与贝叶斯公式、Beta-Binomial 共轭、MAP 与 L1/L2 正则的对应、加性平滑的 Dirichlet 解释、偏差-方差分解与最优收缩量、蒙特卡洛 $1/\sqrt n$、float64 的两道下溢坎。
- `docs/fundamentals/information-theory.md`：惊讶度到熵、Gibbs 不等式、**最大似然 = 最小交叉熵**及其 $(K-1)/2n$ 有限样本偏差、温度与困惑度、标签平滑的闭式最优解 $L^*=H(q^*)$、KL 的两个方向、log-sum-exp、互信息的估计偏差。
- `pseudocode/fundamentals/probability-bayes.md`、`pseudocode/fundamentals/information-theory.md`：两篇伪代码，标出「三不要」（概率域算后验 / 连乘序列概率 / 把 KL 当距离）。
- `code/00-fundamentals/information_theory_demo.py`（六段实验，纯 NumPy）：熵的上界、MLE 与交叉熵的偏差、温度扫描、标签平滑最优解、前向/反向 KL 拟合双峰、log-sum-exp 上溢。
- `code/00-fundamentals/bayes_estimation_demo.py`（五段实验，纯 NumPy）：网格贝叶斯与共轭解析解互验、先验强度、加性平滑的三词表对照、收缩估计的偏差-方差、蒙特卡洛收敛率、概率连乘下溢。
- `tests/test_probability.py`：42 项等式级测试（恒等式、闭式最优解、极值性质、收敛率）。

### 变更

- 全仓测试 252 → **294 passed**；CI 冒烟脚本 25 → 27 个。
- `docs/fundamentals/README.md`：进度 2/4，文档索引与代码表各补两行，误区速查补 6 条。
- `code/00-fundamentals/README.md`：脚本表扩到 4 个，「反直觉结果」补 8 条实测数字。

### 实测结论（非杜撰，均可在脚本中复现）

- 标签平滑 $\varepsilon=0.1,K=10$：最优置信度封顶 0.91、对应 logit gap 4.51、**最优损失 0.5003 而不是 0**。
- 有限样本偏差：$K=8,n=10$ 时 $\mathbb{E}[D(\hat p\Vert p)]=3.62\times10^{-1}$，理论值 $3.5\times10^{-1}$。
- 前向 KL 拟合双峰得 $\mu=0,\sigma=2.07$（矩匹配）；反向 KL 得 $\mu=-2.00,\sigma=0.50$、$D=\ln2$。
- 平滑系数：$V=50/200/1000$ 时最优 $k=0.5/0.1/0.02$，默认 add-1 的困惑度劣化 $4.2\%/58.6\%/71.5\%$。
- 网格贝叶斯与解析 $\mathrm{Beta}(9,5)$ 最大逐点差 $7.11\times10^{-15}$；收缩最优 $\lambda^*=\sigma^2/\theta^2$，MSE 由 0.2 降到 0.1667。

---

## 2026-12-03 · 数学基础（矩阵与特征分解）

### 新增 · 数学基础模块开篇：矩阵与特征分解（📅 规划中 → 🚧 进行中 1/4）

- **原理文档**（`docs/fundamentals/linear-algebra-matrix-decomposition.md`）：
  - 特征分解的存在条件（旋转矩阵的复特征值、Jordan 块的不可对角化）、谱定理
  - SVD 的推导与几何含义（单位球 → 椭球，半轴 = 奇异值）、与特征分解的关系 $\sigma_i^2=\lambda_i(A^\top A)$
  - Eckart-Young 定理及其谱范数证明（子空间维数相交论证）、低秩误差闭式解
  - 条件数与正规方程的 $\kappa^2$ 问题——**并给出它的真实边界：float64 下不致命，float32 下致命**
  - 幂迭代的收敛率 $(|\lambda_2|/|\lambda_1|)^k$、Rayleigh 商的二阶收敛及其「骗人」机制
  - PCA 的三条等价路线、解释方差、白化、Davis-Kahan 稳定性判据 $\delta\gg\sqrt{d/n}$
- **标准伪代码**（`pseudocode/fundamentals/`）：`matrix_decomposition`（特征分解 / SVD / 截断 / 幂迭代 / deflation / 条件数）、`pca`（三条路线 / 标准化 / 白化 / 选 k）
- **零依赖实战**（`code/00-fundamentals/`，纯 NumPy）：
  - `matrix_decomposition_demo.py` — SVD 几何暴力验证、三类矩阵谱对比、幂迭代收敛表、Eckart-Young 最优性对照、条件数与 float32 精度崩塌、LoRA 秩
  - `pca_from_scratch.py` — 三条 PCA 路线互验、解释方差与重建误差闭式解、标准化陷阱（PC1 解释 99.998%）、主成分跨样本稳定性（各向同性 60.5°±17.9°）、白化与两种各向异性成因
- **测试**：新增 `tests/test_fundamentals.py`（41 项，钉住 Eckart-Young 等式、$\kappa(X^\top X)=\kappa(X)^2$、重建误差闭式解、白化后协方差为单位阵），全仓 211 → **252 passed**
- **CI**：冒烟脚本从 23 个扩到 25 个
- README 模块进度表（📅 → 🚧）、测试说明同步更新

---

## 2026-12-03 · 迁移学习

### 新增 · 迁移学习模块完成（📅 规划中 → ✅ 已完成）

- **原理文档**（`docs/transfer-learning/`）：
  - `transfer-learning-basics.md` — 域/任务四分法、Ben-David 风险上界三项、可迁移性随层深下降、负迁移的检测（随机标签负对照）
  - `finetuning-strategies.md` — 线性探针 / 部分微调 / 全参微调的取舍、差分学习率 $\gamma^{L-l}$、L2-SP、BN 统计量的隐形陷阱
  - `domain-adaptation.md` — 协变量偏移 / 标签偏移 / 概念漂移、重要性加权与 ESS、MMD 的中位数带宽、CORAL 的 whiten-recolor 闭式解
  - `domain-adversarial.md` — DANN 的 min-max 目标、GRL 的一行实现、$\lambda$ 爬升与特征坍塌的判别、条件对齐变体
  - `few-shot-learning.md` — 原型网络的负距离 softmax、MAML 的二阶目标与 FOMAML 近似、episodic 训练为何必须与测试一致
- **标准伪代码**（`pseudocode/transfer-learning/`）：`transfer_pipeline` / `finetune_strategies` / `domain_adaptation` / `dann` / `few_shot`
- **零依赖实战**（`code/05-transfer-learning/`，纯 NumPy）：
  - `finetune_vs_linear_probe.py` — 四种策略 + 随机标签负对照，扫描 16/24/40/80 条目标样本（40 条时 0.609 → 0.726）
  - `domain_shift_demo.py` — 三种偏移场景 × 五种方法 + oracle 上界，暴露「CORAL 把 MMD² 压到 0 却修不好分类」
  - `dann_from_scratch.py` — 手写 GRL，捷径维度梯度占比 76% → 46%，目标域 0.269 → 0.417
  - `prototypical_network.py` — episodic 训练原型网络，1-shot 0.275 → 0.476
  - `maml_from_scratch.py` — FOMAML vs 多任务预训练 vs 随机初始化（5 步适配后 MSE 1.73 / 3.99 / 3.86）
- **测试**：新增 `tests/test_transfer_learning.py`（32 项，含 MLP / 原型损失 / MAML 三处梯度对中心差分校验），全仓 179 → **211 passed**
- **CI**：冒烟脚本从 18 个扩到 23 个
- README 模块进度表（📅 → ✅）、测试说明同步更新

---

## 2026-12-03 · 预训练与微调

### 新增 · 预训练与微调模块完成（📅 规划中 → ✅ 已完成）

- **原理文档**（`docs/pretrain-finetune/`）：
  - `pretraining-objectives.md` — CLM 与 MLM 的目标函数、80/10/10 的两个理由、条件独立假设、PPL 与 bits/token（含 BPB 跨模型口径）
  - `data-and-scaling.md` — $C\approx6ND$ 心算、Chinchilla 形式与最优配比、数据重复的收益衰减、温度采样配比
  - `full-finetuning.md` — 16 B/param 的显存构成、灾难性遗忘的度量、分层学习率
  - `parameter-efficient.md` — LoRA 的 $\alpha/r$ 缩放与零初始化、内在维度假说、QLoRA 的 NF4/双重量化/paged optimizer
  - `instruction-tuning.md` — 为什么必须 mask prompt、packing 与块对角掩码、LIMA 的表层对齐假设、DPO 公式
- **标准伪代码**（`pseudocode/pretrain-finetune/`）：`mlm_pretraining`、`data_pipeline`、`full_finetune`、`lora`、`qlora_quantization`、`sft_masking`
- **NumPy 实战**（`code/04-pretrain-finetune/`，5 个脚本，零 GPU / 零 API Key / 零框架依赖）：
  - `mlm_pretrain_demo.py` — 掩码策略对照，暴露「输入=真词」下 77.8% vs 100.0% 的不一致
  - `scaling_law_fit.py` — 12 个观测点复原 α/β，并校正「20 tokens/param 是公式解」的误传
  - `lora_from_scratch.py` — 零初始化逐位等价、合并误差 2.66e-15、低秩 vs 满秩增量的成败对照
  - `qlora_quantization_demo.py` — NF4 格点构造、比 INT4 均匀量化 MSE 低 16.8%、双重量化省 0.373 bit/param
  - `sft_loss_masking_demo.py` — 指令段 top-1 从 0.0% 到 67.8%，量化「模型学会了生成用户提问」
- **测试**：新增 `tests/test_pretrain_finetune.py`（38 项，含 LoRA 梯度对数值校验），全仓 141 → 179 passed
- **CI**：冒烟脚本从 13 个扩到 18 个
- README 进度表（📅 → ✅，补 `code/` 目录）与测试说明同步更新

---

## 2026-12-03

### 新增 · 深度学习基础模块完成（📅 规划中 → ✅ 已完成）

- **原理文档**（`docs/deep-learning/`）：
  - `backpropagation.md` — 计算图、VJP、softmax-CE 合并求导、梯度检查与数值稳定
  - `cnn.md` — 局部连接与权值共享、输出尺寸/参数量/感受野递推、im2col 的代价
  - `rnn.md` — 隐状态、BPTT 的 $\rho^T$ 连乘、梯度消失/爆炸、LSTM 加法路径
  - `optimizers.md` — SGD/Momentum/RMSProp/Adam 偏差修正/AdamW 解耦衰减、warmup+cosine
  - `regularization.md` — L2=高斯 MAP、Dropout 期望一致、BN、早停、泛化间隙
- **标准伪代码**（`pseudocode/deep-learning/`）：上述五篇各一份
- **可运行实战**（`code/02-deep-learning/`，纯 NumPy、零框架依赖）：
  - `mlp_from_scratch.py` — 前向/反向/He 初始化/L2/Dropout/中心差分梯度检查
  - `optimizers_demo.py` — 五种优化器对比 + Adam 偏差修正与 AdamW 解耦衰减验证
  - `cnn_from_scratch.py` — im2col 卷积与反向、最大池化 argmax 回传、TinyCNN
  - `rnn_from_scratch.py` — Vanilla RNN、BPTT、全局范数梯度裁剪、$\|\partial h_T/\partial h_0\|$ 衰减实测
  - `regularization_demo.py` — 40 样本 + 16 维噪声特征下的 L2/Dropout/早停对照（间隙 0.32 → 0.19）
- **测试**：新增 `tests/test_deep_learning.py`（29 项），全仓 112 → **141 passed**
- **CI**：冒烟步骤扩展到 13 个脚本（新增 5 个深度学习脚本）
- README 模块进度表、测试说明与 CHANGELOG 同步更新

---

## 2026-12-03 · 多智能体

### 新增 · 多智能体系统模块完成（📅 规划中 → ✅ 已完成）

- **原理文档**（`docs/multi-agent/`）：
  - `orchestration-patterns.md` — 五种协作拓扑的适用场景与成本结构，信息衰减 $\rho^L$ 的量化解释
  - `role-design.md` — 职责契约四要素、角色趋同的边际信息增益公式、工具权限最小化
  - `communication.md` — 消息字段与 `ref` 因果链、只追加黑板、按需投影与上下文预算
  - `consensus.md` — 加权投票、一致性阈值、独立性假设 $\text{Var}=(1+(k-1)\rho)\sigma^2/k$、`needs_human` 兜底
- **标准伪代码**（`pseudocode/multi-agent/`）：`orchestration.md`、`message_protocol.md`、`consensus.md`
- **可运行实战**（`code/08-multi-agent/`，纯标准库、零 API Key）：
  - `mini_multi_agent.py` — `Blackboard` + `Role` + `Pipeline` + `Orchestrator`，含 `topo_waves`（Kahn 分层，检测缺依赖与成环）
  - `debate_consensus_demo.py` — `DebatePanel`：独立作答 → 辩论修正 → 置信度加权 → 裁决 → 转人工
- **测试**：新增 `tests/test_multi_agent.py`（30 项），全仓 82 → **112 passed**
- **CI**：冒烟步骤扩展到 8 个脚本（新增两个多智能体脚本）
- README 模块进度表（最后一行补 `code/` 目录）与测试说明、CHANGELOG 同步更新

---

## 2026-12-02

### 新增 · Agent 智能体模块完成（原「进行中」→ 已完成）

- **原理文档**（`docs/agent/`）：
  - `react.md` — ReAct 循环：Thought/Action/Observation 协议、POMDP 形式化、步数上限与错误回填
  - `tool-calling.md` — 工具调用：schema 约束解码、工具设计六条原则、注入与副作用防护
  - `planning-and-reflection.md` — Plan-and-Execute / replan / Reflection 的收益与饱和点
  - `memory.md` — 三层记忆、相关性·重要性·新近性打分、摘要压缩与记忆污染
  - `README.md` 重写为模块索引（含阅读顺序与关联实战）
- **标准伪代码**（`pseudocode/agent/`）：`react_loop.md`、`tool_calling.md`、`planning.md`、`memory.md`
- **可运行实战**（`code/07-agent/`，纯标准库、零 API Key）：
  - `mini_agent_from_scratch.py` — `ToolRegistry` + `parse_step` + `ReActAgent`，含 AST 白名单安全计算器与脚本模型 `ScriptedLLM`
  - `plan_and_reflect_demo.py` — `PlanAndExecuteAgent`（含 replan）、`ReflectiveWriter`、`ConversationMemory`
- **测试**：新增 `tests/test_mini_agent.py`（32 项），全仓 50 → **82 passed**
- **CI**：冒烟步骤扩展至 Transformer / RAG / Agent 六个脚本，保证新增模块端到端可运行
- README 模块进度表与测试说明同步更新

---

## 2026-10-10

### 工程

- 新增 `.github/workflows/ci.yml`（多版本 Python CI），CI 首次在远程生效
- 修正默认分支命名：本地 `master` → `main`，与远程保持一致

### 文档

- README 新增「相关项目」章节，与 [ai-education](https://github.com/luckysun001/ai-education) 互链
  （本仓库讲「为什么能用」，实战指南讲「怎么用」）

---

## 2026-08-13

### 新增

- **Agent 智能体模块（进行中）**
  - `docs/agent/prompt_templates.md`：六大提示词模式的原理与完整模板
    - ReAct（Thought / Action / Observation 循环）
    - Plan-and-Execute（规划器 + 执行器）
    - Function Calling（系统提示 + JSON Schema 工具声明）
    - Reflection（Actor 产出 → Critic 评审 → 修订）
    - 对话记忆（角色设定 + 长期记忆注入 + 防注入）
    - 多智能体角色（Orchestrator + Researcher / Engineer / Reviewer）
  - `code/07-agent/prompts/`：6 个可直接被代码读取替换的模板文件

- **传统机器学习模块（已完成）**
  - 12 篇原理文档（线性回归、逻辑回归、决策树、随机森林、SVM、KNN、朴素贝叶斯、
    KMeans、PCA、模型评估、特征工程）
  - 11 篇标准伪代码
  - 8 个可离线运行的实战脚本，全部使用合成数据，无需联网即可跑通
    - 从零实现：梯度下降线性回归、逻辑回归、KMeans++、CART 决策树
    - 综合案例：回归对比、流失预测、聚类 + PCA、信贷评分

- **项目骨架**
  - `docs/` / `code/` / `pseudocode/` 各 8 个模块目录
  - 分级依赖：`requirements-base.txt` / `requirements-dl.txt` /
    `requirements-llm.txt` / `requirements-full.txt`
  - 文档模板 `docs/traditional-ml/_template.md`（六段结构）与伪代码格式 `pseudocode/_format.md`

---

[v未发布]: https://github.com/luckysun001/AI-Learning-Playground/commits/main
