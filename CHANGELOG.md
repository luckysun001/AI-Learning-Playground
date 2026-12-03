# 更新日志

本文件记录 AI-Learning-Playground 的重要变更。

格式参考 [Keep a Changelog](https://keepachangelog.com/zh-CN/)。

项目采用「原理讲解（`docs/`）+ 标准伪代码（`pseudocode/`）+ 可运行实战（`code/`）」三条路径并行的结构，
每个模块的进度见 [README 模块概览](README.md#-模块概览与进度)。

---

## [未发布]

以下模块仍在建设中，欢迎参与贡献：

- 数学基础 & Python 编程
- 预训练与微调
- 迁移学习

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
