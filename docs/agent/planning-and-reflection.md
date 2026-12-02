# 规划与反思（Planning & Reflection）

## 1. 核心概念

[ReAct](react.md) 是「走一步看一步」：每步都重新决定，灵活但容易迷路，长任务上表现为反复试错、上下文被无用 Observation 塞满。两种互补的改进：

**Plan-and-Execute（先规划再执行）** —— 让模型先用一次调用把任务拆成有序子任务，再由执行器逐步做。好处是全局视野：模型在看到任何工具结果之前就对齐了目标，不会因为第一个 Observation 跑偏。代价是计划可能建立在错误假设上，所以需要 `replan`（执行到某步发现前提不成立时，带着已完成部分重新规划）。

**Reflection（先产出再反思）** —— 生成草稿 → 用另一个角色（或同一模型换提示）批评 → 按批评修订。它把「检查」从生成过程里分离出来，是提升单次输出质量最便宜的手段。

两者常一起用：**Planner 出计划 → Executor 执行 → Reflector 检查结果是否满足原始目标 → 不满足则 replan**。

## 2. 数学原理

**计划**是一个偏序结构 $P=(V, \prec)$，$V=\{v_1,\dots,v_n\}$ 为子任务，$\prec$ 表示依赖。线性计划是它的全序特例；能并行的子任务在 $\prec$ 下不可比，执行器可并发：

$$\text{critical\_path}(P)=\max_{\text{chain}} \sum_{v\in\text{chain}} \text{cost}(v)$$

**反思**是算子迭代。令 $x_0$ 为初稿，$c_k=\text{Critique}(x_k, \text{goal})$，$x_{k+1}=\text{Revise}(x_k, c_k)$：

$$x_{k+1}=R\big(x_k,\, C(x_k, g)\big),\qquad \text{stop if } \text{Score}(x_{k+1}) \ge \tau \;\text{or}\; k \ge K$$

实践上 $K=2\sim3$ 即饱和：Self-Refine 类工作普遍报告第 1 轮提升最大、第 3 轮后收益趋近于零，而成本线性增长。因此**反思次数应作为超参显式限制**，并优先用外部可验证信号（单测是否通过、JSON 能否解析、断言是否成立）替代模型自评——模型给自己打分的偏差远大于编译器。

## 3. 伪代码实现

参见 [`pseudocode/agent/planning.md`](../../pseudocode/agent/planning.md)。

实战代码：[`code/07-agent/plan_and_reflect_demo.py`](../../code/07-agent/plan_and_reflect_demo.py)（Planner / Executor / Reflector 三段 + 离线脚本模型）。

## 4. 关键细节与调优

- **计划粒度**：一个子任务应当对应「一次工具调用或一次纯推理」。太粗（"完成调研"）执行器无从下手，太细（"打开浏览器"）计划本身就消耗上千 token。
- **执行器要能说「不」**：子任务的前提不成立时（工具返回空、数据缺失），执行器应返回 `blocked: 原因` 触发 replan，而不是硬编一个答案往下走。
- **replan 要有次数上限**：不设上限会遇到「规划→失败→重新规划→同样失败」的死循环。通常 1~2 次足够，再多说明任务本身缺信息，应回问用户。
- **critic 与 actor 要「不同」**：同一模型同一提示自评几乎必然给高分。可行做法是换角色提示（"你是严格评审，先列出三个可能的问题"）、换温度、换模型，或把评分拆成可判定的检查项（事实是否都有出处、格式是否合规）。
- **批评要具体可执行**：「写得不好」无用；「第 2 段缺少数据来源，第 4 段结论与第 1 段矛盾」才能改。
- **保留修订历史**：每轮 `(draft, critique)` 都存下来，便于事后分析是「critic 误判」还是「actor 没照做」——这是 Agent 调优最常被忽略的证据。
- **成本核算**：反思一轮 = 至少 2 次额外调用。低价值任务（分类、抽取）不值得反思，高价值且可验证的任务（代码、SQL、报表）收益最大。

## 5. 实战案例

- [`plan_and_reflect_demo.py`](../../code/07-agent/plan_and_reflect_demo.py)：`PlanAndExecuteAgent` 产出 JSON 计划 → 逐步调用工具、受阻自动 `replan` → `ReflectiveWriter` 做「草稿 / 批评 / 修订」迭代，达标即停。
- [`mini_agent_from_scratch.py`](../../code/07-agent/mini_agent_from_scratch.py)：对照的 ReAct 逐步试错实现。

## 6. 扩展阅读

- Wang et al., *Plan-and-Solve Prompting* (2023) — 先规划后求解的提示范式。
- Xu et al., *ReWOO: Decoupling Reasoning from Observations* (2023) — 计划里用变量占位，减少重复喂 Observation 的 token 开销。
- Madaan et al., *Self-Refine* (2023) — 迭代自我反馈的收益与饱和点。
- Shinn et al., *Reflexion* (2023) — 把「失败教训」写成自然语言存进记忆，下次任务带上。
