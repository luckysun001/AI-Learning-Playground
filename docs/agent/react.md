# ReAct：推理与行动交替

## 1. 核心概念

单次调用的大模型只能「一次性把答案写完」，它无法查资料、算数、调 API，也就无法在信息不足时主动补信息。**Agent 的本质不是更聪明的模型，而是一个「让模型反复拿结果再想」的循环**。

ReAct（**Rea**soning + **Act**ing）把这个循环写成了模型自己能读懂的文本协议：

```
Thought: 我需要先算出总工时
Action: calculator
Action Input: {"expression": "(7+2)*3"}
Observation: 27          ← 这一行不是模型生成的，是外部执行器填回来的
Thought: 工时已确定，再确认报告保存期限
Action: knowledge_base
Action Input: {"query": "审计报告保存期限"}
Observation: 审计报告自签发之日起至少保存 10 年
Thought: 信息齐了
Final Answer: 总工时 27 小时，审计报告至少保存 10 年。
```

关键点：模型只负责生成 `Thought / Action / Action Input`，**`Observation` 永远由外部代码执行工具后写回**。模型看到 Observation 才能决定下一步，于是「推理」和「行动」在同一段上下文里交替出现，互相纠错。

## 2. 数学原理

把 Agent 建模为部分可观测的序贯决策过程（POMDP）：

- 状态 $s_t$ = 真实世界（我们看不到）
- 观测 $o_t$ = 工具返回的 Observation
- 策略 $\pi$ = LLM，输入历史 $h_t=(q, \tau_1, o_1, \dots, \tau_t)$，输出动作 $\tau_{t+1} = (\text{thought}, \text{action})$

$$\tau_{t+1} \sim \pi(\cdot \mid h_t), \qquad o_{t+1} = \text{Env}(\text{action}_{t+1}), \qquad h_{t+1} = h_t \Vert \tau_{t+1} \Vert o_{t+1}$$

终止条件是模型输出 `Final Answer` 或达到步数上限 $T$：

$$h_T \text{ 中首次出现 } \texttt{Final Answer} \;\Rightarrow\; \text{返回答案},\quad \text{否则} \; t=T \text{ 硬截断}$$

两个直接推论：

1. **上下文长度随步数线性增长**，$|h_t| \approx O(t \cdot (|\tau| + |o|))$，所以必须截断 Observation 并限制 $T$；
2. 每一步都是对当前 $h_t$ 的**条件重采样**，因此 Observation 一旦写错（工具报错、返回垃圾），错误会被后续推理不断放大——工具输出的质量就是 Agent 的天花板。

## 3. 伪代码实现

参见 [`pseudocode/agent/react_loop.md`](../../pseudocode/agent/react_loop.md)。

实战代码：[`code/07-agent/mini_agent_from_scratch.py`](../../code/07-agent/mini_agent_from_scratch.py)（纯标准库，零 API Key）。

## 4. 关键细节与调优

- **输出协议必须机器可解析**：`Action:` / `Action Input:` / `Final Answer:` 的格式要在系统提示里写死，并给 1~2 个 Few-shot。解析失败不要抛异常崩掉，应把「格式错误，请按协议重写」作为一条 Observation 喂回去，让模型自愈。
- **工具报错也返回 Observation**：把 `异常类型: 消息` 变成字符串回填，Agent 往往能自己换个参数重试；直接抛异常会让整个轨迹作废。
- **步数上限是安全阀**：没有 $T$ 的 ReAct 遇到「工具总是返回空」会无限循环烧 token。教学实现取 6~10，生产按任务复杂度设，并在到顶时返回「未完成 + 已获得的中间结论」而不是空字符串。
- **Thought 会持续消耗上下文**：长任务里可以把早期 Thought 摘要掉，只保留 Action 与 Observation 的事实链（见 [memory.md](memory.md)）。
- **Observation 要截断**：一次网页抓取可能几万 token，按 500~2000 字符截断并加 `...(已截断)`，否则第二步就爆上下文。
- **动作粒度**：一个 Action 只做一件事。让模型一次「查三个关键词」不如拆成三次，错了能定位。
- **并行 Action**：现代模型支持一次返回多个工具调用，能并行的查询应并行，把 $T$ 步压缩成 $\lceil T/k \rceil$ 轮。
- **安全边界**：ReAct 会执行模型生成的参数，任何有副作用的工具（写文件、发邮件、扣款）都必须加人工确认或白名单。

## 5. 实战案例

- [`mini_agent_from_scratch.py`](../../code/07-agent/mini_agent_from_scratch.py)：`ToolRegistry` + `parse_step` + `ReActAgent` 三件套，用脚本模型 `ScriptedLLM` 离线跑通「算工时 → 查知识库 → 作答」的多步链路，并记录完整轨迹。
- [`plan_and_reflect_demo.py`](../../code/07-agent/plan_and_reflect_demo.py)：对照实现「先规划再执行」与「先产出再反思」，可与本文件的逐步试错模式直接对比。

## 6. 扩展阅读

- Yao et al., *ReAct: Synergizing Reasoning and Acting in Language Models* (2022) — 原始论文，含 HotpotQA / ALFWorld 实验。
- Shinn et al., *Reflexion* (2023) — 在 ReAct 之上加「失败后写反思、下次带进上下文」。
- Anthropic, *Building effective agents* (2024) — 工程视角的模式划分：workflow 与 agent 的边界。
