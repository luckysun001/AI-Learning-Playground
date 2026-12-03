# 通信与共享状态（Communication）

## 1. 核心概念

多智能体系统里，角色之间**不共享大脑，只共享字符串**。所以「通信」本质上要解决三件事：消息长什么样、放在哪里、什么时候被读。

两种基本形态：

| 形态 | 做法 | 优点 | 缺点 |
|---|---|---|---|
| **消息传递**（message passing） | A 直接把消息发给 B | 意图清晰、可裁剪上下文 | 拓扑写死在代码里，加角色要改流程 |
| **共享黑板**（blackboard） | 所有角色往同一工作区写/读 | 解耦、可追加、便于留痕 | 需要过滤，否则上下文爆炸 |

实践中常用**黑板为主 + 定向寻址**：消息统一落在黑板上，但带 `sender / recipient / type / ref` 元数据，角色只读「发给我的」和「我需要参考的」那部分。这样既有消息传递的针对性，又有黑板的可观测性。

一条消息至少要带这些字段：

```json
{
  "id": "m7",
  "sender": "researcher",
  "recipient": "writer",
  "type": "result",          // task / result / critique / vote / error
  "ref": "m3",               // 回应哪条消息，用于追溯因果链
  "payload": { "content": "..." }
}
```

缺 `ref` 是多智能体调试最痛的点：出了问题你无法知道这条结论是基于哪条输入得出的。

## 2. 数学原理

把黑板看成只追加的日志 $B=[m_1,\dots,m_n]$。角色 $v$ 的上下文是过滤算子 $F_v$ 作用在 $B$ 上：

$$C_v = F_v(B), \qquad |C_v| \le \text{budget}_v$$

如果 $F_v$ 是恒等映射（全量读），上下文长度随轮数线性增长，$|C_v|=O(n)$，最终必然爆窗；而且无关消息会稀释注意力，效果反而下降。所以 $F_v$ 必须是**有选择的投影**：按 `recipient`、`type`、`ref` 链、时间窗口筛。

**信息量守恒**：一条消息被 $k$ 个角色读取，产生 $k$ 份 token 成本；若每个角色还把它摘要进自己的输出，则摘要误差按读取次数累积。设每条消息的摘要损失为 $\epsilon$，经过 $d$ 次转述后误差上界约

$$E_d \le \sum_{i=1}^{d}\epsilon_i\,(1+\delta)^{d-i}$$

$\delta>0$ 表示误差会被后续推理放大（模型会为矛盾编解释）。这解释了为什么**关键产物应存原文、只传引用（id）**：让下游去读原始消息，而不是读别人转述的版本。

**终止条件**同样要用数值表达：轮数上限 $R$、共识阈值 $\tau$、预算上限 $M$（总 token）。三者任一触发就收工，并在结果里标注触发原因。

## 3. 伪代码实现

参见 [`pseudocode/multi-agent/message_protocol.md`](../../pseudocode/multi-agent/message_protocol.md)。

实战代码：[`code/08-multi-agent/mini_multi_agent.py`](../../code/08-multi-agent/mini_multi_agent.py) 的 `Message` / `Blackboard`（只追加、按 recipient/type 过滤、`ref` 追溯）。

## 4. 关键细节与调优

- **只追加，不修改**：黑板上的消息不可变，修正通过追加新消息表达。这样历史可回放，冲突也看得见（否则你只看到最后一句「已修正」）。
- **消息要短，产物要长**：黑板存的是「谁产出了什么、放在哪」，大产物（长文档、表格）存到文件或 KV，消息里放引用。否则每读一次黑板都是一次巨额 token 支出。
- **按需投喂**：工人只拿到自己的任务 + 明确允许参考的上游消息，不要「把全场对话贴给它」。
- **结构化优于自然语言**：`payload` 用 JSON（带 schema 校验），可自动汇总、可断言；自然语言只用于需要解释的字段。
- **写冲突要定规则**：两个角色写同一个 key 时，按「后写覆盖 + 保留旧值」或「按角色优先级」，不要依赖执行顺序的偶然性。
- **失败也是一条消息**：`type="error"` 且带原因与可重试标记，让调度者能决定重派，而不是静默超时。
- **可观测**：把黑板导出成 JSONL/Markdown 轨迹，是复盘多智能体行为最有效的手段（比看日志有用得多）。

## 5. 实战案例

- [`mini_multi_agent.py`](../../code/08-multi-agent/mini_multi_agent.py)：`Blackboard` 只追加 + `read(recipient=..., type=...)` 过滤，`ref` 串起「任务 → 结果 → 审校意见」的因果链。
- [`debate_consensus_demo.py`](../../code/08-multi-agent/debate_consensus_demo.py)：投票消息统一落在黑板，裁决者读到全部 `vote` 后给出最终决定并标注分歧。

## 6. 扩展阅读

- Wu et al., *AutoGen* (2023) — 消息传递式协作，支持群聊与嵌套对话。
- 本仓库 [Agent 记忆系统](../agent/memory.md) — 黑板的「按需检索」与长期记忆的召回是同一类问题。
- Erman et al., *Blackboard Systems* (1980s) — 黑板架构的经典来源，早于 LLM 几十年。
