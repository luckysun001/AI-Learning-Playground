# 记忆系统（Agent Memory）

## 1. 核心概念

模型本身**没有记忆**：每次调用都是无状态的，所谓「记住」全靠把历史塞回上下文。而上下文窗口有限（且越长越贵、越长越容易丢中间信息），于是必须做取舍——**记什么、怎么压、什么时候取回来**。

工程上通常分三层：

| 层次 | 内容 | 生命周期 | 实现 |
|---|---|---|---|
| 工作记忆（scratchpad） | 当前任务的 Thought / Action / Observation | 单次任务 | 直接拼进 prompt |
| 短期记忆 | 最近 N 轮对话 | 单次会话 | 消息列表 + 窗口滑动 |
| 长期记忆 | 用户偏好、事实、过往结论 | 跨会话 | 向量库 / KV / 结构化表 |

三层的关系是**预算分配**：上下文窗口是总预算，工作记忆优先，剩余给短期，长期记忆按相关性**按需检索**注入——而不是全量塞进去。

## 2. 数学原理

把记忆写成「存储 + 检索」两个函数。存储 $S=\{m_1,\dots,m_n\}$，每条记忆带时间戳 $t_i$、重要性 $I_i$ 与向量 $e_i$。检索时对查询 $q$（向量 $e_q$）打分：

$$\text{score}(m_i)=\alpha\cdot\underbrace{\cos(e_q,e_i)}_{\text{相关性}}+\beta\cdot\underbrace{I_i}_{\text{重要性}}+\gamma\cdot\underbrace{e^{-\lambda (t_{\text{now}}-t_i)}}_{\text{新近性}}$$

取 top-$k$（Generative Agents 的经典做法：$\alpha=\beta=\gamma=1$，$\lambda$ 控制遗忘速度）。只有相关性一项时容易召回过时偏好，加上新近性才能让「用户上个月说喜欢红色、昨天说改喜欢蓝色」收敛到蓝色。

**压缩**是另一条主线。摘要把 $n$ 条历史压成一段 $s$，压缩率 $\rho=|s|/\sum|m_i|$，代价是信息损失：

$$\text{保留信息量} \approx H(S) - \Delta_{\text{summary}},\qquad \rho \downarrow \Rightarrow \Delta \uparrow$$

递归摘要有**误差累积**：摘要的摘要会不断丢掉细节数字。可行折中是「摘要 + 关键事实原文保留」——把姓名、金额、日期、ID 这类不可再生信息以结构化字段单独存，摘要只压叙述性内容。

## 3. 伪代码实现

参见 [`pseudocode/agent/memory.md`](../../pseudocode/agent/memory.md)。

实战代码：[`code/07-agent/plan_and_reflect_demo.py`](../../code/07-agent/plan_and_reflect_demo.py) 的 `ConversationMemory`（窗口 + 摘要 + 关键字召回）。

## 4. 关键细节与调优

- **写入策略比检索更关键**：不是所有对话都值得记。只写「可复用的事实与偏好」（"我在审计一部"、"报表口径用 IFRS"），不要写寒暄和过程性推理。
- **去重与冲突更新**：同一事实重复写入会让检索结果被同质内容占满。用「实体 + 属性」做键，新值覆盖旧值并保留时间戳；无法判定新旧时保留两条并标注时间，让模型自己取舍。
- **记忆污染**：模型自己编造的内容一旦写回长期记忆，会在后续会话里被当成事实反复引用。写入前应过滤「来自工具验证的事实」与「模型推测」，后者标记 `confidence`。
- **检索质量决定上限**：用固定窗口切记忆再向量化，会把「一句话偏好」切碎。记忆条目应**按语义单元（一条事实一条记录）**存储，而不是按字数切。
- **注入攻击**：从网页/文档抓来的内容写进记忆后，下次会作为「可信上下文」出现。写入时保留来源标记，注入时降权或加「以下为外部资料」的边界。
- **遗忘是特性**：过期信息（旧价格、旧负责人）必须能失效，否则 Agent 会自信地用错数据。给每条记忆加 `ttl` 或 `valid_until`。
- **隐私**：长期记忆里常有个人信息，需要可删除（按用户 ID 级联清理），并在日志中脱敏。

## 5. 实战案例

- [`plan_and_reflect_demo.py`](../../code/07-agent/plan_and_reflect_demo.py)：`ConversationMemory` 演示窗口滑动、要点摘要与关键字召回三层协作，并与 Planner / Reflector 串联。
- [`mini_agent_from_scratch.py`](../../code/07-agent/mini_agent_from_scratch.py)：工作记忆（scratchpad）如何随步数增长，以及为什么必须截断 Observation。

## 6. 扩展阅读

- Packer et al., *MemGPT: Towards LLMs as Operating Systems* (2023) — 把上下文当内存、外存分层调度。
- Park et al., *Generative Agents* (2023) — memory stream + 相关性/重要性/新近性打分的经典实现。
- 本仓库 [RAG 模块](../rag/vector-retrieval.md) — 长期记忆的检索层与 RAG 共用同一套向量检索原理。
