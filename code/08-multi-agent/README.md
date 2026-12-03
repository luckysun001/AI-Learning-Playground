# 多智能体系统 · 实战代码

> 状态：✅ 已完成（两个零依赖脚本 + 30 项离线测试）

本目录用**纯标准库**实现多智能体的两套核心机制，不需要任何 API Key 或第三方包：

| 脚本 | 内容 | 对应文档 |
|---|---|---|
| [mini_multi_agent.py](mini_multi_agent.py) | `Message` / `Blackboard` / `Role` / `Pipeline` / `Orchestrator` / `parse_tasks` / `topo_waves` | [orchestration-patterns.md](../../docs/multi-agent/orchestration-patterns.md) · [role-design.md](../../docs/multi-agent/role-design.md) · [communication.md](../../docs/multi-agent/communication.md) |
| [debate_consensus_demo.py](debate_consensus_demo.py) | `Proposal` / `weighted_vote` / `DebatePanel`（辩论 → 投票 → 裁决 → 兜底） | [consensus.md](../../docs/multi-agent/consensus.md) |

## 运行

```bash
cd code/08-multi-agent

python mini_multi_agent.py        # 流水线 + 中心调度两种拓扑
python debate_consensus_demo.py   # 一致 / 少数派翻盘 / 转人工 三种收敛情形
```

## 两种拓扑的差别（看输出即可感知）

| | 流水线 | 中心调度 |
|---|---|---|
| 结构 | A → B → C 固定顺序 | 分解 → 拓扑分层 → 派发 → 汇总 |
| 并行 | 无（严格串行） | 同层子任务可并发 |
| 出错 | 上游失败即终止 | 下游自动跳过并记录原因 |
| 适合 | 阶段清晰的加工 | 子任务异质、可分解 |

`mini_multi_agent.py` 里 `topo_waves()` 用 Kahn 算法分层，同时检测「依赖不存在」与「依赖成环」——这是调度类实现最容易漏的两处校验。

## 换成真实模型

每个 `Role` 持有一个 `llm(prompt) -> str`，替换 `ScriptedLLM` 即可：

```python
def llm(prompt: str) -> str:
    return client.chat(...).choices[0].message.content


researcher = Role("researcher", "只从材料提取事实", llm, '{"facts": [...]}')
writer = Role("writer", "只写小结，不新增事实", llm, "纯文本，3 句以内")
```

## 设计要点（也是测试覆盖点）

- **黑板只追加**：修正通过追加新消息表达，历史可回放、冲突可见；`trace(id)` 沿 `ref` 回溯因果链。
- **按需投影**：`read(recipient=..., types=..., budget=...)` 只给角色它该看的部分，避免上下文爆炸。
- **失败即消息**：角色异常转成 `error` 消息，调度器据此跳过下游，而不是静默超时。
- **权限隔离**：`Role.call_tool()` 只允许白名单内的工具，越权直接返回错误。
- **加权而非数票**：高置信少数派可以胜出（0.9 vs 0.45+0.4 的经典场景）。
- **不假装共识**：一致性不足且裁决者也不确定时返回 `needs_human`，并保留少数派意见。
