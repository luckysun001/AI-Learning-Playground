# 多智能体编排（Orchestrator-Worker / Pipeline）

## 输入
- goal：总目标
- roles：角色表 {角色名 → (system 提示, 工具集, 输出契约)}
- board：共享黑板（只追加消息）
- max_rounds：协商轮数上限

## 输出
- result：最终产物
- transcript：完整消息轨迹
- stop_reason：done / max_rounds / error

## 伪代码
1. # ---------- 拓扑 A：流水线 ----------
2. FUNCTION PIPELINE(stages, goal):
3.     payload = goal
4.     FOR EACH stage IN stages:                 # stage = (角色名, 任务模板)
5.         msg = board.POST(sender="orchestrator", recipient=stage.role,
6.                          type="task", payload={task: TEMPLATE(stage, payload)})
7.         out = roles[stage.role].HANDLE(msg, context=board.READ(recipient=stage.role))
8.         IF out.error THEN
9.             board.POST(type="error", ref=msg.id, payload=out)
10.            RETURN (NULL, board, "error")      # 流水线无回退，上游错误即终止
11.        board.POST(sender=stage.role, type="result", ref=msg.id, payload=out)
12.        payload = out                          # 原文继续传，不做摘要
13.    RETURN (payload, board, "done")
14.
15. # ---------- 拓扑 B：中心调度 ----------
16. FUNCTION ORCHESTRATE(goal, workers):
17.    plan = DECOMPOSE(goal, roles=workers)      # [{id, role, task, depends_on}, ...]
18.    ASSERT 每个 plan.role IN workers ELSE 重规划或报错
19.    results = {}
20.    FOR EACH wave IN TOPOLOGICAL_WAVES(plan):  # 无依赖的同波次并行
21.        FOR EACH item IN wave (并行):
22.            msg = board.POST(recipient=item.role, type="task", payload=item.task)
23.            out = workers[item.role].HANDLE(msg)
24.            results[item.id] = out
25.            board.POST(sender=item.role, type="result", ref=msg.id, payload=out)
26.    final = SYNTHESIZE(goal, results)          # 汇总角色，只读原始 result
27.    RETURN (final, board, "done")
28.
29. # ---------- 公共：角色执行 ----------
30. FUNCTION HANDLE(msg, context):
31.     prompt = system + 输出契约 + 任务 + FILTER(context, recipient=me)
32.     RETURN TRY llm(prompt) CATCH e → {error: e}

## 复杂度分析
- 流水线：模型调用 = 角色数 n，延迟 ≈ n × 单次延迟（串行）
- 中心调度：调用 = 1（分解）+ n（工人）+ 1（汇总），工人层可并行，延迟 ≈ 2 × 单次延迟
- 成本：两者均为 O(n) 次调用；层级每深一层，信息保留率乘 ρ（压缩率）

## 说明
- 子任务必须带显式契约（输入、输出格式、交付对象），否则汇总时字段对不上；
- 工人失败要作为 error 消息写回黑板，由调度者决定重派/降级，不能静默丢弃；
- 关键产物传原文或引用 id，不要层层摘要，避免 ρ^L 衰减。
