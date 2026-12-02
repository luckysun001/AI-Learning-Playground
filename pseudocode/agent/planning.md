# 规划-执行-反思（Plan → Execute → Reflect）

## 输入
- goal：用户目标
- tools：可用工具
- max_replans：重新规划次数上限
- max_reflect_rounds：反思轮数上限

## 输出
- result：最终交付内容
- plan_log：每版计划
- reflection_log：[{draft, critique, score}, ...]

## 伪代码
1. plan = PLANNER(goal, tools)                  # 输出有序子任务列表
2. replans = 0
3. WHILE replans <= max_replans:
4.     done = []
5.     blocked = NULL
6.     FOR EACH step IN plan:
7.         result = EXECUTOR(step, context=done, tools=tools)
8.         IF result.blocked THEN
9.             blocked = result.reason
10.            BREAK
11.        done.APPEND(result)
12.    IF blocked IS NULL THEN BREAK
13.    replans += 1
14.    plan = PLANNER(goal, tools, done=done, blocked_at=blocked)   # 带失败原因重规划
15. draft = SYNTHESIZE(done)
16. FOR round = 1 TO max_reflect_rounds:
17.    critique = CRITIC(draft, goal)              # 必须给出可执行的修改项
18.    IF critique.issues IS EMPTY THEN BREAK
19.    new_draft = REVISE(draft, critique)
20.    reflection_log.APPEND(draft, critique, SCORE(new_draft, goal))
21.    IF SCORE 达标 THEN BREAK
22.    draft = new_draft
23. RETURN draft

## 复杂度分析
- 模型调用：1（规划）+ |plan|（执行）+ 1（综合）+ 2·K（反思）+ replans·1
- 时间：执行步骤可并行的应并发，关键路径由依赖图决定

## 说明
- 计划粒度 = 一次工具调用或一次纯推理；过粗执行器无从下手，过细浪费 token；
- 重规划必须有次数上限，否则会陷入同因失败的死循环；
- 反思轮数 2~3 轮后收益饱和，优先用外部可验证信号（测试、schema、断言）代替模型自评。
