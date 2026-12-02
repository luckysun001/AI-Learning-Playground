# ReAct 循环（Reason + Act Loop）

## 输入
- question：用户问题
- tools：工具表 {名称 → (描述, 执行函数, 参数说明)}
- max_steps：最大步数（安全阀）
- llm：语言模型，输入 prompt 输出文本

## 输出
- answer：最终答案（可能为空，表示未完成）
- trace：轨迹 [(thought, action, action_input, observation), ...]
- stop_reason：final_answer / max_steps

## 伪代码
1. scratchpad = ""            # 工作记忆，逐步累积
2. FOR step = 1 TO max_steps:
3.     prompt = SYSTEM_PROMPT + TOOLS_DESCRIPTION(tools) + question + scratchpad
4.     raw = llm(prompt)
5.     IF 解析失败 THEN
6.         scratchpad += "Observation: 格式错误，请严格按 Thought/Action/Final Answer 输出"
7.         CONTINUE                      # 让模型自愈，而不是崩掉
8.     (thought, action, action_input, final) = PARSE(raw)
9.     IF final IS NOT NULL THEN
10.        RETURN (final, trace, "final_answer")
11.    IF action NOT IN tools THEN
12.        observation = "错误：未知工具 " + action
13.    ELSE
14.        observation = TRY tools[action].run(action_input)
15.                      CATCH e → "错误：" + TYPE(e) + ": " + MSG(e)
16.    observation = TRUNCATE(observation, observation_limit)
17.    trace.APPEND(step, thought, action, action_input, observation)
18.    scratchpad += "Thought: " + thought
19.                 + "\nAction: " + action
20.                 + "\nAction Input: " + JSON(action_input)
21.                 + "\nObservation: " + observation + "\n"
22. RETURN ("", trace, "max_steps")

## 复杂度分析
- 时间：O(T) 次模型调用 + 工具调用总耗时；T 为 max_steps
- 上下文：O(T · (|thought| + |observation|))，随步数线性增长 → 必须截断 observation
- 成本：与累计 token 成正比，注意每步都要重发全部历史

## 说明
- Observation 只能由外部执行器写入，模型不得伪造；
- 工具异常、参数错误一律转成 Observation 回填，避免整条轨迹作废；
- 没有 max_steps 的循环在工具持续返回空时会无限运行。
