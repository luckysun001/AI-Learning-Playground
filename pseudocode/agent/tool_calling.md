# 工具调用（Tool Calling）

## 输入
- tool_specs：工具声明列表，每项含 name、description、parameters(JSON Schema)
- messages：对话历史（含用户问题与之前的工具结果）
- llm：支持结构化输出的语言模型

## 输出
- tool_calls：待执行的调用列表 [{name, arguments, call_id}, ...]（可能为空）
- final_text：模型的自然语言回复（当 tool_calls 为空时）

## 伪代码
1. REPEAT
2.     response = llm.complete(messages, tools=tool_specs)
3.     IF response.tool_calls IS EMPTY THEN
4.         RETURN ([], response.text)
5.     FOR EACH call IN response.tool_calls:
6.         spec = tool_specs[call.name]
7.         IF spec IS NULL THEN
8.             result = {"error": "unknown_tool", "name": call.name}
9.         ELSE IF NOT VALIDATE(call.arguments, spec.parameters) THEN
10.            result = {"error": "invalid_arguments", "expected": spec.parameters}
11.        ELSE
12.            result = TRY spec.run(call.arguments)
13.                     CATCH e → {"error": TYPE(e), "message": MSG(e)}
14.        messages.APPEND(role="tool", call_id=call.call_id, content=JSON(result))
15.    # 多个无依赖的 call 可并发执行后统一回填
16. UNTIL 达到最大轮数

## 复杂度分析
- 时间：O(轮数 × (模型延迟 + 最慢工具延迟))；并发执行可把并列工具降为一次最慢
- 空间：messages 随轮数增长，工具结果需按大小截断

## 说明
- 模型只生成调用意图，执行永远发生在宿主侧，宿主必须校验参数；
- 副作用工具（写库 / 发信 / 支付）需要幂等键或人工确认；
- 工具返回值是不可信数据，注入上下文前应加边界标记，不能当指令执行。
