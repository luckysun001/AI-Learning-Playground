# 黑板消息协议（Blackboard Message Protocol）

## 输入
- role：当前角色名
- board：只追加的消息日志 [{id, sender, recipient, type, ref, payload}]
- budget：本角色允许读取的最大消息数

## 输出
- context：投影后的上下文（只含与本角色相关的消息）
- 新消息：{sender, recipient, type, ref, payload}

## 伪代码
1. FUNCTION POST(sender, recipient, type, payload, ref=NULL):
2.     msg = {id: NEXT_ID(), sender, recipient, type, ref, payload, ts: NOW()}
3.     board.APPEND(msg)             # 只追加，不修改历史
4.     RETURN msg
5.
6. FUNCTION READ(role, types=NULL, since=NULL):
7.     VIEW = board.FILTER(m →
8.              (m.recipient = role OR m.recipient = "*")     # 定向或广播
9.              AND (types = NULL OR m.type IN types)
10.             AND (since = NULL OR m.ts >= since))
11.    IF LEN(VIEW) > budget THEN VIEW = VIEW[-budget:]      # 只保留最近 budget 条
12.    RETURN VIEW
13.
14. FUNCTION TRACE(ref):            # 沿 ref 链回溯因果
15.    chain = []
16.    WHILE ref IS NOT NULL:
17.        m = board.GET(ref)
18.        chain.PUSH(m)
19.        ref = m.ref
20.    RETURN REVERSE(chain)
21.
22. # 角色执行时只投影相关上下文
23. context = READ(role, types=["task", "critique"], since=current_round_start)
24. out = role.HANDLE(context)
25. POST(role, "*", "result", out, ref=task_msg.id)

## 复杂度分析
- 追加：O(1)
- 读取：O(n) 过滤（n 为消息总数），可用 (recipient, type) 建索引降为 O(k)
- 上下文大小：O(budget) 条消息，与总消息数解耦

## 说明
- 消息不可变是冲突可见性的前提：修正通过追加「修订版」表达，而不是覆盖；
- 大产物（长文档、表格）存外部存储，消息里只放引用，避免每次读黑板都付巨额 token；
- type 建议固定枚举：task / result / critique / vote / error，便于机器处理。
