# Agent 记忆系统（Memory Store + Retrieval）

## 输入
- memory_store：长期记忆集合，每条含 {id, text, embedding, timestamp, importance, source}
- window_size：短期记忆保留的最近轮数
- top_k：长期记忆召回条数
- query：当前用户输入

## 输出
- context：拼装好的上下文（系统提示 + 摘要 + 召回记忆 + 最近对话）

## 伪代码
1. # 写入
2. FUNCTION WRITE(text, source, importance):
3.     IF IS_TRIVIAL(text) THEN RETURN          # 寒暄、过程性推理不写
4.     key = EXTRACT_ENTITY_ATTRIBUTE(text)      # 如 (用户, 报表口径)
5.     IF memory_store 存在同 key THEN
6.         覆盖旧值，保留 old_value 与 timestamp
7.     ELSE
8.         memory_store.ADD({text, EMBED(text), NOW(), importance, source})
9.
10. # 读取
11. FUNCTION RETRIEVE(query, top_k):
12.    q = EMBED(query)
13.    FOR EACH m IN memory_store:
14.        score(m) = α·COS(q, m.embedding) + β·m.importance + γ·EXP(-λ·(NOW() - m.timestamp))
15.    RETURN TOP_K(memory_store, score, top_k)
16.
17. # 压缩
18. FUNCTION BUILD_CONTEXT(session):
19.    recent = session.turns[-window_size:]
20.    IF session.turns 长度 > window_size THEN
21.        summary = SUMMARY(session.turns[:-window_size])     # 只压叙述性内容
22.        facts  = EXTRACT_FACTS(session.turns[:-window_size]) # 数字/日期/ID 保留原文
23.    recalled = RETRIEVE(session.last_user_message, top_k)
24.    RETURN SYSTEM_PROMPT + summary + facts + recalled + recent

## 复杂度分析
- 写入：O(1) 摊还（含一次 embedding）
- 检索：O(n) 暴力扫描，或 O(log n) 用 ANN 索引
- 上下文构建：O(window_size + top_k) 条消息的 token

## 说明
- 摘要会丢细节且误差递归累积，关键事实必须原文保留而非摘要；
- 模型自己推测的内容不应以高置信度写回，否则会形成「记忆污染」自强化；
- 过期信息需可失效（ttl / valid_until），否则 Agent 会拿旧数据自信作答。
