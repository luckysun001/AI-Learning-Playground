# 基础 RAG 流水线（索引 + 检索 + 生成）

## 输入
- documents：原始文档集合
- query：用户问题

## 输出
- answer：基于检索内容的回答
- sources：引用来源

## 伪代码 —— 离线索引阶段
1. FOR EACH doc IN documents:
2.     chunks = Split(doc, chunk_size=500, overlap=50)    # 分块，保留重叠防语义截断
3.     FOR EACH chunk IN chunks:
4.         vec = Embed(chunk.text)    # 向量化
5.         Store(chunk, vec, metadata={doc_id, chunk_index})

## 伪代码 —— 在线查询阶段
6. q_vec = Embed(query)
7. top_k = VectorSearch(q_vec, k=5)    # 近似最近邻检索
8. context = "\n\n".join([c.text FOR c IN top_k])
9. prompt = "基于以下资料回答问题：\n{context}\n\n问题：{query}"
10. answer = LLM.Generate(prompt)
11. RETURN answer, sources=[c.metadata FOR c IN top_k]

## 复杂度分析
- 索引：O(总字数)，一次性
- 查询：O(向量检索) + O(context 长度 · LLM 生成)

## 说明
- 检索质量决定上限，生成质量只决定下限——优先优化检索；
- 无 LLM 时可用抽取式回答（直接返回最相关片段）做离线演示。
