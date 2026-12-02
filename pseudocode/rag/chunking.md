# 文档分块（Chunking with Overlap）

## 输入
- text：原始长文本
- chunk_size：每块字符数
- overlap：相邻块重叠字符数

## 输出
- chunks：文本块列表

## 伪代码
1. chunks = []
2. start = 0
3. WHILE start < len(text):
4.     end = min(start + chunk_size, len(text))
5.     chunk = text[start:end]
6.     chunks.append(chunk)
7.     IF end >= len(text): BREAK
8.     start = end - overlap    # 下一块回退 overlap，避免跨块语义被切断
9. RETURN chunks

## 说明
- chunk_size 太小：上下文不足、检索碎片化；太大：噪声多、成本高。中文常用 300-800 字符。
- overlap 一般取 chunk_size 的 10%-20%。
- 进阶：按语义边界切分（标题/段落/句子），而非硬切字符；Parent-Child 检索用小 chunk 匹配、大 chunk 生成。
