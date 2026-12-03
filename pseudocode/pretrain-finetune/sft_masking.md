# 指令微调的损失掩码（SFT Loss Masking）

## 输入
- $\mathcal{D}=\{(x^{(i)}_{\text{inst}}, y^{(i)})\}$：指令-回答对
- $\text{Template}(\cdot)$：对话模板，把角色与内容拼成 token 序列
- $L$：打包后的序列长度
- $\text{IGNORE}=-100$：损失忽略标记

## 输出
- $(\text{input\_ids}, \text{labels}, \text{position\_ids}, \text{segment\_ids})$ 批次
- 损失只在回答段回传

## 伪代码
```
1. // ---------- 步骤 1：模板化 ----------
2. FUNCTION build(inst, resp):
3.     prefix = "<|im_start|>user\n" + inst + "<|im_end|>\n<|im_start|>assistant\n"
4.     answer = resp + "<|im_end|>"                    // EOS 必须加！
5.     tokens = tokenize(prefix + answer)
6.     n_prefix = len(tokenize(prefix))                // 回答起始位置
7.     RETURN tokens, n_prefix
8.
9. // ---------- 步骤 2：构造 labels（核心）----------
10. FUNCTION make_labels(tokens, n_prefix):
11.     labels = 复制 tokens
12.     FOR i FROM 0 TO n_prefix - 1:
13.         labels[i] = IGNORE                          // 掩掉指令段
14.     FOR i WHERE tokens[i] == PAD:
15.         labels[i] = IGNORE                          // 掩掉 padding
16.     RETURN labels
17.
18. // ---------- 步骤 3：打包（多条样本共享一个窗口）----------
19. buffer = []；position_ids = []；segment_ids = []；seg = 0
20. FOR 每条样本 (tokens, labels) IN D:
21.     IF len(buffer) + len(tokens) > L THEN
22.         输出一个打包样本；清空 buffer；seg = 0
23.     buffer += tokens
24.     position_ids += [0, 1, ..., len(tokens)-1]      // 每条样本从 0 重新计数
25.     segment_ids += [seg] * len(tokens)              // 标记归属，用于块对角掩码
26.     seg += 1
27.
28. // ---------- 步骤 4：前向与损失 ----------
29. attention_mask[i][j] = 1 IF segment_ids[i] == segment_ids[j] ELSE 0
30. logits = Model(input_ids, position_ids, attention_mask)
31. loss = CrossEntropy(logits, labels, ignore_index=IGNORE)
32. // 等价于：loss = -Σ_{t ∈ resp} log p(y_t | prefix, y_<t) / |resp|
33.
34. // ---------- 步骤 5：自检（必须做）----------
35. 断言：第一个 labels ≠ IGNORE 的位置 == 回答的第一个 token
36. 断言：回答末尾的 token 是 EOS
```

## 复杂度分析
- 时间：与普通语言模型训练相同，$\mathcal{O}(\text{steps}\cdot L^2 d)$；打包后有效 token 利用率从 30%~50% 提升到 ~100%，**吞吐提升 2~3 倍**
- 空间：块对角掩码额外 $\mathcal{O}(L^2)$（可用 `cu_seqlens` 变长接口避免显式掩码）
- 监督信号：仅为总 token 数的回答占比（典型 30%~60%）

## 实现要点
1. **只 mask 掉 prompt 是 SFT 的第一原则**：不 mask 会教模型"生成用户提问"，导致指令跟随能力下降、出现自问自答或复述。
2. **每轮 assistant 回复都算 loss，user 轮次和历史回复都 mask**：多轮对话里历史回复是上下文而非预测目标。
3. **EOS 必须被监督**：把 EOS 也 mask 掉，模型学不会停止，表现为无限生成。
4. **打包必须配 position_ids 与 segment mask**：只做拼接不做隔离，样本间会互相"看到"，产生虚假关联。
5. **自检断言成本极低收益极高**：`第一个非 -100 位置 == 回答起点` 这一条断言能拦住绝大多数掩码实现错误。
6. **特殊 token 需在词表中**：若 `<|im_start|>` 被切成多个普通 token，角色边界模糊，模板不再可靠。
