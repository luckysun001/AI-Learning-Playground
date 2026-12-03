# 循环神经网络（前向 + BPTT）

## 输入
- X：序列输入，形状 (T, m, d_in)
- y：序列级标签（many-to-one），形状 (m,)
- 参数：W_xh (d_in, h)、W_hh (h, h)、b_h (h,)、W_hy (h, K)、b_y (K,)

## 输出
- loss：标量
- grads：{dW_xh, dW_hh, db_h, dW_hy, db_y}

## 伪代码
1. h_0 = 0
2. FOR t = 1 TO T:
3.     z_t = X_t · W_xh + h_{t-1} · W_hh + b_h
4.     h_t = tanh(z_t)
5.     cache[t] = (X_t, h_{t-1}, h_t)
6. logits = h_T · W_hy + b_y
7. loss, dlogits = SOFTMAX_CE(logits, y)
8.
9. # ---------- BPTT ----------
10. dW_hy = h_Tᵀ · dlogits；db_y = Σ dlogits
11. dh = dlogits · W_hyᵀ
12. dW_xh = 0；dW_hh = 0；db_h = 0
13. FOR t = T DOWNTO 1:
14.     dz = dh * (1 - h_t²)                    # tanh 导数
15.     dW_xh += X_tᵀ · dz
16.     dW_hh += h_{t-1}ᵀ · dz
17.     db_h  += Σ dz
18.     dh = dz · W_hhᵀ                          # 传给上一时间步
19. CLIP_GLOBAL_NORM({dW_xh, dW_hh, ...}, max_norm)

## 复杂度分析
- 时间：O(T·(m·d_in·h + m·h²))，无法并行（h_t 依赖 h_{t-1}）
- 空间：O(T·m·h) 存所有隐状态（BPTT 的显存代价）

## 说明
- dh 每回传一步就乘一次 W_hhᵀ，谱半径 <1 时梯度指数衰减（消失），>1 时爆炸；
- 梯度裁剪按全局范数（而非逐元素），能保住方向；
- W_hh 用正交初始化（谱半径≈1）可显著延缓消失；
- 长序列用 truncated BPTT：每 K 步截断回传，牺牲超长依赖换稳定。
