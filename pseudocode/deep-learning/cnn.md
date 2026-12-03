# 卷积层（im2col + 反向传播）

## 输入
- x：输入特征图，形状 (N, C_in, H, W)
- w：卷积核，形状 (C_out, C_in, kh, kw)
- b：偏置，形状 (C_out,)
- stride s，padding p

## 输出
- y：输出特征图，形状 (N, C_out, H_out, W_out)
- cache：反向所需中间量

## 伪代码
1. H_out = floor((H + 2p - kh) / s) + 1；W_out 同理
2. x_pad = PAD(x, p)                                  # (N, C_in, H+2p, W+2p)
3. # im2col：把每个滑动窗口摊平成列
4. cols = 形状 (C_in·kh·kw, N·H_out·W_out) 的矩阵
5. FOR 每个 (i, j) 输出位置:
6.     cols[:, (·, i, j)] = x_pad[:, :, i·s : i·s+kh, j·s : j·s+kw].FLATTEN()
7. # 卷积 → 矩阵乘
8. y = w.RESHAPE(C_out, -1) · cols                    # (C_out, N·H_out·W_out)
9. y = y.RESHAPE(C_out, N, H_out, W_out).TRANSPOSE(1,0,2,3) + b
10.
11. # ---------- 反向 ----------
12. dY = dy.TRANSPOSE(1,0,2,3).RESHAPE(C_out, -1)     # (C_out, N·H_out·W_out)
13. dW = dY · colsᵀ；db = Σ dY
14. dCols = w.RESHAPE(C_out, -1)ᵀ · dY
15. dx_pad = 0；FOR 每个窗口: dx_pad[对应位置] += dCols 的对应列（col2im 累加）
16. dx = CROP(dx_pad, p)                              # 去掉 padding 区域

## 复杂度分析
- 时间：O(N·H_out·W_out·C_out·C_in·kh·kw)，即输出元素数 × 每元素乘加次数
- 空间：cols 占 O(kh·kw·C_in·N·H_out·W_out)，是 im2col 的主要代价（约 k² 倍输入）
- 参数：kh·kw·C_in·C_out + C_out

## 说明
- 反向里 dx 的「累加」是卷积转置的本质：同一个输入像素被多个窗口使用，梯度要相加；
- padding 区域的梯度丢弃（不参与参数更新），因为那是补出来的 0；
- 池化反向：记录每个窗口 argmax 的位置，只把梯度回传给胜出的元素。
