# AI-Learning-Playground

[![CI](https://github.com/luckysun001/AI-Learning-Playground/actions/workflows/ci.yml/badge.svg)](https://github.com/luckysun001/AI-Learning-Playground/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

> 系统化人工智能学习开源项目：从传统机器学习到多智能体系统，配套「原理讲解 + 标准伪代码 + 可运行实战」三重学习路径。

本项目的目标是帮助 AI 学习者建立「理论—算法—工程」三位一体的知识体系。每个知识点都提供：

1. **原理讲解**（`docs/`）——核心概念、数学推导、关键细节与调优经验；
2. **标准伪代码**（`pseudocode/`）——语言无关、可读性优先，专注算法逻辑本身；
3. **可运行实战**（`code/`）——数据 + 代码 + 依赖，尽量一键跑通。

---

## 🗂️ 模块概览与进度

| 模块 | 目录 | 状态 |
|---|---|---|
| 数学基础 & Python 编程 | `docs/fundamentals/` · `code/00-fundamentals/` | ✅ 已完成（线性代数 / 概率与信息论 / 梯度与凸性 / Python 工程化，8 个纯 NumPy 脚本） |
| 传统机器学习 | `docs/traditional-ml/` · `code/01-traditional-ml/` | ✅ 已完成 |
| 深度学习基础 | `docs/deep-learning/` · `code/02-deep-learning/` | ✅ 已完成（反向传播 / CNN / RNN / 优化器 / 正则化，NumPy 手写） |
| Transformer 架构 | `docs/transformer/` · `code/03-transformer/` | ✅ 已完成（自注意力 / 多头 / 位置编码） |
| 预训练与微调 | `docs/pretrain-finetune/` · `code/04-pretrain-finetune/` | ✅ 已完成（预训练目标 / 数据与缩放定律 / 全参微调 / LoRA·QLoRA / SFT，NumPy 实现） |
| 迁移学习 | `docs/transfer-learning/` · `code/05-transfer-learning/` | ✅ 已完成（微调策略 / 域适应 / DANN / 小样本，NumPy 实现） |
| RAG 检索增强生成 | `docs/rag/` · `code/06-rag/` | ✅ 已完成（向量检索 / 分块 / 评估，零 Key 实战） |
| Agent 智能体 | `docs/agent/` · `code/07-agent/` | ✅ 已完成（ReAct / 工具调用 / MCP / 规划反思 / 记忆，零 Key 实战） |
| 多智能体系统 | `docs/multi-agent/` · `code/08-multi-agent/` | ✅ 已完成（协作拓扑 / 角色 / 通信 / 共识，零 Key 实战） |

图例：✅ 已完成 · 🚧 进行中 · 📅 规划中

---

## 🧭 学习路线（递进）

```
数学基础 & Python 编程
    ↓
传统机器学习（监督 / 无监督 / 集成 / 评估 / 特征工程）
    ↓
深度学习基础（CNN / RNN / 优化器 / 正则化）
    ↓
Transformer 架构（自注意力、编码器-解码器）
    ↓
预训练 & 微调 & 迁移学习
    ↓
RAG 检索增强生成
    ↓
单智能体系统
    ↓
多智能体协作系统
```

---

## 🚀 快速开始

```bash
git clone https://github.com/luckysun001/AI-Learning-Playground.git
cd AI-Learning-Playground

# 按需安装依赖（分级，详见下方说明）
pip install -r requirements-base.txt     # 传统机器学习所需
# pip install -r requirements-dl.txt     # 深度学习
# pip install -r requirements-llm.txt    # 大模型 / RAG / Agent
# pip install -r requirements-full.txt   # 全部
```

### 跑通第一个案例（传统机器学习 · 从零线性回归）

```bash
cd code/01-traditional-ml
python linear_regression_gd.py
```

脚本会：用梯度下降从零实现线性回归 → 与 `sklearn` 的 `LinearRegression` 对比 → 打印均方误差。

---

## 📖 使用方式

1. 先读 `docs/<模块>/` 下的原理讲解，建立直觉；
2. 再看 `pseudocode/<模块>/` 下的标准伪代码，把握算法骨架；
3. 最后运行 `code/<NN-模块>/` 下的实战代码，把理论落到工程。

---

## 🤝 贡献指南

欢迎社区共建！新增知识点、补充伪代码、提交实战案例、修复 Bug、润色文档都极度需要。

- 完整贡献流程、分支策略、提交规范见 **[CONTRIBUTING.md](CONTRIBUTING.md)**；
- 单篇知识点文档请遵循 `docs/traditional-ml/_template.md` 提供的六段模板；
- 伪代码请遵循 `pseudocode/_format.md` 提供的统一格式。

---

## 📦 依赖分级

| 文件 | 用途 |
|---|---|
| `requirements-base.txt` | 数学 / 传统机器学习（NumPy、Pandas、scikit-learn、Matplotlib） |
| `requirements-dl.txt` | 深度学习（PyTorch、PyTorch-Lightning、TensorBoard） |
| `requirements-llm.txt` | 大模型 / RAG / Agent（Transformers、LangChain、Chroma、OpenAI 等） |
| `requirements-full.txt` | 以上全部 |

---

## 🧪 测试

仓库为 `code/` 下的「从零实现」算法提供了 pytest 基线测试（共 417 项），覆盖数学基础（SVD / 特征分解 / 低秩近似 / 条件数 / PCA / 白化 / 熵与交叉熵 / 贝叶斯共轭 / 平滑 / 偏差-方差 / 差分收敛阶 / 凸性判据 / 收敛率 / Newton 二次收敛 / 向量化与视图语义 / 浮点累加误差 / 断言容差 / 随机种子可复现性），
线性回归 / 逻辑回归 / 决策树（CART）/ K-Means / WOE-IV / 客户流失特征工程，深度学习基础（反向传播 / CNN / RNN / 优化器 / 正则化），
Transformer（自注意力 / 多头 / 位置编码），预训练与微调（MLM 掩码策略 / Scaling Law 拟合 / LoRA 梯度 / NF4 量化 / SFT 损失掩码），
迁移学习（微调策略 / MMD·CORAL 对齐 / 梯度反转 / 原型网络 / MAML），
RAG（分块 / 混合检索 / 评估），Agent（ReAct 循环 / 工具调用 / MCP 协议 / 规划反思 / 记忆），
多智能体（黑板 / 流水线 / 中心调度 / 辩论共识），以及案例脚本的端到端冒烟。
深度学习及之后的七个模块全部零 API Key、确定性可复现。

```bash
pip install -r requirements-base.txt
pytest                 # 运行全部测试（testpaths=tests）
pytest -o addopts=""   # 跳过覆盖率收集，跑得更快
```

> 说明：`kmeans_scratch.py`、`case3_clustering_pca.py` 在模块级 `import matplotlib`。
> CI 已安装 matplotlib；本地若未安装，测试会自动注入最小桩，使导入与算法逻辑测试照常进行。

### 持续集成 (CI)

所有改动都经过 GitHub Actions 自动验证（`.github/workflows/ci.yml`）：

- **触发条件**：`push` 与 `pull_request` 均覆盖 `main` 与 `dev` 分支
- **运行环境**：Ubuntu，Python 3.11 / 3.12 双版本矩阵（`fail-fast: false`）
- **验证内容**：
  1. `black --check` + `isort --check-only` 代码格式校验
  2. 全部 Python 文件 `py_compile` 语法检查
  3. 从零实现脚本冒烟测试（`linear_regression_gd.py` / `kmeans_scratch.py`）
  4. `pytest -q` 运行基线测试套件

> **依赖版本约束**：`requirements-{base,dl,llm}.txt` 采用「下限 `>=` + 上限 `<` 下一个破坏性版本」区间约束（如 `torch>=2.1,<3.0.0`、`transformers>=4.40,<6.0.0`），分级安装、阻止未来破坏性升级。

---

## 🔗 相关项目

本仓库专注「**为什么**能这么用」——把算法原理和代码实现讲透。

如果你更想先看「AI 到底能怎么用在具体的工作和行业里」，推荐作者的另一个开源项目：

> ### 📚 [开源 AI 实战指南（ai-education）](https://github.com/luckysun001/ai-education)
> 20 万字，覆盖 8 大行业 + 7 大职业 + 无代码实战，
> 全部是可直接复制使用的 Prompt 模板与工具选型建议。

| | 本仓库 | ai-education |
|---|---|---|
| **面向谁** | AI 学习者、想搞懂原理的人 | 普通职场人、非技术背景 |
| **讲什么** | 算法原理、伪代码、可运行代码 | 场景 Prompt、工具选型、避坑指南 |
| **解决什么** | 建立完整知识体系 | 今天就能用起来 |
| **要不要写代码** | 需要跑代码 | 基本不用 |

**两者互补**：实战指南解决「怎么用」，本仓库解决「为什么能用」。

---

## 📝 更新日志

版本变更与模块进度记录见 **[CHANGELOG.md](CHANGELOG.md)**。

---

## 📄 许可证

本项目基于 [MIT License](LICENSE) 开源。

> 注：部分内容由 AI 辅助生成，已在各文档中标注；代码与算法实现均经过人工复核，可放心学习与二次创作。
