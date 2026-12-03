"""pytest 公共配置：路径注入 + 缺失依赖桩。

背景：本仓库的 ML 教学脚本（kmeans_scratch.py、case3_clustering_pca.py 等）
在模块级「import matplotlib」并 `matplotlib.use("Agg")`。CI 环境装了真实
matplotlib，但本地轻量环境（如 rag_demo）可能没有。为了让测试套件在这些环境
都能跑，这里在 matplotlib 不可用时注入一个最小桩模块，使导入成功、绘图调用
成 no-op。算法逻辑（我们要测的部分）完全不依赖绘图。

真实 matplotlib 已安装时（CI），下面的 try/except 会跳过桩逻辑，使用真包。
"""

import sys
import types
from pathlib import Path

# 把业务代码目录加入 sys.path，使测试可 `import linear_regression_gd` 等
ROOT = Path(__file__).resolve().parents[1]
CODE_DIR = ROOT / "code" / "01-traditional-ml"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

# 数学基础模块的实战脚本（numpy 实现，零依赖）
FUNDAMENTALS_DIR = ROOT / "code" / "00-fundamentals"
if str(FUNDAMENTALS_DIR) not in sys.path:
    sys.path.insert(0, str(FUNDAMENTALS_DIR))

# 深度学习模块的实战脚本（numpy 实现，零框架依赖）
DEEP_LEARNING_DIR = ROOT / "code" / "02-deep-learning"
if str(DEEP_LEARNING_DIR) not in sys.path:
    sys.path.insert(0, str(DEEP_LEARNING_DIR))

# Transformer 模块的实战脚本（numpy 实现，无重型依赖）
TRANSFORMER_DIR = ROOT / "code" / "03-transformer"
if str(TRANSFORMER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFORMER_DIR))

# 预训练与微调模块的实战脚本（numpy 实现，零依赖）
PRETRAIN_DIR = ROOT / "code" / "04-pretrain-finetune"
if str(PRETRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(PRETRAIN_DIR))

# 迁移学习模块的实战脚本（numpy 实现，零依赖）
TRANSFER_DIR = ROOT / "code" / "05-transfer-learning"
if str(TRANSFER_DIR) not in sys.path:
    sys.path.insert(0, str(TRANSFER_DIR))

# RAG 模块的实战脚本（numpy 实现，零 API Key）
RAG_DIR = ROOT / "code" / "06-rag"
if str(RAG_DIR) not in sys.path:
    sys.path.insert(0, str(RAG_DIR))

# Agent 模块的实战脚本（纯标准库，零 API Key）
AGENT_DIR = ROOT / "code" / "07-agent"
if str(AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(AGENT_DIR))

# 多智能体模块的实战脚本（纯标准库，零 API Key）
MULTI_AGENT_DIR = ROOT / "code" / "08-multi-agent"
if str(MULTI_AGENT_DIR) not in sys.path:
    sys.path.insert(0, str(MULTI_AGENT_DIR))


def _install_matplotlib_stub() -> None:
    """注入最小 matplotlib / matplotlib.pyplot 桩（仅当真实包不可用时）。"""

    class _NoOp:
        def __call__(self, *args, **kwargs):
            return _NoOp()

        def __getattr__(self, name):
            return _NoOp()

    mpl = types.ModuleType("matplotlib")
    mpl.use = lambda *a, **k: None
    mpl.rcParams = {}
    mpl.rc = types.ModuleType("matplotlib.rc")
    mpl.rcParams = {}
    sys.modules["matplotlib"] = mpl

    plt = types.ModuleType("matplotlib.pyplot")

    def _noop(*args, **kwargs):
        return None

    for name in [
        "figure",
        "scatter",
        "title",
        "legend",
        "tight_layout",
        "savefig",
        "show",
        "xlabel",
        "ylabel",
        "colorbar",
        "close",
        "axis",
        "grid",
        "hist",
        "plot",
        "imshow",
        "clf",
        "pause",
        "suptitle",
        "annotate",
        "bar",
        "text",
        "setp",
        "xticks",
        "yticks",
        "xlim",
        "ylim",
        "subplot",
        "subplot2grid",
        "style",
        "connect",
        "disconnect",
        "switch_backend",
    ]:
        setattr(plt, name, _noop)

    def _subplots(*args, **kwargs):
        return _NoOp(), _NoOp()

    plt.subplots = _subplots
    sys.modules["matplotlib.pyplot"] = plt


try:
    import matplotlib  # noqa: F401
except ImportError:
    _install_matplotlib_stub()
