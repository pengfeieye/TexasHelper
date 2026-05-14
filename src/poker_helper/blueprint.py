"""Blueprint policy 接口与最小实现。

- `UniformBlueprint`：开发用 stub，对所有合法动作均匀。
- `TabularBlueprint`：从 numpy .npz 读取的查表 blueprint，
  训练脚本生成同格式即可即插即用。
- 后续可扩 `NeuralBlueprint`（Deep CFR policy net）。
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from .abstraction import ALL_ACTIONS, AbstractAction


class Blueprint(ABC):
    version: str = "unknown"

    @abstractmethod
    def policy(
        self,
        infoset_key: str,
        legal_actions: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        """返回 legal_actions 上的概率分布，sum=1。"""

    def ev(
        self,
        infoset_key: str,
        legal_actions: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        """每个动作的预期收益（bb 单位）。默认 0；表格 blueprint 重写。"""
        return {a: 0.0 for a in legal_actions}


class UniformBlueprint(Blueprint):
    """开发联调用的均匀策略。"""

    version = "uniform-stub-v0"

    def policy(
        self,
        infoset_key: str,
        legal_actions: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        if not legal_actions:
            raise ValueError("legal_actions must not be empty")
        p = 1.0 / len(legal_actions)
        return {a: p for a in legal_actions}


class TabularBlueprint(Blueprint):
    """查表 blueprint。

    .npz 文件结构：
        keys:  1D array[str]   长度 N
        probs: 2D array[float] (N, len(ALL_ACTIONS))，每行已归一化
        meta:  0D str          版本/训练参数等元信息
    未命中 key 时退化为 UniformBlueprint。
    """

    def __init__(self, path: str | Path, min_visits: int = 5):
        """Load tabular blueprint。

        min_visits: visit count 低于此阈值的 infoset 视为"训练不足"，
        policy()/ev() 会 fallback 到 uniform / 0。设 0 关闭 gating。
        旧 .npz（无 visits 字段）相当于不 gate。
        """
        path = Path(path)
        data = np.load(path, allow_pickle=True)
        self._keys: dict[str, int] = {k: i for i, k in enumerate(data["keys"].tolist())}
        self._probs: np.ndarray = data["probs"]
        # evs 与 visits 都是后加字段；旧 .npz 缺失时降级。
        self._evs: np.ndarray | None = data["evs"] if "evs" in data.files else None
        self._visits: np.ndarray | None = (
            data["visits"] if "visits" in data.files else None
        )
        self._min_visits = min_visits
        self._action_index: dict[AbstractAction, int] = {
            a: i for i, a in enumerate(ALL_ACTIONS)
        }
        meta = data["meta"] if "meta" in data.files else None
        self.version = str(meta) if meta is not None else f"tabular-{path.stem}"
        self._fallback = UniformBlueprint()

    def _undertrained(self, idx: int) -> bool:
        """该 infoset 是否 visit 太少，应该 fallback。"""
        if self._visits is None or self._min_visits <= 0:
            return False
        return int(self._visits[idx]) < self._min_visits

    def policy(
        self,
        infoset_key: str,
        legal_actions: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        idx = self._keys.get(infoset_key)
        if idx is None or self._undertrained(idx):
            return self._fallback.policy(infoset_key, legal_actions)
        row = self._probs[idx]
        raw = {a: float(row[self._action_index[a]]) for a in legal_actions}
        total = sum(raw.values())
        if total <= 0:
            return self._fallback.policy(infoset_key, legal_actions)
        return {a: v / total for a, v in raw.items()}

    def ev(
        self,
        infoset_key: str,
        legal_actions: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        if self._evs is None:
            return {a: 0.0 for a in legal_actions}
        idx = self._keys.get(infoset_key)
        if idx is None or self._undertrained(idx):
            return {a: 0.0 for a in legal_actions}
        row = self._evs[idx]
        return {a: float(row[self._action_index[a]]) for a in legal_actions}


def load_blueprint(path: str | Path | None, min_visits: int = 5) -> Blueprint:
    """path=None 返回 UniformBlueprint，否则返回 TabularBlueprint。"""
    if path is None:
        return UniformBlueprint()
    return TabularBlueprint(path, min_visits=min_visits)
