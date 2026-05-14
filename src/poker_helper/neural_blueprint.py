"""Deep CFR 训出的 strategy net 包装成 Blueprint 接口。

V1：只支持以 HUState 为输入（policy_state(state, player, legal)）。
V2 接 gRPC server 时再补 TableStateLite 适配。

模型文件格式（torch.save 字典）：
  {
    "state_dict": OrderedDict,        # MLP weights
    "cfg": {                          # 重建 MLP 用
        "hidden": int,
        "n_layers": int,
        "feature_dim": int,
        "n_actions": int,
    },
    "meta": str,                      # JSON dump 的训练元信息
  }
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F

from .abstraction import AbstractAction
from .blueprint import Blueprint
from .deep_cfr import MLP
from .features import ACTION_INDEX, encode_state, legal_action_mask


class NeuralBlueprint(Blueprint):
    """Deep CFR 策略网络封装。仅供能拿到 HUState 的调用方使用（LBR、evaluator）。"""

    def __init__(self, model_path: str | Path, device: str = "cpu"):
        path = Path(model_path)
        ckpt = torch.load(path, map_location=device, weights_only=False)
        cfg = ckpt["cfg"]
        self._device = torch.device(device)
        self._net = MLP(
            in_dim=cfg["feature_dim"],
            hidden=cfg["hidden"],
            out_dim=cfg["n_actions"],
            n_layers=cfg["n_layers"],
        ).to(self._device)
        self._net.load_state_dict(ckpt["state_dict"])
        self._net.eval()
        self.version = f"deepcfr-{path.stem}"
        self._meta = ckpt.get("meta", "")

    def policy_state(
        self,
        state: Any,
        player: int,
        legal_actions: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        feat = encode_state(state, player)
        mask = legal_action_mask(legal_actions)
        return self._infer(feat, mask, legal_actions)

    def policy(
        self,
        infoset_key: str,
        legal_actions: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        raise NotImplementedError(
            "NeuralBlueprint 需要 HUState；调 policy_state(state, player, legal) 或用 query_policy()"
        )

    def ev_state(
        self,
        state: Any,
        player: int,
        legal_actions: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        return {a: 0.0 for a in legal_actions}

    def _infer(
        self,
        feat: np.ndarray,
        mask: np.ndarray,
        legal: list[AbstractAction],
    ) -> dict[AbstractAction, float]:
        with torch.no_grad():
            x = torch.from_numpy(feat).float().unsqueeze(0).to(self._device)
            logits = self._net(x).squeeze(0)
            m = torch.from_numpy(mask).float().to(self._device)
            logits = logits.masked_fill(m == 0, -1e9)
            probs = F.softmax(logits, dim=0).cpu().numpy()
        s = float(probs[[ACTION_INDEX[a] for a in legal]].sum())
        if s <= 0:
            p = 1.0 / max(len(legal), 1)
            return {a: p for a in legal}
        return {a: float(probs[ACTION_INDEX[a]]) / s for a in legal}


def query_policy(
    blueprint: Blueprint,
    state: Any,
    player: int,
    legal: list[AbstractAction],
    info_key_fn: Callable[[Any, int], str],
) -> dict[AbstractAction, float]:
    """神经 blueprint 走 state；表格/uniform blueprint 走 info_key。"""
    if isinstance(blueprint, NeuralBlueprint):
        return blueprint.policy_state(state, player, legal)
    return blueprint.policy(info_key_fn(state, player), legal)
