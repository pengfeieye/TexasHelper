"""Deep CFR 用的 infoset 特征编码。

输入 `(HUState, player)`，输出定长 numpy 张量。
设计目标：覆盖 infoset_key 里的全部信息，但用稠密特征替换字符串 key——
神经网络可以在 169 hand class / 20 equity bucket / 历史片段上做泛化。

特征布局（顺序固定，长度 = FEATURE_DIM）：
  [0:2]    position one-hot (SB, BB)
  [2:6]    round one-hot (PREFLOP, FLOP, TURN, RIVER)
  [6:175]  preflop 169-class one-hot（非 preflop 全 0）
  [175:195] postflop 20-bucket one-hot（preflop 全 0）
  [195:199] stack-bucket one-hot
  [199]    pot / starting_stack
  [200]    to_call / starting_stack
  [201]    my_remaining / starting_stack
  [202]    opp_remaining / starting_stack
  [203:251] history bag: 4 街 × 2 玩家 × 6 动作的累计 count，再除以 8 截断
  [251:257] 上一步动作 one-hot（无则全 0）
  [257]    上一步是不是对手动作（1.0/0.0）
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .abstraction import (
    ALL_ACTIONS,
    STACK_BUCKETS_BB,
    AbstractAction,
    hand_class_169,
    nearest_stack_bucket,
)

if TYPE_CHECKING:
    from .game_tree import HUState

# ---- 常量 ----
N_ACTIONS = len(ALL_ACTIONS)
ACTION_INDEX: dict[AbstractAction, int] = {a: i for i, a in enumerate(ALL_ACTIONS)}

_RANK_CHARS = "23456789TJQKA"
_169_CLASSES: list[str] = []
for i, r1 in enumerate(_RANK_CHARS):
    for j, r2 in enumerate(_RANK_CHARS):
        if i < j:
            continue
        if i == j:
            _169_CLASSES.append(f"{r1}{r2}")
        else:
            _169_CLASSES.append(f"{r1}{r2}s")
            _169_CLASSES.append(f"{r1}{r2}o")
HAND169_INDEX: dict[str, int] = {c: i for i, c in enumerate(_169_CLASSES)}
assert len(HAND169_INDEX) == 169, f"expected 169 hand classes, got {len(HAND169_INDEX)}"

N_BUCKETS = 20
N_STACK_BUCKETS = len(STACK_BUCKETS_BB)
STACK_BUCKET_INDEX = {b: i for i, b in enumerate(STACK_BUCKETS_BB)}

N_ROUNDS = 4
ROUND_INDEX = {"PREFLOP": 0, "FLOP": 1, "TURN": 2, "RIVER": 3}

# 偏移
_OFF_POS = 0
_OFF_ROUND = 2
_OFF_PRE169 = 6
_OFF_POSTBUCKET = _OFF_PRE169 + 169          # 175
_OFF_STACK = _OFF_POSTBUCKET + N_BUCKETS     # 195
_OFF_SCALARS = _OFF_STACK + N_STACK_BUCKETS  # 199
_OFF_HIST_BAG = _OFF_SCALARS + 4             # 203
_HIST_BAG_LEN = N_ROUNDS * 2 * N_ACTIONS     # 48
_OFF_LAST_ACT = _OFF_HIST_BAG + _HIST_BAG_LEN  # 251
_OFF_LAST_OPP = _OFF_LAST_ACT + N_ACTIONS    # 257
FEATURE_DIM = _OFF_LAST_OPP + 1               # 258


def _pre169_for_state(state: "HUState", player: int) -> int:
    from .game_tree import card_str
    h0, h1 = state.hole_cards[player]
    return HAND169_INDEX[hand_class_169((card_str(h0), card_str(h1)))]


def _bucket_for_state(state: "HUState", player: int) -> int:
    from .card_abstraction import hand_bucket
    from .game_tree import visible_board
    return hand_bucket(state.hole_cards[player], visible_board(state))


def encode_state(state: "HUState", player: int) -> np.ndarray:
    """把 (state, player) 编码成 FEATURE_DIM 维 float32 向量。"""
    from .game_tree import Round, opponent, remaining, to_call

    feat = np.zeros(FEATURE_DIM, dtype=np.float32)

    feat[_OFF_POS + player] = 1.0

    r_idx = ROUND_INDEX[state.round.value]
    feat[_OFF_ROUND + r_idx] = 1.0

    if state.round == Round.PREFLOP:
        feat[_OFF_PRE169 + _pre169_for_state(state, player)] = 1.0
    else:
        feat[_OFF_POSTBUCKET + _bucket_for_state(state, player)] = 1.0

    eff_bb = state.starting_stack / max(state.big_blind, 1)
    sb_bucket = nearest_stack_bucket(eff_bb)
    feat[_OFF_STACK + STACK_BUCKET_INDEX[sb_bucket]] = 1.0

    ss = max(1, state.starting_stack)
    pot = sum(state.invested_total)
    me = player
    opp = opponent(me)
    # 注意 to_call 取决于 state.to_act 视角；features 通常只在 player == to_act
    # 时被调用，但仍按 player 视角给出 my/opp 信息以便保持对称。
    if state.to_act == me:
        tc = to_call(state)
    else:
        tc = max(0, state.bet_this_round[me] - state.bet_this_round[opp])
    feat[_OFF_SCALARS + 0] = pot / ss
    feat[_OFF_SCALARS + 1] = tc / ss
    feat[_OFF_SCALARS + 2] = remaining(state, me) / ss
    feat[_OFF_SCALARS + 3] = remaining(state, opp) / ss

    for p, rnd, act in state.history:
        rid = ROUND_INDEX[rnd.value]
        aid = ACTION_INDEX[act]
        offset = _OFF_HIST_BAG + (rid * 2 + p) * N_ACTIONS + aid
        feat[offset] = min(1.0, feat[offset] + 1.0 / 8.0)

    if state.history:
        last_p, _last_r, last_a = state.history[-1]
        feat[_OFF_LAST_ACT + ACTION_INDEX[last_a]] = 1.0
        feat[_OFF_LAST_OPP] = 1.0 if last_p != player else 0.0

    return feat


def legal_action_mask(legal_actions: list[AbstractAction]) -> np.ndarray:
    """返回 N_ACTIONS 维 0/1 掩码。"""
    mask = np.zeros(N_ACTIONS, dtype=np.float32)
    for a in legal_actions:
        mask[ACTION_INDEX[a]] = 1.0
    return mask
