"""Minimal Kuhn poker：用于验证 MCCFR 实现正确性。

3 张牌 (J/Q/K)，2 玩家各 ante 1 chip，每人发 1 张。
玩家 0 先动；动作 'p'=pass/check/fold，'b'=bet/call。
合法行动序列（终局加 *）：
    pp*   pbp*   pbb*   bp*   bb*

12 个 infoset (每玩家 6 个: 3 张牌 × 2 历史)。
NE 已知，game value 为玩家 1 = -1/18。任何正确 CFR 实现的平均策略
exploitability 都应随训练单调降到 0。
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, replace

CARDS = ("J", "Q", "K")
ANTE = 1
_TERMINAL_HISTORIES = frozenset({"pp", "bp", "bb", "pbp", "pbb"})


@dataclass(frozen=True)
class KuhnState:
    cards: tuple[str, str]                # (player_0_card, player_1_card)
    history: str

    @property
    def to_act(self) -> int:
        if self.history in _TERMINAL_HISTORIES:
            return -1
        return len(self.history) % 2


# ---------- 与 mccfr.py 约定的游戏接口 ----------

def is_terminal(state: KuhnState) -> bool:
    return state.history in _TERMINAL_HISTORIES


def legal_actions(state: KuhnState) -> list[str]:
    return ["p", "b"]


def apply_action(state: KuhnState, action: str) -> KuhnState:
    return replace(state, history=state.history + action)


def infoset_key(state: KuhnState, player: int) -> str:
    return f"{state.cards[player]}|{state.history}"


def returns(state: KuhnState) -> tuple[float, float]:
    if not is_terminal(state):
        raise RuntimeError("not terminal")
    h = state.history
    c0, c1 = state.cards
    higher = 0 if "JQK".index(c0) > "JQK".index(c1) else 1

    if h == "pp":
        return (1.0, -1.0) if higher == 0 else (-1.0, 1.0)
    if h == "bp":
        return (1.0, -1.0)         # player 0 bet, 1 folded
    if h == "bb":
        return (2.0, -2.0) if higher == 0 else (-2.0, 2.0)
    if h == "pbp":
        return (-1.0, 1.0)         # 0 checked, 1 bet, 0 folded
    if h == "pbb":
        return (2.0, -2.0) if higher == 0 else (-2.0, 2.0)
    raise ValueError(h)


def initial_state_random(rng) -> KuhnState:
    """从 6 种发牌均匀采样。供 mccfr.train 用。"""
    deck = list(CARDS)
    rng.shuffle(deck)
    return KuhnState(cards=(deck[0], deck[1]), history="")


# ---------- 精确 exploitability ----------

_HISTORIES_BY_PLAYER = {0: ["", "pb"], 1: ["p", "b"]}


def all_infosets(player: int) -> list[tuple[str, str]]:
    return [(c, h) for c in CARDS for h in _HISTORIES_BY_PLAYER[player]]


def _eval(state: KuhnState, s0, s1, p: int) -> float:
    if is_terminal(state):
        return returns(state)[p]
    me = state.to_act
    legal = legal_actions(state)
    info = infoset_key(state, me)
    s = s0 if me == 0 else s1
    sigma = s.get(info, {a: 1.0 / len(legal) for a in legal})
    out = 0.0
    for a in legal:
        prob = sigma.get(a, 0.0)
        if prob == 0:
            continue
        out += prob * _eval(apply_action(state, a), s0, s1, p)
    return out


def expected_value(s0, s1, p: int) -> float:
    """E[utility for p] over 6 uniform deals。"""
    deals = [(c0, c1) for c0 in CARDS for c1 in CARDS if c0 != c1]
    total = 0.0
    for deal in deals:
        total += _eval(KuhnState(cards=deal, history=""), s0, s1, p)
    return total / len(deals)


def best_response_value(opp_strategy, p_br: int) -> float:
    """Exact BR value：枚举 p_br 的所有 64 种确定策略取最大。"""
    infosets = all_infosets(p_br)
    best = -float("inf")
    for actions in itertools.product(("p", "b"), repeat=len(infosets)):
        br = {
            f"{c}|{h}": {a: 1.0 if a == actions[i] else 0.0 for a in ("p", "b")}
            for i, (c, h) in enumerate(infosets)
        }
        if p_br == 0:
            v = expected_value(br, opp_strategy, 0)
        else:
            v = expected_value(opp_strategy, br, 1)
        if v > best:
            best = v
    return best


def exploitability(strategy_0, strategy_1) -> float:
    """BR_0(σ_1) + BR_1(σ_0)，2P 0-sum 总可剥削度，chips/hand。"""
    return best_response_value(strategy_1, 0) + best_response_value(strategy_0, 1)


def split_strategy_by_player(avg_strategy: dict) -> tuple[dict, dict]:
    """把 mccfr.average_strategy 按玩家拆成 (s0, s1) 用于 expected_value。"""
    s0, s1 = {}, {}
    p0_keys = {f"{c}|{h}" for c in CARDS for h in _HISTORIES_BY_PLAYER[0]}
    for key, dist in avg_strategy.items():
        if key in p0_keys:
            s0[key] = dist
        else:
            s1[key] = dist
    return s0, s1
