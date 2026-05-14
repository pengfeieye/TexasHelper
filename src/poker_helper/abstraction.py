"""离散 bet 抽象 + stack 分桶 + 共享 infoset 编码。

训练侧（mccfr / game_tree）和推理侧（inference）必须用同一份定义；
改动这里要重新训练 blueprint。
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class AbstractAction(str, Enum):
    FOLD = "fold"
    CHECK_CALL = "check_call"
    BET_33 = "bet_33"      # 0.33x pot
    BET_66 = "bet_66"      # 0.66x pot
    BET_125 = "bet_125"    # 1.25x pot
    ALLIN = "allin"


BET_FRACTIONS: dict[AbstractAction, float] = {
    AbstractAction.BET_33: 0.33,
    AbstractAction.BET_66: 0.66,
    AbstractAction.BET_125: 1.25,
}

SIZED_BET_ACTIONS: tuple[AbstractAction, ...] = (
    AbstractAction.BET_33,
    AbstractAction.BET_66,
    AbstractAction.BET_125,
)

ALL_ACTIONS: tuple[AbstractAction, ...] = tuple(AbstractAction)


# Effective-stack 分桶（big blinds）。推理时取最近邻；训练每桶一个 .npz。
STACK_BUCKETS_BB: tuple[int, ...] = (20, 50, 100, 200)


def nearest_stack_bucket(effective_stack_bb: float) -> int:
    if effective_stack_bb <= 0:
        raise ValueError(f"effective_stack_bb must be positive, got {effective_stack_bb}")
    return min(STACK_BUCKETS_BB, key=lambda b: abs(b - effective_stack_bb))


@dataclass(frozen=True)
class BetSizingContext:
    """计算 bet 大小所需的上下文。所有金额单位统一为 chips。"""
    pot_chips: int
    to_call_chips: int
    effective_stack_chips: int
    hero_chips_invested: int

    def chips_for_bet_fraction(self, fraction: float) -> int:
        """把 pot 倍数翻译成绝对下注 chips（按 call 后的 pot 计算）。"""
        pot_after_call = self.pot_chips + self.to_call_chips
        raw = int(round(pot_after_call * fraction))
        max_bet = self.effective_stack_chips - self.hero_chips_invested
        return max(0, min(raw, max_bet))


# ---------- 共享 infoset 编码 ----------

_RANK_CHARS = "23456789TJQKA"
_RANK_VALUE = {c: i for i, c in enumerate(_RANK_CHARS)}


def hand_class_169(hole_cards: tuple[str, str]) -> str:
    """把 2 张手牌映射到 169 个翻前同构类。

    例：('As', 'Kh') -> 'AKo'；('As', 'Ks') -> 'AKs'；('As', 'Ah') -> 'AA'。
    输入格式必须是 'Rs' 形式（rank ∈ 23456789TJQKA，suit ∈ cdhs）。
    """
    if len(hole_cards) != 2:
        raise ValueError(f"need 2 hole cards, got {len(hole_cards)}")
    r1, s1 = hole_cards[0][0], hole_cards[0][1]
    r2, s2 = hole_cards[1][0], hole_cards[1][1]
    if _RANK_VALUE[r1] < _RANK_VALUE[r2]:
        r1, r2, s1, s2 = r2, r1, s2, s1
    if r1 == r2:
        return f"{r1}{r2}"
    return f"{r1}{r2}{'s' if s1 == s2 else 'o'}"


def _encode_action(action: AbstractAction) -> str:
    if action == AbstractAction.FOLD:
        return "F"
    if action == AbstractAction.CHECK_CALL:
        return "C"
    if action == AbstractAction.ALLIN:
        return "A"
    return f"B{BET_FRACTIONS[action]:.2f}"


def encode_history_item(player_pos: str, round_name: str, action: AbstractAction) -> str:
    """单步编码：player_pos ∈ {'SB','BB'}，round_name ∈ {'PREFLOP','FLOP','TURN','RIVER'}。"""
    return f"{player_pos[0]}{round_name[0]}{_encode_action(action)}"


def encode_history(items: Sequence[tuple[str, str, AbstractAction]]) -> str:
    """整段历史编码，逗号分隔。"""
    return ",".join(encode_history_item(p, r, a) for p, r, a in items)
