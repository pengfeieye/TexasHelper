"""把 TableState 翻译成 blueprint 查询，再翻回 Recommendation。

流程：
  1. 校验 state，算 effective_stack_bb、to_call/pot
  2. 把 history 里的 ActionEvent 解析成 AbstractAction
     - FOLD/CHECK/CALL/ALLIN：按 type 直接映射
     - BET/RAISE：按 amount/pot 倍数用 pseudo-harmonic 翻译到 [0.33, 0.66, 1.25]
  3. 用 abstraction.encode_history_item（与训练共用）拼 infoset_key
  4. 翻前用 169 hand class，翻后用 raw cards
  5. blueprint.policy(...) 返回概率分布
  6. 还原绝对 chip 量给 gRPC 响应
  7. EV 留 0.0（占位，后续接 advantage net 或 hand-vs-range equity）
"""
from __future__ import annotations

import random
from dataclasses import dataclass

from .abstraction import (
    BET_FRACTIONS,
    SIZED_BET_ACTIONS,
    AbstractAction,
    BetSizingContext,
    encode_history_item,
    hand_class_169,
    nearest_stack_bucket,
)
from .blueprint import Blueprint
from .translation import translate_bet


@dataclass
class HeroDecision:
    action: AbstractAction
    bet_fraction_of_pot: float
    amount_chips: int
    frequency: float
    ev_bb: float
    confidence: str  # blueprint / fallback


# 对手 BET/RAISE 翻译的目标集合 = 训练侧的 sized bets。
_DISCRETE_BET_FRACS: tuple[float, ...] = tuple(BET_FRACTIONS[a] for a in SIZED_BET_ACTIONS)


@dataclass
class TableStateLite:
    """从 protobuf 解耦的内部 state；service.py 负责 proto→lite 转换。"""
    hole_cards: tuple[str, ...]          # 如 ("As", "Kd")
    board: tuple[str, ...]
    hero_position: str                   # "SB" / "BB"
    effective_stack_chips: int
    pot_chips: int
    to_call_chips: int
    big_blind_chips: int
    hero_chips_invested: int
    # history 每项：(actor_name, street_name, action_type_name, amount_chips, pot_before)
    history: tuple[tuple[str, str, str, int, int], ...]


def legal_hero_actions(state: TableStateLite) -> list[AbstractAction]:
    """根据当前 state 列出 hero 合法离散动作。规则与 game_tree.legal_actions 对齐。"""
    actions: list[AbstractAction] = []
    if state.to_call_chips > 0:
        actions.append(AbstractAction.FOLD)
    actions.append(AbstractAction.CHECK_CALL)

    remaining = state.effective_stack_chips - state.hero_chips_invested
    if remaining <= state.to_call_chips:
        return actions

    pot_after_call = state.pot_chips + state.to_call_chips
    chips_for_raise = remaining - state.to_call_chips
    seen: set[int] = set()
    for a in SIZED_BET_ACTIONS:
        bet = int(round(pot_after_call * BET_FRACTIONS[a]))
        if bet < state.big_blind_chips:
            continue
        if bet >= chips_for_raise:
            continue
        if bet in seen:
            continue
        seen.add(bet)
        actions.append(a)
    actions.append(AbstractAction.ALLIN)
    return actions


def _proto_to_abstract(
    atype: str,
    amount: int,
    pot_before: int,
    rng: random.Random,
) -> AbstractAction:
    """proto ActionEvent → AbstractAction。BET/RAISE 走 pseudo-harmonic 翻译。"""
    if atype == "FOLD":
        return AbstractAction.FOLD
    if atype in ("CHECK", "CALL"):
        return AbstractAction.CHECK_CALL
    if atype == "ALLIN":
        return AbstractAction.ALLIN
    # BET / RAISE：把 amount/pot 倍数映射到 [0.33, 0.66, 1.25]
    denom = max(pot_before, 1)
    frac = amount / denom
    snapped = translate_bet(frac, _DISCRETE_BET_FRACS, rng=rng)
    if snapped <= BET_FRACTIONS[AbstractAction.BET_33]:
        return AbstractAction.BET_33
    if snapped <= BET_FRACTIONS[AbstractAction.BET_66]:
        return AbstractAction.BET_66
    return AbstractAction.BET_125


_STREET_LETTER_BY_BOARD_LEN = {3: "F", 4: "T", 5: "R"}


def _build_infoset_key(state: TableStateLite, rng: random.Random) -> str:
    """与 game_tree.infoset_key 共用同一格式。

    翻前：hole_repr = 169 hand class，board_repr = ""
    翻后：hole_repr = "b<bucket_id>"（equity 桶），board_repr = "F"/"T"/"R"
    """
    eff_bb = state.effective_stack_chips / max(state.big_blind_chips, 1)
    bucket = nearest_stack_bucket(eff_bb)

    n_board = len(state.board)
    if n_board == 0 and len(state.hole_cards) == 2:
        hole_repr = hand_class_169(state.hole_cards)
        board_repr = ""
    else:
        from .card_abstraction import card_from_str, hand_bucket
        hole_ids = tuple(card_from_str(c) for c in state.hole_cards)
        board_ids = tuple(card_from_str(c) for c in state.board)
        b_id = hand_bucket(hole_ids, board_ids)
        hole_repr = f"b{b_id}"
        board_repr = _STREET_LETTER_BY_BOARD_LEN.get(n_board, "")

    parts = [
        encode_history_item(
            actor, street, _proto_to_abstract(atype, amount, pot_before, rng)
        )
        for actor, street, atype, amount, pot_before in state.history
    ]
    history_repr = ",".join(parts)
    return f"{bucket}|{state.hero_position}|{hole_repr}|{board_repr}|{history_repr}"


def recommend(
    state: TableStateLite,
    blueprint: Blueprint,
    rng: random.Random | None = None,
    max_alternatives: int = 0,
) -> tuple[HeroDecision, list[HeroDecision]]:
    """主入口：返回 (best, alternatives)，按 frequency 降序。"""
    rng = rng or random.Random()
    legal = legal_hero_actions(state)
    key = _build_infoset_key(state, rng)
    dist = blueprint.policy(key, legal)
    evs = blueprint.ev(key, legal)

    sizing = BetSizingContext(
        pot_chips=state.pot_chips,
        to_call_chips=state.to_call_chips,
        effective_stack_chips=state.effective_stack_chips,
        hero_chips_invested=state.hero_chips_invested,
    )

    confidence = (
        "blueprint" if blueprint.version != "uniform-stub-v0" else "fallback"
    )

    decisions = [
        _to_decision(action, freq, evs.get(action, 0.0), sizing, confidence)
        for action, freq in dist.items()
    ]
    decisions.sort(key=lambda d: d.frequency, reverse=True)
    best = decisions[0]
    alts = decisions[1 : 1 + max_alternatives] if max_alternatives > 0 else []
    return best, alts


def _to_decision(
    action: AbstractAction,
    freq: float,
    ev_bb: float,
    sizing: BetSizingContext,
    confidence: str,
) -> HeroDecision:
    if action == AbstractAction.FOLD:
        return HeroDecision(action, 0.0, 0, freq, ev_bb, confidence)
    if action == AbstractAction.CHECK_CALL:
        return HeroDecision(action, 0.0, sizing.to_call_chips, freq, ev_bb, confidence)
    if action == AbstractAction.ALLIN:
        remaining = sizing.effective_stack_chips - sizing.hero_chips_invested
        pot_after_call = sizing.pot_chips + sizing.to_call_chips
        frac = remaining / max(pot_after_call, 1)
        return HeroDecision(action, frac, remaining, freq, ev_bb, confidence)
    frac = BET_FRACTIONS[action]
    amount = sizing.chips_for_bet_fraction(frac)
    return HeroDecision(action, frac, amount, freq, ev_bb, confidence)
