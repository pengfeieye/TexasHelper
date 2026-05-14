"""自有 HU NLHE 游戏树（无 OpenSpiel 依赖）。

只支持 heads-up（无副池）。动作集严格使用 abstraction.py 的 5 档：
FOLD / CHECK_CALL / BET_33 / BET_66 / BET_125 / ALLIN。

设计要点：
- 5 张公牌在初始化时一次性发出，按 round 决定可见部分；CFR 不在牌面上做 chance node。
- Round 推进规则：双方都 acted 且 bet_this_round 相等 → advance。
- All-in 后剩余街自动跳到 RIVER 摊牌。
- infoset_key 与 inference 共用编码（abstraction.encode_history_item）。
"""
from __future__ import annotations

import random
from dataclasses import dataclass, replace
from enum import Enum
from typing import Optional

from .abstraction import (
    BET_FRACTIONS,
    SIZED_BET_ACTIONS,
    AbstractAction,
    encode_history_item,
    hand_class_169,
    nearest_stack_bucket,
)


class Round(Enum):
    PREFLOP = "PREFLOP"
    FLOP = "FLOP"
    TURN = "TURN"
    RIVER = "RIVER"


_NEXT_ROUND = {
    Round.PREFLOP: Round.FLOP,
    Round.FLOP: Round.TURN,
    Round.TURN: Round.RIVER,
}

N_CARDS = 52
RANK_CHARS = "23456789TJQKA"
SUIT_CHARS = "cdhs"


def card_str(card: int) -> str:
    return f"{RANK_CHARS[card // 4]}{SUIT_CHARS[card % 4]}"


@dataclass(frozen=True)
class HUState:
    hole_cards: tuple[tuple[int, int], tuple[int, int]]   # (p0, p1)
    board: tuple[int, ...]                                # 长度恒为 5；按 round 截取可见
    starting_stack: int
    invested_total: tuple[int, int]
    round: Round
    to_act: int                                            # -1 = terminal
    bet_this_round: tuple[int, int]
    has_acted: tuple[bool, bool]
    folded: Optional[int]
    history: tuple[tuple[int, Round, AbstractAction], ...]
    big_blind: int
    small_blind: int


# ---------- helpers ----------

def opponent(p: int) -> int:
    return 1 - p


def is_terminal(state: HUState) -> bool:
    return state.to_act == -1


def to_call(state: HUState) -> int:
    me = state.to_act
    return max(0, state.bet_this_round[opponent(me)] - state.bet_this_round[me])


def remaining(state: HUState, p: int) -> int:
    return state.starting_stack - state.invested_total[p]


def visible_board(state: HUState) -> tuple[int, ...]:
    if state.round == Round.PREFLOP:
        return ()
    if state.round == Round.FLOP:
        return state.board[:3]
    if state.round == Round.TURN:
        return state.board[:4]
    return state.board


# ---------- init ----------

def deal(rng: random.Random):
    deck = list(range(N_CARDS))
    rng.shuffle(deck)
    return (deck[0], deck[1]), (deck[2], deck[3]), tuple(deck[4:9])


def initial_state(
    starting_stack: int,
    big_blind: int,
    small_blind: int,
    rng: random.Random,
) -> HUState:
    p0, p1, board = deal(rng)
    return HUState(
        hole_cards=(p0, p1),
        board=board,
        starting_stack=starting_stack,
        invested_total=(small_blind, big_blind),
        round=Round.PREFLOP,
        to_act=0,                          # SB acts first preflop in HU
        bet_this_round=(small_blind, big_blind),
        has_acted=(False, False),
        folded=None,
        history=(),
        big_blind=big_blind,
        small_blind=small_blind,
    )


# ---------- legal actions ----------

def legal_actions(state: HUState) -> list[AbstractAction]:
    if is_terminal(state):
        return []
    me = state.to_act
    opp = opponent(me)
    tc = to_call(state)
    my_rem = remaining(state, me)
    opp_rem = remaining(state, opp)

    actions: list[AbstractAction] = []
    if tc > 0:
        actions.append(AbstractAction.FOLD)
    actions.append(AbstractAction.CHECK_CALL)

    chips_for_raise = my_rem - tc
    if chips_for_raise <= 0 or opp_rem == 0:
        return actions

    pot_after_call = sum(state.invested_total) + tc
    seen: set[int] = set()
    for a in SIZED_BET_ACTIONS:
        bet = int(round(pot_after_call * BET_FRACTIONS[a]))
        if bet < state.big_blind:
            continue                       # 小于 min raise，跳过
        if bet >= chips_for_raise:
            continue                       # ≥ allin，归并到 ALLIN
        if bet >= opp_rem:
            continue                       # 超过对手剩余筹码，等价 allin
        if bet in seen:
            continue
        seen.add(bet)
        actions.append(a)

    actions.append(AbstractAction.ALLIN)
    return actions


# ---------- transitions ----------

def apply_action(state: HUState, action: AbstractAction) -> HUState:
    if is_terminal(state):
        raise RuntimeError("apply on terminal state")
    me = state.to_act
    opp = opponent(me)
    tc = to_call(state)
    my_rem = remaining(state, me)

    new_history = state.history + ((me, state.round, action),)
    new_has_acted = (
        (True, state.has_acted[1]) if me == 0 else (state.has_acted[0], True)
    )

    if action == AbstractAction.FOLD:
        return replace(
            state,
            folded=me,
            to_act=-1,
            history=new_history,
            has_acted=new_has_acted,
        )

    if action == AbstractAction.CHECK_CALL:
        pay = min(tc, my_rem)
    elif action == AbstractAction.ALLIN:
        pay = my_rem
    else:
        pot_after_call = sum(state.invested_total) + tc
        bet_beyond = int(round(pot_after_call * BET_FRACTIONS[action]))
        bet_beyond = min(bet_beyond, my_rem - tc)
        pay = tc + bet_beyond
    pay = max(0, min(pay, my_rem))

    inv0, inv1 = state.invested_total
    bet0, bet1 = state.bet_this_round
    if me == 0:
        new_invested = (inv0 + pay, inv1)
        new_bet = (bet0 + pay, bet1)
    else:
        new_invested = (inv0, inv1 + pay)
        new_bet = (bet0, bet1 + pay)

    new_state = replace(
        state,
        invested_total=new_invested,
        bet_this_round=new_bet,
        to_act=opp,
        history=new_history,
        has_acted=new_has_acted,
    )
    return _maybe_advance(new_state)


def _maybe_advance(state: HUState) -> HUState:
    if not (state.has_acted[0] and state.has_acted[1]):
        return state
    if state.bet_this_round[0] != state.bet_this_round[1]:
        return state

    p0_rem = remaining(state, 0)
    p1_rem = remaining(state, 1)
    both_allin = p0_rem == 0 and p1_rem == 0
    if both_allin:
        return replace(state, round=Round.RIVER, to_act=-1)
    if state.round == Round.RIVER:
        return replace(state, to_act=-1)

    return replace(
        state,
        round=_NEXT_ROUND[state.round],
        to_act=1,                          # BB 翻后先动
        bet_this_round=(0, 0),
        has_acted=(False, False),
    )


# ---------- showdown ----------

_treys_evaluator = None
_treys_card_cls = None


def _get_treys():
    global _treys_evaluator, _treys_card_cls
    if _treys_evaluator is None:
        from treys import Card, Evaluator
        _treys_evaluator = Evaluator()
        _treys_card_cls = Card
    return _treys_evaluator, _treys_card_cls


def evaluate_hand(hole: tuple[int, int], board: tuple[int, ...]) -> int:
    """返回手牌强度，HIGHER is better（已对 treys 的低分=强反号）。"""
    ev, Card = _get_treys()
    treys_hole = [Card.new(card_str(c)) for c in hole]
    treys_board = [Card.new(card_str(c)) for c in board]
    return -ev.evaluate(treys_board, treys_hole)


def returns(state: HUState) -> tuple[int, int]:
    """终局每个玩家的净筹码变化（赢为正）。"""
    if not is_terminal(state):
        raise RuntimeError("returns on non-terminal")
    pot = sum(state.invested_total)
    inv0, inv1 = state.invested_total

    if state.folded is not None:
        winner = opponent(state.folded)
        if winner == 0:
            return (pot - inv0, -inv1)
        return (-inv0, pot - inv1)

    s0 = evaluate_hand(state.hole_cards[0], state.board)
    s1 = evaluate_hand(state.hole_cards[1], state.board)
    if s0 == s1:
        share = pot // 2
        return (share - inv0, (pot - share) - inv1)   # 奇数 chip 给 BB
    if s0 > s1:
        return (pot - inv0, -inv1)
    return (-inv0, pot - inv1)


# ---------- infoset key ----------

def infoset_key(state: HUState, player: int) -> str:
    """与 inference._build_infoset_key 共用同一格式。

    翻前：hole_repr = 169 hand class，board_repr = ""
    翻后：hole_repr = "b<bucket_id>"（equity 桶），board_repr = "F"/"T"/"R" 区分街
    """
    eff_bb = state.starting_stack / max(state.big_blind, 1)
    bucket = nearest_stack_bucket(eff_bb)
    pos = "SB" if player == 0 else "BB"

    hole = state.hole_cards[player]
    if state.round == Round.PREFLOP:
        hole_strs = (card_str(hole[0]), card_str(hole[1]))
        hole_repr = hand_class_169(hole_strs)
        board_repr = ""
    else:
        # 延迟导入避免循环（card_abstraction 依赖 game_tree.card_str）
        from .card_abstraction import hand_bucket
        b_id = hand_bucket(hole, visible_board(state))
        hole_repr = f"b{b_id}"
        board_repr = state.round.value[0]    # F / T / R

    history_strs = [
        encode_history_item("SB" if p == 0 else "BB", r.value, a)
        for p, r, a in state.history
    ]
    history_repr = ",".join(history_strs)

    return f"{bucket}|{pos}|{hole_repr}|{board_repr}|{history_repr}"
