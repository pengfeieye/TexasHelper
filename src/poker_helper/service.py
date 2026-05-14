"""gRPC 服务实现。

只做 proto<->内部数据结构转换 + 调度 inference.recommend。
跑这个文件之前必须先执行 `scripts/gen_proto.sh` 生成 stubs。
"""
from __future__ import annotations

import random

import grpc

from .abstraction import AbstractAction
from .blueprint import Blueprint
from .generated import poker_helper_pb2 as pb
from .generated import poker_helper_pb2_grpc as pb_grpc
from .inference import HeroDecision, TableStateLite, recommend


_RANK_TO_CHAR = {
    2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9",
    10: "T", 11: "J", 12: "Q", 13: "K", 14: "A",
}
_SUIT_TO_CHAR = {
    pb.CLUBS: "c", pb.DIAMONDS: "d", pb.HEARTS: "h", pb.SPADES: "s",
}
_POSITION_NAME = {
    pb.SB: "SB", pb.BB: "BB",
    pb.UTG: "UTG", pb.HJ: "HJ", pb.CO: "CO", pb.BTN: "BTN",
}
_STREET_NAME = {
    pb.PREFLOP: "PREFLOP", pb.FLOP: "FLOP",
    pb.TURN: "TURN", pb.RIVER: "RIVER",
}
_ACTION_NAME = {
    pb.FOLD: "FOLD", pb.CHECK: "CHECK", pb.CALL: "CALL",
    pb.BET: "BET", pb.RAISE: "RAISE", pb.ALLIN: "ALLIN",
}

_HERO_ACTION_TO_PB = {
    AbstractAction.FOLD: pb.FOLD,
    AbstractAction.CHECK_CALL: pb.CALL,    # to_call=0 时在转换层改成 CHECK
    AbstractAction.BET_33: pb.BET,
    AbstractAction.BET_66: pb.BET,
    AbstractAction.BET_125: pb.BET,
    AbstractAction.ALLIN: pb.ALLIN,
}


def _card_str(c: pb.Card) -> str:
    return f"{_RANK_TO_CHAR[c.rank]}{_SUIT_TO_CHAR[c.suit]}"


def _to_lite(state: pb.TableState) -> TableStateLite:
    """proto → 内部 lite state。"""
    if state.big_blind_chips <= 0:
        raise ValueError("big_blind_chips must be > 0")
    if state.effective_stack_chips <= 0:
        raise ValueError("effective_stack_chips must be > 0")
    if state.hero_position not in (pb.SB, pb.BB):
        raise ValueError(f"unsupported position for HU: {state.hero_position}")

    pot_before = 0
    history: list[tuple[str, str, str, int, int]] = []
    for ev in state.history:
        history.append((
            _POSITION_NAME[ev.actor],
            _STREET_NAME[ev.street],
            _ACTION_NAME[ev.type],
            int(ev.amount_chips),
            pot_before,
        ))
        pot_before += int(ev.amount_chips)

    return TableStateLite(
        hole_cards=tuple(_card_str(c) for c in state.hole_cards),
        board=tuple(_card_str(c) for c in state.board),
        hero_position=_POSITION_NAME[state.hero_position],
        effective_stack_chips=int(state.effective_stack_chips),
        pot_chips=int(state.pot_chips),
        to_call_chips=int(state.to_call_chips),
        big_blind_chips=int(state.big_blind_chips),
        hero_chips_invested=int(state.hero_chips_invested),
        history=tuple(history),
    )


def _to_pb_recommendation(d: HeroDecision, state: pb.TableState) -> pb.Recommendation:
    action_type = _HERO_ACTION_TO_PB[d.action]
    if d.action == AbstractAction.CHECK_CALL and state.to_call_chips == 0:
        action_type = pb.CHECK
    return pb.Recommendation(
        action=pb.Action(
            type=action_type,
            bet_fraction_of_pot=d.bet_fraction_of_pot,
            amount_chips=d.amount_chips,
        ),
        frequency=d.frequency,
        ev_bb=d.ev_bb,
        confidence=d.confidence,
    )


class PokerHelperService(pb_grpc.PokerHelperServicer):
    def __init__(self, blueprint: Blueprint):
        self._blueprint = blueprint

    def Recommend(self, request: pb.RecommendRequest, context: grpc.ServicerContext) -> pb.RecommendResponse:
        try:
            lite = _to_lite(request.state)
        except (ValueError, KeyError) as e:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"bad TableState: {e}")

        rng = random.Random(request.rng_seed) if request.rng_seed != 0 else random.Random()
        best, alts = recommend(
            lite, self._blueprint, rng=rng, max_alternatives=request.max_alternatives
        )

        return pb.RecommendResponse(
            best=_to_pb_recommendation(best, request.state),
            alternatives=[_to_pb_recommendation(a, request.state) for a in alts],
            blueprint_version=self._blueprint.version,
        )

    def HealthCheck(self, request: pb.HealthCheckRequest, context: grpc.ServicerContext) -> pb.HealthCheckResponse:
        return pb.HealthCheckResponse(
            status="ok",
            blueprint_version=self._blueprint.version,
        )
