"""端到端 gRPC 联调客户端。

用法：
    # 终端 1
    poker-helper-server --blueprint /tmp/blueprint_ev.npz

    # 终端 2
    PYTHONPATH=src python3 scripts/demo_client.py
"""
from __future__ import annotations

import argparse
import sys

import grpc

from poker_helper.generated import poker_helper_pb2 as pb
from poker_helper.generated import poker_helper_pb2_grpc as pb_grpc


_RANK_BY_CHAR = {
    "2": pb.TWO, "3": pb.THREE, "4": pb.FOUR, "5": pb.FIVE, "6": pb.SIX,
    "7": pb.SEVEN, "8": pb.EIGHT, "9": pb.NINE, "T": pb.TEN, "J": pb.JACK,
    "Q": pb.QUEEN, "K": pb.KING, "A": pb.ACE,
}
_SUIT_BY_CHAR = {"c": pb.CLUBS, "d": pb.DIAMONDS, "h": pb.HEARTS, "s": pb.SPADES}


def card(s: str) -> pb.Card:
    return pb.Card(rank=_RANK_BY_CHAR[s[0]], suit=_SUIT_BY_CHAR[s[1]])


def build_state(hole: list[str], position: int) -> pb.TableState:
    """SB 翻前初始局面：BB=100, SB=50，effective_stack=10000，hero 已贴小盲。"""
    return pb.TableState(
        hole_cards=[card(c) for c in hole],
        board=[],
        hero_position=position,
        effective_stack_chips=10000,
        pot_chips=150,
        to_call_chips=50,
        big_blind_chips=100,
        hero_chips_invested=50,
        history=[],
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--addr", default="localhost:50051")
    args = parser.parse_args()

    with grpc.insecure_channel(args.addr) as ch:
        stub = pb_grpc.PokerHelperStub(ch)

        health = stub.HealthCheck(pb.HealthCheckRequest())
        print(f"server status: {health.status}  blueprint: {health.blueprint_version}\n")

        scenarios = [
            ("AA", ["As", "Ah"]),
            ("AKo", ["Ah", "Kd"]),
            ("72o", ["7s", "2d"]),
        ]
        for label, hole in scenarios:
            req = pb.RecommendRequest(
                state=build_state(hole, pb.SB),
                max_alternatives=5,
                rng_seed=0,
            )
            resp = stub.Recommend(req)
            print(f"== SB {label} 100bb ==")
            _print_rec(resp.best, prefix="  best")
            for alt in resp.alternatives:
                _print_rec(alt, prefix="  alt ")
            print()
    return 0


def _print_rec(r: pb.Recommendation, prefix: str) -> None:
    name = pb.ActionType.Name(r.action.type)
    print(
        f"{prefix}: {name:6s}  freq={r.frequency:.3f}  "
        f"chips={r.action.amount_chips:6d}  pot×={r.action.bet_fraction_of_pot:.2f}  "
        f"ev_bb={r.ev_bb:+.2f}  conf={r.confidence}"
    )


if __name__ == "__main__":
    sys.exit(main())
