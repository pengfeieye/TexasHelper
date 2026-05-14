"""翻后 equity 分桶。

目的：把翻后 (hole, board) 组合从 ~10^8 数量级压到 N_BUCKETS 个等价类，
让表格 MCCFR 在翻后也能积累有效样本。

方法：
- equity = hero 手牌 vs 随机对手手牌 + 剩余公牌 runout 的 Monte Carlo 胜率
- 用 (sorted hole, sorted board) 的哈希做 RNG seed → 确定性结果
- 训练侧（game_tree）和推理侧（inference）调用同一个 hand_bucket(...) → 同一个 bucket id
- LRU cache 保证重复 (hole, board) 不重算

权衡：
- 用线性等距分桶（[0,1] 切 N 段），不做 percentile 校准。多数手牌 equity 集中在
  0.4-0.6，分桶不均匀，但对 MCCFR 收敛已够用。后续可改用预算样本+分位数。
- 没做 suit isomorphism；(As Ks Kc 板) 和 (Ah Kh Kd 板) 会得到不同 cache 条目
  但同一 bucket id（equity 相同）。代价是 cache 体积，不影响正确性。
"""
from __future__ import annotations

import functools
import random

from .game_tree import card_str

N_BUCKETS = 20
N_EQUITY_SAMPLES = 200

_treys_evaluator = None
_treys_card_cls = None


def _get_treys():
    global _treys_evaluator, _treys_card_cls
    if _treys_evaluator is None:
        from treys import Card, Evaluator
        _treys_evaluator = Evaluator()
        _treys_card_cls = Card
    return _treys_evaluator, _treys_card_cls


@functools.lru_cache(maxsize=1 << 20)
def _equity_canonical(
    hole_sorted: tuple[int, ...],
    board_sorted: tuple[int, ...],
    n_samples: int = N_EQUITY_SAMPLES,
) -> float:
    """确定性 Monte Carlo equity。输入必须是已排序的 tuple。"""
    if len(hole_sorted) != 2:
        raise ValueError(f"hole must be 2 cards, got {len(hole_sorted)}")
    if len(board_sorted) not in (3, 4, 5):
        raise ValueError(f"board must be 3/4/5 cards, got {len(board_sorted)}")

    ev, Card = _get_treys()
    used = set(hole_sorted) | set(board_sorted)
    deck = [c for c in range(52) if c not in used]
    n_board_remaining = 5 - len(board_sorted)

    seed = hash((hole_sorted, board_sorted))
    rng = random.Random(seed)

    treys_hole = [Card.new(card_str(c)) for c in hole_sorted]

    wins = 0.0
    for _ in range(n_samples):
        sample = rng.sample(deck, 2 + n_board_remaining)
        opp_hole = sample[:2]
        extra_board = sample[2:]
        full_board_ints = list(board_sorted) + extra_board

        treys_opp = [Card.new(card_str(c)) for c in opp_hole]
        treys_board = [Card.new(card_str(c)) for c in full_board_ints]

        my_score = -ev.evaluate(treys_board, treys_hole)
        opp_score = -ev.evaluate(treys_board, treys_opp)

        if my_score > opp_score:
            wins += 1.0
        elif my_score == opp_score:
            wins += 0.5
    return wins / n_samples


def equity(hole: tuple[int, int], board: tuple[int, ...]) -> float:
    """对外 API：返回 equity ∈ [0, 1]。自动 canonicalize 输入。"""
    return _equity_canonical(tuple(sorted(hole)), tuple(sorted(board)))


def hand_bucket(
    hole: tuple[int, int],
    board: tuple[int, ...],
    n_buckets: int = N_BUCKETS,
) -> int:
    """返回 [0, n_buckets) 的桶号，按 equity 线性切分。"""
    eq = equity(hole, board)
    b = int(eq * n_buckets)
    return min(b, n_buckets - 1)


# Card int <-> str 互转（与 game_tree.card_str 一致）
_RANK_INDEX = {c: i for i, c in enumerate("23456789TJQKA")}
_SUIT_INDEX = {c: i for i, c in enumerate("cdhs")}


def card_from_str(s: str) -> int:
    """'As' -> 51 (rank * 4 + suit)。与 game_tree.card_str 互逆。"""
    if len(s) != 2:
        raise ValueError(f"bad card string: {s!r}")
    return _RANK_INDEX[s[0]] * 4 + _SUIT_INDEX[s[1]]
