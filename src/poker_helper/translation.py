"""Pseudo-Harmonic Action Translation (Ganzfried & Sandholm, AAAI 2013).

把对手在真实牌桌上的连续下注金额（pot 倍数）映射到训练 blueprint 时
使用的离散 bet 集合。比简单四舍五入的 exploitability 低一个量级。
"""
from __future__ import annotations

import random
from typing import Sequence


def pseudo_harmonic_probs(x: float, a: float, b: float) -> tuple[float, float]:
    """给定 a < x < b，返回 (P(映射到 a), P(映射到 b))。

    论文 §3 公式：
        P(a) = (b - x) * (1 + a) / ((b - a) * (1 + x))
    a, x, b 同尺度（这里是 pot 倍数）。
    """
    if not (a < x < b):
        raise ValueError(f"need a < x < b, got a={a}, x={x}, b={b}")
    p_a = ((b - x) * (1 + a)) / ((b - a) * (1 + x))
    p_a = max(0.0, min(1.0, p_a))
    return p_a, 1.0 - p_a


def translate_bet(
    actual_fraction: float,
    discrete_fractions: Sequence[float],
    rng: random.Random | None = None,
) -> float:
    """把对手实际 bet（pot 倍数）映射到 discrete_fractions 中的一个。

    边界外按最近端；区间内用 pseudo-harmonic 概率随机二选一。
    """
    if not discrete_fractions:
        raise ValueError("discrete_fractions must not be empty")

    sorted_fracs = sorted(discrete_fractions)
    if actual_fraction <= sorted_fracs[0]:
        return sorted_fracs[0]
    if actual_fraction >= sorted_fracs[-1]:
        return sorted_fracs[-1]

    for lo, hi in zip(sorted_fracs, sorted_fracs[1:]):
        if lo <= actual_fraction <= hi:
            p_lo, _ = pseudo_harmonic_probs(actual_fraction, lo, hi)
            r = (rng or random).random()
            return lo if r < p_lo else hi

    raise RuntimeError("unreachable")
