import math
import random

import pytest

from poker_helper.translation import pseudo_harmonic_probs, translate_bet


def test_pseudo_harmonic_basic():
    p_a, p_b = pseudo_harmonic_probs(0.5, 0.33, 0.66)
    assert math.isclose(p_a + p_b, 1.0, abs_tol=1e-9)
    assert 0 < p_a < 1


def test_pseudo_harmonic_endpoints_invalid():
    with pytest.raises(ValueError):
        pseudo_harmonic_probs(0.33, 0.33, 0.66)
    with pytest.raises(ValueError):
        pseudo_harmonic_probs(0.66, 0.33, 0.66)


def test_pseudo_harmonic_midpoint_biased_to_larger():
    # 论文性质：算术中点处 P(a) = (b-x)(1+a) / ((b-a)(1+x))
    # 例 a=0, b=1, x=0.5 → P(a)=1/3, P(b)=2/3，更偏向较大端 b。
    p_a, p_b = pseudo_harmonic_probs(0.5, 0.0, 1.0)
    assert p_b > p_a
    assert abs(p_a - 1 / 3) < 1e-9
    assert abs(p_b - 2 / 3) < 1e-9


def test_translate_bet_clamps_below():
    assert translate_bet(0.05, [0.33, 0.66, 1.25]) == 0.33


def test_translate_bet_clamps_above():
    assert translate_bet(3.0, [0.33, 0.66, 1.25]) == 1.25


def test_translate_bet_random_in_range():
    rng = random.Random(0)
    out = {translate_bet(0.5, [0.33, 0.66, 1.25], rng=rng) for _ in range(50)}
    assert out == {0.33, 0.66}
