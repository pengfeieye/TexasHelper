import pytest

from poker_helper.card_abstraction import (
    N_BUCKETS,
    card_from_str,
    equity,
    hand_bucket,
)
from poker_helper.game_tree import card_str


def test_card_str_inverse_consistent():
    for c in (0, 13, 26, 51):
        assert card_from_str(card_str(c)) == c


def test_card_from_str_examples():
    assert card_from_str("2c") == 0
    assert card_from_str("As") == 51
    assert card_from_str("Td") == 8 * 4 + 1


def test_equity_deterministic_same_input_same_output():
    hole = (card_from_str("As"), card_from_str("Ah"))
    board = (card_from_str("Kh"), card_from_str("Qd"), card_from_str("2c"))
    assert equity(hole, board) == equity(hole, board)


def test_equity_invariant_to_input_order():
    h1 = (card_from_str("As"), card_from_str("Ah"))
    h2 = (card_from_str("Ah"), card_from_str("As"))
    board = (card_from_str("Kh"), card_from_str("Qd"), card_from_str("2c"))
    assert equity(h1, board) == equity(h2, board)


def test_equity_strong_hand_higher_than_weak():
    board = (card_from_str("Ks"), card_from_str("Qd"), card_from_str("2c"))
    strong = (card_from_str("Ah"), card_from_str("Ad"))     # AA overpair
    weak = (card_from_str("3h"), card_from_str("4d"))       # 完全空气
    assert equity(strong, board) > equity(weak, board)


def test_hand_bucket_in_range():
    hole = (card_from_str("As"), card_from_str("Ah"))
    board = (card_from_str("Kh"), card_from_str("Qd"), card_from_str("2c"))
    b = hand_bucket(hole, board)
    assert 0 <= b < N_BUCKETS


def test_hand_bucket_strong_higher_than_weak():
    board = (card_from_str("Ks"), card_from_str("Qd"), card_from_str("2c"))
    strong = (card_from_str("Ah"), card_from_str("Ad"))
    weak = (card_from_str("3h"), card_from_str("4d"))
    assert hand_bucket(strong, board) > hand_bucket(weak, board)


def test_equity_rejects_wrong_board_size():
    hole = (card_from_str("As"), card_from_str("Ah"))
    with pytest.raises(ValueError):
        equity(hole, (card_from_str("Kh"),))     # 1 张板，非法
