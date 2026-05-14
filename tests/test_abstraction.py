import pytest

from poker_helper.abstraction import (
    AbstractAction,
    encode_history,
    encode_history_item,
    hand_class_169,
    nearest_stack_bucket,
)


def test_hand_class_pair():
    assert hand_class_169(("As", "Ah")) == "AA"


def test_hand_class_suited_orders_high_first():
    assert hand_class_169(("Ks", "As")) == "AKs"


def test_hand_class_offsuit():
    assert hand_class_169(("Ad", "Kh")) == "AKo"


def test_hand_class_low_pair():
    assert hand_class_169(("2c", "2d")) == "22"


def test_encode_history_item_format():
    assert encode_history_item("SB", "PREFLOP", AbstractAction.BET_66) == "SPB0.66"


def test_encode_history_item_check_call():
    assert encode_history_item("BB", "FLOP", AbstractAction.CHECK_CALL) == "BFC"


def test_encode_history_item_allin():
    assert encode_history_item("SB", "TURN", AbstractAction.ALLIN) == "STA"


def test_encode_history_full_sequence():
    seq = [
        ("SB", "PREFLOP", AbstractAction.BET_66),
        ("BB", "PREFLOP", AbstractAction.CHECK_CALL),
        ("BB", "FLOP", AbstractAction.CHECK_CALL),
    ]
    assert encode_history(seq) == "SPB0.66,BPC,BFC"


def test_nearest_stack_bucket():
    assert nearest_stack_bucket(95) == 100
    assert nearest_stack_bucket(30) == 20
    assert nearest_stack_bucket(40) == 50


def test_nearest_stack_bucket_invalid():
    with pytest.raises(ValueError):
        nearest_stack_bucket(0)
