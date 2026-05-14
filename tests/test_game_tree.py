import random

import pytest

from poker_helper import game_tree as gt
from poker_helper.abstraction import AbstractAction


def test_initial_state_basics():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    assert s.round == gt.Round.PREFLOP
    assert s.to_act == 0
    assert s.invested_total == (50, 100)
    assert s.bet_this_round == (50, 100)
    assert not gt.is_terminal(s)


def test_legal_actions_preflop_sb_facing_bb():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    legal = gt.legal_actions(s)
    assert AbstractAction.FOLD in legal
    assert AbstractAction.CHECK_CALL in legal
    assert AbstractAction.ALLIN in legal


def test_sb_fold_terminates_with_correct_returns():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    s = gt.apply_action(s, AbstractAction.FOLD)
    assert gt.is_terminal(s)
    rets = gt.returns(s)
    assert rets == (-50, 50)
    assert sum(rets) == 0


def test_sb_call_then_bb_check_advances_to_flop():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    s = gt.apply_action(s, AbstractAction.CHECK_CALL)   # SB calls
    assert s.round == gt.Round.PREFLOP                   # BB still has option
    assert s.to_act == 1
    s = gt.apply_action(s, AbstractAction.CHECK_CALL)   # BB checks
    assert s.round == gt.Round.FLOP
    assert s.to_act == 1                                 # BB acts first postflop


def test_allin_then_call_terminates_zero_sum():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    s = gt.apply_action(s, AbstractAction.ALLIN)
    s = gt.apply_action(s, AbstractAction.CHECK_CALL)
    assert gt.is_terminal(s)
    rets = gt.returns(s)
    assert sum(rets) == 0
    assert max(abs(r) for r in rets) == 10000


def test_returns_raises_on_non_terminal():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    with pytest.raises(RuntimeError):
        gt.returns(s)


def test_infoset_key_preflop_uses_169_class():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    key = gt.infoset_key(s, 0)
    parts = key.split("|")
    # bucket | pos | hole_repr | board_repr | history
    assert len(parts) == 5
    assert parts[1] == "SB"
    assert parts[3] == ""                                # 翻前 board 为空
    assert 2 <= len(parts[2]) <= 3                       # 169 class: AA / AKs / AKo


def test_history_recorded_per_action():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    s = gt.apply_action(s, AbstractAction.BET_66)
    s = gt.apply_action(s, AbstractAction.FOLD)
    assert len(s.history) == 2
    assert s.history[0][0] == 0 and s.history[0][2] == AbstractAction.BET_66
    assert s.history[1][0] == 1 and s.history[1][2] == AbstractAction.FOLD


def test_min_raise_excludes_too_small_sized_bets():
    rng = random.Random(0)
    s = gt.initial_state(10000, 100, 50, rng)
    s = gt.apply_action(s, AbstractAction.CHECK_CALL)   # SB calls
    s = gt.apply_action(s, AbstractAction.CHECK_CALL)   # BB checks → flop
    legal = gt.legal_actions(s)
    # 翻后 pot=200，0.33*200=66 < bb(100)，应被剔除
    assert AbstractAction.BET_33 not in legal
    assert AbstractAction.BET_66 in legal
    assert AbstractAction.ALLIN in legal
