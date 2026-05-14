import random

from poker_helper.abstraction import AbstractAction
from poker_helper.blueprint import UniformBlueprint
from poker_helper.inference import TableStateLite, legal_hero_actions, recommend


def _state(to_call: int = 0, history: tuple = ()) -> TableStateLite:
    return TableStateLite(
        hole_cards=("As", "Kd"),
        board=(),
        hero_position="SB",
        effective_stack_chips=10000,
        pot_chips=150,
        to_call_chips=to_call,
        big_blind_chips=100,
        hero_chips_invested=50,
        history=history,
    )


def test_legal_actions_no_to_call_excludes_fold():
    s = _state(to_call=0)
    legal = legal_hero_actions(s)
    assert AbstractAction.FOLD not in legal
    assert AbstractAction.CHECK_CALL in legal


def test_legal_actions_to_call_includes_fold():
    s = _state(to_call=200)
    legal = legal_hero_actions(s)
    assert AbstractAction.FOLD in legal
    assert AbstractAction.CHECK_CALL in legal


def test_recommend_with_uniform_blueprint_returns_normalized():
    s = _state(to_call=200)
    bp = UniformBlueprint()
    best, alts = recommend(s, bp, rng=random.Random(0), max_alternatives=5)
    total = best.frequency + sum(a.frequency for a in alts)
    assert abs(total - 1.0) < 1e-6
    assert best.confidence == "fallback"


def test_uniform_blueprint_ev_is_zero():
    s = _state(to_call=200)
    bp = UniformBlueprint()
    best, alts = recommend(s, bp, rng=random.Random(0), max_alternatives=5)
    assert best.ev_bb == 0.0
    for a in alts:
        assert a.ev_bb == 0.0


def test_recommend_history_with_continuous_bet_does_not_crash():
    history = (
        ("BB", "PREFLOP", "BET", 173, 150),  # 怪异 sizing → 触发 translation
    )
    s = _state(to_call=173, history=history)
    bp = UniformBlueprint()
    best, _ = recommend(s, bp, rng=random.Random(42))
    assert best.action in legal_hero_actions(s)
