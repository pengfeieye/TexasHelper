"""TabularBlueprint 测试，重点：visit-gated fallback 行为。"""
import numpy as np

from poker_helper.abstraction import ALL_ACTIONS, AbstractAction
from poker_helper.blueprint import TabularBlueprint


def _make_npz(tmp_path, keys, probs, evs=None, visits=None, meta="test-bp"):
    """合成一个 .npz blueprint 文件。"""
    keys_arr = np.array(list(keys), dtype=object)
    probs_arr = np.array(probs, dtype=np.float32)
    fields = {"keys": keys_arr, "probs": probs_arr, "meta": np.array(meta)}
    if evs is not None:
        fields["evs"] = np.array(evs, dtype=np.float32)
    if visits is not None:
        fields["visits"] = np.array(visits, dtype=np.int32)
    path = tmp_path / "bp.npz"
    np.savez_compressed(path, **fields)
    return path


def test_loads_without_visits_field(tmp_path):
    """旧格式 .npz（无 visits）应正常加载，不 gate。"""
    path = _make_npz(
        tmp_path, keys=["k1"],
        probs=[[0, 1, 0, 0, 0, 0]],     # CHECK_CALL=1
    )
    bp = TabularBlueprint(path)
    legal = list(ALL_ACTIONS)
    out = bp.policy("k1", legal)
    assert out[AbstractAction.CHECK_CALL] == 1.0


def test_visit_gating_falls_back_for_low_visits(tmp_path):
    path = _make_npz(
        tmp_path,
        keys=["sparse", "trained"],
        probs=[
            [0, 1, 0, 0, 0, 0],       # sparse: CHECK_CALL=1
            [0, 0, 0, 0, 1, 0],       # trained: BET_125=1
        ],
        visits=[2, 1000],
    )
    bp = TabularBlueprint(path, min_visits=5)
    legal = [AbstractAction.CHECK_CALL, AbstractAction.BET_125]

    sparse = bp.policy("sparse", legal)
    assert sparse[AbstractAction.CHECK_CALL] == 0.5
    assert sparse[AbstractAction.BET_125] == 0.5

    trained = bp.policy("trained", legal)
    assert trained[AbstractAction.BET_125] == 1.0
    assert trained[AbstractAction.CHECK_CALL] == 0.0


def test_min_visits_zero_disables_gating(tmp_path):
    path = _make_npz(
        tmp_path, keys=["k"],
        probs=[[0, 1, 0, 0, 0, 0]],
        visits=[1],
    )
    bp = TabularBlueprint(path, min_visits=0)
    out = bp.policy("k", [AbstractAction.CHECK_CALL, AbstractAction.BET_125])
    assert out[AbstractAction.CHECK_CALL] == 1.0


def test_visit_gating_zeros_ev_for_low_visits(tmp_path):
    path = _make_npz(
        tmp_path,
        keys=["sparse"],
        probs=[[0, 1, 0, 0, 0, 0]],
        evs=[[0, 5.5, 0, 0, 0, 0]],
        visits=[2],
    )
    bp = TabularBlueprint(path, min_visits=5)
    ev = bp.ev("sparse", [AbstractAction.CHECK_CALL])
    assert ev[AbstractAction.CHECK_CALL] == 0.0


def test_unknown_key_falls_back(tmp_path):
    path = _make_npz(
        tmp_path,
        keys=["known"],
        probs=[[0, 1, 0, 0, 0, 0]],
        visits=[1000],
    )
    bp = TabularBlueprint(path, min_visits=5)
    out = bp.policy("never_seen", [AbstractAction.FOLD, AbstractAction.CHECK_CALL])
    assert out[AbstractAction.FOLD] == 0.5
    assert out[AbstractAction.CHECK_CALL] == 0.5
