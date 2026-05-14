"""验证 mccfr.py 实现正确：在 Kuhn 上训练，exploitability 应单调降并接近 0。

如果该测试失败但 HU NLHE 数据不收敛，bug 就在 mccfr.py 而不是 game_tree.py。
"""
import logging

from poker_helper import _kuhn
from poker_helper.mccfr import average_strategy, train, train_parallel


def _train_and_measure(n_iters: int, seed: int) -> tuple[float, dict]:
    log = logging.getLogger("test_kuhn")
    tables = train(_kuhn, _kuhn.initial_state_random, n_iters, log, seed=seed)
    avg = average_strategy(tables)
    s0, s1 = _kuhn.split_strategy_by_player(avg)
    expl = _kuhn.exploitability(s0, s1)
    return expl, avg


def test_kuhn_exploitability_converges():
    """5000 iter 后 exploitability 应 < 0.05 chips/hand（Kuhn 单手 pot ~ 1-2 chips）。"""
    expl, _ = _train_and_measure(n_iters=5000, seed=0)
    assert expl < 0.05, f"expected < 0.05 chips/hand, got {expl:.4f}"


def test_kuhn_exploitability_decreases_with_iters():
    """更多训练应给出更低 exploitability。"""
    expl_500, _ = _train_and_measure(n_iters=500, seed=0)
    expl_5000, _ = _train_and_measure(n_iters=5000, seed=0)
    assert expl_5000 < expl_500, (
        f"more training should give lower exploitability: "
        f"500 iters -> {expl_500:.4f}, 5000 iters -> {expl_5000:.4f}"
    )


def test_kuhn_strategy_covers_all_infosets():
    """5000 iter 应覆盖全部 12 个 infoset。"""
    _, avg = _train_and_measure(n_iters=5000, seed=0)
    expected_infosets = {
        f"{c}|{h}"
        for player in (0, 1)
        for c, h in _kuhn.all_infosets(player)
    }
    assert set(avg.keys()) == expected_infosets, (
        f"missing infosets: {expected_infosets - set(avg.keys())}"
    )


def test_kuhn_parallel_converges():
    """train_parallel 4 worker × 2000 iter 应给出与单进程同 8000 iter 可比的质量。"""
    log = logging.getLogger("test_kuhn_parallel")
    tables = train_parallel(
        _kuhn,
        _kuhn.initial_state_random,
        n_iters_total=8000,
        n_workers=4,
        log=log,
        seed=0,
    )
    avg = average_strategy(tables)
    s0, s1 = _kuhn.split_strategy_by_player(avg)
    expl = _kuhn.exploitability(s0, s1)
    # 4 worker × 2000 iter 受 regrets 不共享影响，threshold 比单进程同总量宽松
    assert expl < 0.10, f"parallel kuhn 8000 iter expl should be < 0.10, got {expl:.4f}"


def test_kuhn_known_property_passive_with_jack_p1():
    """已知性质：玩家 1 持 J 面对 check 不应高频 bet。"""
    _, avg = _train_and_measure(n_iters=5000, seed=0)
    p_bet_with_jack = avg.get("J|p", {}).get("b", 0.5)
    assert p_bet_with_jack < 0.5, (
        f"P(bet|J,opp checked) should be low, got {p_bet_with_jack:.3f}"
    )
