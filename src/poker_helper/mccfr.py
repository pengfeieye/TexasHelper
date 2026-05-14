"""External-Sampling MCCFR.

Generic over游戏模块。`game` 必须暴露：
    is_terminal(state) -> bool
    legal_actions(state) -> list
    apply_action(state, action) -> state
    infoset_key(state, player) -> str
    returns(state) -> tuple[float, float]
state 必须有 `to_act: int` 属性（-1 表示终局）。

为何泛化：让 mccfr.py 既能跑 HU NLHE（game_tree.py）也能跑 Kuhn（tests/_kuhn.py）
等小博弈，便于在已知答案的小博弈上验证算法实现是否正确。
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import random
from collections import defaultdict
from collections.abc import Hashable
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class CFRTables:
    regrets: dict[tuple[str, Hashable], float] = field(
        default_factory=lambda: defaultdict(float)
    )
    strategy_sum: dict[tuple[str, Hashable], float] = field(
        default_factory=lambda: defaultdict(float)
    )
    utility_sum: dict[tuple[str, Hashable], float] = field(
        default_factory=lambda: defaultdict(float)
    )
    visits: dict[str, int] = field(default_factory=lambda: defaultdict(int))


def _current_strategy(
    info_key: str,
    legal: list[Hashable],
    regrets: dict[tuple[str, Hashable], float],
) -> dict[Hashable, float]:
    pos = {a: max(0.0, regrets.get((info_key, a), 0.0)) for a in legal}
    total = sum(pos.values())
    if total > 0:
        return {a: v / total for a, v in pos.items()}
    p = 1.0 / len(legal)
    return {a: p for a in legal}


def _sample(sigma: dict[Hashable, float], rng: random.Random) -> Hashable:
    r = rng.random()
    acc = 0.0
    last = None
    for a, w in sigma.items():
        acc += w
        last = a
        if r <= acc:
            return a
    return last  # type: ignore[return-value]


def es_traverse(
    game: Any,
    state: Any,
    traverser: int,
    tables: CFRTables,
    rng: random.Random,
    iter_t: int,
) -> float:
    """External-Sampling MCCFR with CFR+ improvements (Brown & Sandholm 2019)。

    两项叠加：
    - **RM+**: regret 在存储时即 clamp 到 0（不是只在 lookup 时 clamp），
      让被验证为差的动作不需要"爬出负值"，新证据立刻起作用
    - **Linear weighting**: strategy_sum 按 iter_t 加权累加，
      晚期更接近均衡的策略权重更高
    - 已有：Alternating updates（每 iter 交替 traverser）
    """
    if game.is_terminal(state):
        return float(game.returns(state)[traverser])

    me = state.to_act
    legal = game.legal_actions(state)
    info_key = game.infoset_key(state, me)
    sigma = _current_strategy(info_key, legal, tables.regrets)

    if me == traverser:
        utils: dict[Hashable, float] = {}
        for a in legal:
            utils[a] = es_traverse(
                game, game.apply_action(state, a), traverser, tables, rng, iter_t
            )
        node_util = sum(sigma[a] * utils[a] for a in legal)
        for a in legal:
            # RM+: 累加后 clamp 到 0
            new_regret = tables.regrets.get((info_key, a), 0.0) + utils[a] - node_util
            tables.regrets[(info_key, a)] = max(0.0, new_regret)
            # Linear CFR: iter_t 加权累加平均策略
            tables.strategy_sum[(info_key, a)] += iter_t * sigma[a]
            tables.utility_sum[(info_key, a)] += utils[a]
        tables.visits[info_key] += 1
        return node_util

    a = _sample(sigma, rng)
    return es_traverse(
        game, game.apply_action(state, a), traverser, tables, rng, iter_t
    )


def average_strategy(tables: CFRTables) -> dict[str, dict[Hashable, float]]:
    """把 strategy_sum 归一化得到平均策略。"""
    by_key: dict[str, dict[Hashable, float]] = defaultdict(dict)
    for (info_key, a), s in tables.strategy_sum.items():
        by_key[info_key][a] = s
    out: dict[str, dict[Hashable, float]] = {}
    for info_key, action_sums in by_key.items():
        total = sum(action_sums.values())
        if total <= 0:
            continue
        out[info_key] = {a: s / total for a, s in action_sums.items()}
    return out


def average_utility(tables: CFRTables) -> dict[str, dict[Hashable, float]]:
    """每个 (infoset, action) 的平均 utility（chips 单位）。"""
    out: dict[str, dict[Hashable, float]] = defaultdict(dict)
    for (info_key, a), u in tables.utility_sum.items():
        v = tables.visits.get(info_key, 0)
        if v <= 0:
            continue
        out[info_key][a] = u / v
    return dict(out)


def train(
    game: Any,
    initial_state_fn: Callable[[random.Random], Any],
    n_iters: int,
    log: logging.Logger,
    seed: int = 0,
) -> CFRTables:
    rng = random.Random(seed)
    tables = CFRTables()
    log_every = max(1, n_iters // 20)
    for i in range(n_iters):
        iter_t = i + 1                      # Linear CFR 权重，1-indexed
        for traverser in (0, 1):
            state = initial_state_fn(rng)
            es_traverse(game, state, traverser, tables, rng, iter_t)
        if (i + 1) % log_every == 0:
            n_infosets = len({k for k, _ in tables.strategy_sum})
            log.info("iter %d/%d  infosets=%d", i + 1, n_iters, n_infosets)
    return tables


# ---------- 并行训练 ----------

def merge_tables(tables_list: list[CFRTables]) -> CFRTables:
    """合并多 worker 的 CFRTables。

    只合并 strategy_sum / utility_sum / visits（线性可加）。
    regrets 不合并：每个 worker 的 regrets 反映其自己的采样路径，
    跨 worker 求和反而引入噪声，且导出平均策略不需要 regrets。
    """
    merged = CFRTables()
    for t in tables_list:
        for k, v in t.strategy_sum.items():
            merged.strategy_sum[k] += v
        for k, v in t.utility_sum.items():
            merged.utility_sum[k] += v
        for k, v in t.visits.items():
            merged.visits[k] += v
    return merged


def _worker_main(args: tuple) -> CFRTables:
    """multiprocessing 入口：必须是 module 级函数（picklable）。

    game 用模块名字符串传递（module 对象不可 pickle），worker 内部 importlib 还原。
    """
    import importlib
    game_module_name, initial_state_fn, n_iters, seed = args
    game = importlib.import_module(game_module_name)
    log = logging.getLogger(f"poker_helper.worker[{seed}]")
    return train(game, initial_state_fn, n_iters, log, seed)


def train_parallel(
    game: Any,
    initial_state_fn: Callable[[random.Random], Any],
    n_iters_total: int,
    n_workers: int,
    log: logging.Logger,
    seed: int = 0,
) -> CFRTables:
    """Embarrassingly parallel CFR：worker 各跑 n_total/n_workers 轮再合并。

    与单进程跑 n_iters_total 轮相比：总采样数相同，墙钟时间约 1/n_workers，
    但每个 worker 的 regrets 是孤立的（不共享），因此采样多样性略低于
    单进程同样轮数。在 visit-count-bound 场景下（HU NLHE），加速接近线性。

    initial_state_fn 必须 picklable（用 functools.partial 而非 lambda/closure）。
    """
    if n_workers <= 1:
        return train(game, initial_state_fn, n_iters_total, log, seed)

    iters_per_worker = n_iters_total // n_workers
    args_list = [
        (game.__name__, initial_state_fn, iters_per_worker, seed + i * 10000)
        for i in range(n_workers)
    ]
    log.info(
        "parallel train: %d workers × %d iters (effective total %d)",
        n_workers, iters_per_worker, iters_per_worker * n_workers,
    )

    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        worker_tables = pool.map(_worker_main, args_list)

    merged = merge_tables(worker_tables)
    n_infosets = len({k for k, _ in merged.strategy_sum})
    log.info("merged: %d infosets", n_infosets)
    return merged
