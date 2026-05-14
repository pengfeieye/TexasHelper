"""HU NLHE blueprint 训练入口（自有 MCCFR + 自有游戏树）。

替换了旧版 OpenSpiel + fcpa 实现。动作集严格使用 abstraction.py 的 5 档，
infoset key 与 inference 共用编码，因此训练产物可直接被服务端命中。

Caveats:
- 表格 MCCFR 在 HU NLHE 全街规模上仅翻前可收敛；翻后需要牌面 bucketing
  才有意义。本版翻后输出会很稀疏，服务端命中失败时退化为 UniformBlueprint。
- 默认参数 10000 iters 是 demo 量级，正式训练建议 1e6~1e7。
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import numpy as np

import functools

from . import game_tree
from .abstraction import ALL_ACTIONS
from .mccfr import average_strategy, average_utility, train_parallel


def _export_npz(
    strategy,
    utility,
    visits,
    big_blind: int,
    out_path: Path,
    log: logging.Logger,
) -> None:
    keys = sorted(strategy.keys())
    n_actions = len(ALL_ACTIONS)
    action_idx = {a: i for i, a in enumerate(ALL_ACTIONS)}

    probs = np.zeros((len(keys), n_actions), dtype=np.float32)
    evs = np.zeros((len(keys), n_actions), dtype=np.float32)
    visits_arr = np.zeros(len(keys), dtype=np.int32)
    for i, k in enumerate(keys):
        for a, p in strategy[k].items():
            probs[i, action_idx[a]] = float(p)
        s = probs[i].sum()
        if s > 0:
            probs[i] /= s
        # chips → bb
        for a, u in utility.get(k, {}).items():
            evs[i, action_idx[a]] = float(u) / big_blind
        visits_arr[i] = int(visits.get(k, 0))

    keys_arr = np.array(keys, dtype=object)
    meta = json.dumps({
        "version": "mccfr-5tier-ev-visits-v0",
        "n_infosets": len(keys),
        "abstraction": [a.value for a in ALL_ACTIONS],
        "big_blind": big_blind,
        "min_visits_recommended": 5,
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        keys=keys_arr,
        probs=probs,
        evs=evs,
        visits=visits_arr,
        meta=np.array(meta),
    )
    log.info(
        "exported %d infosets -> %s  (visits: median=%d, p90=%d, max=%d)",
        len(keys), out_path,
        int(np.median(visits_arr)) if len(visits_arr) else 0,
        int(np.percentile(visits_arr, 90)) if len(visits_arr) else 0,
        int(visits_arr.max()) if len(visits_arr) else 0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HU NLHE blueprint via External-Sampling MCCFR")
    parser.add_argument("--stack", type=int, default=10000, help="effective stack in chips")
    parser.add_argument("--small-blind", type=int, default=50)
    parser.add_argument("--big-blind", type=int, default=100)
    parser.add_argument("--iters", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=1, help="并行 worker 数")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="checkpoints/blueprint_hu_100bb.npz")
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    log = logging.getLogger("poker_helper.train_hu")

    log.info(
        "training MCCFR HU NLHE: iters=%d workers=%d stack=%d sb=%d bb=%d",
        args.iters, args.workers, args.stack, args.small_blind, args.big_blind,
    )
    # functools.partial 可被 multiprocessing 序列化（lambda/closure 不行）
    initial_state_fn = functools.partial(
        game_tree.initial_state, args.stack, args.big_blind, args.small_blind,
    )
    tables = train_parallel(
        game_tree, initial_state_fn, args.iters, args.workers, log, args.seed,
    )
    strategy = average_strategy(tables)
    utility = average_utility(tables)
    _export_npz(
        strategy, utility, tables.visits, args.big_blind, Path(args.out), log
    )


if __name__ == "__main__":
    main()
