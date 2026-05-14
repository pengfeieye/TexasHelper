"""Deep CFR HU NLHE 训练入口。

用法：
    PYTHONPATH=src python3 -m poker_helper.train_deep_cfr \
        --iters 50 --traversals 200 --hidden 128 \
        --out checkpoints/deepcfr_hu.pt

输出：torch checkpoint .pt，可被 NeuralBlueprint 加载，
随后 scripts/measure_exploitability.py 加 --neural 跑 LBR 评估。
"""
from __future__ import annotations

import argparse
import functools
import json
import logging
from pathlib import Path

import torch

from . import game_tree
from .deep_cfr import DeepCFRConfig, train_deep_cfr, train_deep_cfr_parallel
from .features import FEATURE_DIM, N_ACTIONS


def _save_checkpoint(
    net: torch.nn.Module,
    cfg: DeepCFRConfig,
    big_blind: int,
    stack: int,
    out_path: Path,
    log: logging.Logger,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta = json.dumps({
        "version": "deepcfr-v0",
        "n_outer_iters": cfg.n_outer_iters,
        "traversals_per_iter": cfg.traversals_per_iter,
        "adv_train_steps": cfg.adv_train_steps,
        "strat_train_steps": cfg.strat_train_steps,
        "big_blind": big_blind,
        "stack": stack,
        "lr": cfg.lr,
    })
    torch.save(
        {
            "state_dict": net.state_dict(),
            "cfg": {
                "hidden": cfg.hidden,
                "n_layers": cfg.n_layers,
                "feature_dim": FEATURE_DIM,
                "n_actions": N_ACTIONS,
            },
            "meta": meta,
        },
        out_path,
    )
    log.info("saved strategy net -> %s", out_path)


def main() -> None:
    p = argparse.ArgumentParser(description="Train HU NLHE Deep CFR")
    p.add_argument("--stack", type=int, default=10000)
    p.add_argument("--small-blind", type=int, default=50)
    p.add_argument("--big-blind", type=int, default=100)
    p.add_argument(
        "--iters", type=int, default=50,
        help="outer iterations 每 worker（workers>=2 时不再被切分；effective total = iters × workers）",
    )
    p.add_argument("--traversals", type=int, default=200, help="ES traversals per player per iter")
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--n-layers", type=int, default=3)
    p.add_argument("--adv-steps", type=int, default=2000)
    p.add_argument("--strat-steps", type=int, default=4000)
    p.add_argument("--batch-size", type=int, default=1024)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--adv-buf", type=int, default=400_000)
    p.add_argument("--strat-buf", type=int, default=1_000_000)
    p.add_argument("--device", default="cpu")
    p.add_argument("--workers", type=int, default=1, help="并行 worker 数；>=2 走多进程")
    p.add_argument(
        "--log-dir", type=str, default=None,
        help="多进程 worker 进度日志目录（每 worker 一个文件）；未指定则不写",
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="checkpoints/deepcfr_hu.pt")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args()

    logging.basicConfig(
        level=args.log_level,
        format="%(asctime)s %(levelname)s %(name)s | %(message)s",
    )
    log = logging.getLogger("poker_helper.train_deep_cfr")

    cfg = DeepCFRConfig(
        n_outer_iters=args.iters,
        traversals_per_iter=args.traversals,
        adv_buffer_capacity=args.adv_buf,
        strat_buffer_capacity=args.strat_buf,
        adv_train_steps=args.adv_steps,
        adv_batch_size=args.batch_size,
        strat_train_steps=args.strat_steps,
        strat_batch_size=args.batch_size,
        hidden=args.hidden,
        n_layers=args.n_layers,
        lr=args.lr,
        device=args.device,
        log_dir=args.log_dir,
    )
    if args.log_dir:
        log.info("worker progress logs -> %s/worker_<seed>.log", args.log_dir)
    log.info("config: %s", cfg)

    initial_state_fn = functools.partial(
        game_tree.initial_state, args.stack, args.big_blind, args.small_blind,
    )

    if args.workers >= 2:
        _, strat_net = train_deep_cfr_parallel(
            game_tree, initial_state_fn, cfg, args.workers, log, seed=args.seed,
        )
    else:
        _, strat_net = train_deep_cfr(
            game_tree, initial_state_fn, cfg, log, seed=args.seed,
        )
    _save_checkpoint(strat_net, cfg, args.big_blind, args.stack, Path(args.out), log)


if __name__ == "__main__":
    main()
