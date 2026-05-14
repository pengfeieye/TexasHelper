"""Deep CFR (Brown et al., 2019) 极简实现，与 mccfr.py 共用游戏树接口。

算法概要：
- 用 advantage net 替代每个 player 的 regret 表。当前策略 σ 由
  regret-matching+ 从 advantage 算出。
- 每个 player 一个 reservoir buffer 存 (features, advantages, mask, iter_t)。
- 每个 outer iter t：对每个 player 采 K 条外部采样轨迹收集样本，
  随后从该 player 的 advantage buffer 训练一个新的 adv_net（从头训）。
- 同一个 strat reservoir buffer 存 (features, sigma, mask, iter_t) → 训练
  strategy net，作为最终输出策略。

简化与原论文差异：
- 每 iter 都从头训 adv_net（论文也支持，更稳）；不做 warm-start。
- 没用 chance node sampling，因为 game_tree 在 init 一次性发牌。
"""
from __future__ import annotations

import logging
import multiprocessing as mp
import random
import signal
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .abstraction import AbstractAction
from .features import ACTION_INDEX, FEATURE_DIM, N_ACTIONS, encode_state, legal_action_mask


# ---------------- 网络 ----------------

class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, out_dim: int, n_layers: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        d = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(d, hidden))
            layers.append(nn.ReLU())
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def make_advantage_net(hidden: int = 128, n_layers: int = 3) -> MLP:
    return MLP(FEATURE_DIM, hidden, N_ACTIONS, n_layers)


def make_strategy_net(hidden: int = 128, n_layers: int = 3) -> MLP:
    return MLP(FEATURE_DIM, hidden, N_ACTIONS, n_layers)


# ---------------- regret matching+ ----------------

def policy_from_advantage(
    adv: np.ndarray,
    legal_mask: np.ndarray,
) -> np.ndarray:
    """单状态：advantage → regret matching+ 概率。"""
    pos = np.maximum(adv, 0.0) * legal_mask
    s = pos.sum()
    if s > 0:
        return pos / s
    n_legal = legal_mask.sum()
    if n_legal == 0:
        return np.zeros_like(legal_mask)
    return legal_mask / n_legal


def policy_from_advantage_net(
    net: MLP,
    feat: np.ndarray,
    legal_mask: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        x = torch.from_numpy(feat).float().unsqueeze(0).to(device)
        adv = net(x).squeeze(0).cpu().numpy()
    return policy_from_advantage(adv, legal_mask)


# ---------------- reservoir buffer ----------------

@dataclass
class ReservoirSample:
    features: np.ndarray
    target: np.ndarray
    mask: np.ndarray
    iter_t: int


class Reservoir:
    """固定容量的 reservoir sampling buffer。"""

    def __init__(self, capacity: int, rng: random.Random):
        self.capacity = capacity
        self._buf: list[ReservoirSample] = []
        self._n_seen = 0
        self._rng = rng

    def add(self, sample: ReservoirSample) -> None:
        self._n_seen += 1
        if len(self._buf) < self.capacity:
            self._buf.append(sample)
        else:
            j = self._rng.randint(0, self._n_seen - 1)
            if j < self.capacity:
                self._buf[j] = sample

    def __len__(self) -> int:
        return len(self._buf)

    def stack(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        feats = np.stack([s.features for s in self._buf])
        tgts = np.stack([s.target for s in self._buf])
        masks = np.stack([s.mask for s in self._buf])
        ts = np.array([s.iter_t for s in self._buf], dtype=np.float32)
        return (
            torch.from_numpy(feats).float(),
            torch.from_numpy(tgts).float(),
            torch.from_numpy(masks).float(),
            torch.from_numpy(ts).float(),
        )


# ---------------- 训练上下文 ----------------

@dataclass
class DeepCFRConfig:
    n_outer_iters: int = 50
    traversals_per_iter: int = 200
    adv_buffer_capacity: int = 400_000
    strat_buffer_capacity: int = 1_000_000
    adv_train_steps: int = 2000
    adv_batch_size: int = 1024
    strat_train_steps: int = 4000
    strat_batch_size: int = 1024
    hidden: int = 128
    n_layers: int = 3
    lr: float = 1e-3
    device: str = "cpu"
    # 多进程 worker 把进度写到 log_dir/worker_<seed>.log；None 表示不写。
    log_dir: Optional[str] = None


@dataclass
class DeepCFRState:
    cfg: DeepCFRConfig
    adv_nets: list[MLP] = field(default_factory=list)
    adv_buffers: list[Reservoir] = field(default_factory=list)
    strat_buffer: Optional[Reservoir] = None
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))


def init_state(cfg: DeepCFRConfig, seed: int = 0) -> DeepCFRState:
    device = torch.device(cfg.device)
    torch.manual_seed(seed)
    rng_a0 = random.Random(seed + 1)
    rng_a1 = random.Random(seed + 2)
    rng_s = random.Random(seed + 3)
    return DeepCFRState(
        cfg=cfg,
        adv_nets=[
            make_advantage_net(cfg.hidden, cfg.n_layers).to(device),
            make_advantage_net(cfg.hidden, cfg.n_layers).to(device),
        ],
        adv_buffers=[
            Reservoir(cfg.adv_buffer_capacity, rng_a0),
            Reservoir(cfg.adv_buffer_capacity, rng_a1),
        ],
        strat_buffer=Reservoir(cfg.strat_buffer_capacity, rng_s),
        device=device,
    )


# ---------------- traversal ----------------

def cfr_traverse(
    game: Any,
    state: Any,
    traverser: int,
    iter_t: int,
    dcfr: DeepCFRState,
    rng: random.Random,
) -> float:
    """External-Sampling 单条轨迹，按 Deep CFR 的方式收集样本。"""
    if game.is_terminal(state):
        # 把 chip 收益归一化到 BB，控制 advantage 数值范围（否则 chip^2 loss 太大）
        return float(game.returns(state)[traverser]) / max(state.big_blind, 1)

    me = state.to_act
    legal = game.legal_actions(state)
    feat = encode_state(state, me)
    mask = legal_action_mask(legal)
    sigma_full = policy_from_advantage_net(
        dcfr.adv_nets[me], feat, mask, dcfr.device,
    )

    if me == traverser:
        utils_full = np.zeros(N_ACTIONS, dtype=np.float32)
        for a in legal:
            ai = ACTION_INDEX[a]
            utils_full[ai] = cfr_traverse(
                game, game.apply_action(state, a), traverser, iter_t, dcfr, rng,
            )
        node_util = float((sigma_full * utils_full * mask).sum())
        adv = (utils_full - node_util) * mask
        dcfr.adv_buffers[traverser].add(
            ReservoirSample(features=feat, target=adv, mask=mask, iter_t=iter_t)
        )
        return node_util

    sigma_legal = sigma_full * mask
    s = sigma_legal.sum()
    if s <= 0:
        sigma_legal = mask / max(mask.sum(), 1.0)
    else:
        sigma_legal = sigma_legal / s
    if dcfr.strat_buffer is not None:
        dcfr.strat_buffer.add(
            ReservoirSample(features=feat, target=sigma_legal, mask=mask, iter_t=iter_t)
        )
    r = rng.random()
    acc = 0.0
    chosen: Optional[AbstractAction] = None
    for a in legal:
        acc += float(sigma_legal[ACTION_INDEX[a]])
        if r <= acc:
            chosen = a
            break
    if chosen is None:
        chosen = legal[-1]
    return cfr_traverse(
        game, game.apply_action(state, chosen), traverser, iter_t, dcfr, rng,
    )


# ---------------- 训练 ----------------

def train_advantage_net(
    cfg: DeepCFRConfig,
    buffer: Reservoir,
    device: torch.device,
    log: logging.Logger,
    label: str,
) -> MLP:
    """每 outer iter 从头训一个 advantage net（更稳）。"""
    net = make_advantage_net(cfg.hidden, cfg.n_layers).to(device)
    if len(buffer) == 0:
        log.warning("adv buffer %s empty, returning untrained net", label)
        return net

    feats, tgts, masks, ts = buffer.stack()
    feats = feats.to(device)
    tgts = tgts.to(device)
    masks = masks.to(device)
    ts = ts.to(device)
    weights = ts / ts.max().clamp_min(1.0)

    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    n = feats.shape[0]
    for step in range(cfg.adv_train_steps):
        idx = torch.randint(0, n, (cfg.adv_batch_size,), device=device)
        x = feats[idx]
        y = tgts[idx]
        m = masks[idx]
        w = weights[idx]
        pred = net(x) * m
        loss = ((pred - y) ** 2 * m).sum(dim=1)
        loss = (loss * w).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % max(1, cfg.adv_train_steps // 4) == 0:
            log.info(
                "adv %s step %d/%d  loss=%.4f  buf=%d",
                label, step + 1, cfg.adv_train_steps, loss.item(), n,
            )
    return net


def train_strategy_net(
    cfg: DeepCFRConfig,
    buffer: Reservoir,
    device: torch.device,
    log: logging.Logger,
) -> MLP:
    """从 strat_buffer 训练最终策略网络。"""
    net = make_strategy_net(cfg.hidden, cfg.n_layers).to(device)
    if len(buffer) == 0:
        log.warning("strat buffer empty, returning untrained net")
        return net

    feats, tgts, masks, ts = buffer.stack()
    feats = feats.to(device)
    tgts = tgts.to(device)
    masks = masks.to(device)
    ts = ts.to(device)
    weights = ts / ts.max().clamp_min(1.0)

    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)
    n = feats.shape[0]
    for step in range(cfg.strat_train_steps):
        idx = torch.randint(0, n, (cfg.strat_batch_size,), device=device)
        x = feats[idx]
        y = tgts[idx]
        m = masks[idx]
        w = weights[idx]
        logits = net(x)
        logits = logits.masked_fill(m == 0, -1e9)
        log_pred = F.log_softmax(logits, dim=1)
        loss = -(y * log_pred).sum(dim=1)
        loss = (loss * w).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % max(1, cfg.strat_train_steps // 4) == 0:
            log.info(
                "strat step %d/%d  loss=%.4f  buf=%d",
                step + 1, cfg.strat_train_steps, loss.item(), n,
            )
    return net


def train_deep_cfr(
    game: Any,
    initial_state_fn: Callable[[random.Random], Any],
    cfg: DeepCFRConfig,
    log: logging.Logger,
    seed: int = 0,
) -> tuple[DeepCFRState, MLP]:
    """主训练循环。返回 (DeepCFRState, strategy_net)。"""
    dcfr = init_state(cfg, seed)
    rng = random.Random(seed + 100)

    for t in range(1, cfg.n_outer_iters + 1):
        for traverser in (0, 1):
            for _ in range(cfg.traversals_per_iter):
                s = initial_state_fn(rng)
                cfr_traverse(game, s, traverser, t, dcfr, rng)
            log.info(
                "iter %d/%d  traverser=%d  adv_buf=%d  strat_buf=%d",
                t, cfg.n_outer_iters, traverser,
                len(dcfr.adv_buffers[traverser]),
                len(dcfr.strat_buffer) if dcfr.strat_buffer else 0,
            )
            new_net = train_advantage_net(
                cfg, dcfr.adv_buffers[traverser], dcfr.device, log, label=f"p{traverser}",
            )
            dcfr.adv_nets[traverser] = new_net

    log.info("training final strategy net from %d samples", len(dcfr.strat_buffer))
    strat_net = train_strategy_net(cfg, dcfr.strat_buffer, dcfr.device, log)
    return dcfr, strat_net


# ---------------- 多进程并行 ----------------

def _worker_main_dcfr(args: tuple) -> list[ReservoirSample]:
    """worker 入口：跑一段 outer iter，返回本 worker 的 strat_buffer 样本列表。

    设计参照 mccfr.py 的 train_parallel：
    - 每 worker 独立维护 adv_nets / adv_buffers，不与其他 worker 同步
    - 只把 strat_buffer 样本回传主进程合并；adv_nets 不合并
    - torch.set_num_threads(1) 避免每 worker 内 BLAS 多线程与进程并行打架
    - 若 cfg.log_dir 提供，worker 把进度写到独立文件，便于 tail -F 实时监控
    """
    import importlib
    import os
    import time

    game_module_name, initial_state_fn, cfg_dict, seed = args
    torch.set_num_threads(1)

    game = importlib.import_module(game_module_name)
    cfg = DeepCFRConfig(**cfg_dict)

    log = logging.getLogger(f"poker_helper.dcfr_worker[{seed}]")
    log.setLevel(logging.INFO)
    if cfg.log_dir:
        os.makedirs(cfg.log_dir, exist_ok=True)
        log_path = os.path.join(cfg.log_dir, f"worker_{seed}.log")
        fh = logging.FileHandler(log_path, mode="w")
        fh.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s | %(message)s")
        )
        log.addHandler(fh)
        log.propagate = False

    log.info(
        "worker[%d] start  iters=%d trav=%d hidden=%d",
        seed, cfg.n_outer_iters, cfg.traversals_per_iter, cfg.hidden,
    )

    dcfr = init_state(cfg, seed)
    rng = random.Random(seed + 100)
    t_start = time.time()

    for t in range(1, cfg.n_outer_iters + 1):
        for traverser in (0, 1):
            trav_start = time.time()
            for _ in range(cfg.traversals_per_iter):
                s = initial_state_fn(rng)
                cfr_traverse(game, s, traverser, t, dcfr, rng)
            trav_sec = time.time() - trav_start
            adv_start = time.time()
            new_net = train_advantage_net(
                cfg, dcfr.adv_buffers[traverser], dcfr.device, log,
                label=f"w{seed}p{traverser}",
            )
            dcfr.adv_nets[traverser] = new_net
            adv_sec = time.time() - adv_start
            log.info(
                "iter %d/%d traverser=%d  trav=%.1fs adv=%.1fs adv_buf=%d strat_buf=%d",
                t, cfg.n_outer_iters, traverser, trav_sec, adv_sec,
                len(dcfr.adv_buffers[traverser]),
                len(dcfr.strat_buffer) if dcfr.strat_buffer else 0,
            )
        elapsed = time.time() - t_start
        pct = t / cfg.n_outer_iters * 100
        eta_min = (elapsed / t) * (cfg.n_outer_iters - t) / 60
        log.info(
            "iter %d/%d DONE  (%.1f%%)  elapsed=%.1fs  eta=%.1fmin",
            t, cfg.n_outer_iters, pct, elapsed, eta_min,
        )

    assert dcfr.strat_buffer is not None
    log.info(
        "worker[%d] finished  iters=%d  total=%.1fs  returning %d strat samples",
        seed, cfg.n_outer_iters, time.time() - t_start, len(dcfr.strat_buffer),
    )
    return list(dcfr.strat_buffer._buf)


def train_deep_cfr_parallel(
    game: Any,
    initial_state_fn: Callable[[random.Random], Any],
    cfg: DeepCFRConfig,
    n_workers: int,
    log: logging.Logger,
    seed: int = 0,
) -> tuple[DeepCFRState, MLP]:
    """多进程版本：**每 worker 跑 cfg.n_outer_iters 个 iter**，主进程合并
    strat 样本后训 strategy net。

    语义说明：cfg.n_outer_iters 表示每 worker 的 iter 数（不是 effective total）。
    这样 --iters 100 --workers 4 = 每 worker 100 iter，effective total 400，
    每 worker 个体的 adv_net 学习深度与单进程 --iters 100 等价，再叠 n_workers
    路 diversity。墙钟约等于单进程 cfg.n_outer_iters 的耗时。
    """
    if n_workers <= 1:
        return train_deep_cfr(game, initial_state_fn, cfg, log, seed)

    iters_per_worker = cfg.n_outer_iters
    # 每 worker 限制 strat_buffer 容量为 1/n_workers，合并后总量 ≈ 原 capacity
    worker_cfg_dict = {**asdict(cfg)}
    worker_cfg_dict["strat_buffer_capacity"] = max(
        1, cfg.strat_buffer_capacity // n_workers
    )

    args_list = [
        (game.__name__, initial_state_fn, worker_cfg_dict, seed + i * 10000)
        for i in range(n_workers)
    ]
    log.info(
        "parallel deep cfr: %d workers × %d iters each (effective total %d)",
        n_workers, iters_per_worker, iters_per_worker * n_workers,
    )

    ctx = mp.get_context("spawn")
    with ctx.Pool(n_workers) as pool:
        # 主进程收到 SIGTERM/SIGINT 时显式 terminate pool，否则 worker 会被 init
        # 收养成孤儿继续吃 CPU。pkill <主 PID> 不会自动级联到 spawn worker。
        def _kill_pool(signum, _frame):
            log.warning("signal %d received → pool.terminate()", signum)
            try:
                pool.terminate()
                pool.join()
            finally:
                sys.exit(128 + signum)

        old_term = signal.signal(signal.SIGTERM, _kill_pool)
        old_int = signal.signal(signal.SIGINT, _kill_pool)
        try:
            worker_samples = pool.map(_worker_main_dcfr, args_list)
        finally:
            signal.signal(signal.SIGTERM, old_term)
            signal.signal(signal.SIGINT, old_int)

    rng_merge = random.Random(seed + 999_999)
    merged = Reservoir(cfg.strat_buffer_capacity, rng_merge)
    for samples in worker_samples:
        for s in samples:
            merged.add(s)
    log.info(
        "merged strat samples from %d workers: total=%d (cap=%d)",
        n_workers, len(merged), cfg.strat_buffer_capacity,
    )

    # 主进程只需 strat_buffer + 训 strategy net；adv 用不到
    device = torch.device(cfg.device)
    strat_net = train_strategy_net(cfg, merged, device, log)

    # 包一个轻量 DeepCFRState 返回，保持签名一致
    main_state = DeepCFRState(
        cfg=cfg, adv_nets=[], adv_buffers=[], strat_buffer=merged, device=device,
    )
    return main_state, strat_net
