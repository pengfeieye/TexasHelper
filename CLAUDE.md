# Texas Hold'em Helper — 项目导览

德州扑克 HU NLHE 辅助工具，gRPC 服务，调用方传桌面状态，返回推荐动作、概率分布、EV。
所有沟通和注释用中文。

## 技术栈

- Python 3.9+
- PyTorch（CPU 版即可——单样本推理无法受益于 GPU，详见下方"已知坑"）
- grpcio + protobuf
- treys（手牌强度评估）
- numpy

依赖装在系统 pip 全局（macOS）。无 venv/poetry。

## 目录结构

```
proto/
  poker_helper.proto              # gRPC 接口定义
src/poker_helper/
  abstraction.py                  # 5 档 bet 抽象 + 169 手牌类 + stack 桶 + 共享 infoset 编码
  game_tree.py                    # 自有 HU NLHE 游戏树（HUState/legal_actions/apply_action/infoset_key）
  card_abstraction.py             # 翻后 20 桶 equity bucketing（deterministic MC）
  mccfr.py                        # 表格 ES-MCCFR + Linear CFR + RM+ + 多进程
  deep_cfr.py                     # Deep CFR (Brown 2019) 神经网络版 + 多进程（已加信号处理）
  features.py                     # Deep CFR 的 258 维特征编码（HUState → np.ndarray）
  blueprint.py                    # Uniform/Tabular blueprint
  neural_blueprint.py             # Deep CFR strategy net 推理封装 + query_policy 分派
  exploitability.py               # LBR exploitability 评估 + 多进程
  translation.py                  # Pseudo-Harmonic action translation
  inference.py                    # TableState → 推荐动作的主流程
  service.py / server.py          # gRPC service 实现 + 启动入口
  train_hu.py                     # 表格 MCCFR 训练 CLI
  train_deep_cfr.py               # Deep CFR 训练 CLI
  _kuhn.py                        # Kuhn 玩具博弈 + 精确 exploitability，用于算法正确性验证
scripts/
  measure_exploitability.py       # LBR 评估 CLI（自动识别 .npz / .pt）
  demo_client.py                  # gRPC 调用 demo
  gen_proto.sh                    # protobuf stub 生成
tests/                            # pytest 单测
```

## 核心概念（不在代码里）

- **5 档动作抽象**：FOLD / CHECK_CALL / BET_33 / BET_66 / BET_125 / ALLIN。对手连续 bet 通过 pseudo-harmonic translation 映射到这 5 档。
- **infoset 编码**：翻前用 169 hand class，翻后用 20 个 equity bucket。stack 用 4 个桶（20/50/100/200 BB）。
- **训练 vs 推理 infoset key 一致性**：`abstraction.encode_history_item` 在两侧共用，改了要重训。
- **LBR**：BR 的下界估计；rollouts 越多越接近真实 exploitability（**会上升**）。当前默认 `--n-rollouts 20`。

## 常用命令

### 表格 MCCFR（旧）

```bash
PYTHONPATH=src python3 -m poker_helper.train_hu \
  --iters 100000 --workers 4 --out /tmp/blueprint.npz
```

### Deep CFR（推荐）

```bash
# 单进程
PYTHONPATH=src python3 -m poker_helper.train_deep_cfr \
  --iters 100 --traversals 300 --adv-steps 1500 --strat-steps 4000 \
  --hidden 128 --out /tmp/dcfr.pt

# 多进程（每 worker 都跑 --iters 个 iter，effective total = iters × workers）
PYTHONPATH=src python3 -m poker_helper.train_deep_cfr \
  --iters 100 --workers 8 --traversals 300 \
  --log-dir /tmp/dcfr_logs \
  --out /tmp/dcfr.pt
```

### LBR 评估（高置信度）

```bash
PYTHONPATH=src python3 scripts/measure_exploitability.py \
  --blueprint /tmp/dcfr.pt \
  --n-games 1000 --n-rollouts 20 --workers 8 --n-seeds 3
```

输出含 mean ± std，3 seed 取均值降噪。

### 启动 gRPC 服务

```bash
# 表格 blueprint
PYTHONPATH=src python3 -m poker_helper.server --blueprint /tmp/blueprint.npz --port 50051

# 神经 blueprint：目前 server.py 还没接，需要补 features_from_lite + isinstance 分派
```

### Demo / 测试

```bash
PYTHONPATH=src python3 scripts/demo_client.py
PYTHONPATH=src pytest tests/
```

## 当前模型水位（HU NLHE，100 BB stack，1000 g × 20 rollouts × 3 seeds × 8 workers）

| 模型 | mbb/h (mean ± std) | 备注 |
|---|---|---|
| Uniform baseline | ~46 000 | 参考线 |
| 表格 MCCFR 100k iter | ~40 000 | 4 worker / 21 分钟 / min_visits=5 |
| **Deep CFR v2 单进程 100 iter** | **18 464 ± 2 113** | **当前最优**（h128, 47 分钟） |
| Deep CFR v5 单进程 200 iter | 23 933 ± 1 776 | 比 v2 差，单进程 iter 已饱和 |
| Deep CFR v3 4w × 25 iter | 29 091 ± 1 528 | 旧语义（每 worker iter 太少） |
| Deep CFR v4 4w × 50 iter | 26 893 ± 1 771 | 同上 |

GTO solver 量级 < 100 mbb/h。当前距 GTO 还有 ~180 倍差距。

## Windows + CUDA 平台对比测试（计划中）

后续要在一台 Windows 机器（NVIDIA GPU）上重复 CPU/GPU 对比，验证 MPS 慢 3x 是 Apple GPU 的问题还是 GPU 单样本 forward 的本质问题。

### 平台 baseline（M4 Pro 已测，对比参考）

| 平台 | 配置 | 墙钟 | mbb/h |
|---|---|---|---|
| M4 Pro CPU | v2 单进程 100 iter | 47 min | 18 464 ± 2 113 |
| M4 Pro CPU | v6 8w × 100 iter | 55 min | 22 421 ± 1 055 |
| M4 Pro **MPS** | v7 单进程 100 iter | **141 min**（CPU 的 3x） | 25 554 ± 491 |

### Windows 上要跑的对比组

固定参数：`--iters 100 --traversals 300 --adv-steps 1500 --strat-steps 4000 --hidden 128 --batch-size 1024`。每个训完接 LBR (1000g × 20r × 3 seeds × 8w)。

| 标签 | 训练命令尾参数 | 目标 |
|---|---|---|
| win_cpu | `--workers 1` | 横向对比 M4 v2，看 x86 CPU 单核性能 |
| win_cpu_8w | `--workers 8` | 横向对比 M4 v6，看 x86 多核并行 |
| win_cuda | `--workers 1 --device cuda` | NVIDIA CUDA vs Apple MPS，谁更适合单样本 forward |

输出落 `checkpoints/dcfr_win_{cpu,cpu_8w,cuda}.pt`、`logs/dcfr_win_{...}.{train,lbr}.log`。

### Windows 注意事项

- **路径用项目相对路径**（`checkpoints/...`, `logs/...`），别用 `/tmp`（Windows 无此目录）
- **PyTorch CUDA 安装**：pip 默认装 CPU-only，要 CUDA 需指定 wheel：
  ```
  pip install torch --index-url https://download.pytorch.org/whl/cu121
  ```
  （cu121 = CUDA 12.1；按本地 CUDA 驱动版本调，查 `nvidia-smi`）
- **环境变量语法**：cmd 用 `set PYTHONPATH=src && python ...`；PowerShell 用 `$env:PYTHONPATH="src"; python ...`；Git Bash / WSL 同 macOS 写法
- **多进程 spawn ctx**：已设置好，Windows 原生只支持 spawn，已兼容
- **信号处理**：Windows 上 SIGTERM 行为略异，但 `pool.terminate()` 仍能干净清理 worker
- **AsyncIO loop policy**：如果遇到 `RuntimeError: There is no current event loop`，加 `asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())`（暂未触发过）

### 测试结果填表（待 Windows 跑完回填）

| 标签 | 训练耗时 | LBR mbb/h ± std | 备注 |
|---|---|---|---|
| win_cpu | TBD | TBD | x86 单核 vs M4 P-core |
| win_cpu_8w | TBD | TBD | x86 多核 vs M4 多核 |
| win_cuda | TBD | TBD | CUDA 是否真的比 MPS 强 |

## 已知坑（踩过的）

### 多进程
- **必须用 spawn ctx**（不能 fork，PyTorch 不兼容）。worker 函数必须是模块级函数才能 pickle。
- **worker 内部要 `torch.set_num_threads(1)`**：否则每 worker 内 BLAS 多线程与进程并行打架。
- **worker 命令行不含主脚本名**（是 `multiprocessing.spawn`），所以 `pkill -f train_deep_cfr` 只杀主，worker 变孤儿。已经在 `train_deep_cfr_parallel` 加 SIGTERM/SIGINT 处理器调 `pool.terminate()` 清理，停训直接 `pkill -TERM -f train_deep_cfr` 即可。
- **worker 日志不会落主 stdout**：每 worker 用 `FileHandler` 写到 `{log_dir}/worker_<seed>.log`，主进程 `tail -F` 监控。
- **`--iters` 在并行模式下是"每 worker"**（不是 effective total）。effective total = iters × workers。这是为了让每 worker 的 adv_net 学习深度有保证（旧语义切分 iter 后单 worker 太弱，质量差）。

### Deep CFR 训练
- **advantage 必须归一化到 BB 单位**（不是 chips）。chips 单位 advantage 经 MSE loss 量级 1e8，数值不稳。在 `cfr_traverse` terminal 处除 `state.big_blind`。
- **adv_net 每 iter 从头训**（论文允许，更稳）。warm-start 未尝试。
- **单进程 iter 上限约 100**：v5 跑 200 iter 反而比 v2 100 iter 差（z≈1.98 显著）。猜想 reservoir + Linear CFR 后期权重过聚于 late policy，drift。
- **多进程 embarrassingly parallel 不省质量**：v3/v4 同 effective total 下比 v2 单进程差很多。tabular MCCFR 能合并 strategy_sum 所以并行不掉质量；Deep CFR 神经网络权重不能合并，只能合并 strat 样本，丢失 adv 学习深度。
- **buffer 容易饱和**：100 iter × 300 trav 在 ~iter 30 就把 adv_buf 400k / strat_buf 1M 填满。再训只是 reservoir 替换。

### LBR 评估
- **n-rollouts 5 系统性低估**：BR 选不准。曾把 v4 评成 20k，重测 20 rollouts 实际 27k（+34%）。**永远用 ≥20 rollouts 做版本比较。**
- **n-games 200 噪声 ±3000 mbb**：v2 vs v4 差 3.8k 但 std 0.4k×√2 ≈ 4.2k，**统计上分不开**。比较必须 ≥1000 games × ≥3 seeds。
- **LBR 是下界**：实际 exploitability ≥ LBR 测出来的值。

### GPU
- 本项目 CPU 即可。瓶颈是 traversal 时的**单样本 forward**（batch=1），CPU↔GPU 传输开销比计算还大。要 GPU 受益需重写为 batched traversal（~300 LOC，未做）。
- **实测验证**（M4 Pro Apple GPU via PyTorch MPS）：v7 单进程 100 iter MPS 跑 141 min，v2 同配置 CPU 47 min，**GPU 慢 3 倍**。质量也未提升（25.5k vs 18.5k mbb/h）。不要再尝试 `--device mps/cuda` 直接跑，除非先做 batched traversal。
- **实测验证**（M4 Pro Apple GPU via PyTorch MPS）：v7 单进程 100 iter MPS 跑 141 min，v2 同配置 CPU 47 min，**GPU 慢 3 倍**。质量也未提升（25.5k vs 18.5k mbb/h）。不要再尝试 `--device mps/cuda` 直接跑，除非先做 batched traversal。

## gRPC 服务集成现状

- 已支持：`server.py --blueprint <.npz>` 加载表格 blueprint。
- **待补**：神经 blueprint 接 server。需要在 `features.py` 加 `features_from_lite(TableStateLite, player)`，让 `inference.recommend` 根据 `isinstance(blueprint, NeuralBlueprint)` 分派到 `policy_state` / `ev_state`。LBR 用的 `query_policy` 已经有这个分派模板。

## 协作约定

- 全程中文回复，包括代码注释、commit message、提问、计划。
- 派 subagent / Task 时显式传 `model: "opus"`。
- 注释默认不写，只在"为什么"非显而易见时写一行（隐含约束、不直觉行为、绕开特定 bug 的 workaround）。
- 不写规划文档、决定文档、过程文档，除非用户明确要求。
- pip 装到全局，无 venv。
- **所有训练产物、临时文件、日志一律放项目目录内**，不用 `/tmp`：
  - 模型 checkpoint → `checkpoints/`（CLI `--out` 默认就在这）
  - 训练日志、LBR 日志 → `logs/`
  - 多进程 worker 进度日志 → `logs/<run_name>_workers/`，传 `--log-dir logs/v7_workers`
  - 三个目录都已被 `.gitignore` 排除，不会进仓库
  - 理由：`/tmp` 系统重启清空会丢模型；项目内放便于审查、备份、版本追踪

## TODO（最近讨论但未做）

- 接神经 blueprint 到 gRPC server（features_from_lite + 分派）
- 大网络 ablation（hidden 256, n_layers 4）
- 算法实验：warm-start adv_net、AdamW、cosine LR schedule
- batched traversal（GPU 路径）
- EV head（让 ev_bb 字段真正可用）
- 表格 MCCFR / Deep CFR 对照表沉淀到 README
