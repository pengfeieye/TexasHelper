# Texas Hold'em Helper — 性能基准与平台对比

> 最近更新：2026-05-15（首次跨平台测试完成）
>
> 所有数据均在 HU NLHE / 100 BB stack 下评估。LBR 协议固定为 **1000 games × 20 rollouts × 3 seeds × 8 workers**，n-rollouts ≥ 20 是为了避免 BR 选不准导致的系统性低估（小 rollouts 实测把 v4 评成 20k，20 rollouts 重测 27k，差 +34%）。

---

## 1. 当前模型水位（M4 Pro 训练，跨版本对比）

| 模型 | mbb/h (mean ± std) | 备注 |
|---|---|---|
| Uniform baseline | ~46 000 | 参考线 |
| 表格 MCCFR 100k iter | ~40 000 | 4 worker / 21 分钟 / min_visits=5 |
| **Deep CFR v2 单进程 100 iter** | **18 464 ± 2 113** | **当前最优**（h128, 47 分钟） |
| Deep CFR v5 单进程 200 iter | 23 933 ± 1 776 | 比 v2 差，单进程 iter 已饱和 |
| Deep CFR v3 4w × 25 iter | 29 091 ± 1 528 | 旧语义（每 worker iter 太少） |
| Deep CFR v4 4w × 50 iter | 26 893 ± 1 771 | 同上 |

GTO solver 量级 < 100 mbb/h。当前距 GTO 还有 ~180 倍差距。

---

## 2. 跨平台对比测试（M4 Pro vs Windows + RTX 5080）

### 2.1 测试目标

验证两件事：
1. **MPS 慢 3x 是 Apple GPU 的问题，还是 GPU 单样本 forward 的本质问题？**
2. **x86 + Windows 在同一算法下的训练墙钟和质量是否能赶上 M4 Pro？**

### 2.2 固定配置

```
--iters 100 --traversals 300 --adv-steps 1500 --strat-steps 4000 \
--hidden 128 --batch-size 1024
```

每个训完接 LBR (1000g × 20r × 3 seeds × 8w)。

### 2.3 平台 baseline

| 平台 | 配置 | 墙钟 | mbb/h |
|---|---|---|---|
| **M4 Pro CPU** | v2 单进程 100 iter | 47 min | 18 464 ± 2 113 |
| **M4 Pro CPU** | v6 8w × 100 iter | 55 min | 22 421 ± 1 055 |
| **M4 Pro MPS** | v7 单进程 100 iter | **141 min**（CPU 的 3x） | 25 554 ± 491 |

### 2.4 Windows 测试结果（2026-05-15）

测试机：Windows 11 + RTX 5080 Laptop GPU 16GB（Blackwell sm_120）+ Python 3.12.10 + PyTorch 2.11.0+cu128

| 标签 | 命令尾参数 | 训练耗时 | LBR mbb/h ± std | 对应 M4 配置 | 结论 |
|---|---|---|---|---|---|
| win_cpu | `--workers 1` | **68 min** | 20 854 ± 536 | M4 v2 47 min / 18 464 ± 2 113 | x86 单核**慢 44%**，质量统计上不显著差异 |
| win_cpu_8w | `--workers 8` | **89 min** | 24 233 ± 1 120 | M4 v6 8w 55 min / 22 421 ± 1 055 | x86 多核**慢 62%**，质量接近（1σ 内） |
| win_cuda | `--workers 1 --device cuda` | **116 min** | 22 424 ± 739 | M4 v7 MPS 141 min / 25 554 ± 491 | **CUDA 比 MPS 快 18%，但仍是同机 CPU 的 1.7x 慢** |

产出落地：
- ckpt：`checkpoints/dcfr_win_{cpu,cpu_8w,cuda}.pt`
- 训练日志：`logs/dcfr_win_{...}.train.log`
- LBR 日志：`logs/dcfr_win_{...}.lbr.log`
- worker 日志：`logs/dcfr_win_cpu_8w_workers/worker_*.log`

### 2.5 关键发现

1. **GPU 单样本 forward 是本质问题，跨平台一致**
   - RTX 5080 CUDA 训练时 `nvidia-smi` 报 GPU 利用率仅 **5%**，显存占 8.9GB 但算力闲置
   - 瓶颈在 traversal 阶段每次 batch=1 forward 的 host-device 传输开销
   - M4 MPS 慢 3x、RTX 5080 CUDA 慢 1.7x，**都是 GPU 慢于同机 CPU**
   - 要 GPU 真受益必须重写 batched traversal（~300 LOC，未做）

2. **M4 Pro 单核显著快于 x86**
   - 单核 47 vs 68 min（差 44%）：Apple Silicon 单核 IPC + ARM SIMD 对小张量 PyTorch op 优势明显
   - 8 worker 55 vs 89 min（差 62%）：Windows 多进程 spawn/IPC 开销也比 macOS 大

3. **质量层面 Windows ≈ M4，差异在统计噪声内**
   - 单进程 20854 vs 18464，差 2390 mbb，但 win_cpu σ=536，M4 v2 σ=2113，合并 σ≈2180，z≈1.10，不显著
   - 8w 24233 vs 22421，差 1812 mbb，σ 合并≈1547，z≈1.17，不显著
   - 算法本身跨平台稳定，差异主要在墙钟而非质量

4. **不要再尝试 GPU 跑 Deep CFR**（除非先做 batched traversal）
   - M4 MPS、RTX 5080 CUDA 都验证过：GPU 比 CPU 慢，质量也不更好
   - GPU 不划算的根因是 batch=1 forward，跟硬件厂商无关

---

## 3. 平台特定注意事项

### 3.1 Windows 安装

- **路径用项目相对路径**（`checkpoints/...`, `logs/...`），别用 `/tmp`（Windows 无此目录）
- **PyTorch CUDA 安装**：pip 默认装 CPU-only，要 CUDA 需指定 wheel：
  ```
  py -3.12 -m pip install torch --index-url https://download.pytorch.org/whl/cu128
  ```
  （cu128 = CUDA 12.8 runtime；**RTX 50 系列 / Blackwell sm_120 必须用 cu128**，cu121/cu126 跑会 "no kernel image available"。按本地驱动版本调，查 `nvidia-smi`）
- **Python 版本**：3.14 太新没 torch wheel，用 **3.12.x**。`py -3.12 ...` 显式选版本。
- **环境变量语法**：cmd 用 `set PYTHONPATH=src && python ...`；PowerShell 用 `$env:PYTHONPATH="src"; python ...`；Git Bash / WSL 同 macOS 写法
- **多进程 spawn ctx**：已设置好，Windows 原生只支持 spawn，已兼容
- **信号处理**：Windows 上 SIGTERM 行为略异，但 `pool.terminate()` 仍能干净清理 worker
- **AsyncIO loop policy**：如果遇到 `RuntimeError: There is no current event loop`，加 `asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())`（暂未触发过）
- **protobuf stubs**：Windows 上 `scripts/gen_proto.sh` 是 bash 脚本，Git Bash 可直接跑；或手动跑：
  ```
  py -3.12 -m grpc_tools.protoc -Iproto \
    --python_out=src/poker_helper/generated \
    --grpc_python_out=src/poker_helper/generated \
    --pyi_out=src/poker_helper/generated \
    proto/poker_helper.proto
  ```
  生成后需把 `poker_helper_pb2_grpc.py` 里的 `import poker_helper_pb2` 改成 `from . import poker_helper_pb2`。

### 3.2 GPU 警告

**默认 CPU 跑训练，不要加 `--device mps` 或 `--device cuda`**，除非先做 batched traversal。
两次实测都证实 GPU 比同机 CPU 慢（M4 MPS 慢 3x，RTX 5080 CUDA 慢 1.7x），且质量未提升。
根因是 traversal 阶段每次 batch=1 forward 的 host-device 传输开销远大于计算。

---

## 4. 复现方法

```bash
# CPU 单进程（推荐，质量最稳）
PYTHONPATH=src python3 -m poker_helper.train_deep_cfr \
  --iters 100 --workers 1 --traversals 300 \
  --adv-steps 1500 --strat-steps 4000 \
  --hidden 128 --batch-size 1024 \
  --out checkpoints/dcfr.pt

# 8 worker 多进程（墙钟更短，质量略降）
PYTHONPATH=src python3 -m poker_helper.train_deep_cfr \
  --iters 100 --workers 8 --traversals 300 \
  --adv-steps 1500 --strat-steps 4000 \
  --hidden 128 --batch-size 1024 \
  --log-dir logs/dcfr_workers \
  --out checkpoints/dcfr_8w.pt

# LBR 评估（高置信度版本对比）
PYTHONPATH=src python3 scripts/measure_exploitability.py \
  --blueprint checkpoints/dcfr.pt \
  --n-games 1000 --n-rollouts 20 --workers 8 --n-seeds 3
```

Windows 把 `python3` 换成 `py -3.12`，路径分隔符不变（PyTorch / Python 接受正斜杠）。
