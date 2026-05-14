# TexasHelper

德州扑克 gRPC 推荐服务，HU（Heads-Up）阶段。

## 架构

```
gRPC 请求 (TableState, 含连续金额 history)
     │
     ▼
service.py            ── proto ↔ 内部 lite state
     │
     ▼
inference.py          ── ActionEvent.type → AbstractAction
     │                ── BET/RAISE 用 pseudo-harmonic 翻译到离散 5 档
     │                ── 共享 encode_history_item 拼 infoset_key
     ▼
blueprint.py          ── Uniform stub | Tabular .npz
     │
     ▼
inference.py          ── 离散动作 → 绝对 chips → Recommendation
     │
     ▼
gRPC 响应 (best + alternatives + frequency + ev_bb)


离线训练（与服务严格对齐）：
game_tree.py          ── 自有 HU NLHE 状态机（5 档动作 + treys 评估）
     │                ── infoset_key 与 inference 同一编码
     ▼
mccfr.py              ── External-Sampling MCCFR
     ▼
train_hu.py           ── 导出 .npz（keys/probs/meta）
```

核心约束：
- **训练侧的 5 档动作 = 推理侧的离散动作**，定义统一在 `abstraction.py`：
  `FOLD / CHECK_CALL / BET_33 / BET_66 / BET_125 / ALLIN`。
- **infoset_key 编码统一**：`abstraction.encode_history_item` + `hand_class_169`
  同时被 `game_tree.infoset_key` 和 `inference._build_infoset_key` 调用，保证训练命中。
- **对手任意金额** 通过 `translation.py` 的 Pseudo-Harmonic Mapping
  (Ganzfried & Sandholm 2013) 翻译到训练分布。
- **EV** 由 MCCFR 累计 utility 平均得到（bb 单位），随训练规模收敛。
  blueprint 文件可选 `evs` 字段缺失时降级返回 0。

## 快速开始

```bash
# 1. 安装（含 treys）
pip install -e ".[dev]"

# 2. 生成 proto stubs
bash scripts/gen_proto.sh

# 3. 跑测试
pytest

# 4. 启动服务（用 stub blueprint，立刻可联调）
poker-helper-server --port 50051
```

## 训练 blueprint

```bash
# demo 量级（几分钟跑完）：
poker-helper-train-hu --iters 10000 --out checkpoints/blueprint_hu_100bb.npz

# 正式量级（小时级，翻前可较稳）：
poker-helper-train-hu --iters 1000000 --out checkpoints/blueprint_hu_100bb.npz

poker-helper-server --blueprint checkpoints/blueprint_hu_100bb.npz
```

本版用纯 Python 表格 MCCFR，无外部求解器依赖。翻后用 **equity 分桶**
（`card_abstraction.py`，20 桶/街，确定性 Monte Carlo + LRU cache）把 infoset 数
压到 ~10 万级。2000 轮训练 ~1 分钟，翻前 14k + 翻后 ~16 万 infoset，
SPC,BPC 翻后线 20 桶能覆盖 18 个。

## proto 关键字段

| 字段 | 必填 | 含义 |
|---|---|---|
| `hole_cards`, `board` | yes | 手牌、公牌 |
| `hero_position` | yes | SB / BB |
| `effective_stack_chips` | yes | 双方较小 stack |
| `pot_chips` | yes | 当前底池（hero 动作前） |
| `to_call_chips` | yes | hero 需要补的筹码（0 = 可 check） |
| `big_blind_chips` | yes | 用于 stack 桶归一 |
| `hero_chips_invested` | yes | hero 本手已投入 |
| `history[]` | yes | 全部动作含连续金额；服务端做 translation |

返回 `Recommendation.action.bet_fraction_of_pot` 是离散集合中的一个，
`amount_chips` 是按当前 pot/stack 折算后的绝对值，调用方直接用即可。

## 量化策略好坏（exploitability）

LBR (Local Best Response) 估计可剥削度，单位 mbb/h（值越小越接近 NE）：

```bash
PYTHONPATH=src python3 scripts/measure_exploitability.py \
    --blueprint checkpoints/blueprint_hu_100bb.npz \
    --n-games 500 --n-rollouts 5
```

参考刻度：随机玩家 ~50000 mbb/h，弱业余 ~10000，强 reg ~500，Pluribus ~50。
**注意**：2000 iter 量级训出来的 blueprint 测得 ~56000 mbb/h，比 uniform 还差——
说明 MCCFR 远未收敛、early-iter regret 噪声给出了误导性"自信"策略。
任何后续优化（多训、Linear CFR、ReBeL）都应该回到这个指标对比。

## 后续路线

1. **percentile bucketing**：当前 equity 用线性 0-1 切 20 桶，多数手牌挤在 0.4-0.6，
   分桶不均。改用预先采样 + 分位数切分会更合理。
3. **Stack 桶训练**：每个 STACK_BUCKETS_BB 各训一个 .npz，加载多个按 stack 选用。
4. **升级到 Deep CFR**：infoset 数继续增长后切到 PyTorch 实现的 Deep CFR
   或者在 OpenSpiel 上用 wrapper（参考早期 fcpa 版本，仅作 baseline）。
5. **实时子博弈求解（ReBeL 风格）**：在当前决策点 depth-limited search 提精。
6. **6max 扩展**：`Position` enum 已预留，需要重新训练且 infoset 再次膨胀。
