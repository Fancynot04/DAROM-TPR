# DAROM-TPR · J2 单 Ego O3→D3

当前分支的运行场景为 J2 Statistical V1 单 Ego 的 Easy、Medium、Hard 三档。旧 Antwerp 双 Ego 基线可从历史分支 `exp/o3-d3-homogeneous-masac-v1` 的 `5597067` 复现。

一辆 Ego 从 O3 的 0 号车道以 10 m/s 出发，经 E75、E76、E77 驶向 D3。成功以车辆实际从 D3 正常驶出为准，回合上限为入网后 250 s（2,500 步）。

## 当前开发状态

J2 单 Ego 的 A/B 公共执行层、观测、DAROM-GRU 编码器和周期掩码 SAC 已接入。公共配置每 0.1 s 更新纵向动作，每 0.5 s 接受一次横向意图，换道请求的名义有效期统一为 4.0 s。A 使用共享策略 MLP 并屏蔽非决策步的横向分量，B 仅在横向决策步运行独立横向头。两组均已通过 Easy 44001 的短程训练和 checkpoint 加载评估。 [公共入口与执行协议](docs/sumo_environment_specification.md#ab-公共运行入口)

## Actor 与 Critic 输入

[`J2CommonEnv`](src/envs/j2_common.py) 默认使用 `j2_async_obs_v1`。`env.observation_snapshot()` 给出下一次动作前的成对观测。索引从 0 开始，切片右端不含。观测字段定义独立于奖励配置。

| 字段 | Actor（139 维） | Critic 状态（98 维） |
| --- | --- | --- |
| 实时自车 | `0:3` 到 D3 入口的剩余路线距离、主车道编号、速度 | `0:3` 同 Actor |
| 30 个周车槽位 | `3:93` 延迟包，每车包含相对纵向位置、相对横向位置与相对纵向速度 | `3:93` 同字段的实时值 |
| 决策意图历史 | `93:133`，20 步 × 纵向和横向，非横向决策步的横向分量记 0 | — |
| 通信观测年龄 | `133`，单位为仿真步 | — |
| 实时横向控制 | `134:139`，依次为横向偏移、横向速度、物理换道状态、名义有效请求方向、横向周期阶段 | `93:98` 同 Actor |

固定 O3→D3 的入口距离在进入 D3 后为 0，观测省略出口编码和剩余换道数。Actor 的 [J2 DAROM-GRU 编码器](src/agents/j2_darom_encoder.py) 用 GRU 处理动作历史，将五维实时横向状态接入融合层，输出 256 维特征。训练时用 `--critic-mode` 选择联合 Twin-Q 的输入。每个 Q 为独立的两层 256 单元 ReLU MLP，输出一个标量。下表按实际拼接顺序列出字段。

| 模式 | 状态输入 | 末尾动作 | 总维度 |
| --- | --- | --- | ---: |
| `live`（默认） | 98 维实时状态 | 2 | 100 |
| `actor_only` | 完整 139 维 Actor 观测 | 2 | 141 |
| `live_actor` | 98 维实时状态、Actor 延迟周车 `3:93`、历史 `93:133`、年龄 `133:134` | 2 | 231 |

实时和延迟交通量沿用逐字段交通尺度。历史按观测中的顺序展开并除以 5，年龄除以 20，五项横向控制沿用观测值，末尾动作按当帧的周期掩码处理后除以 5。确定性评估只加载 Actor，历史 checkpoint 缺少模式字段时按 `live` 解释。完整续训沿用保存的模式并校验原有训练契约，显式指定其他模式会报错。

## J2 训练与评估入口

单 Ego 短程 rollout 使用 `python -B -m src.envs.j2_common --help` 查看参数。

R0 通过 `--reward-version j2_reward_r0_v1 --time-cost-per-second <每秒成本>` 显式选择，逐步记录 `task`、`time` 和 `total`。新训练省略 `--reward-version` 时使用 `j2_driver_reward_v2_no_stalled`。R0 完整续训校验奖励版本及时间成本。 [R0 计费和续训口径](docs/sumo_environment_specification.md#j2-r0-驾驶奖励)

通过 `--reward-version j2_reward_2183b2_v1 --gamma 0.99` 使用历史 `2183b2` 个人奖励在当前单 Ego J2 上训练。使用 `--replay-final-only` 时，中间节点只保存评估模型，达到预算后将完整 Replay 和训练状态写入 `final-training.pt`。 [历史奖励与最终存档口径](docs/sumo_environment_specification.md#j2-历史个人奖励与最终-replay)

`--reward-version j2_reward_nonlinear_v1 --gamma 0.99` 选择独立候选，采用平方速度奖励和 D3 入口前 400 m 的 Tanh 路线准备奖励。 [候选奖励与距离口径](docs/sumo_environment_specification.md#j2-非线性候选奖励)

`--reward-version j2_reward_implicit_v2` 选择极简隐式奖励。每个 0.1 s 动作步根据动作前物理车道，以 E77 末端为距离零点计算未完成换道惩罚，并叠加平方速度奖励和前车 TTC 惩罚。逐步日志的 `implicit_reward_state` 记录距离、拓扑需求、权重及前后车采样，`reward_components` 中的 `reward_total` 为五项之和。回合日志的 `implicit_driving_metrics` 记录首次获奖汇入（仅限从 E75_0 直接进入 E75_1，并在该车道取得横向净空，每回合最多一次）、E77 入口状态、最后一次保持至回合结束的出口准备起点、同路段车道归属变化及安全指标。

First-Legal-A/B 在上述隐式奖励下增加训练参数 `--legal-actions`。新训练默认沿用 Original。评估和完整恢复默认读取 checkpoint 的动作版本，跨版本 Replay 会被拒绝。合法域只读取当前物理道路和 passenger 邻道许可。每个符号半轴以零点为中心缩放，禁止方向压入 KEEP 区间，内部道路及双侧禁止时横向固定为零。SAC 在原归一化坐标下修正横向密度，仅在可自由选择横向动作的决策帧计入横向熵。逐步日志 `legal_mapping` 保存映射前后值与边界，回合日志按横向决策帧统计方向及越界率，越界率分母为该阶段非零方向意图数。配对评估的 `common-arrivals.json` 记录同场景共同到达时的 B 减 A 速度及旅行时间差。反事实评价仍需启用 `--counterfactual`，只覆盖有证据的已发生事件。

独立入口为 `python -B -m src.j2_training`，子命令为 `train` 和 `evaluate`。训练需要指定 `--variant A` 或 `--variant B`、`--steps`、冻结场景 `--config`、官方 SUMO 1.18.0 的 `--sumo-binary` 和新的 `--output` 目录。归档场景同时需要 `--route-sha256`。评估使用同样的场景参数和 `--checkpoint`，取对应 Actor 的确定性动作。输出包含逐步执行日志、训练更新日志、回合指标与 checkpoint。 [训练入口源码](src/j2_training.py)

模型训练种子 `--seed` 默认是 42。每个训练回合的 SUMO 种子为模型训练种子加从 0 开始的回合索引，默认依次为 42、43、44……。训练复用指定的交通路线与出发计划文件，评估继续使用各自场景配置中的 SUMO 种子。

评估可加 `--driving-evaluation-window 2 3`，记录换道决策、请求、物理事件、单前车超车机动与逐步安全和路线证据。两个数分别为换道前后的速度统计窗口，单位为秒。结果写入 `<output>/driving/episode-*/`。 [数据字典与归因口径](docs/sumo_environment_specification.md#j2-驾驶行为评价)

离线反事实入口为 `python -B -m src.j2_counterfactual --cases <案例.json> --sumo-binary <SUMO 1.18.0> --output <新目录>`。从已记录动作重放至指定决策，比较一次横向意图与零意图，并保存 5、10、15、20、30 s 的收益与有效性。 [配对协议与字段](docs/sumo_environment_specification.md#j2-离线反事实配对)

A/B 确定性评估可使用 `python -B -m src.j2_effectiveness_evaluate`，沿用现有评估参数，在回合结束后输出任务、安全、效率、有效换道四项统计。使用 `python -B -m src.j2_lane_effectiveness --pairs <配对目录> --episodes <驾驶日志目录> --output <新目录> --sweep` 可离线复评现有档案。 [判定规则和分母](docs/sumo_environment_specification.md#j2-有效换道判定)

J2 任务时限为 2,500 个有效控制步。任务超时计为驾驶失败，保留 −400 任务惩罚并关闭 bootstrap。外部训练预算截断保留下一真实快照并继续 bootstrap。实验奖励 `--reward-version j2_reward_speed_stalled_v1 --gamma 0.99` 在任务奖励上加入按活动步计算的饱和速度项，启用 `Stalled` 终止。 [速度与 Stalled 口径](docs/sumo_environment_specification.md#j2-速度奖励与-stalled-实验)

完整续训文件 `resume-latest.pt` 只在真实回合结束、Replay 和优化器结算完成后保存，并保留 `resume-previous.pt`。`train --resume <文件> --steps <累计预算>` 或 `--additional-steps <追加步数>` 使用新的输出目录，日志保持全局编号。`--pause-after-episode <回合编号>` 可在指定真实回合边界保存后退出。`checkpoint.pt` 和 `step-*.pt` 为评估权重，亦可通过 `--init-weights` 开始新的训练状态。 [终止与续训规范](docs/sumo_environment_specification.md#j2-任务终止与回合边界续训)

### 配对评估与日志统计

标准评估和驾驶有效性评估的 `summary.json` 均记录模型 SHA-256、训练 seed 和步数、训练与评估奖励版本、任务步限、实际 SUMO seed、评估源码版本和 Python 源文件哈希。旧权重未保存的字段为 `null`。无 Git 的远程快照可通过 `--source-manifest` 指定训练入口使用的同格式源码清单。

配对评估使用同一训练 seed、同一步数的 A/B 权重。随仓库提供的清单在 Easy、Medium、Hard 各有一个 seed44 样本。每个样本固定场景档位、输入路线 SHA-256 和配置内的 SUMO seed。归档样本的档位由清单作者标注，配置路径相对于清单。示例命令：

```bash
python -B -m src.j2_paired_evaluate --cases conf/j2-paired-seed44.json \
  --checkpoint-a <A权重> --checkpoint-b <B权重> --sumo-binary <SUMO路径> --output <新目录>
```

`manifest.json` 保存配对输入，`samples.csv` 每个模型、每个样本一行，链接到逐回合证据。`summary.csv` 按档位和模型汇总。到达率和碰撞率以完整评估回合为分母，预算截断单列。速度按完整回合的均速等权平均，通行时间只对到达回合求均值。安全列给出紧急停车回合数；同车道 TTC 先取回合最小值，再对有观测值的回合求均值，同时给出该分母。请求数、提交数、物理完成数分别累计，有效换道率以可判定的完成事件为分母；分母为零时留空。驾驶有效性沿用现有判定版本，缺少反事实证据的事件保留其可判定性限制。

训练计数读取 `summary.json` 的 `steps`、`updates`、`episodes`。逐步明细可含动作前终止记录，回合明细可含预算截断，汇总时按字段和终止原因统计。完整续训使用实验冻结源码，跨版本恢复须单独验证。

### SUMO 原生基线

使用 First 的 `traffic/input-index.json` 和原评估输入。每个 `--seed` 顺序评估 Native、Strategic、Keep，输出目录必须独立。三组保留原生跟驰，分别使用默认换道模式、仅战略换道和禁止主动换道。轨迹与 SUMO 换道 XML 同时保留，可区分同路段跨线、稳定完成、跨连接前未稳定的事件和自然合流。

```bash
python -m src.j2_native_evaluate --traffic /path/to/traffic --sumo-binary /path/to/sumo-1.18.0 --seed 22001 --output /path/to/evaluation
```

## 冻结背景

背景需求由 Antwerp 实测统计分布生成。路网使用 J2 和 44 个 E1 检测器。验证使用官方 libsumo 1.18.0、0.1 s 步长、0.8 m 子车道分辨率和 120 km/h 道路限速。

| 场景 | 名义需求（辆/h） | 预热（s） | 实际空间密度（辆/km/车道） |
| --- | ---: | ---: | ---: |
| Easy | 3,400 | 100 | 6.49 ± 0.03 |
| Medium | 5,700 | 100 | 12.17 ± 0.16 |
| Hard | 6,500 | 200 | 14.36 ± 0.24 |

密度来自 E75–E77 的 17 条车道，占用统计窗为 750–2,250 s，按 seed42–44 报告均值 ± 样本标准差。seed42 用于探索，seed43、44 用于独立背景验证。 [环境规范](docs/sumo_environment_specification.md) · [冻结配置](sumo_new/j2_statistical_v1/statistical-scenarios.yaml)

## 单 Ego 基准结果

原始三个基准共 90 回合，另补 30 个 Native SUMO No-LC 回合。每档每个基准使用相同的 10 个交通种子（44001–44010）。各场景单元格为“到达数 / 总回合数 · 成功回合平均通行时间”。No-LC 仅禁用 Ego 的自主换道，保留原生纵向跟驰和安全检查。

| 基准 | Easy | Medium | Hard | 失败原因 |
| --- | ---: | ---: | ---: | --- |
| Native SUMO | 10/10 · 74.76 s | 10/10 · 83.88 s | 10/10 · 91.76 s | 无 |
| Zero Action | 9/10 · 193.00 s | 10/10 · 193.00 s | 10/10 · 193.00 s | Easy 1 次碰撞 |
| Random Action | 1/10 · 157.20 s | 1/10 · 152.90 s | 1/10 · 203.30 s | 20 次碰撞、7 次 Missed Exit |
| Native SUMO No-LC | 9/10 · 100.53 s | 9/10 · 119.84 s | 10/10 · 155.35 s | Easy、Medium 各 1 次超时 |

Random Action 各档的通行时间均来自唯一一次成功回合。另以 Native 和 No-LC 均正常到达的种子计算配对差值，Easy、Medium、Hard 的平均节省分别为 26.49 s、34.83 s 和 **63.59 s**。Easy 与 Medium 的 95% 配对区间均跨零，Hard 为 26.47–100.71 s，10 对均由 Native 更早到达。No-LC 的延误主要出现在 E75。

Zero Action 的 29 次成功均沿连续的 0 号车道完成，全程无主动换道。评价车道选择时，应结合通行时间、碰撞及换道行为。当前记录为无训练基准。

## 交互与复现

上述历史单 Ego 基准通过独立 libsumo 适配器调用 历史版本的 `EmpiricalSingleEgoEnv`。控制接口接收加速度与横向请求，原始观测为 `31×3`，基准使用的策略输入为 134 维，含通信延迟观测、动作历史和观测年龄。默认 B0 在终止时结算，到达 +50，碰撞、驶离失败和超时各 −100。

在仓库根目录校验冻结文件，或将相同种子的背景重新生成到新目录。

```bash
shasum -a 256 -c sumo_new/j2_statistical_v1/SHA256SUMS
python -B -m src.envs.statistical_background \
  --config sumo_new/j2_statistical_v1/statistical-scenarios.yaml \
  --output tmp/ai/j2-background-s44 \
  --demand-seed 44 --sumo-seed 44
```

实验档案可通过本地 `exp report <编号>` 查看。

| 档案 | 内容 |
| --- | --- |
| `b9006c` | J2 三档背景验收 |
| `592ccc` | Native、Zero 和 Random 共 90 个单 Ego 回合 |
| `f2a146` | Native No-LC 的 30 个配对回合 |
| `4a4313` | A/B 公共执行入口、连续重定向与脚本调度验证 |
| `66d0cf` | 公共观测和 DAROM-GRU 验证。110 项测试通过，A/B 在 1,927 个配对控制步的观测与命令一致 |
| `174e0e` | A/B 周期掩码 SAC 冒烟。Easy 44001，每组 2,000 个控制步与 1,489 次优化更新 |
| `7372df` | 任务终止与回合边界续训。A/B 各自恢复后的 180 个控制步和 90 次更新与连续运行一致 |

### 单 Ego J2 行为克隆预训练

该入口使用现有 J2Actor、139 维延迟观察和 First-Legal 执行器。规则专家
`j2_route_headway_rule_v1` 读取实时车速、前车速度与间距、道路及规划车道。
纵向请求取目标速度项和跟驰项中的较小值，再裁剪至 ±5 m/s²。横向在 E75
的 0 车道请求向左合流，在其余允许换道的道路按路线所需方向请求。内部连接
保持，由执行器独立处理有效期、去重和拒绝。SUMO-Native 基线自由运行，
其轨迹档案缺少该执行器的动作前请求。每条专家样本单独记录规则输出、
静态映射后的请求、决策 mask、标签有效性、执行反馈和回合结果。

以下命令从 worktree 根执行。使用已归档的 Medium 单 Ego 输入目录、对应的
`staged-inputs.json` 和 SUMO 1.18.0。每个输出目录须为新路径。
`PY` 指向已安装项目依赖的 Python。归档输入目录下每个 seed 拥有独立路由。

```bash
base=/Users/arlikache/workplace/DAROM-TPR
PY="$base/.venv/bin/python"
traffic="$base/tmp/ai/j2-single-ego-full"
binary="$base/tmp/ai/j2-async-protocol/local-build/sumo-1_18_0/bin/sumo"
out=tmp/ai/bc-reproduce
model=models_experiments/bc-reproduce-A
case_run() {
    local seed=$1 split=$2 dest=$3
    shift 3
    local hash
    hash=$("$PY" -c 'import json,sys; print(json.load(open(sys.argv[1]))["inputs/medium/"+sys.argv[2]+"/ego.rou.xml"])' "$traffic/staged-inputs.json" "$seed")
    "$PY" -B -m src.j2_bc_rollout --config "$traffic/execution/inputs/medium/$seed/episode.sumocfg" \
      --sumo-binary "$binary" --route-sha256 "$hash" --split "$split" --output "$out/$dest" "$@"
}
case_run 44001 train t1
"$PY" -B -m src.j2_bc validate --train "$out/t1"
case_run 44002 train t2
case_run 44003 train t3
case_run 44004 val v4
"$PY" -B -m src.j2_bc validate --train "$out/t1" "$out/t2" "$out/t3" --val "$out/v4"
"$PY" -B -m src.j2_bc train --train "$out/t1" "$out/t2" "$out/t3" --val "$out/v4" \
  --variant A --seed 42 --epochs 8 --batch-size 128 --lambda-lat 1 --lc-weight 5 --output "$model"
for seed in 44005 44006; do
    case_run "$seed" eval "expert-$seed"
    case_run "$seed" eval "actor-$seed" --checkpoint "$model/actor.pt"
done
```

训练和验证按整回合隔离，并检查交通种子、路由哈希及开发集
22001–22050。纵向 Huber 监督归一化请求。横向负对数似然使用已有高斯头经
tanh 和静态合法域映射后的区间概率，按有效决策数归一化，左右样本可加权。
编码器、GRU、策略 MLP 和均值头参与更新，两个维度的潜空间 log_std
固定为 −1。评估采用确定性均值动作，奖励沿用 c5cc6f，折扣回报按每
0.1 秒 0.999 单独统计。`samples.jsonl.gz` 和 `driving/` 可追溯到逐帧
行为，`summary.json`、`effectiveness/` 和 `fit.json` 分别记录回合、
物理事件及逐轮离线指标。混淆矩阵按真实类别分行，顺序为右、保持、左。

#### DAgger-4 初始化与分阶段 SAC

`--actor-init` 接受 First-Legal BC／DAgger 的 Actor-only 导出，并校验
Actor 类型、网络布局、观察版本、归一化配置及动作合同。它与
`--resume`、`--init-weights` 互斥。Critic、Target Critic、三个
优化器和熵温度沿用 SAC 的全新初始化。输出 `config.json` 和
`checkpoints.jsonl` 记录权重来源、文件与 Actor 状态 SHA-256、
确定性与固定 RNG 采样的动作差值。传入 `--steps 0` 可以只导出
`step-0.pt`，有效环境交互为零。

`--prefill-steps` 启用冻结 Actor 的真实交互。预填充默认
`--prefill-policy sampled`，也可显式选择 `deterministic`。
Replay 写入 First-Legal 映射且按周期屏蔽后的请求。恰好收满
指定步数后，暂停环境推进并执行 `--critic-warmup-updates` 次
Twin-Q 更新及 Polyak 更新。冻结检查覆盖 Actor 参数和缓冲、
Actor 与温度优化器状态槽、熵温度。之后恢复联合 SAC。
每条非任务终止 Replay 转移跨一个 0.1 秒步，环境奖励保持即时值，
bootstrap 只乘一次 γ。横向熵与梯度只在有效横向决策上启用。
两个阶段的预算默认均为零，沿用原训练日程。

以下命令分别运行两个 100k 训练组。长实验按项目规则确认后在远程执行。
`CFG` 指归档 Medium-44002 配置，`SUMO` 指 SUMO 1.18.0，
`OUT` 为新输出根目录，`PY` 为服务器上的现有 Python。

```bash
common=(--variant A --config "$CFG" --sumo-binary "$SUMO"
  --route-sha256 db24047f487ceb752d5dbe36e158d849bf3743994906b424d11eb89ad94b07de
  --seed 42 --device cuda:0 --torch-threads 1 --critic-mode live --steps 100000
  --legal-actions --reward-version j2_first_legal_terminal_c5cc6f --gamma 0.999
  --learning-rate 0.00003 --tau 0.005 --initial-alpha 0.01
  --replay-capacity 1000000 --batch-size 512 --train-every 1 --learning-starts 5000
  --prefill-steps 5000 --prefill-policy sampled --critic-warmup-updates 2000
  --checkpoint-every 10000)
"$PY" -B -m src.j2_training train "${common[@]}" --output "$OUT/SAC-Scratch"
"$PY" -B -m src.j2_training train "${common[@]}" --output "$OUT/DAgger-SAC" \
  --actor-init models_experiments/j2-65ef0e-DAgger4/actor.pt
```

正式研究运行器会在推进训练前核对第 0 步与 65ef0e 的归档终局，
然后在 0／10k／20k／50k／100k 评估确定性与采样驾驶，并按开发
集终局触发退化暂停。固定 50 例与原留出 20 例用于选模，65ef0e 的
52201–52220 独立列为已知集。选模后才抽取新 20 例。两个 SAC 组
共用相同采样机制，采样初始方差由各自初始化权重决定。

```bash
"$PY" -B -u -m scripts.j2_dagger_sac_study --output "$OUT/study" \
  --traffic "$TRAFFIC" --sumo-binary "$SUMO" \
  --actor models_experiments/j2-65ef0e-DAgger4/actor.pt \
  --development-reference "$DEVELOPMENT_REFERENCE" --source-manifest "$SOURCE_MANIFEST"
```

`TRAFFIC` 是归档的固定 50 例与训练输入树。参考清单由 65ef0e
`study/metrics.jsonl` 中的 DAgger4／G4 行提取，每例包含
`seed`、`route`、`config`、`reason`。运行器逐例核对归档
路由哈希，并记录重建配置的实际哈希。源快照附带
`source.json` 与 `snapshot.sha256`。已完成实验的
`final-seeds.json` 可通过 `--final-seeds` 重放。
冻结 DAgger-4 开发结果对应 DAgger-SAC 的 0 步节点。原始日志记录
请求、合法映射与物理执行，`training-curve.csv` 汇总更新，
`episodes.csv` 与 `paired.csv` 支持按种子复核比较。

#### C2 固定 Replay 的 Critic 预训练

`python -B -m scripts.j2_c2_replay` 提供 `recover`、`build` 和 `supplement`。
历史专家和学生回合按归档请求重放，核对训练种子、路由、二进制、动作、奖励、
终止和执行回执后，通过原 `J2Collector` 写入 Replay。Shadow 专家文件只用于
确认历史来源。单独的评估种子及路由排除表适用于所有训练输入。

```bash
python -B -m src.j2_critic_pretrain --actor models_experiments/j2-65ef0e-DAgger4/actor.pt \
  --dataset "$REPLAY" --output "$OUT" --device cuda:0 --seed 42 --updates 10000
```

每组以相同随机种子初始化 live Twin-Q，使用现有一步 TD Loss、batch 512、
Polyak `tau=0.005` 和 `gamma=0.999`。Actor 和温度固定，保存第
0／2,000／5,000／10,000 次更新的权重、Critic 优化器和 Replay 哈希。
默认均匀采样。传 `--stratified` 可启用分层采样，
`--quotas` 接收各类别的 JSON 比例，`--per-episode` 控制每批次的分层配额上限。
每批记录实际类别数量、强制分层数量和独立 Replay 槽位数。

`scripts.j2_c2_evaluate` 用同一组冻结 DAgger-4 后续分支比较各组。
只按已知状态选候选，在独立状态上核验动作排序和碰撞终止残差。
`scripts.j2_c2_finetune` 读取独立对照的通过记录与匹配 Replay 哈希，
保留在线及目标 Critic 和 Critic Adam 状态。Actor、温度使用新建优化器，
初始温度沿用预训练，进入 SAC 后恢复自适应。

#### V2 专家与碰撞诊断

同一 rollout 命令可用 `--expert v2` 选择基于跟驰模型安全速度、目标车道
4 秒前后间隙预测和在途请求的规则专家。纵向安全速度来自实时 TraCI
`getFollowSpeed`，SL2015 上一仿真步的换道状态不能直接充当下一条请求。
评估旧 Actor 时加入 `--shadow-expert v1`，可同时记录学生实际状态上的
参考动作。参考映射使用独立的日志对象，执行仍只有学生的一条请求。
对纯专家重放，`--diagnostic` 保存相同的时间、实时/延迟周车槽和碰撞对象。

```bash
python -m src.j2_bc_failure <带诊断日志的回合目录> <新建诊断输出目录>
python -m src.j2_bc_supervision_audit --train tmp/ai/bc/final/{t1,t2,t3} \
  --val tmp/ai/bc/final/v4 --output tmp/ai/bc-v2/loss-audit-replay.json
```

前者保存从入网到碰撞的每步前后车间距、相对速度、TTC、实际与请求加速度、
横向执行及观测差异。后者在固定的 466df1 数据和初始化上交叉比较映射前／后
区间监督与换道权重 1／5。训练器的 `--loss-domain raw` 仅切换监督区间，
评估继续使用 First-Legal。V2 示范需在校验与训练时显式传入 `--expert v2`。
默认专家与训练损失沿用 V1 和 mapped。

固定 50 种子使用 `native-first/traffic` 归档的每个独立配置和
`input-index.json` 的 route SHA。复现时从本节前面的命令设置 `base`、
`PY` 和 `binary`，然后在新目录运行：

```bash
traffic="$base/tmp/ai/native-first/traffic"
out=tmp/ai/expert-gate-reproduction
for seed in $(seq 22001 22050); do
    sha=$("$PY" -c 'import json,sys;print(json.load(open(sys.argv[1]))["files"][sys.argv[2]]["route_sha256"])' "$traffic/input-index.json" "$seed")
    for expert in v1 v2 v2-closing-rear; do
        "$PY" -B -m src.j2_bc_rollout --expert "$expert" --split eval \
          --config "$traffic/inputs/medium/$seed/episode.sumocfg" --route-sha256 "$sha" \
          --sumo-binary "$binary" --output "$out/$expert/$seed"
    done
done
```

V2 主方案使用完整目标车道间隙预测。独立的 `v2-closing-rear` 候选只在后车
能于请求窗口内追近时减速让行。复现两组泛化分别取 45001–45010、45101–45110，
用 `python -m src.j2_bc_cases --output <新目录> --seed <seed> --tier Medium
--template-config <44002/episode.sumocfg> --template-route-sha256 <44002 的归档路由哈希>`
生成配置，使用命令返回的配置路径和路由 SHA 执行同一 rollout。

对原 466df1 失败轨迹，在本节开头的 `case_run` 函数中选择新的输出根目录。
执行 `case_run 44005 eval expert-44005 --diagnostic`，再对 44005、44006
执行 `case_run "$seed" eval "bc-$seed" --checkpoint
models_experiments/j2-bc-466df1-A/actor.pt --shadow-expert v1`。
每个生成的目录均可传给 `src.j2_bc_failure`。

#### 原生轨迹近似动作与制动监督

可用 `--record-state` 同时记录 TraCI 返回的原生模型横向状态位和纳入外部影响后的状态位。原生轨迹不包含 DAROM 请求。
下面的工具以同一配置和交通种子创建真实公共执行器实例，核对两条轨迹的
时间、车道、位置、车速和前车身份：

```bash
python -m src.j2_native_evaluate --config <episode.sumocfg> --seed <交通种子> --mode Strategic \
  --record-state --route-sha256 <路由SHA256> --sumo-binary <SUMO-1.18.0> --output <原生输出目录>
python -m src.j2_native_labels --native <原生输出目录>/Strategic/<交通种子> --config <episode.sumocfg> \
  --sumo-binary <SUMO-1.18.0> --route-sha256 <路由SHA256> --tracking --output <新回放目录>
```

目标纵向加速度由相邻速度差除以 0.1 秒得到，并与后帧 SUMO 加速度交叉核验。
固定版本下，公共执行器持续一秒的 setAcceleration 请求与下一步实际响应之间
有插值差异；使用 1.1 倍作为逆映射，超范围请求屏蔽纵向监督。跟踪模式另加
速度和位置误差校正，单独记录实际提交的动作。离线横向标签需要同道路物理
开始与完成证据、方向和原生状态位；跨连接、在途和证据不确定的决策均屏蔽。
监督目标可以读取后帧。回放观察来自当前公共执行器，其历史、有效请求及
物理反馈均由已经执行的步骤产生，逐步按观测年龄验证历史。加上 `--record-observations`
可将动作前 139 维观察写入对齐日志。原生状态与回放偏离时，该帧失去监督资格。

对通过数据校验的 V2 到达示范可使用：

```bash
python -m src.j2_bc train --expert v2 --variant A --loss-domain raw --lc-weight 1 \
  --brake-weight 4 --epochs 8 --batch-size 256 --seed 42 \
  --train <独立训练回合目录...> --val <独立验证回合目录...> --output <新模型目录>
```

将 `--lc-weight` 改为 5 并使用另一个输出目录即可做同种子消融。
`--brake-weight` 只对有效请求 ≤ −2 m/s² 的纵向 Huber 项加权，默认值 1。
验证分开记录普通及关键制动 MAE、减速标签被预测为正加速的比例及分母。
`src.j2_bc_closed_loop` 接受 `--network <路网> <回合目录...>`，从相同物理
判据汇总所有对照。原生控制器的外部非法提议计数留空。闭环 TTC 指标仅涵盖
有同车道前车 TTC < 3 秒且后帧速度可测的步骤。

#### 冻结策略的纵横向交叉控制

在 `src.j2_bc_rollout` 的单回合评估命令中指定 `--checkpoint <BC权重> --expert v2`。
加上 `--expert-component longitudinal` 得到专家纵向、Actor 横向的 G2，
改用 `--expert-component lateral` 得到 Actor 纵向、专家横向的 G3。
混合动作只向公共执行器提交一次，逐步校验观察历史等于此前实际采用的请求。
V2 仍按自己的目标车道及实际在途状态调速。G4 使用原确定性 Actor，
`--shadow-expert v2` 可记录该车实际访问状态上的双分量参考建议。

以下命令分析自然分布上每个有效换道请求的潜空间均值与标准差、原始区间概率、
确定性动作到阈值的有符号距离，以及与前一决策的对比。训练与验证分别运行。

```bash
python -m src.j2_bc_event_audit --checkpoint <BC权重> --split val \
  --episodes <逐回合验证目录...> --output <新审计JSON>
```

可选训练开关 `--event-balanced --expert v2 --loss-domain raw --lc-weight 1 --brake-weight 4` 使用独立采样的两批观察。
每轮纵向遍历一次所有原始帧，横向抽取与原始有效决策数相同的样本。六类目标采样质量为
普通 KEEP 40%、E75 合法等待 22%、LEFT 7%、RIGHT 1%、发起请求前 2 秒的准备 KEEP 15%、
在途 KEEP 15%。同一请求 ID 的标签先均分事件权重再均分帧权重；准备状态沿用原 KEEP 标签。
没有请求关联的重复方向标签不计入独立事件采样。验证保持自然分布。

#### DAgger 学生状态采集与纵向恢复监督

`j2_bc_rollout --split eval --checkpoint <BC2的actor.pt> --shadow-expert v2` 运行确定性学生，
在每个动作前查询原版 V2。准备数据时以同一 seed、step 和仿真时间关联该回合的
`diagnostic.jsonl.gz` 和 `driving/episode-*/trajectory.jsonl.gz`。由学生实际映射后请求重建每回合
20×2 历史，按观测年龄核对 139 维 Actor 输入。合并日志保留完整的实际历史、当前和目标车道
前后车间距/相对速度/TTC、活动请求、师生动作、执行反馈及终局。

`inputs.json` 的 `episodes` 是逐回合列表，每项含 `source`（expert/student）、
`role`（train/val）、`seed`、`route`（输入路由 SHA-256）、`path`、`samples_sha256`。
学生回合另需驱动它的 `checkpoint_sha256`。原专家回合应为 V2 安全到达。顶层
`excluded_seeds` 列出本实验全部评估种子及历史诊断种子。准备入口还单独检查固定集
22001–22050、原留出 49001–49020、重复交通种子及重复路由。

```bash
python -B -m src.j2_dagger prepare --manifest inputs.json --output data
python -B -m src.j2_dagger train --data data --init "$BC2_ACTOR" --updates 2400 \
  --brake-weight 4 --output weights/Control
python -B -m src.j2_dagger train --data data --init "$BC2_ACTOR" --updates 2400 \
  --brake-weight 4 --include-student --output weights/DAgger4
python -B -m src.j2_dagger train --data data --init "$BC2_ACTOR" --updates 2400 \
  --brake-weight 1 --include-student --output weights/DAgger1
```

每次更新使用 192 条自然分布联合样本及 64 条单独的纵向分层样本。纵向分六类，依次识别
关键制动（请求 ≤ −2 m/s²）、低速恢复（车速 <1 m/s 且请求 ≥+1 m/s²）、低速等待
（车速 <1 m/s 且请求 ≤0）、E75_0 合流准备、合流后 E75/E76 以及其他驾驶。
分层部分先在存在的类别间均分概率，再按回合内连续片段均分，最后在片段内均分。
联合部分使用 raw 横向分布及原换道权重 5。新换道且加速的样本只能以联合样本被监督。
对学生状态中的未知状态、无法核实的目标车道、危险加速和碰撞或紧急制动前最后 1 秒分别设置置信掩码；
在 E75_0 没有执行中或同期换道请求时，符合当前匝道剩余停车距离条件的加速标签才可单独监督。
置信度是相对于该仿真协议的筛选。验证保持各来源独立的自然回合分布。

闭环 E75_0 低速恢复按独立事件统计。从低于 1 m/s 起，在 10 秒内达到并连续 10 步保持
至少 5 m/s 计一次成功。离开 E75 后的速度仍可完成该事件。未恢复前反复低速只计一次。

以新 Medium 种子的配置、路由文件和已验证的 SUMO 可执行文件为输入，单回合采集命令如下。
独立闭环使用同一命令的配置、路由和权限，换成待测 checkpoint 并省略 `--shadow-expert v2`。

```bash
python -B -m src.j2_bc_rollout --split eval --expert v2 --shadow-expert v2 \
  --config "$CASE/episode.sumocfg" --route-sha256 "$ROUTE_SHA256" \
  --sumo-binary "$SUMO_BINARY" --checkpoint "$BC2_ACTOR" --output "$NEW_EPISODE"
```

可在包含 `data/manifest.json` 和四个压缩数组的数据目录旁，对任一导出的 Actor
重新计算两套自然分布验证指标。输出的 MAE 单位为 m/s²，混淆矩阵按 RIGHT、KEEP、LEFT 排列。

```bash
python -B - "$ACTOR" <<'PYTHON'
import json, sys
from pathlib import Path
from src.j2_bc import load_actor
from src.j2_dagger import evaluate, load_data

actor, _ = load_actor(Path(sys.argv[1]))
metrics = {source: evaluate(actor, load_data(Path("data"), [source + "-val"]))
           for source in ("expert", "student")}
print(json.dumps(metrics, indent=2))
PYTHON
```
