# DAROM-TPR · J2 单 Ego O3→D3

当前任务使用 J2 Statistical V1。一辆 Ego 从 O3 的 0 号车道以 10 m/s 出发，经 E75、E76、E77 驶向 D3。成功以车辆实际从 D3 正常驶出为准，回合上限为入网后 250 s（2,500 步）。

## 当前开发状态

J2 单 Ego 的 A/B 公共执行层、观测和 DAROM-GRU 编码器已接入，并通过 SUMO 1.18.0 的脚本回放验证。公共配置每 0.1 s 更新纵向动作，每 0.5 s 接受一次横向意图，换道请求的名义有效期统一为 4.0 s。A/B 策略头、Q 网络和 SAC 训练接入待开发，本阶段训练步数为 0。 [公共入口与执行协议](docs/sumo_environment_specification.md#ab-公共运行入口)

## Actor 与 Critic 输入

[`J2CommonEnv`](src/envs/j2_common.py) 默认使用 `j2_async_obs_v1`。`env.observation_snapshot()` 给出下一次动作前的成对观测。索引从 0 开始，切片右端不含。观测字段定义独立于奖励配置。

| 字段 | Actor（139 维） | Critic 状态（98 维） |
| --- | --- | --- |
| 实时自车 | `0:3` 到 D3 入口的剩余路线距离、主车道编号、速度 | `0:3` 同 Actor |
| 30 个周车槽位 | `3:93` 延迟包，每车包含相对纵向位置、相对横向位置与相对纵向速度 | `3:93` 同字段的实时值 |
| 决策意图历史 | `93:133`，20 步 × 纵向和横向，非横向决策步的横向分量记 0 | — |
| 通信观测年龄 | `133`，单位为仿真步 | — |
| 实时横向控制 | `134:139`，依次为横向偏移、横向速度、物理换道状态、名义有效请求方向、横向周期阶段 | `93:98` 同 Actor |

固定 O3→D3 的入口距离在进入 D3 后为 0，观测省略出口编码和剩余换道数。98 维仅指 Critic 状态。Actor 的 [J2 DAROM-GRU 编码器](src/agents/j2_darom_encoder.py) 用 GRU 处理动作历史，将五维实时横向状态接入融合层，输出 256 维特征。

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

上述历史单 Ego 基准通过独立 libsumo 适配器调用 [`EmpiricalSingleEgoEnv`](src/envs/multi_ego_env.py)。控制接口接收加速度与横向请求，原始观测为 `31×3`，基准使用的策略输入为 134 维，含通信延迟观测、动作历史和观测年龄。默认 B0 在终止时结算，到达 +50，碰撞、驶离失败和超时各 −100。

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
