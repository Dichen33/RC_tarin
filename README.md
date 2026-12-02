# RC_tarin · 2027RC 轮足四足机器人强化学习

基于 MuJoCo（mjwarp）+ MJLab + RSL-RL 的 16 自由度轮足四足机器人训练工程：大规模并行 PPO、混合障碍地形课程、梅花桩专项训练、指标监控与仿真回放。

<p align="center">
  <b>中文</b> | <a href="README_EN.md">English</a>
</p>

---

## 项目简介

2027RC 是一台 16 自由度轮足四足机器人（12 个关节位置执行器 + 4 个轮速执行器，整机 25.1 kg，mesh 碰撞）。本仓库是它的完整仿真训练工程：

- **训练规模**：单卡 RTX 5880 Ada 48G 上 20,480 个并行环境，约 2 万样本/秒；300 轮 PPO 共 1.47 亿步，约 2 小时跑完。
- **地形课程**：台阶 / 方块 / 斜坡 / 空隙 / 梅花桩 / 高墙六类障碍，叠加平地与崎岖地形，按训练表现自动升降难度。
- **梅花桩课程**：7 档桩面 0.60 → 0.20 m、轮线间隙 0 → 0.40 m（约 2.35 倍轮径），逐档解锁。
- **策略网络**：AME（Attention + Mixture-of-Experts）actor —— 本体感知历史 MLP、31×13 高度图卷积 + 注意力、轮速策略头、路由器 + 3 个残差专家，输出 16 维动作。
- **基线结果**（300 轮混合障碍训练）：梅花桩 L0 通过率 93.3%、L1 100%，空隙地形约 70%，全程无 NaN / OOM。

> 模型权重、训练日志与大体量网格资产不随仓库提交；2027RC 的训练 MJCF 由 `mujoco/tools/build_2027rc_mjcf.py` 从 URDF 生成。

## 机器人平台

| 项目 | 参数 |
|---|---|
| 自由度 | 16（12 关节位置 + 4 轮速） |
| 整机质量 | 25.1 kg |
| 关节布局 | 山猫式膝内 / 肘外，前后腿镜像 |
| 轮半径 | 0.084 m |
| 碰撞 | mesh 凸包碰撞（mjwarp） |
| 控制频率 | 50 Hz（decimation 10 × 0.02 s） |

任务入口共 7 个：`Robot-2027RC-{Flat,Rough,Step,Gap,PlumBlossom,HighWall,Mixed}-v0`，分别对应平地、崎岖、台阶、空隙、梅花桩、高墙与混合障碍。

## 训练框架

`mujoco/run/`（服务器训练树）与 `mujoco/mjlab/`（本地镜像树）保持逐字节一致，核心模块：

- `rc2027_native/`：2027RC 任务注册、环境 / 奖励配置与 CSV 指标 runner。
- `go2w_native/`：轮足平台通用训练栈 —— AME + MoE 网络、地形生成、课程调度、障碍行奖励平衡。
- `minidog_native/`：通用运动基座、观测项与模型层。
- `scripts/`：`train_native.py` 训练入口、`play_rc2027_plum.py` 回放 / 探针、`train_rc2027_plum.sh` 参数化启动器、`smoke_test.py` 开训预检、`native_check.py` 静态契约检查。

PPO 超参：`num_steps_per_env=24`、`epochs=3`、`lr=2e-4`（KL 自适应，desired_kl=0.02）、`gamma=0.99`、`lam=0.95`、`entropy_coef=0`。

观测为 57 维本体感知 × 6 帧历史 + 31×13 高度扫描；动作 16 维，残差缩放按任务在 0.0–0.40 之间取值。

## 地形与梅花桩课程

混合障碍训练中地形按列分类、按行升档；梅花桩列有独立的 7 行课程：

| 档位 | 桩面尺寸 (m) | 轮线间隙 (m) |
|---|---|---|
| L0 | 0.600 | 0 |
| L1 | 0.557 | 0.043 |
| L2 | 0.499 | 0.101 |
| L3 | 0.435 | 0.170 |
| L4 | 0.357 | 0.243 |
| L5 | 0.282 | 0.318 |
| L6 | 0.200 | 0.400 |

L6 为比赛档：桩面仅 0.200 m，轮线间隙约为轮径的 2.35 倍。每档有独立的通过判定与升级门槛（支撑轮法向过滤、出口保持时间等），障碍行上还会对前进 / 偏航 / 姿态奖励做单独配平。

## 当前结果（300 轮基线，`rc2027_plum_newurdf1`）

- 147.456M 步 / 2:02:45 / 20,142 steps/s，无 NaN、无 OOM。
- 梅花桩 L0 93.3%、L1 100%、L2 0%；空隙地形约 70%；高墙 0%；平均地形等级 2.17。
- 已知问题：偏航与横移指令跟踪偏弱（约 10%）、约 10% 回合退化为原地站立、障碍行上前 / 后髋外展不对称造成航向漂移、动作标准差衰减到 0.11（探索不足）。
- 下一步：限制梅花桩档位、加入 hip_lean 正则并从 `model_299.pt` 续训，先压住站立退化与航向漂移，再放开 L2 与高墙。

## 目录结构

```text
RC_tarin/
├─ mujoco/
│  ├─ run/                     # 服务器训练树
│  │  ├─ rc2027_native/        # 2027RC 任务注册与环境配置
│  │  ├─ go2w_native/          # 轮足平台通用训练栈（AME+MoE、课程、地形）
│  │  ├─ minidog_native/       # 通用运动基座与模型层
│  │  └─ scripts/              # 训练 / 回放 / 预检 / 启动器
│  ├─ mjlab/                   # 本地镜像树（与 run/ 逐字节一致）
│  ├─ tools/                   # URDF → MJCF 构建脚本
│  ├─ htdw_4438/               # 早期 12 自由度点足 MiniDog 仿真（保留）
│  └─ go2w/                    # Go2W 轮足资产（早期平台）
├─ Zh-db/                      # 本地训练曲线查看、记录与 AI 总结
├─ 1.Hardware/ … 5.Images/     # 结构、SDK、文档、论文与图片资料
└─ scripts/                    # 根目录快捷脚本
```

## 快速开始

服务器（Linux + CUDA）上训练：

```bash
cd /root/run
bash scripts/train_rc2027_plum.sh            # 默认 20480 envs × 300 轮
DRY=1 bash scripts/train_rc2027_plum.sh      # 只打印命令，不执行
NUM_ENVS=16384 ITER=300 NAME=my_run bash scripts/train_rc2027_plum.sh
```

仿真回放 / 姿态探针：

```bash
uv run --frozen --extra native --extra cu128 python scripts/play_rc2027_plum.py \
  --checkpoint model/<run_name>/model_299.pt --level 6
```

重新生成 2027RC 训练 MJCF（需本地放置 URDF 源）：

```bash
python mujoco/tools/build_2027rc_mjcf.py
```

本地 Windows 环境初始化与旧任务入口：

```bat
cd /d D:\mujoco_test\HighTorque-MiniDog\mujoco\mjlab
scripts\uv_setup_native.bat
scripts\train_native.bat Robot-Rough-v0 --num_envs 2048 --max_iterations 2000 --run_name rough_v2
scripts\play_native.bat Robot-Rough-v0 --run-name rough_v2 --checkpoint latest
```

## 文档

- `mujoco/mjlab/TRAINING_TASKS.md`：训练 / play 命令、奖励项与参数说明。
- `mujoco/mjlab/OBSERVATION_GAIT_ANALYSIS.md`：观测维度与步态分析。
- `mujoco/mjlab/NATIVE_MJLAB_RSL_RL.md`：原生 MJLab + RSL-RL 训练说明。
- `mujoco/run/TRAINING_MONITOR.md`：训练监控、指标语义与预警哨兵。
- `mujoco/run/README.md`：训练树目录说明与常用命令。

## 其他内容

- `Zh-db/`：本地训练曲线网页，支持历史记录、实时指标、曲线取值、CSV 导出与 DeepSeek 中文总结。
- `1.Hardware/`、`2.Software/`、`3.Document/`、`4.Paper/`、`5.Images/`：机器人结构、SDK、文档、论文与图片资料。
- `mujoco/htdw_4438/`：早期 12 自由度点足 MiniDog 的 IK 仿真与控制面板，作为平台演进参考保留。

## 仓库说明

仓库只提交源码、模型描述、配置与文档。以下内容默认不提交：

- Python 虚拟环境 `.venv/`、缓存 `.warp_cache/`
- 训练日志 `logs/`、`runs/`、`wandb/`、`model/`
- 模型权重 `*.pt`、`*.pth`、`*.onnx`、TensorBoard 事件文件
- 2027RC 等机器人网格资产与 URDF 源文件（体量大，本地保留）
- Zh-db 运行数据 `db-data/`、导出 `db-download/`
- 视频、压缩包与临时文件
