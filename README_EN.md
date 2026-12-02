# RC_tarin · Reinforcement Learning for the 2027RC Wheeled Quadruped

A complete simulation and training stack for a 16-DoF wheeled quadruped, built on MuJoCo (mjwarp), MJLab and RSL-RL: massively parallel PPO, a mixed-obstacle terrain curriculum, a dedicated plum-blossom course, metric monitoring and playback tooling.

<p align="center">
  <a href="README.md">简体中文</a> | <b>English</b>
</p>

---

## Overview

2027RC is a 16-DoF wheeled quadruped (12 joint-position actuators + 4 wheel-velocity actuators, 25.1 kg, mesh collisions). This repository contains its training stack:

- **Scale**: 20,480 parallel environments on a single RTX 5880 Ada 48G, ~20k samples/s; 300 PPO iterations = 147M steps in about 2 hours.
- **Terrain curriculum**: stairs, blocks, slope, gap, plum blossom and high wall, combined with flat and rough terrain; difficulty is promoted automatically from measured performance.
- **Plum-blossom course**: 7 rows from 0.60 m down to 0.20 m cube tops, wheel-line slots from 0 to 0.40 m (about 2.35x the wheel diameter).
- **Policy**: an AME (Attention + Mixture-of-Experts) actor — proprio-history MLP, 31x13 height-scan CNN with attention, wheel-policy head, router and 3 residual experts, 16 actions.
- **Baseline results** (300 mixed-obstacle iterations): plum-blossom L0 93.3%, L1 100%, gap terrain ~70%, no NaN and no OOM.

> Model weights, training logs and large mesh assets are not committed. The 2027RC training MJCF is regenerated from URDF with `mujoco/tools/build_2027rc_mjcf.py`.

## Robot Platform

| Item | Value |
|---|---|
| DoF | 16 (12 joint position + 4 wheel velocity) |
| Total mass | 25.1 kg |
| Leg layout | Lynx-style knee-in / elbow-out, mirrored front and rear |
| Wheel radius | 0.084 m |
| Collision | Mesh convex hulls (mjwarp) |
| Control rate | 50 Hz (decimation 10 x 0.02 s) |

Seven task entries: `Robot-2027RC-{Flat,Rough,Step,Gap,PlumBlossom,HighWall,Mixed}-v0`.

## Training Stack

`mujoco/run/` (server training tree) and `mujoco/mjlab/` (local mirror tree) are kept byte-identical:

- `rc2027_native/` — task registration, environment and reward configuration, CSV metric runner.
- `go2w_native/` — shared wheeled-quadruped stack: AME + MoE networks, terrain generation, curriculum scheduling, obstacle-row reward balancing.
- `minidog_native/` — shared locomotion base, observations and model layers.
- `scripts/` — `train_native.py`, `play_rc2027_plum.py` (playback / posture probe), `train_rc2027_plum.sh` (parameterized launcher), `smoke_test.py` (preflight), `native_check.py` (static contract checks).

PPO: `num_steps_per_env=24`, `epochs=3`, `lr=2e-4` (KL-adaptive, desired_kl=0.02), `gamma=0.99`, `lam=0.95`, `entropy_coef=0`.

Observations: 57-dim proprioception x 6 history frames + 31x13 height scan; 16 actions; residual scale 0.0-0.40 per task.

## Terrain and Plum-Blossom Curriculum

| Row | Cube top (m) | Wheel-line slot (m) |
|---|---|---|
| L0 | 0.600 | 0 |
| L1 | 0.557 | 0.043 |
| L2 | 0.499 | 0.101 |
| L3 | 0.435 | 0.170 |
| L4 | 0.357 | 0.243 |
| L5 | 0.282 | 0.318 |
| L6 | 0.200 | 0.400 |

L6 is the competition row: 0.200 m cube tops with wheel-line gaps about 2.35x the wheel diameter. Each row has its own pass criteria and promotion gates (support-wheel normal filtering, exit hold time), and obstacle rows use separately balanced forward / yaw / posture rewards.

## Current Results (300-iteration baseline, `rc2027_plum_newurdf1`)

- 147.456M steps, 2:02:45, 20,142 steps/s, no NaN, no OOM.
- Plum blossom: L0 93.3%, L1 100%, L2 0%; gap terrain ~70%; high wall 0%; mean terrain level 2.17.
- Known issues: weak yaw and lateral command tracking (~10%), ~10% of episodes collapse into standing, asymmetric front/rear hip abduction on obstacle rows causes heading drift, action std decays to 0.11 (limited exploration).
- Next: cap the plum level, add a hip-lean regularizer and resume from `model_299.pt`; fix standing collapse and heading drift before releasing L2 and the high wall.

## Repository Layout

```text
RC_tarin/
├─ mujoco/
│  ├─ run/                     # server training tree
│  │  ├─ rc2027_native/        # 2027RC task registration and environment configs
│  │  ├─ go2w_native/          # shared wheeled-quadruped stack (AME+MoE, curriculum, terrain)
│  │  ├─ minidog_native/       # shared locomotion base and model layers
│  │  └─ scripts/              # training / playback / preflight / launcher
│  ├─ mjlab/                   # local mirror tree (byte-identical to run/)
│  ├─ tools/                   # URDF -> MJCF build script
│  ├─ htdw_4438/               # early 12-DoF point-foot MiniDog simulation (kept for reference)
│  └─ go2w/                    # Go2W wheeled assets (earlier platform)
├─ Zh-db/                      # local training-curve viewer, recorder and AI summary
├─ 1.Hardware/ ... 5.Images/   # mechanics, SDK, docs, papers and images
└─ scripts/                    # root convenience scripts
```

## Quick Start

Train on a Linux + CUDA server:

```bash
cd /root/run
bash scripts/train_rc2027_plum.sh            # default: 20480 envs x 300 iterations
DRY=1 bash scripts/train_rc2027_plum.sh      # print the command only
NUM_ENVS=16384 ITER=300 NAME=my_run bash scripts/train_rc2027_plum.sh
```

Playback / posture probe:

```bash
uv run --frozen --extra native --extra cu128 python scripts/play_rc2027_plum.py \
  --checkpoint model/<run_name>/model_299.pt --level 6
```

Rebuild the 2027RC training MJCF (place the URDF source locally first):

```bash
python mujoco/tools/build_2027rc_mjcf.py
```

Windows setup and legacy task entry points:

```bat
cd /d D:\mujoco_test\HighTorque-MiniDog\mujoco\mjlab
scripts\uv_setup_native.bat
scripts\train_native.bat Robot-Rough-v0 --num_envs 2048 --max_iterations 2000 --run_name rough_v2
scripts\play_native.bat Robot-Rough-v0 --run-name rough_v2 --checkpoint latest
```

## Documentation

- `mujoco/mjlab/TRAINING_TASKS.md` — training / play commands, rewards and parameters.
- `mujoco/mjlab/OBSERVATION_GAIT_ANALYSIS.md` — observation dimensions and gait analysis.
- `mujoco/mjlab/NATIVE_MJLAB_RSL_RL.md` — native MJLab + RSL-RL training notes.
- `mujoco/run/TRAINING_MONITOR.md` — monitoring, metric semantics and early-warning sentinels.
- `mujoco/run/README.md` — training-tree layout and common commands.

## Other Contents

- `Zh-db/` — local training-curve web app: history, live metrics, curve inspection, CSV export and DeepSeek summaries.
- `1.Hardware/`, `2.Software/`, `3.Document/`, `4.Paper/`, `5.Images/` — mechanics, SDK, docs, papers and images.
- `mujoco/htdw_4438/` — early 12-DoF point-foot MiniDog IK simulation and control panel, kept for platform history.

## Repository Notes

Only source code, model descriptions, configuration and documentation are committed. The following are excluded by default:

- Python virtualenvs `.venv/` and caches `.warp_cache/`
- Training logs `logs/`, `runs/`, `wandb/`, `model/`
- Weights `*.pt`, `*.pth`, `*.onnx` and TensorBoard event files
- 2027RC mesh assets and URDF sources (large; kept locally)
- Zh-db runtime data `db-data/` and exports `db-download/`
- Videos, archives and temporary files
