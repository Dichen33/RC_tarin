#!/usr/bin/env bash
# =============================================================================
# 2027RC 梅花桩训练启动器（参数化，代码更新后无需改脚本，只改下面变量/环境变量）
#
# 用法（服务器 /root/run 下）：
#   bash scripts/train_rc2027_plum.sh                          # 默认 20480 envs x 300 轮（训练 CCD=8）
#   DRY=1 bash scripts/train_rc2027_plum.sh                    # 只打印命令，不执行
#   NUM_ENVS=8192 ITER=300 NAME=rc2027_plum_b1_8k bash scripts/train_rc2027_plum.sh
#   NUM_ENVS=16384 bash scripts/train_rc2027_plum.sh           # 显存仍紧时降并行
#   CCD_ITERS=16 bash scripts/train_rc2027_plum.sh             # 训练接触更保守（默认 8；play 恒 80）
#   GRAPH=1 bash scripts/train_rc2027_plum.sh                  # 重新启用 mjlab CUDA graph（小并行/大显存）
#   PREFLIGHT=0 bash scripts/train_rc2027_plum.sh              # 跳过开训前 smoke 预检
#   GPU=1 bash scripts/train_rc2027_plum.sh                    # 指定 CUDA_VISIBLE_DEVICES
#   PILOT=1 bash scripts/train_rc2027_plum.sh                  # 显式开基础门快通道（基线勿用）
#   EXTRA_ARGS="--agent.resume True" bash scripts/train_rc2027_plum.sh
#
# 超参约定（与 go2w_native/config/rl_cfg.py 一致，勿手动乱改）：
#   num_steps_per_env=24, epochs=3, lr=2e-4 adaptive(desired_kl=0.02),
#   entropy_coef=0.0, gamma=0.99, lam=0.95。
#   * lr 是 KL 自适应的，禁止按 envs 线性放大。
#   * mini-batch 几何规则：保持 mini-batch ≈ 12288 样本（= 2048 envs 默认几何）。
#     MINI 自动 = NUM_ENVS*STEPS/12288（四舍五入，>=1）；20480 -> 40，16384 -> 32。
#     显存紧张时可手动调小 MINI（mini-batch 变大，更省激活显存但每样本更新更少）。
#   * 训练专用 CCD 迭代（CCD_ITERS，默认 8）：mjwarp 凸碰撞按 ccd_iterations 一次性
#     分配 nworld×nconmax 个槽的 scratch，EPA 列数 = 6+5×ccd_iterations（collision_convex.py）：
#       ccd=80 → ≈14 KiB/槽（20480×128 ≈ 35 GiB、16384×128 ≈ 28 GiB；16384 时
#                mempool 总高水位实测 40,082 MiB，正式训练叠加 PPO 后 OOM）
#       ccd=8  → ≈5 KiB/槽（20480×128 ≈ 12 GiB）
#     仓库 go2w_unified 的 --ccd-iterations 既定训练值就是 8（play/sim2sim 恒用 80）。
#     若训练出现轮子穿桩/接触抖动，先试 CCD_ITERS=16（20480 仍放得下）；不要直接回 80。
#     不要靠缩 NCONMAX/NJMAX 换并行——接触/约束槽被静默丢弃会污染物理。
#   * CUDA graph 默认关闭（GRAPH=0）：每张捕获图各持一份上述 scratch，48 GiB 放不下；
#     关图只影响启动开销，物理不变。
#   * 基线不设 GO2W_PLUM_PILOT（默认 0 = 保留基础运动闸门）。
#   * 本脚本绝不 pkill 任何进程；重复启动前请自行确认旧 run 已结束。
# =============================================================================
set -euo pipefail

cd "$(dirname "$0")/.."          # -> /root/run

# --- 可改参数 -----------------------------------------------------------------
TASK="${TASK:-Robot-2027RC-PlumBlossom-v0}"
NUM_ENVS="${NUM_ENVS:-20480}"
ITER="${ITER:-300}"
NAME="${NAME:-rc2027_plum_baseline1}"
STEPS="${STEPS:-24}"             # num_steps_per_env
MINI="${MINI:-auto}"             # auto = 按 12288 样本/mini-batch 推
SEED="${SEED:-42}"
PILOT="${PILOT:-0}"              # 1 = 跳过基础门（go2w 快通道，基线保持 0）
CCD_ITERS="${CCD_ITERS:-8}"      # 训练专用 CCD 迭代（play/sim2sim 恒为 80）
PREFLIGHT="${PREFLIGHT:-1}"      # 1 = 开训前用目标 envs 跑 smoke_test（抓 OOM/契约错误）
GRAPH="${GRAPH:-0}"              # 0 = 关 mjlab CUDA graph（每张图独立临时池，48 GiB 会 OOM）
GPU="${GPU:-}"                   # 空 = 不干预 CUDA_VISIBLE_DEVICES
EXTRA_ARGS="${EXTRA_ARGS:-}"     # 透传给 train_native.py 的额外参数
NCONMAX="${NCONMAX:-}"           # 空 = mjwarp 默认；同时作用于 preflight 与正式训练
NJMAX="${NJMAX:-}"               # 空 = mjwarp 默认；同时作用于 preflight 与正式训练
LOGDIR="logs"

# --- 校验 ---------------------------------------------------------------------
for v in NUM_ENVS ITER STEPS SEED CCD_ITERS; do
  val="${!v}"
  if ! [[ "$val" =~ ^[0-9]+$ ]] || (( val < 1 )); then
    echo "ERROR: $v must be a positive integer, got '$val'" >&2; exit 2
  fi
done
for v in NCONMAX NJMAX; do
  val="${!v}"
  if [[ -n "$val" ]]; then
    if ! [[ "$val" =~ ^[0-9]+$ ]] || (( val < 1 )); then
      echo "ERROR: $v must be a positive integer when set (got '$val')" >&2; exit 2
    fi
  fi
done
if [[ -z "$NCONMAX$NJMAX" && "$EXTRA_ARGS" == *"env.sim."* ]]; then
  echo "WARNING: EXTRA_ARGS 中的 --env.sim.* 不会传给 preflight；请改用 NCONMAX/NJMAX 保证预检与正式训练一致。" >&2
fi
if [[ -z "$NAME" || "$NAME" =~ [[:space:]] ]]; then
  echo "ERROR: NAME must be non-empty and contain no spaces, got '$NAME'" >&2; exit 2
fi
case "$PILOT" in 0|1) ;; *) echo "ERROR: PILOT must be 0 or 1" >&2; exit 2 ;; esac
case "$PREFLIGHT" in 0|1) ;; *) echo "ERROR: PREFLIGHT must be 0 or 1" >&2; exit 2 ;; esac
case "$GRAPH" in 0|1) ;; *) echo "ERROR: GRAPH must be 0 or 1" >&2; exit 2 ;; esac

BATCH=$((NUM_ENVS * STEPS))
if [[ "$MINI" == "auto" ]]; then
  MINI=$(( (BATCH + 6144) / 12288 ))
  (( MINI < 1 )) && MINI=1
elif ! [[ "$MINI" =~ ^[0-9]+$ ]] || (( MINI < 1 )); then
  echo "ERROR: MINI must be 'auto' or a positive integer, got '$MINI'" >&2; exit 2
fi

export GO2W_PLUM_PILOT="$PILOT"
# Training-only CCD iterations; play/sim2sim keeps the nominal 80 (see
# _training_ccd_iterations in minidog_native/config/env_cfgs.py).
export MINIDOG_TRAIN_CCD_ITERATIONS="$CCD_ITERS"
# Inherited by both the preflight and the nohup'd training process, so the
# preflight always exercises the same CUDA-graph mode as the real run.
export MINIDOG_CUDA_GRAPH="$GRAPH"
if [[ -n "$GPU" ]]; then export CUDA_VISIBLE_DEVICES="$GPU"; fi

UV=(uv run --frozen --extra native --extra cu128 python)
CMD=("${UV[@]}" scripts/train_native.py "$TASK"
     --env.scene.num-envs "$NUM_ENVS"
     --env.seed "$SEED"
     --agent.max-iterations "$ITER"
     --agent.run-name "$NAME"
     --agent.logger tensorboard
     --agent.upload-model False
     --agent.algorithm.num-mini-batches "$MINI")
if (( STEPS != 24 )); then
  CMD+=(--agent.num-steps-per-env "$STEPS")
fi
if [[ -n "$NCONMAX" ]]; then
  CMD+=(--env.sim.nconmax "$NCONMAX")
fi
if [[ -n "$NJMAX" ]]; then
  CMD+=(--env.sim.njmax "$NJMAX")
fi
if [[ -n "$EXTRA_ARGS" ]]; then
  # shellcheck disable=SC2206
  CMD+=($EXTRA_ARGS)
fi

LOG="$LOGDIR/$NAME.log"
if [[ -e "$LOG" ]]; then
  LOG="$LOGDIR/$NAME.$(date +%Y%m%d_%H%M%S).log"
fi

echo "------------------------------------------------------------------"
echo " task      : $TASK"
echo " envs      : $NUM_ENVS   steps/env: $STEPS   seed: $SEED"
echo " sim caps  : nconmax=${NCONMAX:-default}  njmax=${NJMAX:-default}"
echo " batch     : $BATCH  -> mini-batch $((BATCH / MINI))  (num_mini_batches=$MINI)"
echo " iterations: $ITER"
echo " pilot     : GO2W_PLUM_PILOT=$PILOT  (0=保留基础闸门)"
echo " ccd iters : $CCD_ITERS (training only; play/sim2sim=80)"
echo " cuda graph: MINIDOG_CUDA_GRAPH=$GRAPH  (0=关图，仅省每图独立临时池，物理不变)"
echo " gpu       : CUDA_VISIBLE_DEVICES=${GPU:-(unset)}"
echo " run name  : $NAME"
echo " log       : $LOG"
echo " extra     : ${EXTRA_ARGS:-(none)}"
echo "------------------------------------------------------------------"

if [[ "${DRY:-0}" == "1" ]]; then
  printf 'DRY RUN: '; printf '%q ' "${CMD[@]}"; echo
  exit 0
fi

# Reuse the account-wide uv cache populated by setup_linux.sh; a private
# run/.cache/uv would make uv re-download the whole CUDA stack.
export UV_CACHE_DIR="${UV_CACHE_DIR:-$HOME/.cache/uv}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$PWD/.cache/warp}"
mkdir -p "$UV_CACHE_DIR" "$WARP_CACHE_PATH" "$LOGDIR"

if [[ "$PREFLIGHT" == "1" ]]; then
  echo "[preflight] smoke_test @ $NUM_ENVS envs x 2 steps（另开终端盯 nvidia-smi）..."
  SMOKE_ARGS=(--task "$TASK" --num-envs "$NUM_ENVS" --steps 2)
  if [[ -n "$NCONMAX" ]]; then SMOKE_ARGS+=(--nconmax "$NCONMAX"); fi
  if [[ -n "$NJMAX" ]]; then SMOKE_ARGS+=(--njmax "$NJMAX"); fi
  "${UV[@]}" scripts/smoke_test.py "${SMOKE_ARGS[@]}"
  echo "[preflight] OK"
fi

PYTHONUNBUFFERED=1 nohup "${CMD[@]}" > "$LOG" 2>&1 &
echo "started pid $!  ->  tail -f $LOG"
echo "tensorboard --logdir model/$NAME --port 6006"