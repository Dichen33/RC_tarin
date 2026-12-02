from __future__ import annotations

from mjlab.tasks.registry import register_mjlab_task

# The AME + MoE runner config is robot-agnostic (16 actions, 57-value proprio
# frame, 31x13 height scan are identical for any 16-DoF wheeled quadruped), so it
# is imported from the go2w module rather than duplicated.
from go2w_native.config.rl_cfg import go2w_ppo_runner_cfg

from .config.env_cfgs import (
    rc2027_flat_env_cfg,
    rc2027_gap_env_cfg,
    rc2027_high_wall_env_cfg,
    rc2027_mixed_env_cfg,
    rc2027_plum_blossom_env_cfg,
    rc2027_rough_env_cfg,
    rc2027_step_env_cfg,
)
from .runner import CsvMetricsRunner


def _register(task_id: str, env_cfg, run_name: str, residual_scale: float) -> None:
    try:
        train_cfg = env_cfg()
        play_cfg = env_cfg(play=True)
    except ValueError as exc:
        # A focused task whose obstacle family was switched off through
        # MINIDOG_OBSTACLES must not abort the import of every other task.
        print(f"[2027RC] task {task_id} unavailable: {exc}", flush=True)
        return
    register_mjlab_task(
        task_id=task_id,
        env_cfg=train_cfg,
        play_env_cfg=play_cfg,
        rl_cfg=go2w_ppo_runner_cfg(run_name, residual_scale=residual_scale),
        runner_cls=CsvMetricsRunner,
    )


_register("Robot-2027RC-Flat-v0", rc2027_flat_env_cfg, "rc2027_flat", residual_scale=0.0)
_register("Robot-2027RC-Rough-v0", rc2027_rough_env_cfg, "rc2027_rough", residual_scale=0.0)
_register("Robot-2027RC-Step-v0", rc2027_step_env_cfg, "rc2027_step", residual_scale=0.20)
_register("Robot-2027RC-PlumBlossom-v0", rc2027_plum_blossom_env_cfg, "rc2027_plum_blossom", residual_scale=0.35)
_register("Robot-2027RC-Gap-v0", rc2027_gap_env_cfg, "rc2027_gap", residual_scale=0.30)
_register("Robot-2027RC-HighWall-v0", rc2027_high_wall_env_cfg, "rc2027_high_wall", residual_scale=0.40)
_register("Robot-2027RC-Mixed-v0", rc2027_mixed_env_cfg, "rc2027_mixed", residual_scale=0.40)