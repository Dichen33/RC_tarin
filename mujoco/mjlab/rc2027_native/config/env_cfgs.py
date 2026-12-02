"""2027RC task configs: the shared obstacle stack with the 2027RC robot plugged in.

Every builder here delegates to the corresponding ``go2w_native`` builder with
``robot=RC2027_ROBOT``.  The terrain, curriculum, reward shaping, terminations,
observation contract and AME + MoE network are all robot-agnostic and imported,
not copied -- this module only swaps the robot contract.  That is the whole
"detachable building block" seam: to train a different wheeled quadruped, supply
a different ``RobotContract`` and reuse these same builders.
"""

from __future__ import annotations

from go2w_native.config.env_cfgs import (
    go2w_flat_env_cfg,
    go2w_gap_env_cfg,
    go2w_high_wall_env_cfg,
    go2w_mixed_env_cfg,
    go2w_plum_blossom_env_cfg,
    go2w_rough_env_cfg,
    go2w_step_env_cfg,
)

from ..robot_cfg import RC2027_ROBOT


def rc2027_flat_env_cfg(play: bool = False):
    return go2w_flat_env_cfg(play=play, robot=RC2027_ROBOT)


def rc2027_rough_env_cfg(play: bool = False):
    return go2w_rough_env_cfg(play=play, robot=RC2027_ROBOT)


def rc2027_step_env_cfg(play: bool = False):
    return go2w_step_env_cfg(play=play, robot=RC2027_ROBOT)


def rc2027_plum_blossom_env_cfg(play: bool = False):
    return go2w_plum_blossom_env_cfg(play=play, robot=RC2027_ROBOT)


def rc2027_gap_env_cfg(play: bool = False):
    return go2w_gap_env_cfg(play=play, robot=RC2027_ROBOT)


def rc2027_high_wall_env_cfg(play: bool = False):
    return go2w_high_wall_env_cfg(play=play, robot=RC2027_ROBOT)


def rc2027_mixed_env_cfg(play: bool = False):
    return go2w_mixed_env_cfg(play=play, robot=RC2027_ROBOT)