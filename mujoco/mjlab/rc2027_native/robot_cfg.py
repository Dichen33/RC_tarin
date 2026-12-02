"""Robot module for the user's 2027RC 16-DoF wheeled quadruped.

2027RC is a lynx-style (山猫) knee-in / elbow-out wheeled quadruped: the front
legs bend one way and the rear legs mirror them, so the standing joint angles are
sign-flipped front-to-rear (see ``STAND_JOINT_POS``).  It is mechanically a
16-DoF wheeled robot just like Go2W (12 leg position joints + 4 wheel velocity
joints), so the policy contract -- 16 actions, the 57-value proprio frame, the
31x13 height scan -- is identical and the whole AME + MoE network and obstacle
task stack are reused unchanged.

This module is the detachable "building block": it supplies a ``RobotContract``
(``RC2027_ROBOT``) and an ``EntityCfg`` factory, and the shared task builders in
``go2w_native.config.env_cfgs`` are called with ``robot=RC2027_ROBOT``.  No task
logic is forked, so the two robots cannot drift apart.
"""

from __future__ import annotations

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg, BuiltinVelocityActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from go2w_native.robot_cfg import RobotContract


MJLAB_ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = MJLAB_ROOT / "2027rc" / "2027rc_description.xml"

# Policy contract order FR, FL, RR, RL (same convention as Go2W).  The XML's
# natural body order is FR, FL, RL, RR, so actions are created as one exact-name
# term per joint to pin the order regardless of the model's internal ordering.
RC2027_JOINT_NAMES = (
    "FR_hip_joint", "FR_thigh_joint", "FR_calf_joint",
    "FL_hip_joint", "FL_thigh_joint", "FL_calf_joint",
    "RR_hip_joint", "RR_thigh_joint", "RR_calf_joint",
    "RL_hip_joint", "RL_thigh_joint", "RL_calf_joint",
    "FR_wheel_joint", "FL_wheel_joint", "RR_wheel_joint", "RL_wheel_joint",
)
RC2027_LEG_JOINT_NAMES = RC2027_JOINT_NAMES[:12]
RC2027_WHEEL_JOINT_NAMES = RC2027_JOINT_NAMES[12:]
# Wheel bodies are the contact "feet"; order matches the joint contract above.
RC2027_FOOT_BODY_NAMES = ("FR_wheel_Link", "FL_wheel_Link", "RR_wheel_Link", "RL_wheel_Link")
# Each wheel has a single collision geom named after its body (a full-STL
# convex hull; Go2W used two mesh geoms per foot).
RC2027_WHEEL_GEOM_NAMES = tuple(f"{body}_collision" for body in RC2027_FOOT_BODY_NAMES)
RC2027_THIGH_BODY_NAMES = ("FR_thigh_Link", "FL_thigh_Link", "RR_thigh_Link", "RL_thigh_Link")
RC2027_CALF_BODY_NAMES = ("FR_calf_Link", "FL_calf_Link", "RR_calf_Link", "RL_calf_Link")
RC2027_LEG_BODY_NAMES = RC2027_THIGH_BODY_NAMES + RC2027_CALF_BODY_NAMES
RC2027_BASE_BODY_NAME = "base"
# The URDF effort limits differ between hip/thigh (30 Nm) and calf (20 Nm), so
# the legs form two actuator groups to keep the limit correct per joint class.
RC2027_HIP_THIGH_JOINT_NAMES = tuple(
    name for name in RC2027_LEG_JOINT_NAMES if "hip" in name or "thigh" in name
)
RC2027_CALF_JOINT_NAMES = tuple(name for name in RC2027_LEG_JOINT_NAMES if "calf" in name)

# Kinematic standing base height above the floor, measured by FK at the home
# keyframe (base freejoint z = 0.38405 with the wheels 1 mm off the floor).
# Used as the spawn height and the base_height / stand_still reward target.
STAND_HEIGHT = 0.383
CRAWL_HEIGHT = 0.305
LEG_ACTION_SCALE = 0.25
WHEEL_ACTION_SCALE = 8.0
# The wheel collision is the full-STL convex hull; the rolling radius is the
# max vertex distance from the axle in the x-z plane (0.08403 m).  The wheel
# body origin is the axle, so a grounded wheel sits one radius above its
# support surface; every foot-height-vs-block-top comparison subtracts this.
WHEEL_RADIUS = 0.0840
# Nominal wheel-axle offsets in the base frame at the standing pose, measured by
# FK: wheelbase 0.5885 m (front x=0.1274, rear x=-0.4611), track 0.4122 m
# (y=+/-0.205).  The plum course rows sit at y=+/-0.20 (0.20 m stones, 0.20 m
# central gutter), so the wheel centres run almost exactly over the stone-row
# centres and the hull (half width 0.084 m) stays on the stones.
WHEEL_OFFSETS = {
    "FL": (0.1274, 0.2059),
    "FR": (0.1274, -0.2047),
    "RL": (-0.4611, 0.2044),
    "RR": (-0.4611, -0.2062),
}

# Lynx knee-in / elbow-out stance: front and rear legs are mirrored, so the thigh
# and calf angles are sign-flipped front-to-rear (home keyframe ctrl).  This is a
# design intent of the 2027RC layout, not a model error -- do not "fix" the rear
# leg limits to match the front.
STAND_JOINT_POS = {
    ".*_hip_joint": 0.0,
    "(FR|FL)_thigh_joint": 0.55,
    "(RL|RR)_thigh_joint": -0.55,
    "(FR|FL)_calf_joint": -1.25,
    "(RL|RR)_calf_joint": 1.25,
    ".*_wheel_joint": 0.0,
}


def get_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ROBOT_XML))
    # The 2027RC XML already names every geom, so this loop is a no-op here; it
    # is kept identical to the Go2W spec builder so any unnamed geom still gets a
    # stable body-local name for contact randomization.
    geom_counts: dict[str, int] = {}
    for geom in spec.geoms:
        if not geom.name:
            body_name = geom.parent.name
            index = geom_counts.get(body_name, 0)
            geom.name = f"{body_name}_geom_{index}"
            geom_counts[body_name] = index + 1
    # MJLab recreates actuators from ARTICULATION_CFG, so drop the XML's general
    # actuators and the home keyframe (the init pose comes from InitialStateCfg).
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for key in list(spec.keys):
        spec.delete(key)
    if not any(joint.type == mujoco.mjtJoint.mjJNT_FREE for joint in spec.joints):
        spec.body(RC2027_BASE_BODY_NAME).add_joint(name="base_freejoint", type=mujoco.mjtJoint.mjJNT_FREE)
    return spec


# Training gains are hyperparameters (legs kp=100, kd=1.0; wheels kv=0.15);
# the URDF only prescribes effort limits, kept here per joint class: hip/thigh
# 30 Nm, calf 20 Nm, wheel 5 Nm.
HIP_THIGH_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
    target_names_expr=RC2027_HIP_THIGH_JOINT_NAMES,
    stiffness=100.0,
    damping=1.0,
    effort_limit=30.0,
)
CALF_ACTUATOR_CFG = BuiltinPositionActuatorCfg(
    target_names_expr=RC2027_CALF_JOINT_NAMES,
    stiffness=100.0,
    damping=1.0,
    effort_limit=20.0,
)
WHEEL_ACTUATOR_CFG = BuiltinVelocityActuatorCfg(
    target_names_expr=RC2027_WHEEL_JOINT_NAMES,
    damping=0.15,
    effort_limit=5.0,
)
ARTICULATION_CFG = EntityArticulationInfoCfg(
    actuators=(HIP_THIGH_ACTUATOR_CFG, CALF_ACTUATOR_CFG, WHEEL_ACTUATOR_CFG),
    soft_joint_pos_limit_factor=0.95,
)


def get_robot_cfg(crawl: bool = False) -> EntityCfg:
    return EntityCfg(
        init_state=EntityCfg.InitialStateCfg(
            pos=(0.0, 0.0, CRAWL_HEIGHT if crawl else STAND_HEIGHT),
            joint_pos=STAND_JOINT_POS,
            joint_vel={".*": 0.0},
        ),
        spec_fn=get_spec,
        articulation=ARTICULATION_CFG,
    )


RC2027_ROBOT = RobotContract(
    name="2027rc",
    joint_names=RC2027_JOINT_NAMES,
    leg_joint_names=RC2027_LEG_JOINT_NAMES,
    wheel_joint_names=RC2027_WHEEL_JOINT_NAMES,
    foot_body_names=RC2027_FOOT_BODY_NAMES,
    wheel_geom_names=RC2027_WHEEL_GEOM_NAMES,
    thigh_body_names=RC2027_THIGH_BODY_NAMES,
    calf_body_names=RC2027_CALF_BODY_NAMES,
    base_body_name=RC2027_BASE_BODY_NAME,
    stand_height=STAND_HEIGHT,
    leg_action_scale=LEG_ACTION_SCALE,
    wheel_action_scale=WHEEL_ACTION_SCALE,
    wheel_radius=WHEEL_RADIUS,
    wheel_offsets=WHEEL_OFFSETS,
    robot_cfg_fn=get_robot_cfg,
    leg_actuator_ids=(0, 1),
)