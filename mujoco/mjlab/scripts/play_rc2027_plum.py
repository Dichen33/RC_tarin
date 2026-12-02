"""Play the 2027RC plum-blossom policy on a chosen difficulty row.

Stock play spawns at terrain level 0 (``max_init_terrain_level=0``) and
``play=True`` shrinks the terrain grid to 5 rows with the curriculum off, so the
competition-size row (level 6, 0.200 m cubes) is never shown.  This script
restores the training grid and pins the plum column + row before the reset.

Examples
--------
# live window (Windows / any machine with a display)
python scripts/play_rc2027_plum.py --checkpoint D:/models/model_299.pt --level 6 --viewer native

# browser viewer (viser), same as mjlab play --viewer viser
python scripts/play_rc2027_plum.py --checkpoint D:/models/model_299.pt --level 6 --viewer viser

# headless check of the pinning only: build, reset, 3 steps, exit
python scripts/play_rc2027_plum.py --checkpoint D:/models/model_299.pt --level 6 --smoke
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Importing the task package registers ``Robot-2027RC-*`` in mjlab's registry;
# ``mjlab.scripts.play`` gets this as a side effect of its own imports, but a
# small script has to do it explicitly.
import rc2027_native  # noqa: E402,F401  (registers the Robot-2027RC-* tasks)


TASK_ID = "Robot-2027RC-PlumBlossom-v0"
DEFAULT_TERRAIN = "rough_plum_blossom"


def build_env(args, device):
    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.tasks.registry import load_env_cfg
    from mjlab.viewer.viewer_config import ViewerConfig

    env_cfg = load_env_cfg(TASK_ID, play=True)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.viewer.width = args.width
    env_cfg.viewer.height = args.height
    env_cfg.viewer.origin_type = ViewerConfig.OriginType.ASSET_ROOT
    env_cfg.viewer.entity_name = "robot"
    env_cfg.viewer.distance = args.cam_distance
    env_cfg.viewer.elevation = args.cam_elevation
    env_cfg.viewer.azimuth = args.cam_azimuth

    generator = env_cfg.scene.terrain.terrain_generator
    if generator is None:
        raise RuntimeError("This task has no curriculum terrain.")
    # Put the training ladder back (7 rows, curriculum on) so "level 6" means
    # the same patch it meant during training.
    generator.curriculum = True
    generator.num_rows = args.rows
    generator.num_cols = len(generator.sub_terrains)
    print(
        f"[play_rc2027] terrain grid: rows={generator.num_rows} "
        f"cols={generator.num_cols} curriculum=True"
    )

    env = ManagerBasedRlEnv(cfg=env_cfg, device=device)

    terrain = env.scene.terrain
    if terrain is None or terrain.terrain_origins is None:
        raise RuntimeError("This task has no curriculum terrain to pin a level on.")
    names = list(generator.sub_terrains.keys())
    if args.terrain not in names:
        raise RuntimeError(f"{args.terrain!r} not in terrain columns: {names}")
    column = names.index(args.terrain)
    max_level = int(terrain.terrain_origins.shape[0]) - 1
    level = max(0, min(args.level, max_level))

    env_ids = torch.arange(args.num_envs, device=device)
    terrain.terrain_types[env_ids] = column
    terrain.terrain_levels[env_ids] = level
    # The reset spawns from env_origins, so both tensors must move.
    terrain.env_origins[env_ids] = terrain.terrain_origins[
        terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
    ]
    print(
        f"[play_rc2027] column={column} ({args.terrain})  level={level}/{max_level}  "
        f"origin={terrain.env_origins[0].tolist()}  num_envs={args.num_envs}"
    )
    return env, level


def _yaw_of(quat) -> float:
    import math

    w, x, y, z = (float(v) for v in quat)
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def probe(wrapped, policy, args, env, level):
    """Measure forward-motion posture headlessly: roll/pitch, hip lean, drift.

    Both robots use ``axis="1 0 0"`` hip joints, so a one-sided leg lean shows
    up as a common-mode hip deflection (``FL+FR``, ``RL+RR``); a symmetric
    splay cancels in the sum.  Use this to compare checkpoints before/after a
    posture-reward change without staring at the viewer.
    """
    import math

    robot = env.scene["robot"]
    index = {name: i for i, name in enumerate(robot.joint_names)}
    hips = [index[f"{corner}_hip_joint"] for corner in ("FL", "FR", "RL", "RR")]
    command_term = env.command_manager.get_term("twist")
    override = None
    if args.probe_command is not None:
        override = torch.tensor(args.probe_command, device=env.device)
        print(f"[probe] holding command vx={override[0]:.3f} vy={override[1]:.3f} wz={override[2]:.3f}")
    obs, _ = wrapped.reset()
    rows = []
    with torch.no_grad():
        for _ in range(args.probe_steps):
            if override is not None:
                command_term.command[:] = override
            obs, _, dones, _ = wrapped.step(policy(obs))
            gravity = robot.data.projected_gravity_b[0]
            joint_pos = robot.data.joint_pos[0]
            command = env.command_manager.get_command("twist")[0]
            rows.append(
                [
                    math.degrees(math.atan2(-float(gravity[1]), -float(gravity[2]))),
                    math.degrees(math.atan2(float(gravity[0]), -float(gravity[2]))),
                    float(joint_pos[hips[0]]),
                    float(joint_pos[hips[1]]),
                    float(joint_pos[hips[2]]),
                    float(joint_pos[hips[3]]),
                    float(robot.data.root_link_pos_w[0, 1] - env.scene.env_origins[0, 1]),
                    math.degrees(_yaw_of(robot.data.root_link_quat_w[0])),
                    float(command[0]),
                    float(command[2]),
                ]
            )
            if bool(torch.as_tensor(dones).any()):
                print(f"[probe] episode ended after {len(rows)} steps")
                break
    if not rows:
        print("[probe] no steps; nothing to report")
        return
    data = torch.tensor(rows, dtype=torch.float64)
    labels = (
        "roll_deg", "pitch_deg", "FL_hip", "FR_hip", "RL_hip", "RR_hip",
        "y_drift_m", "yaw_deg", "cmd_vx", "cmd_wz",
    )
    mean = data.mean(dim=0).tolist()
    rms = data.pow(2).mean(dim=0).sqrt().tolist()
    lo = data.min(dim=0).values.tolist()
    hi = data.max(dim=0).values.tolist()
    print(f"[probe] level={level} steps={data.shape[0]}")
    for name, m, r, a, b in zip(labels, mean, rms, lo, hi):
        print(f"[probe]   {name:9s} mean={m:+.3f}  rms={r:.3f}  min={a:+.3f}  max={b:+.3f}")
    front_lean = data[:, 2] + data[:, 3]
    rear_lean = data[:, 4] + data[:, 5]
    front_splay = data[:, 2] - data[:, 3]
    print(
        f"[probe]   lean FL+FR mean={front_lean.mean():+.3f} "
        f"rms={front_lean.pow(2).mean().sqrt():.3f}  "
        f"RL+RR mean={rear_lean.mean():+.3f} "
        f"rms={rear_lean.pow(2).mean().sqrt():.3f}  "
        f"splay FL-FR mean={front_splay.mean():+.3f}"
    )


def build_policy(env, args, device):
    from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
    from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

    agent_cfg = load_rl_cfg(TASK_ID)
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
    runner_cls = load_runner_cls(TASK_ID) or MjlabOnPolicyRunner
    runner = runner_cls(wrapped, asdict(agent_cfg), device=device)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    runner.load(
        str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=device
    )
    print(f"[play_rc2027] loaded {checkpoint.name}")
    return wrapped, runner.get_inference_policy(device=device)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--checkpoint", required=True, help="model_XXXX.pt to load")
    parser.add_argument(
        "--level", type=int, default=6, help="terrain row to pin (0..6, 6 = competition)"
    )
    parser.add_argument(
        "--rows", type=int, default=7, help="curriculum rows to build (training used 7)"
    )
    parser.add_argument(
        "--terrain", default=DEFAULT_TERRAIN, help="terrain column to pin"
    )
    parser.add_argument("--num-envs", type=int, default=1)
    parser.add_argument("--device", default=None, help="cuda:0 / cpu (default: auto)")
    parser.add_argument("--viewer", choices=("viser", "native"), default="viser")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="build env, pin the row, step 3 times and exit (offline check)",
    )
    parser.add_argument(
        "--probe-steps",
        type=int,
        default=0,
        help="run N headless steps and print roll/pitch, hip lean and drift",
    )
    parser.add_argument(
        "--probe-command",
        type=float,
        nargs=3,
        default=None,
        metavar=("VX", "VY", "WZ"),
        help="hold this twist command during the probe (default: sampled)",
    )
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--cam-distance", type=float, default=2.6)
    parser.add_argument("--cam-elevation", type=float, default=-18.0)
    parser.add_argument("--cam-azimuth", type=float, default=90.0)
    args = parser.parse_args()

    from mjlab.utils.torch import configure_torch_backends

    configure_torch_backends()
    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")

    env, _level = build_env(args, device)
    wrapped, policy = build_policy(env, args, device)

    if args.smoke:
        obs, _ = wrapped.reset()
        with torch.no_grad():
            for _ in range(3):
                obs, _, _, _ = wrapped.step(policy(obs))
        pos = env.scene["robot"].data.root_link_pos_w[0].tolist()
        print(f"[play_rc2027] smoke ok, robot root pos = {pos}")
        env.close()
        return 0

    if args.probe_steps > 0:
        probe(wrapped, policy, args, env, _level)
        env.close()
        return 0

    if args.viewer == "native":
        from mjlab.viewer import NativeMujocoViewer

        NativeMujocoViewer(wrapped, policy).run()
    else:
        from mjlab.viewer import ViserPlayViewer

        ViserPlayViewer(wrapped, policy).run()
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
