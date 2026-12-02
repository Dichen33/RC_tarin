#!/usr/bin/env python3
"""Rebuild the 2027RC-16DOF training MJCF from the SolidWorks URDF.

The URDF (16DOF-URDF_new_sml) is the only source of truth for link inertials,
joint limits, effort limits, joint damping and collision meshes.  The script
writes the same robot XML and mesh folder to both mirrored trees (run/ and
mjlab/) and validates the result in MuJoCo.

Usage:
    python tools/build_2027rc_mjcf.py
    python tools/build_2027rc_mjcf.py --out /tmp/2027rc
"""

from __future__ import annotations

import argparse
import filecmp
import shutil
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
URDF = ROOT / "16DOF-URDF_new_sml" / "urdf" / "16DOF-URDF.urdf"
DEFAULT_OUT = (ROOT / "run" / "2027rc", ROOT / "mjlab" / "2027rc")

XML_NAME = "2027rc_description.xml"
LEGS = ("FR", "FL", "RL", "RR")
REAR_LEGS = ("RL", "RR")

# Front legs: thigh forward, calf folded back (lynx-style knee-in layout).
# Rear legs use the mirrored signs.  calf=-1.25 stays inside the front calf
# limit [-2.7, -0.9] and the rear limit [0.9, 2.7].
STANCE_THIGH = 0.55
STANCE_CALF = 1.25

LEG_KP, LEG_KV = 100.0, 1.0
WHEEL_KV = 0.15

GEOM_RGBA_VISUAL = [0.75, 0.75, 0.75, 1.0]
GEOM_RGBA_COLLISION = [0.94, 0.27, 0.27, 1.0]


def rpy_matrix(rpy) -> np.ndarray:
    """URDF fixed-axis rotation R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    rx = np.array([[1.0, 0.0, 0.0], [0.0, np.cos(r), -np.sin(r)], [0.0, np.sin(r), np.cos(r)]])
    ry = np.array([[np.cos(p), 0.0, np.sin(p)], [0.0, 1.0, 0.0], [-np.sin(p), 0.0, np.cos(p)]])
    rz = np.array([[np.cos(y), -np.sin(y), 0.0], [np.sin(y), np.cos(y), 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def mesh_relpath(filename: str) -> str:
    """Map a URDF mesh filename to the relative path stored under meshes/."""
    path = Path(filename.replace("package://", ""))
    parts = path.parts
    if parts and parts[0] == "..":
        parts = parts[1:]
    if parts and parts[0] == "meshes":
        parts = parts[1:]
    return Path(*parts).as_posix()


def parse_urdf():
    root = ET.parse(URDF).getroot()
    links = [link.get("name") for link in root.findall("link")]
    visuals: dict[str, list[dict]] = {}
    mesh_sources: dict[str, Path] = {}
    for link in root.findall("link"):
        name = link.get("name")
        entries = []
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            if mesh is None:
                continue
            rel = mesh_relpath(mesh.get("filename"))
            mesh_sources[rel] = (URDF.parent / mesh.get("filename")).resolve()
            origin = visual.find("origin")
            xyz = [float(v) for v in (origin.get("xyz", "0 0 0")).split()] if origin is not None else [0.0] * 3
            rpy = [float(v) for v in (origin.get("rpy", "0 0 0")).split()] if origin is not None else [0.0] * 3
            entries.append({"rel": rel, "pos": xyz, "rpy": rpy})
        if entries:
            visuals[name] = entries
    for link in root.findall("link"):
        for collision in link.findall("collision"):
            mesh = collision.find("geometry/mesh")
            if mesh is not None:
                rel = mesh_relpath(mesh.get("filename"))
                mesh_sources[rel] = (URDF.parent / mesh.get("filename")).resolve()

    joints = {}
    mass = 0.0
    inertials = {}
    for link in root.findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        mass += float(inertial.find("mass").get("value"))
        origin = inertial.find("origin")
        xyz = [float(v) for v in (origin.get("xyz", "0 0 0")).split()] if origin is not None else [0.0] * 3
        rpy = [float(v) for v in (origin.get("rpy", "0 0 0")).split()] if origin is not None else [0.0] * 3
        inertia = inertial.find("inertia")
        ixx, iyy, izz = (float(inertia.get(k)) for k in ("ixx", "iyy", "izz"))
        ixy, ixz, iyz = (float(inertia.get(k, "0")) for k in ("ixy", "ixz", "iyz"))
        tensor = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
        rot = rpy_matrix(rpy)
        inertials[link.get("name")] = {
            "pos": xyz,
            "mass": float(inertial.find("mass").get("value")),
            # URDF expresses the tensor in the rpy-rotated inertial frame.
            "tensor": rot @ tensor @ rot.T,
        }
    for joint in root.findall("joint"):
        kind = joint.get("type")
        limit = joint.find("limit")
        dynamics = joint.find("dynamics")
        joints[joint.get("name")] = {
            "type": kind,
            "range": (
                (float(limit.get("lower")), float(limit.get("upper")))
                if kind == "revolute" and limit is not None
                else None
            ),
            "effort": float(limit.get("effort")) if limit is not None else None,
            "damping": float(dynamics.get("damping", "0")) if dynamics is not None else 0.0,
            "frictionloss": float(dynamics.get("friction", "0")) if dynamics is not None else 0.0,
        }
    return {
        "links": links,
        "visuals": visuals,
        "mesh_sources": mesh_sources,
        "joints": joints,
        "mass": mass,
        "inertials": inertials,
    }


def copy_meshes(out_dir: Path, urdf) -> Path:
    mesh_dir = out_dir / "meshes"
    if mesh_dir.exists():
        shutil.rmtree(mesh_dir)
    mesh_dir.mkdir(parents=True)
    for rel, src in urdf["mesh_sources"].items():
        if not src.is_file():
            raise SystemExit(f"mesh source missing: {src}")
        dst = mesh_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return mesh_dir


def body_name(link_name: str) -> str:
    return "base" if link_name == "base_link" else link_name.strip()


def build_spec(mesh_dir: Path, urdf) -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(URDF))
    spec.meshdir = mesh_dir.as_posix()
    spec.compiler.discardvisual = 0
    # The importer keeps the URDF's relative mesh paths; rewrite them to the
    # clean relative paths copied into the output meshes dir.
    for mesh in spec.meshes:
        mesh.file = mesh_relpath(mesh.file)
        clean = mesh.name.strip()
        if clean != mesh.name:
            for body in spec.bodies:
                for geom in body.geoms:
                    if geom.meshname == mesh.name:
                        geom.meshname = clean
            mesh.name = clean
    base = spec.body("base")
    if not any(joint.type == mujoco.mjtJoint.mjJNT_FREE for joint in spec.joints):
        base.add_joint(name="base_freejoint", type=mujoco.mjtJoint.mjJNT_FREE)

    existing_meshes = {m.name for m in spec.meshes}
    for link_name, entries in urdf["visuals"].items():
        body = spec.body(body_name(link_name))
        multiple = len(entries) > 1
        for index, visual in enumerate(entries):
            stem = Path(visual["rel"]).stem
            if stem not in existing_meshes:
                spec.add_mesh(name=stem, file=visual["rel"])
                existing_meshes.add(stem)
            geom = body.add_geom(
                name=f"{body.name}_visual_{index}" if multiple else f"{body.name}_visual",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                group=1,
                contype=0,
                conaffinity=0,
                mass=0.0,
            )
            geom.meshname = stem
            geom.pos = visual["pos"]
            if any(visual["rpy"]):
                quat = np.zeros(4)
                mujoco.mju_euler2Quat(quat, np.asarray(visual["rpy"]), "XYZ")
                geom.quat = quat
            geom.rgba = GEOM_RGBA_VISUAL

    # Collision geoms already carry the URDF names (one per leg link, two split
    # meshes for the base); only the rendering/contact flags need normalizing.
    for body in spec.bodies:
        if body.name == "world":
            continue
        for index, geom in enumerate(body.geoms):
            if geom.name.endswith("_visual") or (geom.contype == 0 and geom.group == 1):
                continue
            geom.group, geom.contype, geom.conaffinity = 3, 1, 1
            if not geom.name:
                geom.name = f"{body.name}_collision_{index}"
            geom.rgba = GEOM_RGBA_COLLISION
        if not any(geom.group == 3 for geom in body.geoms):
            raise SystemExit(f"body {body.name} has no collision geom")
    return spec


def add_actuators(spec: mujoco.MjSpec, urdf) -> list[float]:
    ctrl = []
    for joint in spec.joints:
        if joint.type == mujoco.mjtJoint.mjJNT_FREE:
            continue
        info = urdf["joints"][joint.name]
        if info["effort"] is None:
            raise SystemExit(f"joint {joint.name} has no URDF effort limit")
        wheel = joint.name.endswith("_wheel_joint")
        actuator = spec.add_actuator(name=joint.name, target=joint.name)
        actuator.trntype = mujoco.mjtTrn.mjTRN_JOINT
        if wheel:
            actuator.set_to_velocity(kv=WHEEL_KV)
            joint.limited = mujoco.mjtLimited.mjLIMITED_FALSE
            ctrl.append(0.0)
        else:
            actuator.set_to_position(kp=LEG_KP, kv=LEG_KV, inheritrange=False)
            joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
            rear = joint.name[:2] in REAR_LEGS
            if "thigh" in joint.name:
                ctrl.append(-STANCE_THIGH if rear else STANCE_THIGH)
            elif "calf" in joint.name:
                ctrl.append(STANCE_CALF if rear else -STANCE_CALF)
            else:
                ctrl.append(0.0)
        actuator.inheritrange = 0.0
        actuator.ctrllimited = False
        actuator.forcelimited = True
        actuator.forcerange = [-info["effort"], info["effort"]]
    return ctrl


def add_excludes(spec: mujoco.MjSpec):
    for leg in LEGS:
        spec.add_exclude(bodyname1="base", bodyname2=f"{leg}_thigh_Link")


def wheel_radius_and_axles(model: mujoco.MjModel) -> tuple[float, dict]:
    data = mujoco.MjData(model)
    data.qpos[:] = 0.0
    data.qpos[2] = 0.0
    data.qpos[3] = 1.0
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name is None or name == "base_freejoint":
            continue
        adr = model.jnt_qposadr[joint_id]
        if "thigh" in name:
            data.qpos[adr] = -STANCE_THIGH if name[:2] in REAR_LEGS else STANCE_THIGH
        elif "calf" in name:
            data.qpos[adr] = STANCE_CALF if name[:2] in REAR_LEGS else -STANCE_CALF
    mujoco.mj_kinematics(model, data)
    axles = {}
    radius = np.inf
    half_width = 0.0
    for leg in LEGS:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_wheel_Link")
        axles[leg] = tuple(float(v) for v in data.xpos[body_id])
        for geom_id in range(model.body_geomadr[body_id], model.body_geomadr[body_id] + model.body_geomnum[body_id]):
            if model.geom_contype[geom_id] == 0:
                continue
            mesh_id = model.geom_dataid[geom_id]
            if mesh_id < 0:
                continue
            adr = model.mesh_vertadr[mesh_id]
            num = model.mesh_vertnum[mesh_id]
            vert = model.mesh_vert[adr:adr + num].reshape(-1, 3)
            radius = min(radius, float(np.sqrt(vert[:, 0] ** 2 + vert[:, 2] ** 2).max()))
            half_width = max(half_width, float(np.abs(vert[:, 1]).max()))
    return radius, {"axles": axles, "half_width": half_width}


def home_qpos(model: mujoco.MjModel, radius: float, axles: dict) -> list[float]:
    qpos = np.zeros(model.nq)
    qpos[3] = 1.0
    for joint_id in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
        if name is None or name == "base_freejoint":
            continue
        adr = model.jnt_qposadr[joint_id]
        if "thigh" in name:
            qpos[adr] = -STANCE_THIGH if name[:2] in REAR_LEGS else STANCE_THIGH
        elif "calf" in name:
            qpos[adr] = STANCE_CALF if name[:2] in REAR_LEGS else -STANCE_CALF
    # One millimetre of clearance so the spawn never starts in penetration.
    qpos[2] = radius - min(a[2] for a in axles.values()) + 0.001
    return qpos.tolist()


def apply_urdf_inertials(xml: str, urdf) -> str:
    # The URDF importer applies a different rpy convention than URDF's
    # fixed-axis R=Rz(y)Ry(p)Rx(r) and locks bodies into fullinertia mode, so
    # rewrite <inertial> from the URDF as an explicit full tensor.
    by_body = {body_name(name): info for name, info in urdf["inertials"].items()}
    root = ET.fromstring(xml)
    for body in root.iter("body"):
        info = by_body.get(body.get("name"))
        if info is None:
            continue
        inertial = body.find("inertial")
        if inertial is None:
            raise SystemExit(f"body {body.get('name')} has no inertial element")
        fmt = lambda vals: " ".join(f"{v:.12g}" for v in vals)
        tensor = info["tensor"]
        inertial.set("pos", fmt(info["pos"]))
        inertial.set("mass", f"{info['mass']:.12g}")
        inertial.set(
            "fullinertia",
            fmt([
                tensor[0, 0], tensor[1, 1], tensor[2, 2],
                tensor[0, 1], tensor[0, 2], tensor[1, 2],
            ]),
        )
        inertial.attrib.pop("quat", None)
        inertial.attrib.pop("diaginertia", None)
    ET.indent(root)
    return ET.tostring(root, encoding="unicode")


def save(spec: mujoco.MjSpec, out_dirs, urdf) -> str:
    absolute_meshdir = spec.meshdir.rstrip("/")
    xml = spec.to_xml().replace(absolute_meshdir, "meshes")
    if 'meshdir="meshes' not in xml:
        raise SystemExit("failed to rewrite meshdir to a relative path")
    xml = apply_urdf_inertials(xml, urdf)
    for out_dir in out_dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / XML_NAME).write_text(xml, encoding="utf-8")
    if len(out_dirs) == 2:
        if not filecmp.cmp(out_dirs[0] / XML_NAME, out_dirs[1] / XML_NAME, shallow=False):
            raise SystemExit("generated XML differs between output trees")
    return xml


def reconstruct(model: mujoco.MjModel, body_id: int) -> np.ndarray:
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, model.body_iquat[body_id])
    rot = rot.reshape(3, 3)
    return rot @ np.diag(model.body_inertia[body_id]) @ rot.T


def validate(xml_path: Path, urdf):
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    checks = {
        "nbody": model.nbody == 18,
        "njnt": model.njnt == 17,
        "nu": model.nu == 16,
        "nexclude": model.nexclude == 4,
        "nkey": model.nkey == 1,
        "nmesh": model.nmesh == 18,
        "mass": abs(sum(model.body_mass[1:]) - urdf["mass"]) < 1e-6,
    }
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    checks["base_mass"] = abs(model.body_mass[base_id] - 5.5) < 1e-6
    free_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "base_freejoint")
    checks["base_freejoint"] = free_id >= 0 and model.jnt_type[free_id] == mujoco.mjtJoint.mjJNT_FREE
    for link_name, inertial in urdf["inertials"].items():
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name(link_name))
        tensor = reconstruct(model, body_id)
        checks[f"{link_name}_inertial"] = (
            abs(model.body_mass[body_id] - inertial["mass"]) < 1e-9
            and np.allclose(model.body_ipos[body_id], inertial["pos"], atol=1e-9)
            and np.allclose(tensor, inertial["tensor"], atol=1e-8)
        )
    for name, info in urdf["joints"].items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if info["range"] is None:
            checks[f"{name}_unlimited"] = not model.jnt_limited[joint_id]
        else:
            checks[f"{name}_range"] = bool(model.jnt_limited[joint_id]) and np.allclose(
                model.jnt_range[joint_id], info["range"], atol=1e-9
            )
        checks[f"{name}_damping"] = (
            abs(model.dof_damping[model.jnt_dofadr[joint_id]] - info["damping"]) < 1e-12
            and abs(model.dof_frictionloss[model.jnt_dofadr[joint_id]] - info["frictionloss"]) < 1e-12
        )
    for actuator_id in range(model.nu):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, actuator_id)
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        effort = urdf["joints"][name]["effort"]
        checks[f"actuator_{name}"] = (
            joint_id >= 0
            and model.actuator_forcelimited[actuator_id]
            and np.allclose(model.actuator_forcerange[actuator_id], [-effort, effort], atol=1e-12)
        )
    for leg in LEGS:
        checks[f"{leg}_wheel_geom"] = (
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_wheel_Link_collision") >= 0
        )
    checks["base_collision_0"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "base_collision_0") >= 0
    checks["base_collision_1"] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "base_collision_1") >= 0
    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise SystemExit(
            f"validation failed: {', '.join(failed)}\n"
            f"  mass={sum(model.body_mass[1:]):.6f} base={model.body_mass[base_id]:.6f} "
            f"nbody={model.nbody} nu={model.nu} nexclude={model.nexclude} nmesh={model.nmesh}"
        )
    return model


def drop_test(xml_path: Path, seconds: float = 3.0):
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.worldbody.add_geom(
        name="floor",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0.0, 0.0, 0.1],
        contype=1,
        conaffinity=1,
    )
    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, 0)
    start = data.qpos[:3].copy()
    steps = int(round(seconds / model.opt.timestep))
    for _ in range(steps):
        mujoco.mj_step(model, data)
    rot = np.zeros(9)
    mujoco.mju_quat2Mat(rot, data.qpos[3:7])
    rot = rot.reshape(3, 3)
    roll = np.degrees(np.arctan2(rot[2, 1], rot[2, 2]))
    pitch = np.degrees(np.arcsin(-rot[2, 0]))
    drift = float(np.linalg.norm(data.qpos[:2] - start[:2]))
    return {
        "z": float(data.qpos[2]),
        "drift": drift,
        "roll": float(roll),
        "pitch": float(pitch),
        "qvel_max": float(np.abs(data.qvel).max()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", nargs="+", type=Path, help="output directories")
    args = parser.parse_args()
    out_dirs = [Path(p).resolve() for p in args.out] if args.out else list(DEFAULT_OUT)

    urdf = parse_urdf()
    mesh_dirs = [copy_meshes(out_dir, urdf) for out_dir in out_dirs]

    spec = build_spec(mesh_dirs[0], urdf)
    add_excludes(spec)
    ctrl = add_actuators(spec, urdf)

    model = spec.compile()
    radius, geometry = wheel_radius_and_axles(model)
    qpos = home_qpos(model, radius, geometry["axles"])
    spec.add_key(name="home", qpos=qpos, ctrl=ctrl)

    xml_paths = [out_dir / XML_NAME for out_dir in out_dirs]
    xml = save(spec, out_dirs, urdf)
    model = validate(xml_paths[0], urdf)
    result = drop_test(xml_paths[0])
    base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    axles = geometry["axles"]

    copies = f", {len(out_dirs)} identical copies" if len(out_dirs) > 1 else ""
    print(f"{XML_NAME}: {len(xml.encode('utf-8'))} bytes{copies}")
    print(
        f"  bodies={model.nbody} joints={model.njnt} actuators={model.nu} meshes={model.nmesh} "
        f"mass={sum(model.body_mass[1:]):.2f} kg base={model.body_mass[base_id]:.2f} kg excludes={model.nexclude}"
    )
    print(
        f"  thigh mass={model.body_mass[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'FR_thigh_Link')]:.2f} kg "
        f"home z={qpos[2]:.4f} m"
    )
    print(
        f"  wheel radius={radius:.6f} m half_width={geometry['half_width']:.6f} m "
        f"wheelbase={max(a[0] for a in axles.values()) - min(a[0] for a in axles.values()):.4f} m "
        f"track={max(a[1] for a in axles.values()) - min(a[1] for a in axles.values()):.4f} m"
    )
    print("  wheel offsets (base frame at stance):")
    for leg in LEGS:
        print(f"    {leg}: ({axles[leg][0]:.4f}, {axles[leg][1]:.4f})")
    print(
        f"  drop test {3.0:.1f} s: z={result['z']:.4f} m drift={result['drift'] * 1000:.2f} mm "
        f"roll={result['roll']:.2f} deg pitch={result['pitch']:.2f} deg |qvel|={result['qvel_max']:.3f}"
    )
    if result["z"] < 0.30 or result["z"] > 0.45 or result["drift"] > 0.03 or max(abs(result["roll"]), abs(result["pitch"])) > 5.0:
        raise SystemExit("drop test failed: robot did not settle on all four wheels")
    return 0


if __name__ == "__main__":
    sys.exit(main())
