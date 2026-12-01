"""Convert one already-retargeted SONIC G1 clip for InstinctLab's AmassMotion.

This is an offline NumPy/stdlib tool; it never opens Isaac Sim. The simulation
must still spawn the requested USD. Its matching URDF is used here only for
joint limits and an independent forward-kinematics check of SONIC's unnamed
joint/body columns. No human-motion retargeting or root-frame conversion occurs.

Example::

    python scripts/sonic_to_instinct.py --out-dir ../data/sonic_walk
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


DEFAULT_SOURCE = Path(
    "/media/renlab/E63A74AE3A747CFD/datasets/zyh/sonic/210531/"
    "walk_forward_confident_002__A001.npz"
)
DEFAULT_URDF = Path(
    "/home/renlab/.codex-zyh/worktrees/omniretarget-path-goal/perceptive_loco/"
    "legged_lab/assets/g1_omniretarget/g1_omniretarget.urdf"
)
DEFAULT_OUT_DIR = Path(__file__).resolve().parents[2] / "data" / "sonic_walk"

# Isaac Lab/PhysX breadth-first order of the SONIC/PARC G1 files. These NPZ
# files do not contain names. FK below verifies this assumption against their
# recorded world-space body states and the exact target URDF.
SONIC_JOINT_NAMES = (
    "left_hip_pitch_joint", "right_hip_pitch_joint", "waist_yaw_joint",
    "left_hip_roll_joint", "right_hip_roll_joint", "waist_roll_joint",
    "left_hip_yaw_joint", "right_hip_yaw_joint", "waist_pitch_joint",
    "left_knee_joint", "right_knee_joint",
    "left_shoulder_pitch_joint", "right_shoulder_pitch_joint",
    "left_ankle_pitch_joint", "right_ankle_pitch_joint",
    "left_shoulder_roll_joint", "right_shoulder_roll_joint",
    "left_ankle_roll_joint", "right_ankle_roll_joint",
    "left_shoulder_yaw_joint", "right_shoulder_yaw_joint",
    "left_elbow_joint", "right_elbow_joint",
    "left_wrist_roll_joint", "right_wrist_roll_joint",
    "left_wrist_pitch_joint", "right_wrist_pitch_joint",
    "left_wrist_yaw_joint", "right_wrist_yaw_joint",
)
SONIC_BODY_NAMES = (
    "pelvis", "left_hip_pitch_link", "right_hip_pitch_link", "waist_yaw_link",
    "left_hip_roll_link", "right_hip_roll_link", "waist_roll_link",
    "left_hip_yaw_link", "right_hip_yaw_link", "torso_link",
    "left_knee_link", "right_knee_link",
    "left_shoulder_pitch_link", "right_shoulder_pitch_link",
    "left_ankle_pitch_link", "right_ankle_pitch_link",
    "left_shoulder_roll_link", "right_shoulder_roll_link",
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_shoulder_yaw_link", "right_shoulder_yaw_link",
    "left_elbow_link", "right_elbow_link",
    "left_wrist_roll_link", "right_wrist_roll_link",
    "left_wrist_pitch_link", "right_wrist_pitch_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
)
SOURCE_TAIL_SHAPES = {
    "joint_pos": (29,), "joint_vel": (29,),
    "body_pos_w": (30, 3), "body_quat_w": (30, 4),
    "body_lin_vel_w": (30, 3), "body_ang_vel_w": (30, 3),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def quat_matrix(quat: np.ndarray) -> np.ndarray:
    """Convert normalized wxyz quaternions to rotation matrices."""
    # Stored float32 quaternions have tiny norm errors. Normalize for the
    # geometric audit so trace/acos does not amplify those into angle errors.
    quat = quat / np.linalg.norm(quat, axis=-1, keepdims=True)
    w, x, y, z = np.moveaxis(quat, -1, 0)
    return np.stack((
        1 - 2 * (y*y + z*z), 2 * (x*y - w*z), 2 * (x*z + w*y),
        2 * (x*y + w*z), 1 - 2 * (x*x + z*z), 2 * (y*z - w*x),
        2 * (x*z - w*y), 2 * (y*z + w*x), 1 - 2 * (x*x + y*y),
    ), axis=-1).reshape(*quat.shape[:-1], 3, 3)


def axis_matrix(axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    angles = np.asarray(angles)
    return (np.eye(3) + np.sin(angles)[..., None, None] * cross
            + (1 - np.cos(angles))[..., None, None] * (cross @ cross))


def load_target_urdf(path: Path) -> tuple[list[dict], dict]:
    tree = ET.parse(path).getroot()
    links = {link.attrib["name"] for link in tree.findall("link")}
    joints = []
    for element in tree.findall("joint"):
        origin, axis, limit = (element.find(k) for k in ("origin", "axis", "limit"))
        xyz = np.fromstring(origin.get("xyz", "0 0 0") if origin is not None else "0 0 0", sep=" ")
        rpy = np.fromstring(origin.get("rpy", "0 0 0") if origin is not None else "0 0 0", sep=" ")
        axis_xyz = np.fromstring(axis.get("xyz", "1 0 0") if axis is not None else "1 0 0", sep=" ")
        if any(v.shape != (3,) or not np.isfinite(v).all() for v in (xyz, rpy, axis_xyz)):
            raise ValueError(f"Malformed origin/axis in URDF joint {element.get('name')}")
        transform = np.eye(4)
        transform[:3, :3] = (
            axis_matrix(np.array([0, 0, 1]), rpy[2])
            @ axis_matrix(np.array([0, 1, 0]), rpy[1])
            @ axis_matrix(np.array([1, 0, 0]), rpy[0])
        )
        transform[:3, 3] = xyz
        kind = element.attrib["type"]
        if kind not in ("fixed", "revolute", "continuous"):
            raise ValueError(f"Unsupported target joint type: {kind}")
        if kind != "fixed" and np.linalg.norm(axis_xyz) < 1e-12:
            raise ValueError(f"Zero axis in URDF joint {element.get('name')}")
        joints.append({
            "name": element.attrib["name"], "type": kind,
            "parent": element.find("parent").attrib["link"],
            "child": element.find("child").attrib["link"],
            "transform": transform, "axis": axis_xyz,
            "lower": float(limit.attrib["lower"]) if kind == "revolute" and limit is not None else None,
            "upper": float(limit.attrib["upper"]) if kind == "revolute" and limit is not None else None,
        })
    names = [j["name"] for j in joints if j["type"] != "fixed"]
    if len(names) != len(set(names)) or set(names) != set(SONIC_JOINT_NAMES):
        raise ValueError(f"Target joint set differs from SONIC: missing={set(SONIC_JOINT_NAMES)-set(names)}, extra={set(names)-set(SONIC_JOINT_NAMES)}")
    roots = links - {j["child"] for j in joints}
    if roots != {"pelvis"}:
        raise ValueError(f"Target must use pelvis root, found {sorted(roots)}")
    if not set(SONIC_BODY_NAMES).issubset(links):
        raise ValueError("Target URDF does not contain all 30 SONIC body names")
    for joint in joints:
        if joint["type"] == "revolute" and (
            joint["lower"] is None or not np.isfinite([joint["lower"], joint["upper"]]).all()
            or joint["lower"] >= joint["upper"]
        ):
            raise ValueError(f"Invalid angle limits for {joint['name']}")
    return joints, {"root_link": "pelvis", "movable_joint_names_urdf_order": names}


def load_source(path: Path) -> tuple[dict[str, np.ndarray], float, dict]:
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in SOURCE_TAIL_SHAPES}
        fps_array = archive["fps"]
        for key, expected in (("joint_names", SONIC_JOINT_NAMES), ("body_names", SONIC_BODY_NAMES)):
            if key in archive and archive[key].tolist() != list(expected):
                raise ValueError(f"Explicit {key} do not match SONIC BFS order")
    if fps_array.size != 1 or not np.isfinite(fps_array).all() or float(fps_array.reshape(-1)[0]) <= 0:
        raise ValueError("Source fps must contain exactly one positive finite value")
    fps = float(fps_array.reshape(-1)[0])
    frames = data["joint_pos"].shape[0]
    for key, tail in SOURCE_TAIL_SHAPES.items():
        if data[key].shape != (frames, *tail):
            raise ValueError(f"Unexpected {key} shape: {data[key].shape}")
        if not np.isfinite(data[key]).all():
            raise ValueError(f"Nonfinite values in source {key}")
    quaternion_error = float(np.max(np.abs(np.linalg.norm(data["body_quat_w"], axis=-1) - 1)))
    if quaternion_error > 1e-4:
        raise ValueError(f"Source quaternions are not normalized: max error {quaternion_error}")
    return data, fps, {
        "finite_all_source_arrays": True, "quaternion_order": "wxyz",
        "maximum_quaternion_norm_error": quaternion_error,
        "source_schema": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in data.items()},
    }


def limit_report(joint_pos: np.ndarray, joints: list[dict]) -> dict:
    report = {}
    for joint in joints:
        if joint["type"] == "fixed":
            continue
        values = joint_pos[:, SONIC_JOINT_NAMES.index(joint["name"])]
        violation = (np.maximum(np.maximum(joint["lower"] - values, values - joint["upper"]), 0)
                     if joint["lower"] is not None else np.zeros_like(values))
        report[joint["name"]] = {
            "minimum_rad": float(values.min()), "maximum_rad": float(values.max()),
            "lower_rad": joint["lower"], "upper_rad": joint["upper"],
            "violating_frames": int(np.sum(violation > 1e-6)),
            "maximum_violation_rad": float(violation.max()),
        }
    return report


def check_fk(data: dict[str, np.ndarray], joints: list[dict], max_position_error: float, max_rotation_error: float) -> dict:
    """Check every selected frame/body; tolerate known minor URDF geometry differences."""
    frames = len(data["joint_pos"])
    transforms = {"pelvis": np.broadcast_to(np.eye(4), (frames, 4, 4)).copy()}
    transforms["pelvis"][:, :3, :3] = quat_matrix(data["body_quat_w"][:, 0].astype(np.float64))
    transforms["pelvis"][:, :3, 3] = data["body_pos_w"][:, 0]
    pending = list(joints)
    while pending:
        remaining = []
        for joint in pending:
            if joint["parent"] not in transforms:
                remaining.append(joint)
                continue
            relative = np.broadcast_to(joint["transform"], (frames, 4, 4)).copy()
            if joint["type"] != "fixed":
                values = data["joint_pos"][:, SONIC_JOINT_NAMES.index(joint["name"])].astype(np.float64)
                relative[:, :3, :3] = relative[:, :3, :3] @ axis_matrix(joint["axis"], values)
            transforms[joint["child"]] = transforms[joint["parent"]] @ relative
        if len(remaining) == len(pending):
            raise ValueError("URDF contains disconnected joints or a cycle")
        pending = remaining
    report = {}
    for index, name in enumerate(SONIC_BODY_NAMES):
        expected = transforms[name]
        position_error = np.linalg.norm(expected[:, :3, 3] - data["body_pos_w"][:, index], axis=-1)
        relative_rotation = expected[:, :3, :3].swapaxes(-1, -2) @ quat_matrix(data["body_quat_w"][:, index].astype(np.float64))
        rotation_error = np.arccos(np.clip((np.trace(relative_rotation, axis1=-2, axis2=-1) - 1) / 2, -1, 1))
        report[name] = {"maximum_position_error_m": float(position_error.max()), "maximum_rotation_error_rad": float(rotation_error.max())}
    max_pos = max(v["maximum_position_error_m"] for v in report.values())
    max_rot = max(v["maximum_rotation_error_rad"] for v in report.values())
    if max_pos > max_position_error or max_rot > max_rotation_error:
        raise ValueError(f"FK disagrees with source body states: position={max_pos:.6g} m, rotation={max_rot:.6g} rad; check column order, quaternion convention and target geometry")
    return {"checked_frames": frames, "checked_bodies_per_frame": 30,
            "maximum_position_error_m": max_pos, "maximum_rotation_error_rad": max_rot,
            "position_tolerance_m": max_position_error, "rotation_tolerance_rad": max_rotation_error,
            "by_body": report}


def convert(source_npz: Path, target_urdf: Path, out_dir: Path, start_sec: float = 4.0, end_sec: float = 10.0,
            max_fk_position_error_m: float = 0.03, max_fk_rotation_error_rad: float = 0.001) -> dict:
    source_npz, target_urdf, out_dir = (Path(p).resolve() for p in (source_npz, target_urdf, out_dir))
    data, fps, checks = load_source(source_npz)
    joints, target_info = load_target_urdf(target_urdf)
    if not np.isfinite([start_sec, end_sec, max_fk_position_error_m, max_fk_rotation_error_rad]).all():
        raise ValueError("Trim times and FK tolerances must be finite")
    if max_fk_position_error_m <= 0 or max_fk_rotation_error_rad <= 0:
        raise ValueError("FK tolerances must be positive")
    first, last = int(round(start_sec * fps)), int(round(end_sec * fps))
    if start_sec < 0 or end_sec <= start_sec or last > len(data["joint_pos"]) or last - first < 11:
        raise ValueError(f"Invalid segment [{first}:{last}] for {len(data['joint_pos'])} frames; need at least 11 frames")
    checks["joint_limits_full_source"] = limit_report(data["joint_pos"], joints)
    selected = {key: value[first:last] for key, value in data.items()}
    checks["joint_limits_selected"] = limit_report(selected["joint_pos"], joints)
    violations = {name: item for name, item in checks["joint_limits_selected"].items() if item["violating_frames"]}
    if violations:
        raise ValueError(f"Selected motion exceeds target joint angle limits: {violations}")
    checks["forward_kinematics"] = check_fk(selected, joints, max_fk_position_error_m, max_fk_rotation_error_rad)
    root_quat = selected["body_quat_w"][:, 0].copy()
    # A quaternion and its negative encode the same pose. Preserve a continuous
    # representative to avoid derivative/interpolation spikes on other clips.
    sign_flips = 0
    for frame in range(1, len(root_quat)):
        if np.dot(root_quat[frame - 1], root_quat[frame]) < 0:
            root_quat[frame] *= -1
            sign_flips += 1
    output = {
        "joint_names": np.asarray(SONIC_JOINT_NAMES),
        "joint_pos": selected["joint_pos"].astype(np.float32),
        "base_pos_w": selected["body_pos_w"][:, 0].astype(np.float32),
        "base_quat_w": root_quat.astype(np.float32),
        "framerate": np.asarray(fps, dtype=np.float64),
    }
    motion_path = out_dir / "sonic_walk_retargeted.npz"
    if motion_path in (source_npz, target_urdf):
        raise ValueError("Output path must not overwrite source inputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(motion_path, **output)
    selection_path = out_dir / "single_motion.yaml"
    selection_path.write_text('selected_files:\n  - sonic_walk_retargeted.npz\nmotion_weights:\n  - 1.0\n', encoding="utf-8")
    checks["root_quaternion_sign_flips_corrected"] = sign_flips
    checks["root_xy_displacement_m"] = float(np.linalg.norm(output["base_pos_w"][-1, :2] - output["base_pos_w"][0, :2]))
    speed = np.linalg.norm(selected["body_lin_vel_w"][:, 0, :2], axis=-1)
    checks["horizontal_speed_min_median_max_m_s"] = [float(v) for v in (speed.min(), np.median(speed), speed.max())]
    manifest = {
        "schema_version": 1,
        "converter": str(Path(__file__).resolve()), "converter_sha256": sha256(Path(__file__).resolve()),
        "source": {"path": str(source_npz), "sha256": sha256(source_npz), "fps": fps, "frames": len(data["joint_pos"]),
                   "joint_order": list(SONIC_JOINT_NAMES), "body_order": list(SONIC_BODY_NAMES),
                   "units": {"position": "m", "joint_position": "rad", "linear_velocity": "m/s", "angular_velocity": "rad/s"}},
        "target": {"urdf_path": str(target_urdf), "urdf_sha256": sha256(target_urdf), **target_info,
                   "note": "URDF is for FK and limits only; training must spawn the separately configured user USD."},
        "segment": {"requested_start_sec": start_sec, "requested_end_sec": end_sec,
                    "start_frame_inclusive": first, "end_frame_exclusive": last, "frames": last - first,
                    "start_sec": first / fps, "end_sec_exclusive": last / fps,
                    "nominal_duration_sec": (last - first) / fps, "sample_time_span_sec": (last - first - 1) / fps},
        "output": {"path": str(motion_path), "sha256": sha256(motion_path), "selection_yaml": str(selection_path),
                   "selection_yaml_sha256": sha256(selection_path),
                   "schema": {key: {"shape": list(value.shape), "dtype": str(value.dtype)} for key, value in output.items()},
                   "root_link": "pelvis", "quaternion_order": "wxyz", "framerate": fps,
                   "loader": "AmassMotion._read_retargetted_motion_file",
                   "velocity_policy": "AmassMotion estimates velocities from poses with frontward differences; source velocities are not copied.",
                   "recommended_motion_interpolate_func": None},
        "checks": checks,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source-npz", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--target-urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--start-sec", type=float, default=4.0)
    parser.add_argument("--end-sec", type=float, default=10.0)
    parser.add_argument("--max-fk-position-error-m", type=float, default=0.03)
    parser.add_argument("--max-fk-rotation-error-rad", type=float, default=0.001)
    args = parser.parse_args()
    try:
        manifest = convert(**vars(args))
    except (ValueError, KeyError, OSError, ET.ParseError) as error:
        parser.exit(1, f"SONIC conversion failed: {error}\n")
    print(json.dumps({"output": manifest["output"]["path"], "frames": manifest["segment"]["frames"],
                      "framerate": manifest["output"]["framerate"], "checks": "passed"}))


if __name__ == "__main__":
    main()
