"""The portable robot and runtime drives of the accepted Contact9 capture.

The USD preserves the capture's fixed joints, masses, inertias and 49 robot
collision shapes.  It is referenced directly, never reimported or merged.  The
implicit actuator below restores the measured SI drives, which are not the
zero-valued importer drive opinions authored in the USD.

The scene must bind ``G1_CONTACT9_CAPTURE_MATERIAL_CFG`` to both the robot and
terrain with a stronger-than-descendants physics binding.  Shape contact
offsets keep the captured USD's automatic/default opinions; the snapshot's
runtime shape array must not be assigned in an assumed USD traversal order.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import yaml

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from pxr import PhysxSchema, Usd, UsdPhysics


_PROJECT_ROOT = Path(__file__).resolve().parents[6]
G1_CONTACT9_CAPTURE_SNAPSHOT_PATH = Path(
    os.environ.get(
        "INSTINCT_CONTACT9_CAPTURE_SNAPSHOT",
        str(
            _PROJECT_ROOT
            / "datasets/isaac_contact9/2026-12-01_11-15-24_model30000_contact9_env_snapshot_v2"
        ),
    )
).expanduser().resolve()


def _read_report(relative_path: str):
    path = G1_CONTACT9_CAPTURE_SNAPSHOT_PATH / relative_path
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


_ASSET_REPORT = _read_report("assets/asset_snapshot_report.json")
_JOINT_REPORT = _read_report("physics/joint_physics.json")
_BODY_REPORT = _read_report("physics/body_physics.json")
_COLLISION_REPORT = _read_report("physics/collision_physics.json")
G1_CONTACT9_CAPTURE_USD_PATH = (
    G1_CONTACT9_CAPTURE_SNAPSHOT_PATH / "assets" / _ASSET_REPORT["portable_root_usd"]
).resolve()
G1_CONTACT9_CAPTURE_URDF_PATH = G1_CONTACT9_CAPTURE_SNAPSHOT_PATH / "assets/urdf/portable_prepared.urdf"
if not G1_CONTACT9_CAPTURE_USD_PATH.is_file():
    raise FileNotFoundError(f"Contact9 portable robot USD is missing: {G1_CONTACT9_CAPTURE_USD_PATH}")
if _JOINT_REPORT["joint_count"] != 29 or _BODY_REPORT["body_count"] != 48:
    raise ValueError("Contact9 snapshot must preserve its 29 movable joints and 48 rigid bodies")
if _COLLISION_REPORT["collision_count"] != 50:
    raise ValueError("Contact9 snapshot must contain 49 robot colliders plus its Terrain collider")

G1_CONTACT9_CAPTURE_JOINT_NAMES = list(_JOINT_REPORT["physx_joint_order"])
G1_CONTACT9_CAPTURE_SOURCE_JOINT_NAMES = list(_JOINT_REPORT["joint_order"])
G1_CONTACT9_CAPTURE_BODY_NAMES = list(_BODY_REPORT["body_order"])
G1_CONTACT9_CAPTURE_RUNTIME_JOINTS = {row["name"]: row["runtime"] for row in _JOINT_REPORT["joints"]}
G1_CONTACT9_CAPTURE_FILTERED_BODY_PAIRS = (
    ("left_ankle_roll_link", "left_knee_link"),
    ("right_ankle_roll_link", "right_knee_link"),
)
G1_CONTACT9_CAPTURE_CONTACT_BODY_NAMES = (
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_knee_link", "right_knee_link",
    "left_elbow_link", "right_elbow_link", "pelvis",
)
if len(set(G1_CONTACT9_CAPTURE_JOINT_NAMES)) != 29:
    raise ValueError("Contact9 PhysX joint names are not unique")
if set(G1_CONTACT9_CAPTURE_JOINT_NAMES) != set(G1_CONTACT9_CAPTURE_RUNTIME_JOINTS):
    raise ValueError("Contact9 PhysX joints and named runtime parameter report disagree")


def _runtime_values(key: str):
    return {name: G1_CONTACT9_CAPTURE_RUNTIME_JOINTS[name][key] for name in G1_CONTACT9_CAPTURE_JOINT_NAMES}


_SOURCE_CONFIG_PATH = G1_CONTACT9_CAPTURE_SNAPSHOT_PATH / "assets/source_config/env.yaml"
with _SOURCE_CONFIG_PATH.open(encoding="utf-8") as _stream:
    _source_config = yaml.safe_load(_stream)
_pose_patterns = _source_config["scene"]["entities"]["robot"]["init_state"]["joint_pos"]
G1_CONTACT9_CAPTURE_DEFAULT_JOINT_POS = {
    name: float(next((value for pattern, value in _pose_patterns.items() if re.fullmatch(pattern, name)), 0.0))
    for name in G1_CONTACT9_CAPTURE_JOINT_NAMES
}

# Preserve the present AMP task's position-action convention.  The historical
# tracking actor used 0.25 rad/action for every joint, only for replay diagnostics.
G1_CONTACT9_CAPTURE_ACTION_SCALE = {
    name: 0.25 * values["effort_limit_Nm"] / values["stiffness_Nm_per_rad"]
    for name, values in G1_CONTACT9_CAPTURE_RUNTIME_JOINTS.items()
}
G1_CONTACT9_CAPTURE_TRACKER_ACTION_SCALE = 0.25

G1_CONTACT9_CAPTURE_MIRROR_INDICES = [
    G1_CONTACT9_CAPTURE_JOINT_NAMES.index(
        name.replace("left_", "right_", 1) if name.startswith("left_")
        else name.replace("right_", "left_", 1) if name.startswith("right_")
        else name
    )
    for name in G1_CONTACT9_CAPTURE_JOINT_NAMES
]
_urdf_joints = {joint.attrib["name"]: joint for joint in ET.parse(G1_CONTACT9_CAPTURE_URDF_PATH).getroot().findall("joint")}
G1_CONTACT9_CAPTURE_MIRROR_SIGNS = []
for _name in G1_CONTACT9_CAPTURE_JOINT_NAMES:
    _axis = tuple(float(value) for value in _urdf_joints[_name].find("axis").get("xyz").split())
    if sum(abs(value) > 1e-8 for value in _axis) != 1:
        raise ValueError(f"Contact9 mirror axis requires explicit review: {_name}: {_axis}")
    G1_CONTACT9_CAPTURE_MIRROR_SIGNS.append(1 if abs(_axis[1]) > 1e-8 else -1)


@sim_utils.clone
def spawn_contact9_capture_from_usd(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Add the two capture exclusions before cloning the referenced robot."""
    prim = sim_utils.spawn_from_usd.__wrapped__(
        prim_path, cfg, translation=translation, orientation=orientation, **kwargs
    )
    stage = prim.GetStage()
    for first, second in G1_CONTACT9_CAPTURE_FILTERED_BODY_PAIRS:
        first_path = prim.GetPath().AppendChild(first)
        second_path = prim.GetPath().AppendChild(second)
        for path in (first_path, second_path):
            body = stage.GetPrimAtPath(path)
            if not body.IsValid() or not body.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f"Contact9 capture rigid body missing: {path}")
        # The source authored one directed relationship per unordered pair.
        UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(first_path)).CreateFilteredPairsRel().AddTarget(second_path)
    return prim


G1_CONTACT9_CAPTURE_MATERIAL_CFG = sim_utils.RigidBodyMaterialCfg(
    static_friction=1.0, dynamic_friction=1.0, restitution=0.0,
    friction_combine_mode="average", restitution_combine_mode="average",
)

G1_CONTACT9_CAPTURE_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        func=spawn_contact9_capture_from_usd,
        usd_path=str(G1_CONTACT9_CAPTURE_USD_PATH),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=1000.0, max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8, solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.8),
        joint_pos=G1_CONTACT9_CAPTURE_DEFAULT_JOINT_POS,
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators={
        "capture_source_pd": ImplicitActuatorCfg(
            joint_names_expr=G1_CONTACT9_CAPTURE_JOINT_NAMES,
            stiffness=_runtime_values("stiffness_Nm_per_rad"),
            damping=_runtime_values("damping_Nm_per_radps"),
            armature=_runtime_values("armature_kg_m2"),
            effort_limit_sim=_runtime_values("effort_limit_Nm"),
            velocity_limit_sim=_runtime_values("velocity_limit_radps"),
        ),
    },
)

G1_CONTACT9_CAPTURE_METADATA = {
    "snapshot": str(G1_CONTACT9_CAPTURE_SNAPSHOT_PATH),
    "portable_robot_usd": str(G1_CONTACT9_CAPTURE_USD_PATH),
    "expected_dofs": 29,
    "expected_rigid_bodies": 48,
    "expected_robot_collision_shapes": 49,
    "expected_total_mass_kg": _BODY_REPORT["total_mass_kg"],
    "merge_fixed_joints": False,
    "asset_import": "reference existing portable robot USD; no URDF conversion or fixed-joint merging",
    "position_limits": "preserved in portable USD; verify against runtime report in radians",
    "shape_offsets": "preserve USD automatic/default opinions; verify runtime getters without assuming USD traversal order",
    "material": "scene must strongly bind mu_static=mu_dynamic=1, restitution=0, average combine to robot and Terrain",
    "amp_position_action_scale": "0.25 * effort_limit_Nm / stiffness_Nm_per_rad, by joint name",
    "recorded_tracker_position_action_scale_rad": G1_CONTACT9_CAPTURE_TRACKER_ACTION_SCALE,
}


def validate_contact9_capture_layout(env, env_ids=None):
    """Fail startup if the capture articulation or clone-local filters differ.

    This is a structural check.  Physics acceptance must additionally read back
    materials, shape offsets, masses/inertias, named limits and runtime drives.
    """
    robot = env.scene["robot"]
    if list(robot.joint_names) != G1_CONTACT9_CAPTURE_JOINT_NAMES:
        raise RuntimeError("Contact9 PhysX joint order changed; rebuild named observation/action/mirror mappings")
    if list(robot.body_names) != G1_CONTACT9_CAPTURE_BODY_NAMES:
        raise RuntimeError("Contact9 rigid-body order/count changed; fixed-joint capture asset must be preserved")
    robot_prims = sim_utils.find_matching_prims(robot.cfg.prim_path)
    for root in robot_prims:
        stage = root.GetStage()
        for first, second in G1_CONTACT9_CAPTURE_FILTERED_BODY_PAIRS:
            source = stage.GetPrimAtPath(root.GetPath().AppendChild(first))
            target = root.GetPath().AppendChild(second)
            if target not in UsdPhysics.FilteredPairsAPI(source).GetFilteredPairsRel().GetTargets():
                raise RuntimeError(f"Contact9 collision exclusion missing or escaped its clone: {source.GetPath()} -> {target}")
        roots = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
        if len(roots) != 1 or PhysxSchema.PhysxArticulationAPI(roots[0]).GetEnabledSelfCollisionsAttr().Get() is not True:
            raise RuntimeError(f"Contact9 must preserve one self-colliding articulation: {root.GetPath()}")
        colliders = [
            p for p in Usd.PrimRange(root, Usd.TraverseInstanceProxies())
            if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()
        ]
        if len(colliders) != 49:
            raise RuntimeError(f"Contact9 must preserve 49 enabled robot collision shapes; got {len(colliders)}")
