"""The user's pelvis-root OmniRetarget G1 USD and its source motor settings."""

from collections import defaultdict, deque
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from pxr import PhysxSchema, UsdPhysics


G1_OMNIRETARGET_USD_PATH = Path(
    os.environ.get(
        "INSTINCT_G1_OMNIRETARGET_USD",
        "/home/renlab/.codex-zyh/worktrees/omniretarget-path-goal/perceptive_loco/"
        "legged_lab/assets/g1_omniretarget/g1_omniretarget.usd",
    )
).expanduser().resolve()
G1_OMNIRETARGET_URDF_PATH = G1_OMNIRETARGET_USD_PATH.with_suffix(".urdf")

# The source convex collision meshes interpenetrate across these two non-adjacent
# links. Keep all other self-collisions, including contacts with the environment.
G1_OMNIRETARGET_FILTERED_BODY_PAIRS = (
    ("left_knee_link", "left_ankle_roll_link"),
    ("right_knee_link", "right_ankle_roll_link"),
)


def _filter_omniretarget_knee_foot_collisions(robot_prim):
    """Author only the two diagnosed exclusions in the spawned stage, never the USD."""
    stage = robot_prim.GetStage()
    root_path = robot_prim.GetPath()
    for first, second in G1_OMNIRETARGET_FILTERED_BODY_PAIRS:
        paths = (root_path.AppendChild(first), root_path.AppendChild(second))
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid() or not prim.HasAPI(UsdPhysics.RigidBodyAPI):
                raise RuntimeError(f"Missing OmniRetarget collision-filter rigid body: {path}")
        # A pair is symmetric in PhysX; author both directions explicitly so its
        # intent can also be audited on either body. AddTarget preserves any
        # filters already supplied by the source USD.
        for source, target in (paths, paths[::-1]):
            UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(source)).CreateFilteredPairsRel().AddTarget(target)


@sim_utils.clone
def spawn_omniretarget_from_usd(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Apply the source USD settings and exclusions before Isaac Lab clones it.

    The outer ``clone`` decorator must own cloning: applying filters after the
    normal decorated spawner returns would miss independently copied robots.
    USD remaps the internal relationship targets when copying/inheriting the
    prototype, keeping each knee paired with the foot in its own environment.
    """
    # Isaac Lab's public USD spawner uses functools.wraps. Its undecorated body
    # applies the normal USD overrides without starting a second clone pass.
    prim = sim_utils.spawn_from_usd.__wrapped__(
        prim_path, cfg, translation=translation, orientation=orientation, **kwargs
    )
    _filter_omniretarget_knee_foot_collisions(prim)
    return prim


def _validate_omniretarget_collision_filters(robot_prim):
    """Check composed targets and the self-collision flag after environment cloning."""
    stage = robot_prim.GetStage()
    root_path = robot_prim.GetPath()
    for first, second in G1_OMNIRETARGET_FILTERED_BODY_PAIRS:
        paths = (root_path.AppendChild(first), root_path.AppendChild(second))
        for source, target in (paths, paths[::-1]):
            prim = stage.GetPrimAtPath(source)
            targets = UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()
            if target not in targets:
                raise RuntimeError(
                    f"OmniRetarget collision filter missing or not remapped within its environment: "
                    f"{source} must filter {target}; got {targets}"
                )
    # Normal training has the articulation API on pelvis. The root-fixing
    # diagnostic moves it onto the robot Xform, so accept that placement too.
    roots = [
        prim for prim in (robot_prim, robot_prim.GetChild("pelvis"))
        if prim.IsValid() and prim.HasAPI(UsdPhysics.ArticulationRootAPI)
    ]
    if len(roots) != 1:
        raise RuntimeError(f"Expected one OmniRetarget articulation root at {root_path}, got {roots}")
    if PhysxSchema.PhysxArticulationAPI(roots[0]).GetEnabledSelfCollisionsAttr().Get() is not True:
        raise RuntimeError(f"OmniRetarget self-collisions must remain enabled: {roots[0].GetPath()}")


def _read_source_layout():
    """Read limits and breadth-first DOF order from the matching source URDF."""
    if not G1_OMNIRETARGET_USD_PATH.is_file() or not G1_OMNIRETARGET_URDF_PATH.is_file():
        raise FileNotFoundError(
            "OmniRetarget requires the specified USD and its matching, adjacent URDF: "
            f"{G1_OMNIRETARGET_USD_PATH}, {G1_OMNIRETARGET_URDF_PATH}"
        )
    robot = ET.parse(G1_OMNIRETARGET_URDF_PATH).getroot()
    joints_by_parent = defaultdict(list)
    child_links = set()
    for joint in robot.findall("joint"):
        joints_by_parent[joint.find("parent").get("link")].append(joint)
        child_links.add(joint.find("child").get("link"))
    roots = {link.get("name") for link in robot.findall("link")} - child_links
    if roots != {"pelvis"}:
        raise ValueError(f"Expected a pelvis-root OmniRetarget model, got {roots}")
    queue = deque(["pelvis"])
    names, limits, signs = [], {}, []
    while queue:
        for joint in joints_by_parent[queue.popleft()]:
            queue.append(joint.find("child").get("link"))
            if joint.get("type") == "fixed":
                continue
            if joint.get("type") != "revolute":
                raise ValueError(f"Unsupported source joint: {joint.attrib}")
            name = joint.get("name")
            names.append(name)
            limits[name] = {key: float(value) for key, value in joint.find("limit").attrib.items()}
            axis = tuple(float(value) for value in joint.find("axis").get("xyz").split())
            # Reflection about the sagittal plane negates X/Z rotation axes.
            if axis not in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
                raise ValueError(f"Review the mirror transform for {name}: {axis}")
            signs.append(1 if axis[1] else -1)
    if len(names) != 29 or len(set(names)) != 29:
        raise ValueError(f"Expected 29 unique actuated joints, got {names}")
    return names, limits, signs


G1_OMNIRETARGET_JOINT_NAMES, G1_OMNIRETARGET_LIMITS, G1_OMNIRETARGET_MIRROR_SIGNS = _read_source_layout()
G1_OMNIRETARGET_MIRROR_INDICES = [
    G1_OMNIRETARGET_JOINT_NAMES.index(
        name.replace("left_", "right_", 1)
        if name.startswith("left_")
        else name.replace("right_", "left_", 1) if name.startswith("right_") else name
    )
    for name in G1_OMNIRETARGET_JOINT_NAMES
]

ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925


def _actuator(names, stiffness, damping, armature):
    return ImplicitActuatorCfg(
        joint_names_expr=names,
        effort_limit_sim={name: G1_OMNIRETARGET_LIMITS[name]["effort"] for name in names},
        velocity_limit_sim={name: G1_OMNIRETARGET_LIMITS[name]["velocity"] for name in names},
        stiffness=stiffness,
        damping=damping,
        armature=armature,
    )


_legs = [name for name in G1_OMNIRETARGET_JOINT_NAMES if "_hip_" in name or "_knee_" in name or "waist_" in name]
_feet = [name for name in G1_OMNIRETARGET_JOINT_NAMES if "_ankle_" in name]
_shoulders = [name for name in G1_OMNIRETARGET_JOINT_NAMES if "_shoulder_pitch_" in name or "_shoulder_roll_" in name]
_arms = [name for name in G1_OMNIRETARGET_JOINT_NAMES if "_shoulder_yaw_" in name or "_elbow_" in name]
_wrists = [name for name in G1_OMNIRETARGET_JOINT_NAMES if "_wrist_" in name]
_leg_stiffness = {name: 150.0 if "hip_yaw" in name or "hip_roll" in name else 200.0 for name in _legs}
_leg_armature = {
    name: (
        ARMATURE_7520_22 if "hip_roll" in name or "knee" in name
        else ARMATURE_5020 if "waist_roll" in name or "waist_pitch" in name
        else ARMATURE_7520_14
    )
    for name in _legs
}
G1_OMNIRETARGET_ACTUATORS = {
    "legs": _actuator(_legs, _leg_stiffness, 5.0, _leg_armature),
    "feet": _actuator(_feet, 20.0, 2.0, ARMATURE_5020),
    "shoulders": _actuator(_shoulders, 100.0, 2.0, ARMATURE_5020),
    "arms": _actuator(_arms, 50.0, 2.0, ARMATURE_5020),
    "wrists": _actuator(_wrists, 40.0, 2.0, ARMATURE_5020),
}
G1_OMNIRETARGET_ACTION_SCALE = {}
for _motor in G1_OMNIRETARGET_ACTUATORS.values():
    for _name in _motor.joint_names_expr:
        _kp = _motor.stiffness[_name] if isinstance(_motor.stiffness, dict) else _motor.stiffness
        G1_OMNIRETARGET_ACTION_SCALE[_name] = 0.25 * G1_OMNIRETARGET_LIMITS[_name]["effort"] / _kp
if set(G1_OMNIRETARGET_ACTION_SCALE) != set(G1_OMNIRETARGET_JOINT_NAMES):
    raise ValueError("Every source joint must have exactly one motor and action scale")

G1_OMNIRETARGET_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        func=spawn_omniretarget_from_usd,
        usd_path=str(G1_OMNIRETARGET_USD_PATH),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.80),
        joint_pos={
            ".*_hip_pitch_joint": -0.20,
            ".*_knee_joint": 0.42,
            ".*_ankle_pitch_joint": -0.23,
            ".*_elbow_joint": 0.87,
            "left_shoulder_roll_joint": 0.18,
            "left_shoulder_pitch_joint": 0.35,
            "right_shoulder_roll_joint": -0.18,
            "right_shoulder_pitch_joint": 0.35,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=1.0,
    actuators=G1_OMNIRETARGET_ACTUATORS,
)


def validate_omniretarget_layout(env, env_ids=None):
    """Fail before training if simulation and reference/mirror indexing diverge."""
    robot = env.scene["robot"]
    actual = list(robot.joint_names)
    if actual != G1_OMNIRETARGET_JOINT_NAMES:
        raise RuntimeError(
            "OmniRetarget PhysX joint order differs from the source pelvis BFS; "
            "rebuild the reference and symmetry maps before training. "
            f"Expected {G1_OMNIRETARGET_JOINT_NAMES}, got {actual}"
        )
    if robot.body_names[0] != "pelvis":
        raise RuntimeError(f"Expected pelvis root, got {robot.body_names[0]}")
    robot_prims = sim_utils.find_matching_prims(robot.cfg.prim_path)
    if len(robot_prims) != env.num_envs:
        raise RuntimeError(f"Expected {env.num_envs} OmniRetarget robot prims, got {len(robot_prims)}")
    for robot_prim in robot_prims:
        _validate_omniretarget_collision_filters(robot_prim)
    print(
        f"[OmniRetarget] Validated pelvis root, {len(actual)} DOFs, symmetry/action maps and "
        f"two knee/foot exclusions with self-collisions enabled in all {len(robot_prims)} environments"
    )
