"""Parkour AMP with the specified pelvis-root USD and one Sonic walking clip."""

import copy
import os
from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.envs import ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm, SceneEntityCfg
from isaaclab.utils import configclass

from instinctlab.assets.unitree_g1 import G1_29DOF_LINKS
from instinctlab.assets.unitree_g1_omniretarget import (
    G1_OMNIRETARGET_ACTION_SCALE,
    G1_OMNIRETARGET_CFG,
    G1_OMNIRETARGET_MIRROR_INDICES,
    G1_OMNIRETARGET_MIRROR_SIGNS,
    G1_OMNIRETARGET_URDF_PATH,
    validate_omniretarget_layout,
)
from instinctlab.motion_reference import MotionReferenceManagerCfg
from instinctlab.motion_reference.motion_files.amass_motion_cfg import AmassMotionCfg
from instinctlab.sensors import get_link_prim_targets
import instinctlab.tasks.parkour.mdp as mdp
from instinctlab.tasks.parkour.config.parkour_env_cfg import ParkourEnvCfg, ROUGH_TERRAINS_CFG


SONIC_DATA_ROOT = Path(
    os.environ.get("INSTINCT_SONIC_DATA_ROOT", str(Path(__file__).resolve().parents[8] / "data/sonic_walk"))
).expanduser().resolve()
SONIC_SELECTION = SONIC_DATA_ROOT / "single_motion.yaml"


@configclass
class SonicWalkMotionCfg(AmassMotionCfg):
    path = str(SONIC_DATA_ROOT)
    retargetting_func = None
    filtered_motion_selection_filepath = str(SONIC_SELECTION)
    motion_start_from_middle_range = [0.0, 0.9]
    motion_start_height_offset = 0.0
    ensure_link_below_zero_ground = False
    buffer_device = "output_device"
    # Conversion already resamples to the environment's 50 Hz reference rate.
    motion_interpolate_func = None
    velocity_estimation_method = "frontward"


OMNIRETARGET_MOTION_REFERENCE_CFG = MotionReferenceManagerCfg(
    prim_path="{ENV_REGEX_NS}/Robot/pelvis",
    robot_model_path=str(G1_OMNIRETARGET_URDF_PATH),
    reference_prim_path="/World/envs/env_.*/RobotReference/pelvis",
    symmetric_augmentation_link_mapping=[0, 1, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12],
    symmetric_augmentation_joint_mapping=G1_OMNIRETARGET_MIRROR_INDICES,
    symmetric_augmentation_joint_reverse_buf=G1_OMNIRETARGET_MIRROR_SIGNS,
    frame_interval_s=0.02,
    update_period=0.02,
    num_frames=10,
    motion_buffers={"sonic_walk": SonicWalkMotionCfg()},
    link_of_interests=[
        "pelvis", "torso_link",
        "left_shoulder_roll_link", "right_shoulder_roll_link",
        "left_elbow_link", "right_elbow_link",
        "left_wrist_yaw_link", "right_wrist_yaw_link",
        "left_hip_roll_link", "right_hip_roll_link",
        "left_knee_link", "right_knee_link",
        "left_ankle_roll_link", "right_ankle_roll_link",
    ],
    # Each process needs this same single reference clip.
    mp_split_method="None",
)


@configclass
class G1OmniParkourEnvCfg(ParkourEnvCfg):
    """The complete rough-terrain task; retains depth observations and AMP."""

    def __post_init__(self):
        super().__post_init__()
        if not SONIC_SELECTION.is_file():
            raise FileNotFoundError(f"Convert the Sonic walking reference first: {SONIC_SELECTION}")
        self.scene.robot = G1_OMNIRETARGET_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.terrain.terrain_generator = copy.deepcopy(ROUGH_TERRAINS_CFG)
        self.scene.terrain.visual_material = sim_utils.PreviewSurfaceCfg(
            diffuse_color=(0.45, 0.45, 0.45), roughness=1.0
        )
        self.scene.sky_light.spawn.texture_file = None
        self.viewer = ViewerCfg(
            eye=[3.0, 3.0, 1.8], lookat=[0.0, 0.0, 0.4],
            origin_type="asset_root", asset_name="robot", env_index=0,
        )
        self.scene.camera.mesh_prim_paths.extend(get_link_prim_targets(G1_29DOF_LINKS))
        self.scene.motion_reference = copy.deepcopy(OMNIRETARGET_MOTION_REFERENCE_CFG)
        self.actions.joint_pos.scale = dict(G1_OMNIRETARGET_ACTION_SCALE)
        # The requested USD has a 35.4 mm sole; it does not have the original task's shoes.
        self.rewards.rewards.feet_at_plane.params["height_offset"] = 0.0354
        # Preserve the original torso/pelvis orientation penalties after changing the root.
        self.rewards.rewards.flat_orientation_l2.func = mdp.link_orientation
        self.rewards.rewards.flat_orientation_l2.params = {
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link")
        }
        # Retain the original allowable drop from the nominal starting root height.
        self.terminations.root_height.params["minimum_height"] = 0.4
        self.events.validate_omniretarget_layout = EventTerm(func=validate_omniretarget_layout, mode="startup")


@configclass
class G1OmniParkourEnvCfg_PLAY(G1OmniParkourEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 10
        self.scene.env_spacing = 2.5
        self.episode_length_s = 10
        self.viewer = ViewerCfg(
            eye=[4.0, 0.75, 1.0], lookat=[0.0, 0.75, 0.0], origin_type="asset_root", asset_name="robot"
        )
        self.scene.terrain.terrain_generator.num_rows = 4
        self.scene.terrain.terrain_generator.num_cols = 10
        for terrain in self.scene.terrain.terrain_generator.sub_terrains.values():
            terrain.wall_prob = [0.0, 0.0, 0.0, 0.0]
        self.terminations.root_height = None
        self.scene.leg_volume_points.debug_vis = True
        self.commands.base_velocity.debug_vis = True
        self.events.physics_material = None
        self.events.reset_robot_joints.params = {"position_range": (0.0, 0.0), "velocity_range": (0.0, 0.0)}


@configclass
class G1OmniParkourFlatEnvCfg(G1OmniParkourEnvCfg):
    """Flat-ground AMP training with target patches and no terrain curriculum."""

    def __post_init__(self):
        super().__post_init__()
        # Keep generated target patches required by PoseVelocityCommand.
        generator = self.scene.terrain.terrain_generator
        flat = copy.deepcopy(generator.sub_terrains["perlin_rough"])
        flat.proportion = 1.0
        flat.noise_scale = 0.0
        flat.border_width = 0.0
        flat.wall_prob = [0.0, 0.0, 0.0, 0.0]
        flat.wall_height = 0.0
        flat.wall_thickness = 0.0
        generator.sub_terrains = {"perlin_rough": flat}
        # A single row makes every terrain level exactly zero, including resets.
        generator.num_rows = 1
        generator.num_cols = 2
        generator.curriculum = False
        generator.difficulty_range = (0.0, 0.0)
        # This border extends the same z=0 surface; its thickness is below ground.
        # Keep the extra flat area so the existing 2 m bounds termination does not
        # cut off target patches near the edge of the 8 m terrain tiles.
        generator.border_width = 3.0
        generator.border_height = 1.0
        self.scene.terrain.max_init_terrain_level = 0
        self.curriculum.terrain_levels = None
        self.commands.base_velocity.velocity_ranges = {
            "perlin_rough": self.commands.base_velocity.velocity_ranges["perlin_rough"]
        }
        self.commands.base_velocity.random_velocity_terrain = None
