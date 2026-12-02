"""Independent capture-model AMP and motion-only box traversal experiments."""
import copy
import os
from pathlib import Path
import re

import isaaclab.sim as sim_utils
from isaaclab.envs import ViewerCfg
from isaaclab.managers import EventTermCfg as EventTerm, ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm, RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg, TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from pxr import Usd, UsdGeom

from instinctlab.assets.unitree_g1_contact9_capture import (
    G1_CONTACT9_CAPTURE_ACTION_SCALE, G1_CONTACT9_CAPTURE_BODY_NAMES,
    G1_CONTACT9_CAPTURE_CFG, G1_CONTACT9_CAPTURE_MATERIAL_CFG,
    G1_CONTACT9_CAPTURE_USD_PATH, validate_contact9_capture_layout,
)
from instinctlab.envs.contact9_amp_env import contact9_amp_policy, contact9_amp_reference
from instinctlab.sensors import get_link_prim_targets
from instinctlab.tasks.parkour.mdp import contact9 as task_mdp
from instinctlab.tasks.parkour.config.parkour_env_cfg import ParkourEnvCfg


CONTACT9_DATASET = str(Path(os.environ.get(
    "INSTINCT_CONTACT9_DATASET", str(Path(__file__).resolve().parents[9] / "datasets/isaac_contact9/2026-12-01_11-15-24_model30000_contact9")
)).expanduser().resolve())


@configclass
class Contact9PolicyAmpObs(ObsGroup):
    features = ObsTerm(func=contact9_amp_policy)
    concatenate_terms = True
    enable_corruption = False


@configclass
class Contact9ReferenceAmpObs(ObsGroup):
    features = ObsTerm(func=contact9_amp_reference)
    concatenate_terms = True
    enable_corruption = False


@configclass
class G1Contact9AmpEnvCfg(ParkourEnvCfg):
    contact9_dataset_path: str = CONTACT9_DATASET
    contact9_include_wrench: bool = True
    contact9_history_length: int = 10
    contact9_first_frame_probability: float = .3
    contact9_rsi_min_remaining_s: float = 1.0
    contact9_terrain_prim_path: str = "/World/ground/terrain"
    contact9_terrain_filter_pattern: str = "/World/ground/terrain/mesh"
    contact9_tile_size: float = 6.0

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 25.
        self.scene.num_envs = 1024
        self.scene.env_spacing = 6.
        self.scene.robot = G1_CONTACT9_CAPTURE_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.robot.spawn.func = task_mdp.spawn_contact9_task_robot
        self.scene.terrain = task_mdp.Contact9BoxTerrainCfg(
            prim_path="/World/ground", dataset_path=self.contact9_dataset_path,
            num_envs=self.scene.num_envs, env_spacing=6., collision_group=-1,
            physics_material=copy.deepcopy(G1_CONTACT9_CAPTURE_MATERIAL_CFG),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(.55, .46, .34), roughness=1.),
        )
        self.sim.physics_material = copy.deepcopy(G1_CONTACT9_CAPTURE_MATERIAL_CFG)
        # Keep the inherited actor/critic proprioception, command shape and
        # delayed depth encoder. Reference motion is discriminator-only.
        self.scene.motion_reference = None
        self.observations.amp_policy = Contact9PolicyAmpObs()
        self.observations.amp_reference = Contact9ReferenceAmpObs()
        stage = Usd.Stage.Open(str(G1_CONTACT9_CAPTURE_USD_PATH))
        root = stage.GetDefaultPrim().GetPath()
        visual_links = []
        for name in G1_CONTACT9_CAPTURE_BODY_NAMES:
            visual = stage.GetPrimAtPath(root.AppendPath(name + "/visuals"))
            if visual.IsValid() and any(prim.IsA(UsdGeom.Mesh) for prim in Usd.PrimRange(visual, Usd.TraverseInstanceProxies())):
                visual_links.append(name)
        self.scene.camera.mesh_prim_paths = [self.contact9_terrain_prim_path] + get_link_prim_targets(visual_links)
        self.scene.left_height_scanner.mesh_prim_paths = [self.contact9_terrain_prim_path]
        self.scene.right_height_scanner.mesh_prim_paths = [self.contact9_terrain_prim_path]
        self.scene.leg_volume_points = None
        self.scene.sky_light.spawn.texture_file = None
        self.actions.joint_pos.scale = dict(G1_CONTACT9_CAPTURE_ACTION_SCALE)
        self.commands.base_velocity = task_mdp.Contact9TraversalCommandCfg()
        self.curriculum.terrain_levels = None
        self.events.physics_material = None
        self.events.register_virtual_obstacles = None
        self.events.reset_robot_joints = None
        self.events.reset_base = EventTerm(func=task_mdp.reset_contact9_start, mode="reset")
        self.events.validate_contact9_layout = EventTerm(func=validate_contact9_capture_layout, mode="startup")
        self.events.validate_contact9_material = EventTerm(func=task_mdp.validate_contact9_material, mode="startup")
        rewards = self.rewards.rewards
        for name in ("flat_orientation_l2", "pelvis_orientation_l2", "freeze_upper_body", "stand_still", "feet_flat_ori", "feet_at_plane", "volume_points_penetration"):
            setattr(rewards, name, None)
        allowed = [name for name in G1_CONTACT9_CAPTURE_BODY_NAMES if ("ankle_" in name or "wrist_" in name or "sphere_hand" in name or name in ("left_knee_link", "right_knee_link"))]
        disallowed = [name for name in G1_CONTACT9_CAPTURE_BODY_NAMES if name not in allowed]
        rewards.undesired_contacts.params["sensor_cfg"] = SceneEntityCfg("contact_forces", body_names=disallowed)
        rewards.traversal_progress = RewTerm(func=task_mdp.traversal_progress, weight=3.)
        rewards.traversal_milestone = RewTerm(func=task_mdp.traversal_milestone, weight=50.)
        # RewardManager multiplies by dt: this is a one-time 100-point
        # completion reward, above the discounted positive-reward opportunity
        # cost of continuing (including AMP) with gamma=.99 and dt=.02.
        rewards.traversal_success = RewTerm(func=task_mdp.traversal_success, weight=5000.)
        self.terminations.dataset_exhausted = None
        self.terminations.terrain_out_bound = DoneTerm(func=task_mdp.tile_out_of_bounds, params={"radius": 2.5})
        self.terminations.bad_orientation.params["limit_angle"] = 1.4
        self.terminations.root_height.params["minimum_height"] = .4
        self.terminations.base_contact = DoneTerm(
            func=task_mdp.head_terrain_contact,
            params={"threshold": 1.0},
        )
        self.terminations.traversal_success = DoneTerm(func=task_mdp.traversal_success, time_out=False)
        self.viewer = ViewerCfg(eye=(3., 2., 2.2), lookat=(0., -1., .7), origin_type="env", env_index=0)


@configclass
class G1Contact9MotionOnlyEnvCfg(G1Contact9AmpEnvCfg):
    contact9_include_wrench: bool = False
