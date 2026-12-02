"""Paired static-box traversal with contact-gated ascent and descent."""
from __future__ import annotations

import numpy as np
import torch
import trimesh
import isaaclab.sim as sim_utils

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.terrains import TerrainImporter, TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply_inverse, quat_from_euler_xyz, quat_mul, wrap_to_pi, yaw_quat

from .contact9_layout import load_contact9_layout, tile_contact9_mesh


@sim_utils.clone
def spawn_contact9_task_robot(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import UsdShade
    from instinctlab.assets.unitree_g1_contact9_capture import (
        G1_CONTACT9_CAPTURE_MATERIAL_CFG, spawn_contact9_capture_from_usd,
    )
    prim = spawn_contact9_capture_from_usd.__wrapped__(prim_path, cfg, translation=translation, orientation=orientation, **kwargs)
    stage = prim.GetStage()
    material_path = "/World/Contact9CaptureMaterial"
    if not stage.GetPrimAtPath(material_path).IsValid():
        G1_CONTACT9_CAPTURE_MATERIAL_CFG.func(material_path, G1_CONTACT9_CAPTURE_MATERIAL_CFG)
    material = UsdShade.Material.Get(stage, material_path)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics")
    return prim


class Contact9BoxTerrainImporter(TerrainImporter):
    """One exact box/floor tile per environment, in a common static mesh."""

    def import_ground_plane(self, name, size=(2e6, 2e6)):
        layout = load_contact9_layout(self.cfg.dataset_path)
        origins = self._compute_env_origins_grid(self.cfg.num_envs, self.cfg.env_spacing)
        vertices, faces = tile_contact9_mesh(layout["vertices"], layout["faces"], origins.cpu().numpy())
        self.import_mesh(name, trimesh.Trimesh(vertices=vertices, faces=faces, process=False))


@configclass
class Contact9BoxTerrainCfg(TerrainImporterCfg):
    class_type: type = Contact9BoxTerrainImporter
    terrain_type: str = "plane"  # importer hook above supplies a mesh, not a plane
    dataset_path: str = ""
    env_spacing: float = 6.0
    terrain_generator = None
    max_init_terrain_level = 0


class Contact9TraversalCommand(CommandTerm):
    """Expose the existing 3D body-twist command for a strict up/down task.

    Stage 0 approaches the box; 1 targets the box top; 2 targets the far-side
    landing; 3 is success. Stage 1 requires both feet to support on the box top
    for 0.5 s. Stage 2 requires both feet on the floor beyond the box for 0.5 s.
    Walking around the obstacle cannot unlock stage 2 or success.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.robot = env.scene[cfg.asset_name]
        layout = load_contact9_layout(env.cfg.contact9_dataset_path)
        tensor = lambda value: torch.as_tensor(value, device=self.device, dtype=torch.float32)
        self.goals = tensor(layout["goals"])
        self.box_origin = tensor(layout["box_origin_xy"])
        self.inverse_basis = tensor(layout["box_inverse_basis_xy"])
        self.box_top = layout["box_top"]
        self.foot_ids = [self.robot.body_names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.stage = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.top_dwell = torch.zeros(self.num_envs, device=self.device)
        self.landing_dwell = torch.zeros_like(self.top_dwell)
        self.progress = torch.zeros_like(self.top_dwell)
        self.milestone = torch.zeros_like(self.top_dwell)
        self.success = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.top_supported = torch.zeros_like(self.success)
        self.land_supported = torch.zeros_like(self.success)
        self.vel_command_b = torch.zeros(self.num_envs, 3, device=self.device)
        self.previous_potential = torch.zeros_like(self.top_dwell)
        self.initialized = torch.zeros_like(self.success)
        self.top_reached = torch.zeros_like(self.success)
        self.start_is_rsi = torch.zeros_like(self.success)
        self.start_stage = torch.zeros_like(self.stage)
        self.start_phase = torch.full_like(self.stage, -1)
        self.start_frame = torch.zeros_like(self.stage)
        # Cumulative conditional rates have their own denominators. RSI suffix
        # completion is never reported as a full-task first-frame success.
        self.start_group_counts = torch.zeros(5, device=self.device, dtype=torch.long)
        self.start_group_successes = torch.zeros_like(self.start_group_counts)
        self._last_refresh = -1
        for key in ("stage", "box_top_reached", "traversal_success", "top_support_seconds", "landing_support_seconds"):
            self.metrics[key] = torch.zeros_like(self.top_dwell)

    @property
    def command(self):
        return self.vel_command_b

    def _local_root(self):
        return self.robot.data.root_pos_w - self._env.scene.env_origins

    def _potential(self, root):
        targets = self.goals[self.stage.clamp(max=2)]
        distance = torch.linalg.vector_norm(root[:, :2] - targets[:, :2], dim=1)
        # Height is useful only while climbing within the footprint. Signed
        # changes in this potential avoid paying repeatedly for a static pose.
        uv = (root[:, :2] - self.box_origin) @ self.inverse_basis.T
        near_box = ((uv > -.15) & (uv < 1.15)).all(dim=1)
        height = (root[:, 2] - .78).clamp(0., self.box_top)
        return -distance + 1.5 * height * (self.stage == 1) * near_box

    def _resample_command(self, env_ids):
        self.start_is_rsi[env_ids] = self._env._contact9_reset_is_rsi[env_ids]
        self.start_stage[env_ids] = self._env._contact9_reset_stage[env_ids]
        self.start_phase[env_ids] = self._env._contact9_reset_phase[env_ids]
        self.start_frame[env_ids] = self._env._contact9_reset_frame[env_ids]
        self.stage[env_ids] = self.start_stage[env_ids]
        self.top_dwell[env_ids] = 0
        self.landing_dwell[env_ids] = 0
        self.success[env_ids] = False
        self.top_reached[env_ids] = False
        self.top_supported[env_ids] = False
        self.land_supported[env_ids] = False
        self.progress[env_ids] = 0
        self.milestone[env_ids] = 0
        self.previous_potential[env_ids] = self._potential(self._local_root())[env_ids]
        self.initialized[env_ids] = True
        # Manual reset computes observations before the next command.compute.
        # Update these rows now without advancing dwell or refreshing other envs.
        self._update_command_values(env_ids)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        completed = self.initialized[ids] & (self._env.episode_length_buf[ids] > 0)
        group = torch.where(self.start_is_rsi[ids], self.start_phase[ids] + 1, 0)
        for index in range(5):
            selected = completed & (group == index)
            self.start_group_counts[index] += selected.sum()
            self.start_group_successes[index] += (selected & self.success[ids]).sum()
        extras = super().reset(env_ids)
        for index, name in enumerate(("first_frame", "rsi_approach", "rsi_climb", "rsi_top", "rsi_descent")):
            count = self.start_group_counts[index].item()
            extras[name + "/completed_episodes"] = count
            if count:
                extras[name + "/success_rate"] = self.start_group_successes[index].item() / count
        return extras

    def refresh(self):
        step = int(self._env.common_step_counter)
        if step == self._last_refresh:
            return
        self._last_refresh = step
        self.progress.zero_()
        self.milestone.zero_()
        if not hasattr(self._env, "contact9_collector"):
            return  # Observation-manager construction precedes the collector.
        root = self._local_root()
        feet = self.robot.data.body_link_pos_w[:, self.foot_ids] - self._env.scene.env_origins[:, None]
        uv = (feet[:, :, :2] - self.box_origin) @ self.inverse_basis.T
        inside = ((uv >= -.015) & (uv <= 1.015)).all(dim=-1)
        outside = ((uv < -.025) | (uv > 1.025)).any(dim=-1)
        force_z = self._env.contact9_collector.latest_force_w[:, :2, 2]
        supported = force_z > 20.
        top = supported & inside & (feet[:, :, 2] > self.box_top + .01) & (feet[:, :, 2] < self.box_top + .17)
        floor = supported & outside & (feet[:, :, 2] > .01) & (feet[:, :, 2] < .17)
        self.top_supported[:] = top.all(dim=1) & (root[:, 2] > self.box_top + .5)
        landing_close = torch.linalg.vector_norm(root[:, :2] - self.goals[2, :2], dim=1) < .35
        self.land_supported[:] = floor.all(dim=1) & landing_close & (root[:, 2] < 1.)
        old_stage = self.stage.clone()
        approach = torch.linalg.vector_norm(root[:, :2] - self.goals[0, :2], dim=1) < .20
        self.stage[(self.stage == 0) & approach] = 1
        self.top_dwell[:] = torch.where((self.stage == 1) & self.top_supported, self.top_dwell + self._env.step_dt, 0.)
        self.stage[(self.stage == 1) & (self.top_dwell >= self.cfg.support_dwell_s)] = 2
        self.landing_dwell[:] = torch.where((self.stage == 2) & self.land_supported, self.landing_dwell + self._env.step_dt, 0.)
        self.stage[(self.stage == 2) & (self.landing_dwell >= self.cfg.support_dwell_s)] = 3
        self.success[:] = self.stage == 3
        self.top_reached |= (old_stage == 1) & (self.stage >= 2)
        potential = self._potential(root)
        same_stage = (self.stage == old_stage) & self.initialized
        self.progress[:] = torch.where(same_stage, (potential - self.previous_potential) / self._env.step_dt, 0.).clamp(-2., 2.)
        self.previous_potential[:] = potential
        self.milestone[:] = (self.stage > old_stage).float()
        self.metrics["stage"][:] = self.stage.float()
        self.metrics["box_top_reached"][:] = self.top_reached.float()
        self.metrics["traversal_success"][:] = self.success.float()
        self.metrics["top_support_seconds"][:] = self.top_dwell
        self.metrics["landing_support_seconds"][:] = self.landing_dwell

    def _update_metrics(self):
        self.refresh()

    def _update_command(self):
        self.refresh()
        self._update_command_values(slice(None))

    def _update_command_values(self, env_ids):
        target = self.goals[self.stage[env_ids].clamp(max=2)] + self._env.scene.env_origins[env_ids]
        delta = target - self.robot.data.root_pos_w[env_ids]
        local = quat_apply_inverse(yaw_quat(self.robot.data.root_quat_w[env_ids]), delta)
        command = torch.zeros_like(delta)
        command[:, :2] = (local[:, :2] * self.cfg.velocity_gain).clamp(-self.cfg.max_speed, self.cfg.max_speed)
        yaw_error = wrap_to_pi(torch.atan2(delta[:, 1], delta[:, 0]) - self.robot.data.heading_w[env_ids])
        command[:, 2] = (yaw_error * 2.).clamp(-1., 1.)
        near = torch.linalg.vector_norm(delta[:, :2], dim=1) < .08
        command[near | self.success[env_ids]] = 0
        self.vel_command_b[env_ids] = command


@configclass
class Contact9TraversalCommandCfg(CommandTermCfg):
    class_type: type = Contact9TraversalCommand
    asset_name: str = "robot"
    resampling_time_range: tuple[float, float] = (1.e6, 1.e6)
    debug_vis: bool = False
    max_speed: float = .65
    velocity_gain: float = 2.
    support_dwell_s: float = .5


def traversal_progress(env, command_name="base_velocity"):
    command = env.command_manager.get_term(command_name)
    command.refresh()
    return command.progress


def traversal_milestone(env, command_name="base_velocity"):
    command = env.command_manager.get_term(command_name)
    command.refresh()
    return command.milestone


def traversal_success(env, command_name="base_velocity"):
    command = env.command_manager.get_term(command_name)
    command.refresh()
    return command.success


def tile_out_of_bounds(env, radius=2.5):
    local = env.scene["robot"].data.root_pos_w - env.scene.env_origins
    return torch.linalg.vector_norm(local[:, :2], dim=1) > radius


def head_terrain_contact(env, threshold: float):
    """Only terrain forces assigned to the actual head collision surface terminate.

    The capture model owns its head collider under torso_link, so filtering
    head_link forces would miss head impacts. See HeadTerrainContactDetector.
    """
    return env.head_terrain_contact.terminated(threshold)


def reset_contact9_start(env, env_ids, position_jitter=.03, yaw_jitter=.03, joint_jitter=.02):
    robot = env.scene["robot"]
    layout = load_contact9_layout(env.cfg.contact9_dataset_path)
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    n = len(ids)
    to = lambda value: torch.as_tensor(value, device=env.device, dtype=torch.float32)
    sample = env.contact9_rsi.sample(n, first_frame_probability=env.cfg.contact9_first_frame_probability)
    first = ~sample["is_rsi"]
    pose = torch.cat([sample["root_pos"], sample["root_quat_wxyz"]], dim=1).clone()
    initial_pose = torch.cat([to(layout["initial"]["root_pos"]), to(layout["initial"]["root_quat_wxyz"])])
    pose[first] = initial_pose
    pose[:, :3] += env.scene.env_origins[ids]
    count = int(first.sum())
    pose[first, :2] += (torch.rand(count, 2, device=env.device) * 2 - 1) * position_jitter
    angle = (torch.rand(count, device=env.device) * 2 - 1) * yaw_jitter
    zeros = torch.zeros_like(angle)
    pose[first, 3:] = quat_mul(quat_from_euler_xyz(zeros, zeros, angle), pose[first, 3:])
    joint_order = [layout["joint_names"].index(name) for name in robot.joint_names]
    q = sample["joint_pos"].clone()
    q[first] = to(layout["initial"]["q"])[joint_order]
    q[first] += (torch.rand(count, q.shape[1], device=env.device) * 2 - 1) * joint_jitter
    limits = robot.data.soft_joint_pos_limits[ids]
    q[first] = torch.clamp(q[first], limits[first, :, 0], limits[first, :, 1])
    velocity = torch.cat([sample["root_lin_vel_world"], sample["root_ang_vel_world"]], dim=1).clone()
    joint_velocity = sample["joint_vel"].clone()
    velocity[first] = 0
    joint_velocity[first] = 0
    env._contact9_reset_frame[ids] = sample["frame_indices"]
    env._contact9_reset_stage[ids] = sample["stage"]
    env._contact9_reset_phase[ids] = sample["phase"]
    env._contact9_reset_is_rsi[ids] = sample["is_rsi"]
    robot.write_root_link_pose_to_sim(pose, env_ids=ids)
    robot.write_root_link_velocity_to_sim(velocity, env_ids=ids)
    robot.write_joint_state_to_sim(q, joint_velocity, env_ids=ids)
    robot.set_joint_position_target(q, env_ids=ids)
    robot.set_joint_velocity_target(torch.zeros_like(q), env_ids=ids)
    robot.set_joint_effort_target(torch.zeros_like(q), env_ids=ids)


def validate_contact9_material(env, env_ids=None):
    values = env.scene["robot"].root_physx_view.get_material_properties()
    expected = torch.tensor([1., 1., 0.], dtype=values.dtype, device=values.device)
    if not torch.allclose(values, expected.expand_as(values), atol=1e-6, rtol=0):
        raise RuntimeError("Contact9 robot shape materials must match capture friction=1, restitution=0")
