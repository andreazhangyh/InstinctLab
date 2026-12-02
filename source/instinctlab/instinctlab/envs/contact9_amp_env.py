"""Paired-box AMP environment with post-solve, pre-reset Contact9 transitions.

Only this dedicated subclass installs lifecycle hooks. Generic IsaacLab and
InstinctLab step methods remain unchanged: the scene's update hook sees the
four completed physics steps, and the termination hook seals the transition
before any automatic reset or interval event can replace its state.
"""
from __future__ import annotations

import torch

from .manager_based_rl_env import InstinctRlEnv
from instinctlab.sensors.contact9_wrench import Contact9WrenchCollector, CompletedIntervalHistory, CANDIDATE_NAMES
from instinctlab.sensors.head_terrain_contact import HeadTerrainContactDetector
from instinctlab.utils.contact9_features import build_motion_frame, build_wrench_frame, build_amp_window
from instinctlab.motion_reference.contact9_expert import Contact9Expert
from instinctlab.motion_reference.contact9_rsi import Contact9RsiStateBank


def contact9_amp_policy(env):
    """ObsTerm getter; placeholders are masked until ten real intervals exist."""
    return env._contact9_policy_observation


def contact9_amp_reference(env):
    """ObsTerm getter with exactly the same schema as the policy window."""
    return env._contact9_reference_observation


class Contact9AmpEnv(InstinctRlEnv):
    def load_managers(self):
        # ObservationManager evaluates ObsTerms while loading. Establish buffers
        # before invoking the parent, without sampling an initial fake wrench.
        self._contact9_stepping = False
        self._contact9_finalized = False
        self._contact9_include_wrench = bool(self.cfg.contact9_include_wrench)
        length = int(getattr(self.cfg, "contact9_history_length", 10))
        self.contact9_history = CompletedIntervalHistory(self.num_envs, length, device=self.device)
        width = length*(67+216 if self._contact9_include_wrench else 67)
        self._contact9_policy_observation = torch.zeros(self.num_envs, width, device=self.device)
        self._contact9_transition_policy = torch.zeros_like(self._contact9_policy_observation)
        self._contact9_transition_valid = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self._contact9_transition_history_count = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        robot = self.scene["robot"]
        self._contact9_joint_names = list(robot.joint_names)
        self._contact9_default_q = robot.data.default_joint_pos[0].clone()
        self._contact9_mass_kg = float(robot.root_physx_view.get_masses()[0].sum().item())
        self.contact9_rsi = Contact9RsiStateBank(
            self.cfg.contact9_dataset_path, joint_names=self._contact9_joint_names,
            device=self.device, seed=int(42 if self.cfg.seed is None else self.cfg.seed),
            min_remaining_s=self.cfg.contact9_rsi_min_remaining_s,
        )
        # RSI restores measured states without clamping; reject states outside
        # this articulation's configured joint range instead of changing them.
        q = self.contact9_rsi.states["joint_pos"]
        limits = robot.data.soft_joint_pos_limits[0]
        joint_valid = ((q >= limits[:, 0]) & (q <= limits[:, 1])).all(dim=1)
        self.contact9_rsi.set_valid_frames(self.contact9_rsi.valid_mask & joint_valid)
        self._contact9_reset_frame = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self._contact9_reset_stage = torch.zeros_like(self._contact9_reset_frame)
        self._contact9_reset_phase = torch.full_like(self._contact9_reset_frame, -1)
        self._contact9_reset_is_rsi = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)
        self.contact9_expert = Contact9Expert(
            self.cfg.contact9_dataset_path, joint_names=self._contact9_joint_names,
            default_joint_pos=self._contact9_default_q, mass_kg=self._contact9_mass_kg,
            device=self.device, seed=int(42 if self.cfg.seed is None else self.cfg.seed),
        )
        self._contact9_reference_observation = self.contact9_expert.sample(
            self.num_envs, include_wrench=self._contact9_include_wrench)
        self._contact9_transition_reference = self._contact9_reference_observation.clone()
        super().load_managers()
        # Startup material/asset validation has now run, and PhysX handles are
        # live. The collector filters terrain explicitly, independent of the
        # diagnostic unfiltered ContactSensor retained by other task rewards.
        self.contact9_collector = Contact9WrenchCollector(self)
        self.head_terrain_contact = HeadTerrainContactDetector(self)
        self._contact9_scene_update = self.scene.update
        self._contact9_scene_write = self.scene.write_data_to_sim
        self._contact9_termination_compute = self.termination_manager.compute

        def write_and_capture_pose():
            result = self._contact9_scene_write()
            if self._contact9_stepping:
                self.head_terrain_contact.capture_pre_solve()
            return result

        def update_and_capture(dt):
            result = self._contact9_scene_update(dt)
            if self._contact9_stepping:
                self.contact9_collector.capture_post_solve()
                self.head_terrain_contact.capture_post_solve()
            return result

        def seal_and_compute_terminations():
            if self._contact9_stepping and not self._contact9_finalized:
                self._contact9_finalize_interval()
            return self._contact9_termination_compute()

        self.scene.update = update_and_capture
        self.scene.write_data_to_sim = write_and_capture_pose
        self.termination_manager.compute = seal_and_compute_terminations

    def _contact9_finalize_interval(self):
        raw_wrench, root_quat_substeps, interval_valid = self.contact9_collector.finish_interval()
        data = self.scene["robot"].data
        motion = build_motion_frame(
            data.joint_pos, data.joint_vel, data.root_link_quat_w,
            data.root_link_lin_vel_w, data.root_link_ang_vel_w,
            joint_names=self._contact9_joint_names, target_joint_names=self._contact9_joint_names,
            default_joint_pos=self._contact9_default_q,
        )
        wrench = build_wrench_frame(
            raw_wrench, root_quat_substeps, mass_kg=self._contact9_mass_kg,
            gravity_m_s2=9.81, moment_length_m=.1,
        )
        valid = self.contact9_history.append(motion, wrench, interval_valid)
        policy = build_amp_window(self.contact9_history.motion, self.contact9_history.wrench,
                                  include_wrench=self._contact9_include_wrench)
        reference = self.contact9_expert.sample(self.num_envs, include_wrench=self._contact9_include_wrench)
        self._contact9_policy_observation.copy_(policy)
        self._contact9_reference_observation.copy_(reference)
        # These independent copies survive _reset_idx and its observation reset.
        self._contact9_transition_policy.copy_(policy)
        self._contact9_transition_reference.copy_(reference)
        self._contact9_transition_valid.copy_(valid)
        self._contact9_transition_history_count.copy_(self.contact9_history.count)
        self._contact9_finalized = True

    def step(self, action):
        self.contact9_collector.begin_interval()
        self._contact9_finalized = False
        self._contact9_stepping = True
        try:
            observations, rewards, terminated, truncated, extras = super().step(action)
        finally:
            self._contact9_stepping = False
        if not self._contact9_finalized:
            raise RuntimeError("Contact9 transition was not sealed before the automatic reset boundary")
        extras["contact9_amp_policy"] = self._contact9_transition_policy
        extras["contact9_amp_reference"] = self._contact9_transition_reference
        extras["contact9_amp_valid"] = self._contact9_transition_valid
        extras["contact9_capture"] = {
            "substeps": self.contact9_collector.substep,
            "valid_windows": self._contact9_transition_valid,
            "history_count": self._contact9_transition_history_count,
            "post_reset_history_count": self.contact9_history.count.clone(),
            "max_normal_count": self.contact9_collector.max_normal_count,
            "max_friction_count": self.contact9_collector.max_friction_count,
            "max_reconstruction_error_N": self.contact9_collector.max_reconstruction_error_N,
            "health_flags": self.contact9_collector.health_flags,
        }
        # Use the sealed four-substep data: automatic resets clear the live
        # endpoint buffer, while this completed transition must remain logged.
        raw_wrench = self.contact9_collector.interval_wrench_w
        force_norm = raw_wrench[..., :3].norm(dim=-1)
        force_means = force_norm.mean(dim=(0, 1))
        vertical_means = raw_wrench[..., 2].mean(dim=(0, 1))
        moment_means = raw_wrench[..., 3:].norm(dim=-1).mean(dim=(0, 1))
        contact_rates = (force_norm > 5.).float().mean(dim=(0, 1))
        stats = extras.setdefault("step", {})
        for candidate, name in enumerate(CANDIDATE_NAMES):
            prefix = "contact9/" + name
            stats[prefix + "/force_norm_N"] = force_means[candidate]
            stats[prefix + "/force_z_N"] = vertical_means[candidate]
            stats[prefix + "/moment_norm_Nm"] = moment_means[candidate]
            stats[prefix + "/contact_fraction"] = contact_rates[candidate]
        stats["contact9/normal_patch_max"] = self.contact9_collector.max_normal_count.clone()
        stats["contact9/friction_patch_max"] = self.contact9_collector.max_friction_count.clone()
        stats["contact9/reconstruction_error_max_N"] = self.contact9_collector.max_reconstruction_error_N.clone()
        stats["contact9/capture_invalid_fraction"] = (~self.contact9_collector.interval_valid).float().mean()
        return observations, rewards, terminated, truncated, extras

    def _reset_idx(self, env_ids):
        # Manual reset and automatic reset both clear all completed-interval
        # history. A just-sealed terminal transition remains separate above.
        if hasattr(self, "contact9_history"):
            self.contact9_history.reset(env_ids)
            self._contact9_policy_observation[env_ids] = 0
            if not self._contact9_stepping:
                self._contact9_transition_policy[env_ids] = 0
                self._contact9_transition_valid[env_ids] = False
        if hasattr(self, "contact9_collector"):
            self.contact9_collector.reset(env_ids)
        if hasattr(self, "head_terrain_contact"):
            self.head_terrain_contact.reset(env_ids)
        result = super()._reset_idx(env_ids)
        # ActionTerm.reset clears raw actions but not its cached PD targets.
        # Clear targets from the previous episode after every reset manager.
        robot = self.scene["robot"]
        q = robot.data.joint_pos[env_ids]
        robot.set_joint_position_target(q, env_ids=env_ids)
        robot.set_joint_velocity_target(torch.zeros_like(q), env_ids=env_ids)
        robot.set_joint_effort_target(torch.zeros_like(q), env_ids=env_ids)
        term = self.action_manager.get_term("joint_pos")
        term._processed_actions[env_ids] = q[:, term._joint_ids]
        return result

    def close(self):
        if hasattr(self, "_contact9_scene_update"):
            self.scene.update = self._contact9_scene_update
            self.scene.write_data_to_sim = self._contact9_scene_write
            self.termination_manager.compute = self._contact9_termination_compute
        return super().close()
