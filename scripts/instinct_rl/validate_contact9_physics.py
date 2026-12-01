"""Physical acceptance of the real Contact9 task and its batched wrench view.

Run with IsaacLab's Python, --headless, and normally four environments. The
stable-window test replays recorded position targets open loop; it is NOT a
checkpoint, closed-loop control, or a training-success evaluation. State is
written once at each scenario's start, never frozen during solver steps.

--cpu-self-test checks independent NumPy reduction, action remapping, and source
window indexing without importing Isaac/Omni or launching a GPU application.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import traceback
from zoneinfo import ZoneInfo

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATA = ROOT / "datasets/isaac_contact9/2026-12-01_11-15-24_model30000_contact9"
CANDIDATES = ("left_foot", "right_foot", "left_hand", "right_hand", "left_knee",
              "right_knee", "left_elbow", "right_elbow", "pelvis")
# Fixed before physical execution; all environments must satisfy every gate.
STABLE_LIMITS = {"settle_seconds": .4, "legal_Fz_over_mg": [.8, 1.2],
                 "feet_Fz_over_mg": [.75, 1.25], "max_root_displacement_m": .2,
                 "max_root_z_range_m": .15, "max_tilt_rad": .6,
                 "min_any_foot_support_fraction": .95, "min_both_feet_support_fraction": .75,
                 "support_Fz_N": 20., "ankle_height_over_box_m": [.005, .17]}
FORCE_ATOL, MOMENT_ATOL, REDUCTION_RTOL = .002, .0005, 2.e-6


def array(value):
    return value.detach().cpu().numpy().copy()


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in archive.files}


def output_path(value):
    value = value.expanduser().resolve()
    return value if value.suffix == ".json" else value / "report.json"


def write_json(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def source_defaults(dataset, names):
    import yaml
    snapshot = dataset.with_name(dataset.name + "_env_snapshot_v2")
    config = yaml.safe_load((snapshot / "assets/source_config/env.yaml").read_text())
    patterns = config["scene"]["entities"]["robot"]["init_state"]["joint_pos"]
    return np.asarray([next((v for pattern, v in patterns.items() if re.fullmatch(pattern, n)), 0.)
                       for n in names], dtype=np.float64)


def source_state(physics, frame):
    if frame < 1:
        raise ValueError("This acceptance test expects an explicit physical frame >= 1")
    row = 4 * frame - 1
    assert int(physics["control_index"][row]) == frame - 1
    assert int(physics["substep"][row]) == 4
    assert abs(float(physics["time"][row]) - .02 * frame) < 1.e-5
    return {key: physics[key][row].copy() for key in
            ("root_pos", "root_quat_wxyz", "root_lin_vel_w", "root_ang_vel_w", "q", "qd")}


def targets_in_action_order(source_action, defaults, source_names, action_names):
    order = [source_names.index(name) for name in action_names]
    return defaults[order] + .25 * np.asarray(source_action)[order]


def numpy_patch_wrench(normal_scalar, normal_point, normal_direction, normal_counts, normal_starts,
                        friction_force, friction_point, friction_counts, friction_starts, origins):
    """Independent variable-count CPU loops; no production reducer is imported.

    Normal force acts at its normal point, friction at its separate patch point.
    All inputs are world-frame SI; moments are about simultaneous link origins.
    Only active packed slots are read, including when inactive buffers have NaNs.
    """
    origins = np.asarray(origins, dtype=np.float64)
    fn = np.zeros_like(origins)
    ft = np.zeros_like(origins)
    mn = np.zeros_like(origins)
    mt = np.zeros_like(origins)
    normal_scalar = np.asarray(normal_scalar).reshape(-1)
    for sensor in range(len(origins)):
        for count, start, is_normal in ((int(np.asarray(normal_counts).reshape(-1)[sensor]),
                                         int(np.asarray(normal_starts).reshape(-1)[sensor]), True),
                                        (int(np.asarray(friction_counts).reshape(-1)[sensor]),
                                         int(np.asarray(friction_starts).reshape(-1)[sensor]), False)):
            if count < 0:
                raise ValueError("Negative patch count")
            capacity = len(normal_scalar) if is_normal else len(friction_force)
            if count and (start < 0 or start + count > capacity):
                raise ValueError("Raw patch slice out of bounds")
            for index in range(start, start + count):
                force = (float(normal_scalar[index]) * np.asarray(normal_direction[index], dtype=np.float64)
                         if is_normal else np.asarray(friction_force[index], dtype=np.float64))
                point = np.asarray(normal_point[index] if is_normal else friction_point[index], dtype=np.float64)
                if not (np.isfinite(force).all() and np.isfinite(point).all() and np.isfinite(origins[sensor]).all()):
                    raise ValueError("Non-finite active patch/origin")
                moment = np.cross(point - origins[sensor], force)
                if is_normal:
                    fn[sensor] += force
                    mn[sensor] += moment
                else:
                    ft[sensor] += force
                    mt[sensor] += moment
    return fn, ft, mn, mt


class RawPatchAudit:
    """Read after the production collector, at each actual solver timestamp."""

    def __init__(self, raw):
        self.raw = raw
        self.collector = raw.contact9_collector
        self.sensor_env = array(self.collector.sensor_env).astype(int)
        self.sensor_candidate = array(self.collector.sensor_candidate).astype(int)
        self.active = False
        self.scenario = None
        self.rows = {}
        self.resets = {}
        self.max_abs_error = np.zeros((9, 6))
        self.max_normal_pair_error = np.zeros(9)
        self.normal_peak = np.zeros(9)
        self.friction_peak = np.zeros(9)
        self.moment_peak = np.zeros(9)
        self.normal_nonzero = np.zeros(9, dtype=np.int64)
        self.friction_nonzero = np.zeros(9, dtype=np.int64)
        self.moment_nonzero = np.zeros(9, dtype=np.int64)
        self.valid = True
        self.samples = 0

    def capture(self):
        if not self.active or not self.raw._contact9_stepping:
            return
        c = self.collector
        view = c.view
        # Each array is copied before another getter can reuse its device buffer.
        scalar, point, normal, _, nc, ns = view.get_contact_data(dt=self.raw.physics_dt)
        scalar, point, normal, nc, ns = map(array, (scalar, point, normal, nc, ns))
        friction, friction_point, fc, fs = view.get_friction_data(dt=self.raw.physics_dt)
        friction, friction_point, fc, fs = map(array, (friction, friction_point, fc, fs))
        pair = array(view.get_contact_force_matrix(dt=self.raw.physics_dt)).reshape(-1, 3)
        robot = self.raw.scene["robot"]
        candidate_origins = array(robot.data.body_link_pos_w[:, c.body_ids])
        origins = candidate_origins[self.sensor_env, self.sensor_candidate]
        fn, ft, mn, mt = numpy_patch_wrench(scalar, point, normal, nc, ns,
                                           friction, friction_point, fc, fs, origins)
        expected_sensor = np.concatenate((fn + ft, mn + mt), axis=-1)
        expected = np.zeros((self.raw.num_envs, 9, 6), dtype=np.float64)
        expected[self.sensor_env, self.sensor_candidate] = expected_sensor
        actual = array(c.latest_wrench_w)
        error = np.abs(expected - actual)
        tolerance = np.r_[np.full(3, FORCE_ATOL), np.full(3, MOMENT_ATOL)] + REDUCTION_RTOL * np.abs(expected)
        self.valid &= bool(np.isfinite(actual).all() and (error <= tolerance).all())
        self.max_abs_error = np.maximum(self.max_abs_error, error.max(axis=0))
        pair_error = np.linalg.norm(fn - pair, axis=-1)
        self.valid &= bool(np.isfinite(pair).all() and (pair_error <= .1 + .005 * np.linalg.norm(pair, axis=-1)).all())
        for sensor, candidate in enumerate(self.sensor_candidate):
            f_normal = float(np.linalg.norm(fn[sensor]))
            f_tangent = float(np.linalg.norm(ft[sensor]))
            moment = float(np.linalg.norm(mn[sensor] + mt[sensor]))
            self.max_normal_pair_error[candidate] = max(self.max_normal_pair_error[candidate], float(pair_error[sensor]))
            self.normal_peak[candidate] = max(self.normal_peak[candidate], f_normal)
            self.friction_peak[candidate] = max(self.friction_peak[candidate], f_tangent)
            self.moment_peak[candidate] = max(self.moment_peak[candidate], moment)
            self.normal_nonzero[candidate] += f_normal > 1.e-4
            self.friction_nonzero[candidate] += f_tangent > 1.e-4
            self.moment_nonzero[candidate] += moment > 1.e-4
        # Probe power uses RAW friction vectors at their own patch locations,
        # never the normal-only contact_force_matrix. The box top is horizontal
        # and stationary, hence its relative tangent plane is world XY.
        power = np.zeros(self.raw.num_envs)
        negative_power = np.zeros_like(power)
        positive_power = np.zeros_like(power)
        slip_patches = np.zeros(self.raw.num_envs, dtype=np.int64)
        slip_peak = np.zeros(self.raw.num_envs)
        friction_peak = np.zeros(self.raw.num_envs)
        link_velocity = array(robot.data.body_link_lin_vel_w[:, c.body_ids])
        link_omega = array(robot.data.body_link_ang_vel_w[:, c.body_ids])
        for sensor, candidate in enumerate(self.sensor_candidate):
            if candidate >= 2:
                continue
            env = self.sensor_env[sensor]
            start, count = int(fs.reshape(-1)[sensor]), int(fc.reshape(-1)[sensor])
            for index in range(start, start + count):
                force = np.asarray(friction[index], dtype=np.float64)
                contact_velocity = link_velocity[env, candidate] + np.cross(
                    link_omega[env, candidate], friction_point[index] - origins[sensor])
                speed = float(np.linalg.norm(contact_velocity[:2]))
                force_size = float(np.linalg.norm(force[:2]))
                slip_peak[env] = max(slip_peak[env], speed)
                friction_peak[env] = max(friction_peak[env], force_size)
                if force_size <= 1. or speed <= .01:
                    continue  # Explicit near-static/near-zero exclusion.
                work_rate = float(np.dot(force[:2], contact_velocity[:2]))
                power[env] += work_rate
                negative_power[env] += min(work_rate, 0.)
                positive_power[env] += max(work_rate, 0.)
                slip_patches[env] += 1
        rows = self.rows[self.scenario]
        rows.append({"time_s": (len(rows) + 1) * self.raw.physics_dt,
                     "sim_step": int(self.raw.sim.current_time_step_index),
                     "wrench": actual, "root_pos": array(robot.data.root_link_pos_w),
                     "root_quat": array(robot.data.root_link_quat_w),
                     "candidate_pos": candidate_origins,
                     "raw_friction_power_W": power, "raw_friction_negative_power_W": negative_power,
                     "raw_friction_positive_power_W": positive_power, "slip_patch_count": slip_patches,
                     "slip_peak_m_s": slip_peak, "raw_friction_patch_peak_N": friction_peak})
        self.samples += 1

    def summary(self):
        coverage = {name: {"max_abs_component_error_N_Nm": self.max_abs_error[j].tolist(),
                           "max_normal_pair_error_N": float(self.max_normal_pair_error[j]),
                           "peak_normal_force_norm_N": float(self.normal_peak[j]),
                           "peak_friction_force_norm_N": float(self.friction_peak[j]),
                           "peak_point_force_moment_norm_Nm": float(self.moment_peak[j]),
                           "nonzero_normal_sensor_samples": int(self.normal_nonzero[j]),
                           "nonzero_friction_sensor_samples": int(self.friction_nonzero[j]),
                           "nonzero_moment_sensor_samples": int(self.moment_nonzero[j])}
                    for j, name in enumerate(CANDIDATES)}
        exercised = bool((self.normal_nonzero > 0).any() and (self.friction_nonzero > 0).any()
                         and (self.moment_nonzero > 0).any())
        return {"passed": bool(self.valid and self.samples > 0 and exercised),
                "post_solve_samples": self.samples, "all_nine_candidates_compared_every_sample": True,
                "nonzero_normal_friction_and_moment_exercised": exercised,
                "comparison": "CPU scalar patch loops vs production GPU batched reduction at the same post-solve state",
                "force_absolute_tolerance_N": FORCE_ATOL, "moment_absolute_tolerance_Nm": MOMENT_ATOL,
                "relative_tolerance": REDUCTION_RTOL, "by_body": coverage,
                "unexercised_candidates_are_zero_checks_only": True}


def summarize_stable(rows, mass, origins, source_start, box_top, resets):
    wrench = np.stack([row["wrench"] for row in rows])
    root = np.stack([row["root_pos"] for row in rows]) - origins[None]
    quat = np.stack([row["root_quat"] for row in rows])
    feet = np.stack([row["candidate_pos"][:, :2, :] for row in rows]) - origins[None, :, None, :]
    times = np.asarray([row["time_s"] for row in rows])
    settled = times > STABLE_LIMITS["settle_seconds"]
    if not settled.any():
        raise ValueError("No settled samples")
    tilt = np.arccos(np.clip(1. - 2. * (quat[..., 1] ** 2 + quat[..., 2] ** 2), -1., 1.))
    foot_support = ((wrench[..., :2, 2] > STABLE_LIMITS["support_Fz_N"])
                    & (feet[..., 2] > box_top + STABLE_LIMITS["ankle_height_over_box_m"][0])
                    & (feet[..., 2] < box_top + STABLE_LIMITS["ankle_height_over_box_m"][1]))
    result = []
    for env in range(len(mass)):
        mg = float(mass[env] * 9.81)
        mean_feet = float(wrench[settled, env, :2, 2].sum(-1).mean())
        # Feet, hands and knees are the configured legal support candidates.
        mean_legal = float(wrench[settled, env, :6, 2].sum(-1).mean())
        displacement = float(np.linalg.norm(root[:, env] - source_start[None], axis=-1).max())
        z_range = float(np.ptp(root[:, env, 2]))
        max_tilt = float(tilt[:, env].max())
        any_support = float(foot_support[settled, env].any(-1).mean())
        both_support = float(foot_support[settled, env].all(-1).mean())
        checks = {"legal_mean_Fz_matches_mg": STABLE_LIMITS["legal_Fz_over_mg"][0] <= mean_legal / mg <= STABLE_LIMITS["legal_Fz_over_mg"][1],
                  "feet_mean_Fz_matches_mg": STABLE_LIMITS["feet_Fz_over_mg"][0] <= mean_feet / mg <= STABLE_LIMITS["feet_Fz_over_mg"][1],
                  "root_displacement": displacement < STABLE_LIMITS["max_root_displacement_m"],
                  "root_z_range": z_range < STABLE_LIMITS["max_root_z_range_m"],
                  "tilt": max_tilt < STABLE_LIMITS["max_tilt_rad"],
                  "any_foot_support": any_support >= STABLE_LIMITS["min_any_foot_support_fraction"],
                  "both_feet_support": both_support >= STABLE_LIMITS["min_both_feet_support_fraction"],
                  "no_automatic_reset": not any(env in event["env_ids"] for event in resets)}
        result.append({"env_id": env, "passed": bool(all(checks.values())), "checks": checks,
                       "mass_kg": float(mass[env]), "mg_N": mg,
                       "settled_feet_mean_Fz_N": mean_feet, "settled_legal_mean_Fz_N": mean_legal,
                       "feet_Fz_over_mg": mean_feet / mg, "legal_Fz_over_mg": mean_legal / mg,
                       "settled_all_nine_mean_Fz_N": float(wrench[settled, env, :, 2].sum(-1).mean()),
                       "max_root_displacement_m": displacement, "final_root_displacement_m": (root[-1, env] - source_start).tolist(),
                       "root_z_range_m": z_range, "max_tilt_rad": max_tilt,
                       "settled_any_foot_support_fraction": any_support, "settled_both_feet_support_fraction": both_support})
    return {"passed": bool(all(row["passed"] for row in result)), "source_frame": 500,
            "source_time_s": 10., "duration_s": 1., "physical_samples": len(rows),
            "initial_state_written_once": True, "recorded_control_indices": [500, 549],
            "open_loop_recorded_targets_not_checkpoint_control": True,
            "settled_interval_s": [STABLE_LIMITS["settle_seconds"], 1.], "limits": STABLE_LIMITS,
            "automatic_resets": resets, "per_env": result}


def summarize_freefall(rows, initial_root, resets):
    wrench = np.stack([row["wrench"] for row in rows])
    root = np.stack([row["root_pos"] for row in rows])
    peak_f = np.abs(wrench[..., :3]).max(axis=(0, 2, 3))
    peak_m = np.abs(wrench[..., 3:]).max(axis=(0, 2, 3))
    drop = initial_root[:, 2] - root[-1, :, 2]
    result = []
    for env in range(len(drop)):
        checks = {"zero_external_force": bool(peak_f[env] <= 1.e-6),
                  "zero_external_moment": bool(peak_m[env] <= 1.e-6),
                  "root_actually_fell": bool(.08 < drop[env] < .35),
                  "no_automatic_reset": not any(env in event["env_ids"] for event in resets)}
        result.append({"env_id": env, "passed": bool(all(checks.values())), "checks": checks,
                       "peak_abs_force_component_N": float(peak_f[env]), "peak_abs_moment_component_Nm": float(peak_m[env]),
                       "root_drop_m": float(drop[env]), "initial_root_z_m": float(initial_root[env, 2])})
    return {"passed": bool(all(row["passed"] for row in result)), "duration_s": .2,
            "physical_samples": len(rows), "initial_source_frame": 500, "upward_translation_m": 2.,
            "initial_root_link_velocity": "zero linear and angular; recorded q and qd preserved",
            "recorded_control_indices": [500, 509], "automatic_resets": resets, "per_env": result}


def summarize_friction_probe(rows, resets):
    power = np.stack([row["raw_friction_power_W"] for row in rows])
    negative = np.stack([row["raw_friction_negative_power_W"] for row in rows])
    positive = np.stack([row["raw_friction_positive_power_W"] for row in rows])
    patch_count = np.stack([row["slip_patch_count"] for row in rows]).sum(0)
    peak_force = np.stack([row["raw_friction_patch_peak_N"] for row in rows]).max(0)
    peak_speed = np.stack([row["slip_peak_m_s"] for row in rows]).max(0)
    result = []
    for env in range(power.shape[1]):
        work = float(power[:, env].sum() * .005)
        negative_work = float(negative[:, env].sum() * .005)
        positive_work = float(positive[:, env].sum() * .005)
        checks = {"nonzero_raw_friction": bool(peak_force[env] > 5.),
                  "sliding_patches_exercised": bool(patch_count[env] > 0 and peak_speed[env] > .02),
                  "nonzero_dissipative_work": negative_work < -.001,
                  "overall_friction_dissipative": work <= .002,
                  "no_automatic_reset": not any(env in event["env_ids"] for event in resets)}
        result.append({"env_id": env, "passed": bool(all(checks.values())), "checks": checks,
                       "raw_friction_patch_peak_N": float(peak_force[env]),
                       "peak_contact_point_tangent_speed_m_s": float(peak_speed[env]),
                       "active_sliding_patch_samples": int(patch_count[env]),
                       "signed_friction_work_J": work, "negative_friction_work_J": negative_work,
                       "positive_friction_work_J": positive_work,
                       "mean_signed_friction_power_W": float(power[:, env].mean())})
    return {"passed": bool(all(row["passed"] for row in result)), "duration_s": .2,
            "source_frame": 500, "root_initial_horizontal_velocity_addition_m_s": [.5, 0.],
            "terrain_friction_unchanged": True, "raw_friction_vectors_used": True,
            "power_definition": "sum raw friction patch Ft_xy dot (v_link + omega cross (patch_point-link_origin))_xy; stationary horizontal box top",
            "velocity_sampling": "same post-solve endpoint as measured friction impulse/dt",
            "near_static_exclusion_speed_m_s": .01, "near_zero_patch_force_exclusion_N": 1.,
            "net_positive_work_tolerance_J": .002,
            "no_contact_or_no_sliding_is_failure_not_a_pass": True,
            "automatic_resets": resets, "per_env": result}


def summarize_hand_transition(rows, resets, source_first_contacts):
    wrench = np.stack([row["wrench"] for row in rows])
    norm = np.linalg.norm(wrench[..., 2:4, :3], axis=-1)
    time = np.asarray([row["time_s"] for row in rows])
    early = time <= .05
    result = []
    for env in range(wrench.shape[1]):
        peak = norm[:, env].max(0)
        first = [float(time[np.flatnonzero(norm[:, env, j] > 10.)[0]]) if (norm[:, env, j] > 10.).any() else None for j in range(2)]
        upward_impulse = np.maximum(wrench[:, env, 2:4, 2], 0.).sum(0) * .005
        checks = {"initial_hands_unloaded": bool(norm[early, env].max() < 2.),
                  "hand_contact_became_nonzero": bool(peak.max() > 20.),
                  "hand_upward_support_impulse": bool(upward_impulse.sum() > .5),
                  "no_automatic_reset": not any(env in event["env_ids"] for event in resets)}
        result.append({"env_id": env, "passed": bool(all(checks.values())), "checks": checks,
                       "left_right_peak_force_norm_N": peak.tolist(),
                       "left_right_first_contact_over10N_s_after_start": first,
                       "left_right_upward_force_impulse_Ns": upward_impulse.tolist(),
                       "first_0_05s_peak_hand_force_N": float(norm[early, env].max())})
    return {"passed": bool(all(row["passed"] for row in result)), "duration_s": .8,
            "source_frame": 120, "source_time_s": 2.4, "recorded_control_indices": [120, 159],
            "state_written_once_then_recorded_targets": True,
            "source_first_contact_over10N_reference_only": source_first_contacts,
            "force_values_are_new_task_physics_not_source_labels": True,
            "automatic_resets": resets, "per_env": result}


def validate(args, app):
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    import instinctlab.tasks  # noqa: F401

    output = output_path(args.output)
    report = {"passed": False, "status": "running", "kind": "physical_acceptance",
              "task": args.task, "num_envs": args.num_envs, "seed": args.seed,
              "semantics": "Real task solver, recorded-target open-loop acceptance; not a trained policy evaluation",
              "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()}
    write_json(output, report)
    env = raw = audit = previous_update = previous_reset = None
    failure = None
    try:
        cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
        cfg.seed = args.seed
        cfg.observations.policy.enable_corruption = False
        cfg.events.reset_base.params.update(position_jitter=0., yaw_jitter=0., joint_jitter=0.)
        report["diagnostic_configuration_changes"] = {"policy_observation_corruption": False,
            "reset_position_yaw_joint_jitter": 0., "state_override": "only at scenario starts, source frame 500 (top/freefall/friction) or 120 (hands)",
            "terrain_material_PD_timestep_and_all_physics_parameters": "dedicated task values retained"}
        dataset = Path(cfg.contact9_dataset_path).resolve()
        p = load_npz(dataset / "physics_200hz.npz")
        names = p["joint_names"].tolist()
        defaults = source_defaults(dataset, names)
        state = source_state(p, 500)
        commands = p["action"][::4]
        assert np.array_equal(p["action"], np.repeat(commands, 4, axis=0))
        with torch.no_grad():
            env = gym.make(args.task, cfg=cfg)
            raw = env.unwrapped
            robot = raw.scene["robot"]
            audit = RawPatchAudit(raw)
            previous_update, previous_reset = raw.scene.update, raw._reset_idx

            def update_and_audit(dt):
                result = previous_update(dt)
                audit.capture()
                return result

            def reset_and_record(ids):
                if audit.active:
                    active_ids = torch.as_tensor(ids, device=raw.device, dtype=torch.long)
                    audit.resets[audit.scenario].append({"sim_step": int(raw.sim.current_time_step_index),
                        "env_ids": active_ids.detach().cpu().tolist(),
                        "termination_flags": {name: array(raw.termination_manager.get_term(name)[active_ids]).tolist()
                                              for name in raw.termination_manager.active_terms}})
                return previous_reset(ids)

            raw.scene.update, raw._reset_idx = update_and_audit, reset_and_record
            term = raw.action_manager.get_term("joint_pos")
            action_names = list(term._joint_names)
            if raw.action_manager.total_action_dim != 29 or len(action_names) != 29:
                raise ValueError("Expected only the dedicated task's 29 position actions")
            source_ids = [robot.joint_names.index(name) for name in names]
            mass = array(robot.root_physx_view.get_masses()).sum(axis=1)
            origins = array(raw.scene.env_origins)
            scale = np.broadcast_to(array(term._scale) if torch.is_tensor(term._scale) else term._scale, (raw.num_envs, 29))
            offset = np.broadcast_to(array(term._offset) if torch.is_tensor(term._offset) else term._offset, (raw.num_envs, 29))
            if not np.isfinite(scale).all() or (np.abs(scale) < 1.e-12).any():
                raise ValueError("Non-finite/zero training action scale")
            to = lambda value: torch.as_tensor(value, device=raw.device, dtype=torch.float32)

            def training_actions(control):
                target = targets_in_action_order(commands[control], defaults, names, action_names)
                actions = to((target[None] - offset) / scale)
                # Explicitly prove the actual training term realizes the recorded
                # target, including checking that no configured clip intervenes.
                term.process_actions(actions)
                if not np.allclose(array(term.processed_actions), target[None], atol=2.e-6, rtol=0):
                    raise RuntimeError("Training position-action transform clipped or changed the recorded target")
                return actions

            report.update(dataset=str(dataset), dataset_hashes={name: digest(dataset / name) for name in
                ("physics_200hz.npz", "initial_state.npz", "terrain_mesh.npz", "contact_wrench_200hz.npz")},
                robot_usd=str(cfg.scene.robot.spawn.usd_path), robot_usd_sha256=digest(cfg.scene.robot.spawn.usd_path),
                actual_mass_kg=mass.tolist(), actual_physics_dt_s=raw.physics_dt, actual_control_dt_s=raw.step_dt,
                source_joint_names=names, source_joint_ids=source_ids, action_joint_names=action_names,
                action_scale=scale[0].tolist(), action_offset=offset[0].tolist(),
                source_default_joint_pos=defaults.tolist(), collector_audit=raw.contact9_collector.audit,
                target_conversion="target=source_default_q+0.25*source_action; training_action=(target-training_offset)/training_scale")

            def run_scenario(name, steps, airborne=False, start_frame=500, horizontal_velocity_addition=0.):
                audit.active = False
                raw.reset()
                scenario_state = source_state(p, start_frame)
                pose = np.tile(np.r_[scenario_state["root_pos"], scenario_state["root_quat_wxyz"]], (raw.num_envs, 1))
                pose[:, :3] += origins
                if airborne:
                    pose[:, 2] += 2.
                velocity = np.zeros((raw.num_envs, 6)) if airborne else np.tile(np.r_[scenario_state["root_lin_vel_w"], scenario_state["root_ang_vel_w"]], (raw.num_envs, 1))
                velocity[:, 0] += horizontal_velocity_addition
                robot.write_root_link_pose_to_sim(to(pose))
                robot.write_root_link_velocity_to_sim(to(velocity))
                robot.write_joint_state_to_sim(to(np.tile(scenario_state["q"], (raw.num_envs, 1))),
                                               to(np.tile(scenario_state["qd"], (raw.num_envs, 1))), joint_ids=source_ids)
                robot.set_joint_position_target(to(np.tile(defaults + .25 * commands[start_frame], (raw.num_envs, 1))), joint_ids=source_ids)
                robot.write_data_to_sim()
                raw.sim.forward()
                raw.scene.update(0.)
                audit.scenario = name
                audit.rows[name], audit.resets[name] = [], []
                audit.active = True
                for control in range(start_frame, start_frame + steps):
                    if not app.is_running():
                        raise RuntimeError("Application closed during physical acceptance")
                    raw.step(training_actions(control))
                audit.active = False
                if len(audit.rows[name]) != steps * 4:
                    raise RuntimeError("Missing/duplicated physical audit samples")
                return pose[:, :3].copy()

            run_scenario("stable_top", 50)
            terrain = load_npz(dataset / "terrain_mesh.npz")
            box_top = float(terrain["vertices"][:, 2].max())
            report["stable_recorded_action_window"] = summarize_stable(audit.rows["stable_top"], mass, origins,
                state["root_pos"], box_top, audit.resets["stable_top"])
            write_json(output, report)
            print(json.dumps({"physical_acceptance_stage": "stable_top", "passed": report["stable_recorded_action_window"]["passed"]}), flush=True)
            airborne_root = run_scenario("freefall", 10, airborne=True)
            report["freefall"] = summarize_freefall(audit.rows["freefall"], airborne_root, audit.resets["freefall"])
            run_scenario("friction_probe", 10, horizontal_velocity_addition=.5)
            report["friction_probe"] = summarize_friction_probe(audit.rows["friction_probe"], audit.resets["friction_probe"])
            print(json.dumps({"physical_acceptance_stage": "friction_probe", "passed": report["friction_probe"]["passed"]}), flush=True)
            run_scenario("hand_transition", 40, start_frame=120)
            source_force = p["normal_force_w"] + p["friction_force_w"]
            source_first_contacts = {}
            for candidate in (2, 3):
                row = int(np.flatnonzero(np.linalg.norm(source_force[:, candidate], axis=-1) > 10.)[0])
                source_first_contacts[CANDIDATES[candidate]] = {"physical_row": row, "source_time_s": float(p["time"][row]),
                    "source_control_index": int(p["control_index"][row])}
            report["hand_transition"] = summarize_hand_transition(audit.rows["hand_transition"], audit.resets["hand_transition"], source_first_contacts)
            # Retain actual new-task solver measurements, not source labels,
            # so the four substep hand/foot sample remains independently
            # inspectable after this process closes.
            samples_path = output.with_name("physical_samples.npz")
            saved = {}
            for scenario, rows in audit.rows.items():
                for field in ("time_s", "sim_step", "wrench", "root_pos", "root_quat", "candidate_pos"):
                    saved[scenario + "_" + field] = np.asarray([row[field] for row in rows])
            saved["candidate_names"] = np.asarray(CANDIDATES)
            saved["candidate_body_names"] = np.asarray(raw.contact9_collector.audit["candidate_body_names"])
            saved["terrain_filter"] = np.asarray(raw.contact9_collector.audit["terrain_filter"])
            np.savez_compressed(samples_path, **saved)
            hand_rows = audit.rows["hand_transition"]
            hand_wrench = saved["hand_transition_wrench"][:, 0]
            loaded = np.flatnonzero((np.linalg.norm(hand_wrench[:, 2:4, :3], axis=-1) > 10.).any(-1))
            start = 4 * (int(loaded[0]) // 4) if len(loaded) else 0
            report["physical_samples"] = {"path": str(samples_path), "sha256": digest(samples_path),
                "source": "Actual new-task post-solve collector and independent point audit, not the stored expert dataset",
                "scenario_axis_order": "physical_substep, environment, candidate, Fx/Fy/Fz/Mx/My/Mz",
                "interval_example": {"scenario": "hand_transition", "environment": 0,
                    "control_index_in_source_commands": 120 + start // 4,
                    "substep_indices": [1, 2, 3, 4], "physics_dt_s": raw.physics_dt,
                    "collision_counterpart": raw.contact9_collector.audit["terrain_filter"],
                    "candidate_names": list(CANDIDATES), "axes": "world", "units": ["N"] * 3 + ["N*m"] * 3,
                    "moment_reference": "same-substep candidate link origin",
                    "time_after_scenario_start_s": [row["time_s"] for row in hand_rows[start:start + 4]],
                    "wrench_4x9x6": hand_wrench[start:start + 4].tolist(),
                    "candidate_origins_4x9x3": [row["candidate_pos"][0].tolist() for row in hand_rows[start:start + 4]]}}
            report["independent_raw_patch_reconstruction"] = audit.summary()
            report["passed"] = bool(report["stable_recorded_action_window"]["passed"] and report["freefall"]["passed"]
                                    and report["friction_probe"]["passed"] and report["hand_transition"]["passed"]
                                    and report["independent_raw_patch_reconstruction"]["passed"])
            report["existing_collector_math_validation"] = {"path": str(ROOT / "outputs/contact9_collector_cpu_validation.json"),
                "scope": "Equal/opposite forces retain nonzero moment, same-time origin shift, inactive NaNs, actual expert raw patches, history/reset isolation",
                "separate_from_actual_gpu_physical_acceptance": True}
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        if audit is not None:
            audit.active = False
            report["independent_raw_patch_reconstruction"] = audit.summary()
        if raw is not None and previous_update is not None:
            raw.scene.update, raw._reset_idx = previous_update, previous_reset
        report.update(status="complete" if report["passed"] and failure is None else "failed", error=failure)
        report["passed"] = bool(report["passed"] and failure is None)
        write_json(output, report)
        print(json.dumps({"passed": report["passed"], "physical_acceptance_status": report["status"], "report": str(output)}), flush=True)
        if env is not None:
            env.close()
    if not report["passed"]:
        raise RuntimeError("Physical acceptance failed; inspect the explicit per-scenario result gates")


def cpu_self_test(args):
    import importlib.util
    import torch
    # Deliberately unrelated force and friction points, nonzero origin, two
    # sensors and NaN inactive storage catch centroid/offset/slot mistakes.
    scalar = np.array([2., 3., 5., np.nan])
    normal = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.], [np.nan] * 3])
    points = np.array([[1., 2., 1.], [1., 3., 0.], [1., 0., 0.], [np.nan] * 3])
    friction = np.array([[0., 4., 0.], [0., 0., 2.], [np.nan] * 3])
    friction_points = np.array([[2., 2., 0.], [0., 0., 1.], [np.nan] * 3])
    origins = np.array([[1., 2., 0.], [0., 0., 0.]])
    fn, ft, mn, mt = numpy_patch_wrench(scalar, points, normal, [2, 1], [0, 2],
                                        friction, friction_points, [1, 1], [0, 1], origins)
    assert np.array_equal(fn, [[3., 0., 2.], [0., 5., 0.]])
    assert np.array_equal(ft, [[0., 4., 0.], [0., 0., 2.]])
    assert np.array_equal(mn, [[0., 0., -3.], [0., 0., 5.]])
    assert np.array_equal(mt, [[0., 0., 4.], [0., 0., 0.]])
    asymmetric_scalar = np.array([75., 25.])
    asymmetric_points = np.array([[.1, 0., 0.], [-.1, 0., 0.]])
    asymmetric_normals = np.array([[0., 0., 1.], [0., 0., 1.]])
    empty = np.empty((0, 3))
    af, _, am, _ = numpy_patch_wrench(asymmetric_scalar, asymmetric_points, asymmetric_normals,
                                     [2], [0], empty, empty, [0], [0], np.zeros((1, 3)))
    swapped_f, _, swapped_m, _ = numpy_patch_wrench(asymmetric_scalar, asymmetric_points[::-1], asymmetric_normals,
                                                   [2], [0], empty, empty, [0], [0], np.zeros((1, 3)))
    assert np.allclose(af, [[0., 0., 100.]]) and np.allclose(am, [[0., -5., 0.]])
    assert np.allclose(swapped_f, af) and np.allclose(swapped_m, [[0., 5., 0.]])
    # The same asymmetric check also exercises the actual production reducer
    # on CPU; importing this standalone module starts no Isaac/GPU application.
    collector_path = ROOT / "work/InstinctLab/source/instinctlab/instinctlab/sensors/contact9_wrench.py"
    spec = importlib.util.spec_from_file_location("contact9_wrench_physics_cpu", collector_path)
    production = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(production)
    packed_force = torch.tensor(asymmetric_scalar[:, None] * asymmetric_normals)
    count, start = torch.tensor([2]), torch.tensor([0])
    # Padding keeps the final active index away from the deliberate capacity
    # boundary sentinel; the unused slot may contain non-finite data.
    packed_force = torch.cat((packed_force, torch.full((1, 3), torch.nan)))
    packed_point = torch.cat((torch.tensor(asymmetric_points), torch.full((1, 3), torch.nan)))
    pf, pm, pd = production.reduce_contact_patches(packed_force, packed_point, count, start,
                                                  torch.zeros((1, 3), dtype=torch.float64), slots_per_pair=4)
    assert pd["valid"].all() and np.allclose(pf.numpy(), af) and np.allclose(pm.numpy(), am)
    packed_point[:2] = packed_point[:2].flip(0)
    pf, pm, pd = production.reduce_contact_patches(packed_force, packed_point, count, start,
                                                  torch.zeros((1, 3), dtype=torch.float64), slots_per_pair=4)
    assert pd["valid"].all() and np.allclose(pf.numpy(), swapped_f) and np.allclose(pm.numpy(), swapped_m)
    bad_bounds_rejected = False
    try:
        numpy_patch_wrench(scalar, points, normal, [8, 0], [0, 0], friction, friction_points, [0, 0], [0, 0], origins)
    except ValueError:
        bad_bounds_rejected = True
    assert bad_bounds_rejected
    dataset = args.dataset.expanduser().resolve()
    p = load_npz(dataset / "physics_200hz.npz")
    state = source_state(p, 500)
    names = p["joint_names"].tolist()
    defaults = source_defaults(dataset, names)
    action_names = list(reversed(names))
    expected = (defaults + .25 * p["action"][2000])[::-1]
    target = targets_in_action_order(p["action"][2000], defaults, names, action_names)
    assert np.array_equal(target, expected)
    scale = np.linspace(.02, .2, 29)
    offset = defaults[::-1] + .013
    assert np.allclose(((target - offset) / scale) * scale + offset, target, atol=1.e-15)
    assert np.array_equal(p["action"][2000:2200], np.repeat(p["action"][2000:2200:4], 4, axis=0))
    report = {"passed": True, "kind": "cpu_helper_self_test_only", "gpu_physical_acceptance_run": False,
              "numpy_independent_normal_friction_separate_point_moments": True,
              "asymmetric_75N_25N_at_plus_minus_0_1m": {"total_force_N": af[0].tolist(),
                  "moment_Nm": am[0].tolist(), "swapped_points_moment_Nm": swapped_m[0].tolist(),
                  "actual_production_reducer_and_independent_numpy_both_verified": True},
              "inactive_nan_slots_ignored": True, "out_of_bounds_active_slots_rejected": bad_bounds_rejected,
              "source_frame500_state_physical_row": 1999, "source_frame500_state_time_s": float(p["time"][1999]),
              "recorded_next_action_row": 2000, "source_window_controls": [500, 549],
              "source_window_repeated_actions_consistent": True, "named_action_order_roundtrip": True,
              "initial_source_root_pos": state["root_pos"].tolist(), "stable_thresholds_fixed": STABLE_LIMITS}
    write_json(output_path(args.output), report)
    print(json.dumps(report), flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Instinct-Parkour-Contact9-Amp-G1-v0")
    parser.add_argument("--num_envs", "--num-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpu-self-test", action="store_true")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA, help="CPU self-test source only; GPU task uses its cfg dataset.")
    if "--cpu-self-test" in sys.argv:
        return cpu_self_test(parser.parse_args())
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, device="cuda:0")
    args = parser.parse_args()
    if args.num_envs <= 0:
        parser.error("--num_envs must be positive")
    app = None
    try:
        app = AppLauncher(args, fast_shutdown=True).app
        validate(args, app)
        return 0
    finally:
        if app is not None:
            app.close(wait_for_replicator=False)


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(exit_code)
