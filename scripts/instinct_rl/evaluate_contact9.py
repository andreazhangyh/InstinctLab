"""Evaluate a Contact9 checkpoint with deterministic closed-loop episodes.

Statistics are captured after physics and before automatic resets. This script
never calls learn(), optimizer.step(), or runner.save(). Use the same seed and
evaluation-mode settings for motion-only and wrench-AMP comparisons.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import traceback
from zoneinfo import ZoneInfo


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


class Contact9EpisodeAudit:
    """Accumulate real control intervals and seal terminal rows before reset."""

    def __init__(self, raw, requested_episodes):
        import torch
        self.torch, self.raw = torch, raw
        self.requested = requested_episodes
        self.n, self.device = raw.num_envs, raw.device
        base, remainder = divmod(self.requested, self.n)
        self.episode_quotas = [base + int(env < remainder) for env in range(self.n)]
        self.episode_counts = [0] * self.n
        self.dt, self.physics_dt = raw.step_dt, raw.physics_dt
        self.collector = raw.contact9_collector
        self.command = raw.command_manager.get_term("base_velocity")
        self.robot = raw.scene["robot"]
        self.names = list(self.collector.audit["candidate_names"])
        self.foot_ids = [self.robot.body_names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.steps = torch.zeros(self.n, dtype=torch.long, device=self.device)
        self.invalid_steps = torch.zeros_like(self.steps)
        self.max_stage = torch.zeros_like(self.steps)
        self.top_dwell = torch.zeros(self.n, device=self.device)
        self.landing_dwell = torch.zeros_like(self.top_dwell)
        self.landing_observed = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.fz_impulse = torch.zeros(self.n, 9, device=self.device)
        self.upward_impulse = torch.zeros_like(self.fz_impulse)
        self.valid_duration = torch.zeros_like(self.top_dwell)
        self.slip_speed_integral = torch.zeros_like(self.top_dwell)
        self.slip_support_time = torch.zeros_like(self.top_dwell)
        self.slip_peak = torch.zeros_like(self.top_dwell)
        self.slip_over_threshold_time = torch.zeros_like(self.top_dwell)
        self.action_square_difference = torch.zeros_like(self.top_dwell)
        self.action_pairs = torch.zeros_like(self.steps)
        self.previous_action = torch.zeros(self.n, raw.action_manager.total_action_dim, device=self.device)
        self.has_previous_action = torch.zeros(self.n, dtype=torch.bool, device=self.device)
        self.completed = []
        self.completed_observed = 0
        self.active = False
        self.control_step = 0

    def _point_slip(self):
        """Force-weighted contact-point tangential speed, measured at 50 Hz."""
        torch, collector = self.torch, self.collector
        force, points, normals, _, counts, starts = collector.view.get_contact_data(dt=self.physics_dt)
        rows = (collector.sensor_candidate < 2).nonzero(as_tuple=True)[0]
        envs, feet = collector.sensor_env[rows], collector.sensor_candidate[rows]
        counts = counts.reshape(-1)[rows].long()
        starts = starts.reshape(-1)[rows].long()
        slot = torch.arange(collector.slots_per_pair, device=self.device)
        indices = starts[:, None] + slot
        active = (slot < counts[:, None]) & (indices >= 0) & (indices < force.shape[0])
        index = indices.clamp(0, force.shape[0] - 1)
        fn = force.reshape(-1)[index]
        point, normal = points[index], normals[index]
        finite = torch.isfinite(point).all(-1) & torch.isfinite(normal).all(-1) & torch.isfinite(fn)
        active &= finite & (fn > 2.)
        weights = torch.where(active, fn, torch.zeros_like(fn))
        data = self.robot.data
        body_ids = torch.as_tensor(self.foot_ids, device=self.device)[feet]
        origin = data.body_link_pos_w[envs, body_ids]
        velocity = data.body_link_lin_vel_w[envs, body_ids]
        omega = data.body_link_ang_vel_w[envs, body_ids]
        point = torch.where(active[..., None], point, origin[:, None])
        normal = torch.where(active[..., None], normal, torch.zeros_like(normal))
        contact_velocity = velocity[:, None] + torch.cross(omega[:, None].expand_as(point), point - origin[:, None], dim=-1)
        tangent = contact_velocity - (contact_velocity * normal).sum(-1, keepdim=True) * normal
        speed = (torch.linalg.vector_norm(tangent, dim=-1) * weights).sum(-1) / weights.sum(-1).clamp(min=1.e-9)
        supported = (collector.latest_force_w[envs, feet, 2] > 20.) & (weights.sum(-1) > 0) & collector.interval_valid[envs]
        speeds = torch.zeros(self.n, 2, device=self.device)
        valid = torch.zeros(self.n, 2, dtype=torch.bool, device=self.device)
        speeds[envs, feet], valid[envs, feet] = speed, supported
        return speeds, valid

    def capture_interval(self, actions):
        if not self.active:
            return
        torch = self.torch
        self.command.refresh()
        valid = self.collector.interval_valid
        self.steps += 1
        self.invalid_steps += (~valid).long()
        self.valid_duration += valid.float() * self.dt
        fz = self.collector.interval_wrench_w[..., 2]
        self.fz_impulse += fz.sum(dim=1) * self.physics_dt * valid[:, None]
        self.upward_impulse += fz.clamp(min=0).sum(dim=1) * self.physics_dt * valid[:, None]
        self.max_stage = torch.maximum(self.max_stage, self.command.stage)
        self.top_dwell = torch.maximum(self.top_dwell, self.command.top_dwell)
        self.landing_dwell = torch.maximum(self.landing_dwell, self.command.landing_dwell)
        self.landing_observed |= (self.command.stage >= 2) & self.command.land_supported
        speeds, supported = self._point_slip()
        self.slip_speed_integral += (speeds * supported).sum(dim=1) * self.dt
        self.slip_support_time += supported.sum(dim=1) * self.dt
        self.slip_peak = torch.maximum(self.slip_peak, torch.where(supported, speeds, 0.).amax(dim=1))
        self.slip_over_threshold_time += ((speeds > .05) & supported).sum(dim=1) * self.dt
        delta = (actions - self.previous_action).square().mean(dim=1)
        self.action_square_difference += delta * self.has_previous_action
        self.action_pairs += self.has_previous_action.long()
        self.previous_action.copy_(actions)
        self.has_previous_action[:] = True

    def capture_terminal(self, env_ids):
        if not self.active:
            return
        ids = self.torch.as_tensor(env_ids, device=self.device, dtype=self.torch.long)
        flags = {name: self.raw.termination_manager.get_term(name)[ids].detach().cpu().tolist()
                 for name in self.raw.termination_manager.active_terms}
        for offset, env_id in enumerate(ids.detach().cpu().tolist()):
            self.completed_observed += 1
            # A global first-N completion rule over-samples environments that
            # fail quickly and can omit slower successful episodes entirely.
            # Each environment instead contributes its preassigned quota.
            if self.episode_counts[env_id] >= self.episode_quotas[env_id]:
                continue
            scalar = lambda value: float(value[env_id].item())
            terminal_flags = [name for name, values in flags.items() if values[offset]]
            success = bool(self.command.success[env_id].item())
            steps = int(self.steps[env_id].item())
            assert steps == int(self.raw.episode_length_buf[env_id].item()), "Pre-reset evaluation interval accounting drifted"
            support_time = scalar(self.slip_support_time)
            action_pairs = int(self.action_pairs[env_id].item())
            positive = self.upward_impulse[env_id].detach().cpu().tolist()
            signed = self.fz_impulse[env_id].detach().cpu().tolist()
            total_up = sum(positive)
            self.completed.append({
                "episode_index": len(self.completed), "env_id": env_id,
                "episode_index_in_environment": self.episode_counts[env_id],
                "terminal_control_step": self.control_step, "episode_steps": steps,
                "episode_seconds": steps * self.dt, "success": success,
                "max_stage": int(self.max_stage[env_id].item()),
                "box_top_reached": bool(self.max_stage[env_id].item() >= 2),
                "landing_support_observed": bool(self.landing_observed[env_id].item()),
                "landing_hold_completed": success,
                "top_support_hold_peak_s": scalar(self.top_dwell),
                "landing_support_hold_peak_s": scalar(self.landing_dwell),
                "termination_flags": terminal_flags,
                "failure_flags": [name for name in terminal_flags if name not in ("time_out", "traversal_success")],
                "outcome": "success" if success else "time_limit" if terminal_flags == ["time_out"] else "other_termination",
                "invalid_contact_intervals": int(self.invalid_steps[env_id].item()),
                "valid_contact_duration_s": scalar(self.valid_duration),
                "body_Fz_impulse_Ns": {name: {"signed": signed[j], "upward_positive": positive[j], "upward_share": positive[j] / total_up if total_up > 0 else None} for j, name in enumerate(self.names)},
                "foot_slip": {"mean_tangential_speed_m_s": scalar(self.slip_speed_integral) / support_time if support_time else None,
                              "peak_weighted_tangential_speed_m_s": scalar(self.slip_peak),
                              "supported_foot_time_s": support_time,
                              "foot_time_above_0_05_m_s": scalar(self.slip_over_threshold_time)},
                "action_smoothness": {"adjacent_action_pairs": action_pairs,
                                      "rms_action_increment": math.sqrt(scalar(self.action_square_difference) / action_pairs) if action_pairs else None},
                "captured_before_reset": True,
            })
            self.episode_counts[env_id] += 1
        self.reset_accumulators(ids)

    def reset_accumulators(self, ids):
        for field in ("steps", "invalid_steps", "max_stage", "top_dwell", "landing_dwell", "landing_observed", "fz_impulse", "upward_impulse", "valid_duration", "slip_speed_integral", "slip_support_time", "slip_peak", "slip_over_threshold_time", "action_square_difference", "action_pairs", "previous_action", "has_previous_action"):
            getattr(self, field)[ids] = 0

    def summary(self):
        episodes = self.completed
        sampling = {"episode_quotas_per_env": self.episode_quotas,
                    "episode_counts_per_env": self.episode_counts,
                    "all_env_quotas_met": self.episode_counts == self.episode_quotas,
                    "sampling_method": "Fixed episode quota per environment; ignore further episodes after its quota, wait for slower environments"}
        if not episodes:
            return {"completed_episodes": 0, **sampling}
        n = len(episodes)
        termination_counts = Counter(name for episode in episodes for name in episode["termination_flags"])
        slip_integral = sum(e["foot_slip"]["mean_tangential_speed_m_s"] * e["foot_slip"]["supported_foot_time_s"] for e in episodes if e["foot_slip"]["mean_tangential_speed_m_s"] is not None)
        support_time = sum(e["foot_slip"]["supported_foot_time_s"] for e in episodes)
        action_pairs = sum(e["action_smoothness"]["adjacent_action_pairs"] for e in episodes)
        action_square = sum(e["action_smoothness"]["rms_action_increment"] ** 2 * e["action_smoothness"]["adjacent_action_pairs"] for e in episodes if e["action_smoothness"]["rms_action_increment"] is not None)
        return {"completed_episodes": n, "completed_observed_including_final_batch": self.completed_observed,
                **sampling,
                "successes": sum(e["success"] for e in episodes), "success_rate": sum(e["success"] for e in episodes) / n,
                "box_top_rate": sum(e["box_top_reached"] for e in episodes) / n,
                "landing_support_rate": sum(e["landing_support_observed"] for e in episodes) / n,
                "mean_episode_seconds": sum(e["episode_seconds"] for e in episodes) / n,
                "mean_success_seconds": sum(e["episode_seconds"] for e in episodes if e["success"]) / sum(e["success"] for e in episodes) if any(e["success"] for e in episodes) else None,
                "termination_counts_overlapping": dict(termination_counts),
                "invalid_contact_intervals": sum(e["invalid_contact_intervals"] for e in episodes),
                "mean_supported_foot_tangential_speed_m_s": slip_integral / support_time if support_time else None,
                "rms_action_increment": math.sqrt(action_square / action_pairs) if action_pairs else None,
                "body_Fz_impulse_sum_Ns": {name: {kind: sum(e["body_Fz_impulse_Ns"][name][kind] for e in episodes) for kind in ("signed", "upward_positive")} for name in self.names}}


def evaluate(args, app):
    # Simulation/Omni imports follow AppLauncher initialization.
    import gymnasium as gym
    import torch
    from instinct_rl.runners import OnPolicyRunner
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab.utils.io import load_yaml
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    checkpoint_hash = digest(checkpoint)
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    cfg.seed = args.seed
    # Full-task success must always include the approach and climb, even when
    # training mixes first-frame resets with random reference states.
    cfg.contact9_first_frame_probability = 1.0
    changes = ["first-frame initialization forced for all evaluation episodes (RSI disabled)"]
    if not args.training_noise:
        cfg.observations.policy.enable_corruption = False
        reset = cfg.events.reset_base
        reset.params = dict(reset.params)
        reset.params.update(position_jitter=0., yaw_jitter=0., joint_jitter=0.)
        changes += ["policy observation corruption disabled", "reset position/yaw/joint jitter set to zero"]
    saved_agent = checkpoint.parent / "params/agent.yaml"
    if saved_agent.is_file():
        agent = load_yaml(str(saved_agent))
        agent_origin = str(saved_agent)
    else:
        agent_cfg = load_cfg_from_registry(args.task, "instinct_rl_cfg_entry_point")
        agent = agent_cfg.to_dict()
        agent_origin = "registered task runner configuration"
    agent["seed"], agent["device"] = args.seed, args.device
    agent.pop("ckpt_manipulator", None)
    agent.pop("ckpt_manipulator_kwargs", None)
    output = args.output.expanduser().resolve()
    if output.suffix != ".json":
        output = output / "evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "initializing", "task": args.task, "checkpoint": str(checkpoint),
              "checkpoint_sha256": checkpoint_hash, "seed": args.seed, "num_envs": args.num_envs,
              "requested_episodes": args.episodes, "deterministic_policy": True,
              "initialization": {"first_frame_probability": cfg.contact9_first_frame_probability,
                                 "rsi_enabled": False, "evaluation_scope": "complete traversal from the expert first frame"},
              "evaluation_configuration_changes": changes,
              "shared_evaluation_mode": "training noise" if args.training_noise else "observation corruption and reset jitter disabled identically across variants",
              "agent_config_origin": agent_origin, "optimizer_state_loaded": False, "training_invoked": False,
              "robot_usd": cfg.scene.robot.spawn.usd_path, "robot_usd_sha256": digest(cfg.scene.robot.spawn.usd_path),
              "metric_semantics": {"success": "Production traversal command.success sampled before automatic reset; terminated alone is not counted as falling.",
                                   "force": "Nine body-to-Terrain external wrenches, signed and positive upward Fz integrated over all four 5 ms substeps; invalid contact intervals excluded.",
                                   "slip": "50 Hz terminal-safe endpoint sample: per-foot normal-force-weighted contact-point tangential speed, v_link + omega cross (point-link_origin), under external Fz>20 N. Time denominator sums individual supported feet.",
                                   "action_smoothness": "RMS of successive raw policy-action differences over joints and within-episode action pairs; reset boundaries excluded.",
                                   "termination_flags": "Overlapping flags; success is a real terminal, time_out is truncated, and failure flags are reported separately."}}
    env = raw = audit = None
    original_reset = original_termination = None
    completed_steps = 0
    failure = None
    try:
        env = InstinctRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
        raw = env.unwrapped
        runner = OnPolicyRunner(env, agent, log_dir=None, device=args.device)
        # Runner.load has no load_optimizer argument. Use its normal loading
        # path with an ephemeral copy containing all model/normalizer states,
        # while omitting the two optimizer states. Never rewrite the checkpoint.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        omitted = [key for key in ("optimizer_state_dict", "discriminator_optimizer") if key in state]
        inference_state = {key: value for key, value in state.items() if key not in omitted}
        inference_state.setdefault("infos", None)
        with tempfile.TemporaryDirectory(prefix="contact9-eval-") as temp:
            lightweight = Path(temp) / "inference.pt"
            torch.save(inference_state, lightweight)
            runner.load(str(lightweight))
        del inference_state, state
        assert not runner.alg.optimizer.state
        if hasattr(runner.alg, "discriminator_optimizer"):
            assert not runner.alg.discriminator_optimizer.state
        policy = runner.get_inference_policy(device=raw.device)
        # Different discriminator widths consume different RNG draws during
        # construction. Re-seed after loading so both variants begin evaluation
        # with the same reset/noise seed, independent of those unused draws.
        raw.seed(args.seed)
        env.reset()
        report["evaluation_rng_reseeded_after_model_loading"] = True
        data = raw.scene["robot"].data
        report["initial_conditions_sha256"] = {
            name: hashlib.sha256(getattr(data, name).detach().cpu().contiguous().numpy().tobytes()).hexdigest()
            for name in ("root_link_pos_w", "root_link_quat_w", "root_link_lin_vel_w",
                         "root_link_ang_vel_w", "joint_pos", "joint_vel")
        }
        audit = Contact9EpisodeAudit(raw, args.episodes)
        original_reset, original_termination = raw._reset_idx, raw.termination_manager.compute
        current_actions = None

        def terminal_safe_statistics():
            result = original_termination()
            if current_actions is not None:
                audit.capture_interval(current_actions)
            return result

        def before_reset(env_ids):
            audit.capture_terminal(env_ids)
            return original_reset(env_ids)

        raw.termination_manager.compute = terminal_safe_statistics
        raw._reset_idx = before_reset
        audit.active = True
        obs, _ = env.get_observations()
        cap = args.max_steps or (math.ceil(args.episodes / args.num_envs) + 1) * raw.max_episode_length
        report.update(status="running", max_control_steps=cap, loaded_iteration=runner.current_learning_iteration,
                      omitted_checkpoint_fields=omitted, control_dt_s=raw.step_dt, physics_dt_s=raw.physics_dt,
                      include_wrench=bool(cfg.contact9_include_wrench))
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        for step in range(cap):
            if not app.is_running():
                raise RuntimeError("Simulation application closed before evaluation completed")
            audit.control_step = step + 1
            with torch.inference_mode():
                current_actions = policy(obs)
                if not torch.isfinite(current_actions).all():
                    raise RuntimeError("Checkpoint produced non-finite policy actions")
                obs, _, dones, _ = env.step(current_actions)
                runner.alg.actor_critic.reset(dones)
            completed_steps += 1
            if completed_steps % 100 == 0:
                progress = {"evaluation_step": completed_steps, **audit.summary()}
                print(json.dumps(progress), flush=True)
                report.update(control_steps=completed_steps, summary=audit.summary())
                output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            if len(audit.completed) >= args.episodes:
                break
        if len(audit.completed) != args.episodes or audit.episode_counts != audit.episode_quotas:
            raise RuntimeError(f"Step cap reached after only {len(audit.completed)}/{args.episodes} completed episodes")
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        if audit is not None:
            audit.active = False
        if raw is not None and original_reset is not None:
            raw._reset_idx = original_reset
            raw.termination_manager.compute = original_termination
        report.update(status="failed" if failure else "complete", error=failure, control_steps=completed_steps,
                      created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat())
        if audit is not None:
            report.update(summary=audit.summary(), episodes=audit.completed)
            report["contact_measurements_valid"] = report["summary"].get("invalid_contact_intervals", 0) == 0
            report["partial_active_episodes_excluded"] = True
        report["passed"] = bool(failure is None and audit is not None
                                and len(audit.completed) == args.episodes
                                and report.get("contact_measurements_valid", False))
        report["status"] = "complete" if report["passed"] else "failed"
        report["checkpoint_unchanged"] = digest(checkpoint) == checkpoint_hash
        output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if env is not None:
            env.close()
        print(json.dumps({"passed": report["passed"], "evaluation_status": report["status"], "report": str(output), "summary": report.get("summary")}), flush=True)
    if not report["passed"]:
        raise RuntimeError("Evaluation did not satisfy its explicit episode/contact-validity result gate")


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--num_envs", "--num-envs", type=int, default=128)
    parser.add_argument("--episodes", type=int, default=256)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--training-noise", action="store_true", help="Retain training observation corruption and reset jitter in both variants.")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, device="cuda:0")
    args = parser.parse_args()
    if args.num_envs <= 0 or args.episodes <= 0 or (args.max_steps is not None and args.max_steps <= 0):
        parser.error("Environment, episode and step limits must be positive")
    app = None
    try:
        app = AppLauncher(args, fast_shutdown=True).app
        evaluate(args, app)
        return 0
    finally:
        if app is not None:
            app.close(wait_for_replicator=False)


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
