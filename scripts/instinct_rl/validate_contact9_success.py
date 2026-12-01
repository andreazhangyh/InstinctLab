"""Validate the production success boundary, terminal reward and AMP reset path.

This is a boundary diagnostic, not a policy or traversal-success evaluation.
One source landing state (frame 1000) is written once and stage=2 explicitly
marks an assumed earlier box ascent. Actual physics, recorded targets and the
unchanged production 0.5 s landing hold must then trigger success naturally.
The recorded display tail is used ONLY here, never added to the AMP expert.
"""
from __future__ import annotations

import argparse
import ast
from datetime import datetime
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np

from validate_contact9_physics import (
    ROOT, DEFAULT_DATA, array, digest, load_npz, output_path, source_defaults,
    source_state, targets_in_action_order, write_json,
)


def feature_summary(value):
    value = np.asarray(value)
    return {"finite": bool(np.isfinite(value).all()),
            "nonzero": bool(np.isfinite(value).all() and np.any(value != 0)),
            "max_abs": float(np.abs(value).max()), "dimension": int(value.size),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest()}


def assess_record(record):
    if record is None:
        return {"passed": False, "checks": {"terminal_observed": False}}
    pre, same = record["pre_reset"], record.get("same_step", {})
    post = record.get("next_episode_first_nine", [])
    flags = pre["termination_flags"]
    checks = {
        "production_success_true": pre["command_success"] and pre["command_stage"] == 3,
        "natural_landing_hold_completed": pre["landing_dwell_s"] >= .5 and pre["land_supported"],
        "only_success_termination_flag": flags.get("traversal_success", False) and not any(
            value for name, value in flags.items() if name != "traversal_success"),
        "genuine_terminal_not_truncated": pre["terminated"] and not pre["truncated"],
        "success_reward_exactly_100": abs(pre["success_reward_after_dt"] - 100.) <= 1.e-5,
        "terminal_pre_reset_amp_valid": pre["amp_valid"] and pre["history_count"] == 10,
        "terminal_pre_reset_amp_nonzero_finite": pre["amp"]["finite"] and pre["amp"]["nonzero"],
        "wrapper_done_true": same.get("done", False),
        "bootstrap_timeout_mask_present_false": same.get("timeout_mask_present", False) and same.get("timeout_mask") is False,
        "same_step_terminal_amp_valid": same.get("amp_valid", False) and same.get("history_count") == 10,
        "same_step_terminal_amp_nonzero_finite": same.get("amp", {}).get("finite", False) and same.get("amp", {}).get("nonzero", False),
        "wrapper_routes_captured_terminal_amp": same.get("amp_equals_pre_reset", False) and same.get("observation_amp_equals_terminal_extra", False),
        "reset_history_count_zero": same.get("post_reset_history_count") == 0 and same.get("extra_post_reset_history_count") == 0,
        "reset_current_amp_zero": same.get("post_reset_current_amp_zero", False),
        "reset_command_stage_zero": same.get("post_reset_command_stage") == 0,
        "next_nine_steps_all_observed": len(post) == 9,
        "next_nine_history_counts_1_to_9": [row["history_count"] for row in post] == list(range(1, 10)),
        "next_nine_windows_invalid": len(post) == 9 and all(not row["amp_valid"] for row in post),
        "next_nine_real_intervals_valid": len(post) == 9 and all(row["collector_interval_valid"] for row in post),
        "next_nine_no_reset": len(post) == 9 and all(not row["done"] and row["episode_length"] == k for k, row in enumerate(post, 1)),
        "no_extra_reset": not record.get("extra_resets", []),
    }
    return {"passed": bool(all(checks.values())), "checks": checks}


def preset_landing_stage(command, raw):
    """Explicit diagnostic assumption; never forces support or success."""
    command.stage[:] = 2
    command.top_dwell[:] = .5
    command.landing_dwell[:] = 0.
    command.success[:] = False
    command.top_supported[:] = False
    command.land_supported[:] = False
    command.progress[:] = 0.
    command.milestone[:] = 0.
    command.initialized[:] = True
    command.previous_potential[:] = command._potential(command._local_root())
    command._last_refresh = int(raw.common_step_counter) - 1
    for key, value in (("stage", 2.), ("box_top_reached", 1.), ("traversal_success", 0.),
                       ("top_support_seconds", .5), ("landing_support_seconds", 0.)):
        command.metrics[key][:] = value


def validate(args, app):
    # Every simulator/task import follows AppLauncher startup.
    import gymnasium as gym
    import torch
    from isaaclab_tasks.utils import parse_env_cfg
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    output = output_path(args.output)
    report = {"passed": False, "status": "running", "kind": "production_success_boundary_diagnostic",
              "task": args.task, "num_envs": args.num_envs, "seed": args.seed,
              "created_at": datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
              "scope": "Preset stage 2 assumes prior box ascent. This tests genuine production landing success, reward, wrapper routing and reset isolation, NOT a policy completing the traversal.",
              "source_initial_frame": 1000, "source_initial_time_s": 20.,
              "source_landing_controls_available": [1000, 1029],
              "display_tail_used_only_for_diagnostic": True,
              "production_reward_termination_physics_and_reset_configuration_unchanged": True}
    write_json(output, report)
    env = raw = original_reset = None
    records = [None] * args.num_envs
    active = False
    global_step = 0
    failure = None
    try:
        cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
        cfg.seed = args.seed
        data = Path(cfg.contact9_dataset_path).resolve()
        p = load_npz(data / "physics_200hz.npz")
        state = source_state(p, 1000)
        names = p["joint_names"].tolist()
        defaults = source_defaults(data, names)
        commands = p["action"][::4]
        if len(commands) < 1030 or not np.array_equal(p["action"], np.repeat(commands, 4, axis=0)):
            raise ValueError("Recorded actions do not cover the explicit diagnostic tail")
        with torch.no_grad():
            env = InstinctRlVecEnvWrapper(gym.make(args.task, cfg=cfg))
            raw = env.unwrapped
            robot = raw.scene["robot"]
            command = raw.command_manager.get_term("base_velocity")
            term = raw.action_manager.get_term("joint_pos")
            action_names = list(term._joint_names)
            if raw.action_manager.total_action_dim != 29 or len(action_names) != 29:
                raise ValueError("Expected the unmodified 29 position-action interface")
            to = lambda value: torch.as_tensor(value, device=raw.device, dtype=torch.float32)
            scale = np.broadcast_to(array(term._scale) if torch.is_tensor(term._scale) else term._scale, (raw.num_envs, 29))
            offset = np.broadcast_to(array(term._offset) if torch.is_tensor(term._offset) else term._offset, (raw.num_envs, 29))
            if not np.isfinite(scale).all() or (np.abs(scale) < 1.e-12).any():
                raise ValueError("Invalid training action scale")
            source_ids = [robot.joint_names.index(name) for name in names]
            pose = np.tile(np.r_[state["root_pos"], state["root_quat_wxyz"]], (raw.num_envs, 1))
            pose[:, :3] += array(raw.scene.env_origins)
            velocity = np.tile(np.r_[state["root_lin_vel_w"], state["root_ang_vel_w"]], (raw.num_envs, 1))
            # The only state writes in the diagnostic. All later movement and
            # resets follow the production environment and real solver steps.
            robot.write_root_link_pose_to_sim(to(pose))
            robot.write_root_link_velocity_to_sim(to(velocity))
            robot.write_joint_state_to_sim(to(np.tile(state["q"], (raw.num_envs, 1))),
                                           to(np.tile(state["qd"], (raw.num_envs, 1))), joint_ids=source_ids)
            robot.set_joint_position_target(to(np.tile(defaults + .25 * commands[1000], (raw.num_envs, 1))), joint_ids=source_ids)
            robot.write_data_to_sim()
            raw.sim.forward()
            raw.scene.update(0.)
            preset_landing_stage(command, raw)
            original_reset = raw._reset_idx

            def before_reset(env_ids):
                ids = torch.as_tensor(env_ids, device=raw.device, dtype=torch.long).detach().cpu().tolist()
                if active:
                    for env_id in ids:
                        if records[env_id] is not None:
                            records[env_id]["extra_resets"].append({"global_control_step": global_step,
                                "termination_flags": {name: bool(raw.termination_manager.get_term(name)[env_id].item())
                                                      for name in raw.termination_manager.active_terms}})
                            continue
                        feature = array(raw._contact9_transition_policy[env_id])
                        success_value = float(raw.reward_manager._termwise_reward_buf["rewards"]["traversal_success"][env_id].item())
                        records[env_id] = {"env_id": env_id, "terminal_global_control_step": global_step,
                            "pre_reset": {"episode_steps": int(raw.episode_length_buf[env_id].item()),
                                "command_stage": int(command.stage[env_id].item()), "command_success": bool(command.success[env_id].item()),
                                "landing_dwell_s": float(command.landing_dwell[env_id].item()),
                                "land_supported": bool(command.land_supported[env_id].item()),
                                "termination_flags": {name: bool(raw.termination_manager.get_term(name)[env_id].item())
                                                      for name in raw.termination_manager.active_terms},
                                "terminated": bool(raw.termination_manager.terminated[env_id].item()),
                                "truncated": bool(raw.termination_manager.time_outs[env_id].item()),
                                "success_term_weighted_rate": success_value,
                                "success_reward_after_dt": success_value * raw.step_dt,
                                "amp_valid": bool(raw._contact9_transition_valid[env_id].item()),
                                "history_count": int(raw._contact9_transition_history_count[env_id].item()),
                                "amp": feature_summary(feature),
                                "endpoint_external_wrench_w_N_Nm": array(raw.contact9_collector.latest_wrench_w[env_id]).tolist(),
                                "mean_external_Fz_N_by_candidate": array(raw.contact9_collector.interval_wrench_w[env_id, :, :, 2].mean(0)).tolist()},
                            "next_episode_first_nine": [], "extra_resets": []}
                return original_reset(env_ids)

            raw._reset_idx = before_reset
            report.update(dataset=str(data), physics_source_sha256=digest(data / "physics_200hz.npz"),
                robot_usd=str(cfg.scene.robot.spawn.usd_path), robot_usd_sha256=digest(cfg.scene.robot.spawn.usd_path),
                source_joint_ids=source_ids, action_joint_names=action_names,
                control_dt_s=raw.step_dt, physics_dt_s=raw.physics_dt,
                production_success_weight=float(cfg.rewards.rewards.traversal_success.weight),
                production_success_timeout=bool(cfg.terminations.traversal_success.time_out),
                is_finite_horizon=bool(cfg.is_finite_horizon),
                expert_intervals=int(raw.contact9_expert.num_intervals),
                expert_maximum_time_s=int(raw.contact9_expert.num_intervals) * raw.step_dt,
                preset_stage={"stage": 2, "top_dwell_s": .5, "landing_dwell_s": 0., "initialized": True,
                              "support_and_success_flags": False, "assumption": "prior box ascent only; no contact, timer completion, reward or termination forced"},
                actual_reset_event_params=dict(cfg.events.reset_base.params))
            if int(raw.contact9_expert.num_intervals) != 1006:
                raise ValueError("AMP expert must retain only its accepted 1006 main intervals")
            active = True
            for index in range(39):
                if not app.is_running():
                    raise RuntimeError("Application closed before boundary validation completed")
                if index >= 30 and any(record is None for record in records):
                    break  # Never consume a landing source control >=1030.
                targets = []
                for env_id, record in enumerate(records):
                    control = 1000 + index if record is None else min(len(record["next_episode_first_nine"]), 8)
                    targets.append(targets_in_action_order(commands[control], defaults, names, action_names))
                target = np.stack(targets)
                actions = to((target - offset) / scale)
                term.process_actions(actions)
                if not np.allclose(array(term.processed_actions), target, atol=2.e-6, rtol=0):
                    raise RuntimeError("Actual training action transform changed a recorded target")
                global_step = index + 1
                _, _, dones, extras = env.step(actions)
                for env_id, record in enumerate(records):
                    if record is None:
                        continue
                    if record["terminal_global_control_step"] == global_step:
                        feature = array(extras["contact9_amp_policy"][env_id])
                        routed = array(extras["observations"]["amp_policy"][env_id])
                        feature_info = feature_summary(feature)
                        record["same_step"] = {"done": bool(dones[env_id].item()),
                            "timeout_mask_present": "time_outs" in extras,
                            "timeout_mask": bool(extras["time_outs"][env_id].item()) if "time_outs" in extras else None,
                            "amp_valid": bool(extras["contact9_amp_valid"][env_id].item()),
                            "history_count": int(extras["contact9_capture"]["history_count"][env_id].item()),
                            "amp": feature_info,
                            "amp_equals_pre_reset": feature_info["sha256"] == record["pre_reset"]["amp"]["sha256"],
                            "observation_amp_equals_terminal_extra": bool(np.array_equal(routed, feature)),
                            "post_reset_history_count": int(raw.contact9_history.count[env_id].item()),
                            "extra_post_reset_history_count": int(extras["contact9_capture"]["post_reset_history_count"][env_id].item()),
                            "post_reset_current_amp_zero": bool((raw._contact9_policy_observation[env_id] == 0).all().item()),
                            "post_reset_command_stage": int(command.stage[env_id].item())}
                    elif len(record["next_episode_first_nine"]) < 9:
                        record["next_episode_first_nine"].append({
                            "step_after_terminal": global_step - record["terminal_global_control_step"],
                            "history_count": int(extras["contact9_capture"]["history_count"][env_id].item()),
                            "amp_valid": bool(extras["contact9_amp_valid"][env_id].item()),
                            "collector_interval_valid": bool(raw.contact9_collector.interval_valid[env_id].item()),
                            "done": bool(dones[env_id].item()), "episode_length": int(raw.episode_length_buf[env_id].item())})
                if all(record is not None and len(record["next_episode_first_nine"]) == 9 for record in records):
                    break
            active = False
            report["per_env"] = [{"env_id": env_id, "record": record, **assess_record(record)}
                                 for env_id, record in enumerate(records)]
            report["passed"] = bool(all(row["passed"] for row in report["per_env"]))
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"
        raise
    finally:
        active = False
        if raw is not None and original_reset is not None:
            raw._reset_idx = original_reset
        if "per_env" not in report:
            report["per_env"] = [{"env_id": env_id, "record": record, **assess_record(record)}
                                 for env_id, record in enumerate(records)]
        report["passed"] = bool(report["passed"] and failure is None)
        report.update(status="complete" if report["passed"] else "failed", error=failure, actual_control_steps=global_step)
        write_json(output, report)
        print(json.dumps({"passed": report["passed"], "success_boundary_status": report["status"], "report": str(output),
                          "terminal_steps": [record["terminal_global_control_step"] if record else None for record in records]}), flush=True)
        if env is not None:
            env.close()
    if not report["passed"]:
        raise RuntimeError("Production success-boundary result gate failed; inspect per-environment checks")


def cpu_self_test(args):
    """Exercise actual production refresh on measured tail, plus result gates."""
    import copy
    import torch

    class CommandContext:
        def __init__(self, cfg, env):
            self.cfg, self._env = cfg, env
            self.num_envs, self.device = env.num_envs, env.device
            self.metrics = {}

    class Scene(SimpleNamespace):
        def __getitem__(self, name):
            return getattr(self, name)

    mdp = ROOT / "work/InstinctLab/source/instinctlab/instinctlab/tasks/parkour/mdp"
    spec = importlib.util.spec_from_file_location("contact9_success_layout_cpu", mdp / "contact9_layout.py")
    layout = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(layout)
    tree = ast.parse((mdp / "contact9.py").read_text())
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Contact9TraversalCommand")
    scope = {"CommandTerm": CommandContext, "torch": torch, "load_contact9_layout": layout.load_contact9_layout}
    exec(compile(ast.Module(body=[cls], type_ignores=[]), str(mdp / "contact9.py"), "exec"), scope)
    p = load_npz(args.dataset / "physics_200hz.npz")
    source_state(p, 1000)
    robot = SimpleNamespace(body_names=["left_ankle_roll_link", "right_ankle_roll_link"], data=SimpleNamespace(
        root_pos_w=torch.zeros(4, 3), body_link_pos_w=torch.zeros(4, 2, 3)))
    raw = SimpleNamespace(num_envs=4, device="cpu", step_dt=.02, common_step_counter=0,
        cfg=SimpleNamespace(contact9_dataset_path=str(args.dataset)),
        scene=Scene(robot=robot, env_origins=torch.zeros(4, 3)),
        contact9_collector=SimpleNamespace(latest_force_w=torch.zeros(4, 9, 3)))
    command = scope["Contact9TraversalCommand"](SimpleNamespace(asset_name="robot", support_dwell_s=.5), raw)
    robot.data.root_pos_w[:] = torch.from_numpy(p["root_pos"][3999])
    preset_landing_stage(command, raw)
    first_success = [None] * 4
    for step in range(1, 31):
        row = 4 * (1000 + step) - 1
        raw.common_step_counter = step
        robot.data.root_pos_w[:] = torch.from_numpy(p["root_pos"][row])
        robot.data.body_link_pos_w[:] = torch.from_numpy(p["body_pos_w"][row, :2])
        raw.contact9_collector.latest_force_w[:] = torch.from_numpy(p["normal_force_w"][row] + p["friction_force_w"][row])
        # Synthetic delayed support tests asynchronous bookkeeping; these
        # delayed masks are CPU tests only, never the GPU diagnostic.
        for env_id in range(4):
            if step <= env_id:
                raw.contact9_collector.latest_force_w[env_id, :2] = 0.
        command.refresh()
        for env_id in range(4):
            if command.success[env_id] and first_success[env_id] is None:
                first_success[env_id] = step
    assert first_success == [25, 26, 27, 28], first_success
    good = {"pre_reset": {"command_success": True, "command_stage": 3, "landing_dwell_s": .5000001, "land_supported": True,
               "termination_flags": {"traversal_success": True, "time_out": False}, "terminated": True, "truncated": False,
               "success_reward_after_dt": 100., "amp_valid": True, "history_count": 10,
               "amp": {"finite": True, "nonzero": True}},
            "same_step": {"done": True, "timeout_mask_present": True, "timeout_mask": False,
               "amp_valid": True, "history_count": 10, "amp": {"finite": True, "nonzero": True},
               "amp_equals_pre_reset": True, "observation_amp_equals_terminal_extra": True,
               "post_reset_history_count": 0, "extra_post_reset_history_count": 0,
               "post_reset_current_amp_zero": True, "post_reset_command_stage": 0},
            "next_episode_first_nine": [{"history_count": k, "amp_valid": False,
               "collector_interval_valid": True, "done": False, "episode_length": k} for k in range(1, 10)], "extra_resets": []}
    assert assess_record(good)["passed"]
    negative = {}
    for name, section, key, value in (("timeout_bootstrap", "same_step", "timeout_mask", True),
                                     ("wrong_reward", "pre_reset", "success_reward_after_dt", 20.),
                                     ("terminal_history_short", "pre_reset", "history_count", 9),
                                     ("reset_history_leak", "same_step", "post_reset_history_count", 10),
                                     ("terminal_features_replaced", "same_step", "amp_equals_pre_reset", False)):
        bad = copy.deepcopy(good)
        bad[section][key] = value
        assert not assess_record(bad)["passed"]
        negative[name] = True
    bad = copy.deepcopy(good)
    bad["next_episode_first_nine"][0]["amp_valid"] = True
    assert not assess_record(bad)["passed"]
    negative["early_post_reset_amp_valid"] = True
    report = {"passed": True, "kind": "cpu_success_boundary_helpers_only", "gpu_physics_run": False,
        "actual_production_command_refresh_on_measured_tail": True,
        "measured_landing_plus_cpu_only_delayed_support_success_steps": first_success,
        "production_command_source_sha256": digest(mdp / "contact9.py"),
        "source_frame1000_physics_row": 3999, "source_window_controls": [1000, 1029],
        "display_tail_not_added_to_amp_loader": True, "bad_boundary_results_rejected": negative,
        "scope": "Recorded kinematics and forces with actual production refresh, not real solver or wrapper validation"}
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
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATA, help="CPU self-test source only")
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
    code = 1
    try:
        code = main()
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
