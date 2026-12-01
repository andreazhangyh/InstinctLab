"""Record deterministic custom-G1 inference and audit real contact/termination data.

Uses the training task, including its physical parameters, randomizations and
terminations. It never invokes learn(), saves a checkpoint, or opens an editor.
Terminal sensor samples are captured immediately before the normal auto-reset.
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
import time
import traceback
from zoneinfo import ZoneInfo

import numpy as np


TASK_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_STATUS = TASK_ROOT / "outputs/headless_training_status.json"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def checkpoint_path(args):
    run = args.run_directory
    if run is None:
        run = Path(json.loads(args.training_status.read_text())["run_directory"])
    run = run.expanduser().resolve()
    if args.checkpoint is not None:
        selected = args.checkpoint.expanduser()
        selected = selected if selected.is_absolute() else run / selected
    else:
        candidates = []
        for path in run.glob("model_*.pt"):
            match = re.fullmatch(r"model_(\d+)\.pt", path.name)
            if match and path.stat().st_size > 0 and time.time() - path.stat().st_mtime >= 5:
                candidates.append((int(match.group(1)), path))
        if not candidates:
            raise FileNotFoundError(f"No checkpoint stable for at least five seconds in {run}")
        selected = max(candidates, key=lambda item: item[0])[1]
    selected = selected.resolve()
    before = selected.stat()
    if before.st_size == 0 or time.time() - before.st_mtime < 5:
        raise RuntimeError(f"Checkpoint is empty or still being written: {selected}")
    checksum = digest(selected)
    after = selected.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise RuntimeError(f"Checkpoint changed while checking integrity: {selected}")
    match = re.fullmatch(r"model_(\d+)\.pt", selected.name)
    if match is None:
        raise ValueError("Expected a numbered model_<iteration>.pt checkpoint")
    return selected, int(match.group(1)), checksum


def array(tensor):
    return tensor.detach().cpu().numpy()


class ContactAudit:
    def __init__(self, env, threshold):
        self.env = env
        self.threshold = threshold
        self.active = False
        self.step = -1
        self.samples = 0
        self.sensor = env.scene["contact_forces"]
        self.names = list(self.sensor.body_names)
        self.feet = [self.names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
        bodies = len(self.names)
        self.contact_count = np.zeros(bodies, dtype=np.int64)
        self.history_contact_count = np.zeros(bodies, dtype=np.int64)
        self.force_sum = np.zeros(bodies)
        self.force_max = np.zeros(bodies)
        self.air_sum = np.zeros(bodies)
        self.air_max = np.zeros(bodies)
        self.air_positive = np.zeros(bodies, dtype=np.int64)
        self.contact_time_sum = np.zeros(bodies)
        self.contact_time_max = np.zeros(bodies)
        self.samples_per_env = np.zeros(env.num_envs, dtype=np.int64)
        self.root_height_sum = np.zeros(env.num_envs)
        self.root_height_min = np.full(env.num_envs, np.inf)
        self.root_height_max = np.full(env.num_envs, -np.inf)
        self.done_counts = np.zeros(env.num_envs, dtype=np.int64)
        self.termination_counts = {name: np.zeros(env.num_envs, dtype=np.int64)
                                   for name in env.termination_manager.active_terms}
        self.env0_series = []

    def capture(self, env_ids, terminal=False):
        if not self.active or len(env_ids) == 0:
            return
        ids = array(env_ids).astype(int)
        data = self.sensor.data
        forces = array(data.net_forces_w[env_ids].norm(dim=-1))
        history_forces = array(data.net_forces_w_history[env_ids].norm(dim=-1).amax(dim=1))
        if data.current_air_time is None or data.current_contact_time is None:
            raise RuntimeError("The original contact sensor must have track_air_time=True")
        air = array(data.current_air_time[env_ids])
        contact_time = array(data.current_contact_time[env_ids])
        robot = self.env.scene["robot"]
        root_z = robot.data.root_pos_w[env_ids, 2]
        # Exactly the frame used by this task's root_height termination.
        height = array(root_z - self.env.scene.env_origins[env_ids, 2].clamp(max=0.0))
        self.samples += len(ids)
        self.samples_per_env[ids] += 1
        self.contact_count += (forces > self.threshold).sum(axis=0)
        self.history_contact_count += (history_forces > self.threshold).sum(axis=0)
        self.force_sum += forces.sum(axis=0)
        self.force_max = np.maximum(self.force_max, forces.max(axis=0))
        self.air_sum += air.sum(axis=0)
        self.air_max = np.maximum(self.air_max, air.max(axis=0))
        self.air_positive += (air > 0).sum(axis=0)
        self.contact_time_sum += contact_time.sum(axis=0)
        self.contact_time_max = np.maximum(self.contact_time_max, contact_time.max(axis=0))
        self.root_height_sum[ids] += height
        self.root_height_min[ids] = np.minimum(self.root_height_min[ids], height)
        self.root_height_max[ids] = np.maximum(self.root_height_max[ids], height)
        if terminal:
            for name, counts in self.termination_counts.items():
                counts[ids] += array(self.env.termination_manager.get_term(name)[env_ids]).astype(np.int64)
        if 0 in ids:
            row = list(ids).index(0)
            self.env0_series.append({
                "control_step": self.step + 1, "time_s": (self.step + 1) * self.env.step_dt,
                "sample_before_auto_reset": terminal, "root_height_m": float(height[row]),
                "feet": {self.names[body]: {
                    "force_norm_N": float(forces[row, body]),
                    "history_max_force_norm_N": float(history_forces[row, body]),
                    "current_air_time_s": float(air[row, body]),
                    "current_contact_time_s": float(contact_time[row, body]),
                } for body in self.feet},
            })

    def summary(self):
        denominator = max(self.samples, 1)
        bodies = {}
        for i, name in enumerate(self.names):
            bodies[name] = {
                "force_above_threshold_fraction": float(self.contact_count[i] / denominator),
                "history_force_above_threshold_fraction": float(self.history_contact_count[i] / denominator),
                "mean_force_norm_N": float(self.force_sum[i] / denominator),
                "maximum_force_norm_N": float(self.force_max[i]),
                "mean_current_air_time_s": float(self.air_sum[i] / denominator),
                "maximum_current_air_time_s": float(self.air_max[i]),
                "nonzero_air_time_fraction": float(self.air_positive[i] / denominator),
                "mean_current_contact_time_s": float(self.contact_time_sum[i] / denominator),
                "maximum_current_contact_time_s": float(self.contact_time_max[i]),
            }
        root_height = []
        for env_id, count in enumerate(self.samples_per_env):
            root_height.append({"env_id": env_id, "samples": int(count),
                                "minimum_m": float(self.root_height_min[env_id]) if count else None,
                                "mean_m": float(self.root_height_sum[env_id] / count) if count else None,
                                "maximum_m": float(self.root_height_max[env_id]) if count else None})
        return {
            "measurement": {
                "sample_period_s": self.env.step_dt, "total_env_step_samples": self.samples,
                "contact_force_threshold_N": self.threshold,
                "timing": "Terminal states sampled before normal auto-reset; surviving states sampled after step.",
                "contact_history_length": self.sensor.cfg.history_length,
                "sensor_update_period_s": self.sensor.cfg.update_period,
                "force_scope": "Net contact force across all counterparts; no ground-only filtering.",
                "root_height_frame": "root_pos_w.z - clamp(scene.env_origins.z, max=0), matching the actual termination",
            },
            "per_body": bodies, "root_height": root_height,
            "done_counts_per_env": self.done_counts.tolist(),
            "termination_flags_not_mutually_exclusive": True,
            "termination_counts_per_env": {name: counts.tolist() for name, counts in self.termination_counts.items()},
            "env0_time_series": sorted(self.env0_series, key=lambda row: row["control_step"]),
        }


def run_recording(args, checkpoint, iteration, checksum, app):
    # Isaac/Omni modules must be imported after AppLauncher starts the app.
    import gymnasium as gym
    import torch

    from instinct_rl.runners import OnPolicyRunner
    from isaaclab.envs import ViewerCfg
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry

    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    env_cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    env_cfg.seed = args.seed
    terrain = env_cfg.scene.terrain.terrain_generator
    original_terrain = {"num_rows": terrain.num_rows, "num_cols": terrain.num_cols,
                        "max_init_terrain_level": env_cfg.scene.terrain.max_init_terrain_level}
    if args.terrain_rows is not None:
        terrain.num_rows = args.terrain_rows
        env_cfg.scene.terrain.max_init_terrain_level = min(
            env_cfg.scene.terrain.max_init_terrain_level, terrain.num_rows - 1
        )
    if args.terrain_cols is not None:
        terrain.num_cols = args.terrain_cols
    env_cfg.viewer = ViewerCfg(
        eye=(2.8, 2.8, 1.5), lookat=(0.0, 0.0, -0.1),
        origin_type="asset_root", asset_name="robot", env_index=0,
        resolution=(args.width, args.height),
    )
    agent_cfg = load_cfg_from_registry(args.task, "instinct_rl_cfg_entry_point")
    agent_cfg.seed = args.seed
    agent_cfg.device = args.device
    agent = agent_cfg.to_dict()
    # A recording never runs checkpoint manipulation/save hooks.
    agent.pop("ckpt_manipulator", None)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    basename = f"inference_model_{iteration}"
    video_path = args.output_dir / f"{basename}.mp4"
    report_path = args.output_dir / f"{basename}_audit.json"
    report = {
        "status": "initializing", "task": args.task, "checkpoint": str(checkpoint),
        "checkpoint_iteration": iteration, "checkpoint_sha256": checksum,
        "deterministic_policy": True, "num_envs": args.num_envs, "requested_control_steps": args.steps,
        "seed": args.seed, "headless": args.headless, "device": args.device,
        "video": str(video_path.resolve()), "camera_tracks": "robot root, env 0",
        "camera_resolution": [args.width, args.height],
        "usd": env_cfg.scene.robot.spawn.usd_path,
        "usd_sha256": digest(env_cfg.scene.robot.spawn.usd_path),
        "physics_configuration_changes": [], "terminations_removed": [],
        "randomizations_and_observation_noise": "Original training task settings retained.",
        "terrain": {"original": original_terrain,
                    "actual": {"num_rows": terrain.num_rows, "num_cols": terrain.num_cols,
                               "max_init_terrain_level": env_cfg.scene.terrain.max_init_terrain_level},
                    "types": list(terrain.sub_terrains),
                    "note": "Only terrain grid dimensions and the valid initial-level bound may differ; all terrain types, walls, difficulty ranges and curriculum remain configured."},
    }
    env = None
    raw = None
    audit = None
    original_reset = None
    completed = 0
    error_message = None
    try:
        raw_env = gym.make(args.task, cfg=env_cfg, render_mode="rgb_array")
        raw = raw_env.unwrapped
        fps = round(1.0 / raw.step_dt)
        recorder = gym.wrappers.RecordVideo(
            raw_env, video_folder=str(args.output_dir), episode_trigger=lambda episode: False,
            video_length=args.steps, name_prefix=basename, fps=fps, disable_logger=True,
        )
        env = InstinctRlVecEnvWrapper(recorder)
        runner = OnPolicyRunner(env, agent, log_dir=None, device=args.device)
        runner.load(str(checkpoint))
        policy = runner.get_inference_policy(device=raw.device)
        report.update(loaded_iteration=runner.current_learning_iteration, control_step_s=raw.step_dt, video_fps=fps)
        audit = ContactAudit(raw, args.contact_threshold)
        original_reset = raw._reset_idx

        def observed_reset(env_ids):
            audit.capture(env_ids, terminal=True)
            return original_reset(env_ids)

        raw._reset_idx = observed_reset
        # Warm up RGB without advancing simulation or recording blank startup frames.
        frame = None
        for _ in range(12):
            raw.sim.render()
            frame = raw.render()
        if frame is None or frame.size == 0 or not np.any(frame):
            raise RuntimeError("RGB renderer still returns blank frames after warm-up")
        report["rgb_warmup_shape"] = list(frame.shape)
        obs, _ = env.get_observations()
        # Public Gymnasium API gives the exact requested filename. No initial
        # reset frame is captured: 1000 post-step frames at 50 fps is 20 seconds.
        recorder.start_recording(basename)
        audit.active = True
        report["status"] = "recording"
        for step in range(args.steps):
            if not app.is_running():
                raise RuntimeError(f"Simulation closed at control step {step}")
            audit.step = step
            with torch.inference_mode():
                actions = policy(obs)
                obs, _, dones, _ = env.step(actions)
            audit.done_counts += array(dones).astype(np.int64)
            audit.capture((dones == 0).nonzero(as_tuple=True)[0])
            runner.alg.actor_critic.reset(dones)
            completed += 1
            if completed % 100 == 0:
                print(json.dumps({"recorded_steps": completed, "requested_steps": args.steps,
                                  "video": str(video_path)}), flush=True)
    except BaseException as error:
        error_message = f"{type(error).__name__}: {error}"
        raise
    finally:
        if audit is not None:
            audit.active = False
        if original_reset is not None:
            raw._reset_idx = original_reset
        close_error = None
        try:
            if env is not None:
                env.close()  # RecordVideo flushes and encodes its frames here.
            elif raw is not None:
                raw.close()
        except BaseException as error:
            close_error = f"{type(error).__name__}: {error}"
            raise
        finally:
            report.update(completed_control_steps=completed,
                          created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
                          error=error_message, close_error=close_error,
                          video_bytes=video_path.stat().st_size if video_path.exists() else 0)
            report["status"] = "complete" if not error_message and not close_error and completed == args.steps and report["video_bytes"] > 0 else "failed"
            if audit is not None:
                report["contact_audit"] = audit.summary()
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
            print(json.dumps({"status": report["status"], "checkpoint": str(checkpoint),
                              "iteration": iteration, "video": str(video_path), "audit": str(report_path),
                              "steps": completed}), flush=True)
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError(f"RecordVideo did not save a usable file: {video_path}")


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Instinct-Parkour-Target-Amp-G1-Omni-v0")
    parser.add_argument("--checkpoint", type=Path, help="Numbered checkpoint path, or name relative to run directory.")
    parser.add_argument("--run-directory", type=Path)
    parser.add_argument("--training-status", type=Path, default=DEFAULT_STATUS)
    parser.add_argument("--output-dir", type=Path, default=TASK_ROOT / "outputs")
    parser.add_argument("--num-envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--terrain-rows", type=int, default=4,
                        help="Recorded in audit; default shrinks the training grid from 10 to 4 rows.")
    parser.add_argument("--terrain-cols", type=int, default=20)
    parser.add_argument("--contact-threshold", type=float, default=1.0, help="Newtons; measurement only.")
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, device="cuda:0")
    args = parser.parse_args()
    if min(args.num_envs, args.steps, args.width, args.height, args.terrain_rows, args.terrain_cols) <= 0:
        parser.error("Environment count, steps, image and terrain sizes must be positive")
    args.enable_cameras = True
    checkpoint, iteration, checksum = checkpoint_path(args)
    print(json.dumps({"checkpoint": str(checkpoint), "iteration": iteration,
                      "checkpoint_sha256": checksum}), flush=True)
    app = None
    exit_code = 0
    try:
        # Fast Kit shutdown can terminate Python from inside app.close(), losing
        # exception status. Match the validated runtime launcher's teardown.
        app = AppLauncher(args, fast_shutdown=False).app
        run_recording(args, checkpoint, iteration, checksum, app)
    except BaseException:
        traceback.print_exc()
        exit_code = 1
    finally:
        shutdown_error = None
        if app is not None:
            try:
                app.close()
            except BaseException:
                shutdown_error = traceback.format_exc()
                print(shutdown_error, file=sys.stderr, flush=True)
                exit_code = 1
        # The recording audit is already on disk before native app shutdown.
        # Annotate graceful completion if Python control returns normally.
        report_path = args.output_dir / f"inference_model_{iteration}_audit.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text())
            report["application_shutdown"] = shutdown_error or "completed"
            if shutdown_error:
                report["status"] = "failed"
            report_path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return exit_code


if __name__ == "__main__":
    exit_code = 1
    try:
        exit_code = main()
    except SystemExit as error:
        exit_code = error.code if isinstance(error.code, int) else 1
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    # Avoid Sim 5.1 native background-thread teardown during CPython's second
    # finalization pass, while preserving our actual recording result.
    os._exit(exit_code)
