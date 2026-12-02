"""Record a real Contact9 policy with terminal-safe normal-contact arrows.

Example (run with the Isaac/Instinct environment's Python)::

    python record_contact9_inference.py --task Instinct-Parkour-Contact9-Amp-G1-v0 \
        --checkpoint /path/model_1000.pt --output-dir /path/video \
        --steps 1250 --seed 42 --headless --enable_cameras

Only policy actions drive the production task. Every video frame is rendered
after Contact9 seals its four real 5 ms substeps and before automatic reset.
The NPZ preserves unscaled full wrenches and raw endpoint normal patches;
display thresholds and arrow clipping never modify those measurements.
``--self-test`` exercises geometry and hook ordering without importing Isaac.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np


CANDIDATES = ("left_foot", "right_foot", "left_hand", "right_hand", "left_knee",
              "right_knee", "left_elbow", "right_elbow", "pelvis")
BODY_NAMES = ("left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link",
              "right_wrist_yaw_link", "left_knee_link", "right_knee_link",
              "left_elbow_link", "right_elbow_link", "pelvis")
COLORS = ((.05, .85, 1.), (1., .55, .08), (.25, 1., .25), (1., .23, .65),
          (.9, .9, .1), (.7, .35, 1.), (.2, .8, .65), (.9, .5, .3), (1., 1., 1.))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def array(value):
    # Independent host storage is essential: automatic reset clears live data.
    return value.detach().cpu().numpy().copy()


def unpack_normal_patches(scalar, points, normals, separations, counts, starts,
                          sensor_env, sensor_candidate, env_index=0):
    """Unpack only active PhysX entries using its explicit sensor-row mapping."""
    counts, starts = np.asarray(counts).reshape(-1), np.asarray(starts).reshape(-1)
    scalar, separations = np.asarray(scalar).reshape(-1), np.asarray(separations).reshape(-1)
    sensor_env, sensor_candidate = np.asarray(sensor_env), np.asarray(sensor_candidate)
    rows = np.flatnonzero(sensor_env == env_index)
    if sorted(sensor_candidate[rows].tolist()) != list(range(9)):
        raise RuntimeError("The recorded environment must have one sensor row per Contact9 candidate")
    indices, candidates, sensor_rows = [], [], []
    for row in rows:
        count, start = int(counts[row]), int(starts[row])
        if count < 0 or (count and (start < 0 or start + count > len(scalar))):
            raise RuntimeError("Active normal patch indices are outside the packed PhysX buffer")
        indices.extend(range(start, start + count))
        candidates.extend([int(sensor_candidate[row])] * count)
        sensor_rows.extend([int(row)] * count)
    index = np.asarray(indices, dtype=np.int64)
    result = {"scalar_N": scalar[index].copy(), "point_w_m": np.asarray(points)[index].copy(),
              "normal_w": np.asarray(normals)[index].copy(), "separation_m": separations[index].copy(),
              "candidate_index": np.asarray(candidates, dtype=np.int32),
              "sensor_row": np.asarray(sensor_rows, dtype=np.int32)}
    for name in ("scalar_N", "point_w_m", "normal_w", "separation_m"):
        if not np.isfinite(result[name]).all():
            raise RuntimeError("Non-finite active normal contact data: " + name)
    result["force_w_N"] = result["scalar_N"][:, None] * result["normal_w"]
    return result


def arrow_transforms(points, vectors, scale, max_length):
    """World-space transforms for +Z cylinders/cones; tails stay at contacts."""
    points, vectors = np.asarray(points, dtype=np.float64), np.asarray(vectors, dtype=np.float64)
    norm = np.linalg.norm(vectors, axis=-1)
    if np.any(norm <= 0) or not np.isfinite(norm).all():
        raise ValueError("Visible arrows require finite nonzero force vectors")
    direction = vectors / norm[:, None]
    raw_length = norm * scale
    length = np.minimum(raw_length, max_length)
    # Quaternion rotating +Z to direction. The antiparallel case is explicit.
    quat = np.column_stack((1. + direction[:, 2], -direction[:, 1], direction[:, 0], np.zeros(len(norm))))
    opposite = np.linalg.norm(quat, axis=-1) < 1.e-12
    quat[opposite] = (0., 1., 0., 0.)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    head_length = np.minimum(.045, .3 * length)
    shaft_length = length - head_length
    shaft_position = points + direction * (shaft_length / 2.)[:, None]
    head_position = points + direction * (shaft_length + head_length / 2.)[:, None]
    shaft_scale = np.column_stack((np.ones(len(norm)), np.ones(len(norm)), shaft_length))
    head_scale = np.column_stack((np.ones(len(norm)), np.ones(len(norm)), head_length))
    return {"orientations": quat.astype(np.float32), "shaft_positions": shaft_position.astype(np.float32),
            "head_positions": head_position.astype(np.float32), "shaft_scales": shaft_scale.astype(np.float32),
            "head_scales": head_scale.astype(np.float32), "length_m": length,
            "clipped": raw_length > max_length}


class PreResetCaptureHook:
    """An outer observer of the production seal/termination call, not a reset."""

    def __init__(self, raw, original_compute, capture):
        self.raw, self.original_compute, self.capture = raw, original_compute, capture
        self.active = False

    def __call__(self):
        result = self.original_compute()
        if self.active and self.raw._contact9_stepping:
            if not self.raw._contact9_finalized:
                raise RuntimeError("Contact9 must seal the interval before rendering")
            self.capture(result)
        return result


class NormalMarkers:
    """Native, non-colliding PointInstancer markers, with no asset downloads."""

    def __init__(self):
        import isaaclab.sim as sim_utils
        from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg
        self.groups = {}
        for group in ("points", "shafts", "heads"):
            prototypes = {}
            for name, color in zip(CANDIDATES, COLORS):
                material = sim_utils.PreviewSurfaceCfg(diffuse_color=color, roughness=.8)
                if group == "points":
                    prototype = sim_utils.SphereCfg(radius=.007, visual_material=material)
                elif group == "shafts":
                    prototype = sim_utils.CylinderCfg(radius=.003, height=1., axis="Z", visual_material=material)
                else:
                    prototype = sim_utils.ConeCfg(radius=.009, height=1., axis="Z", visual_material=material)
                prototypes[name] = prototype
            self.groups[group] = VisualizationMarkers(VisualizationMarkersCfg(
                prim_path="/Visuals/Contact9Inference/" + group, markers=prototypes))
        self.hide()

    def hide(self):
        for marker in self.groups.values():
            marker.set_visibility(False)

    def draw(self, patches, args):
        selected = (patches["scalar_N"] >= args.normal_threshold) & (np.linalg.norm(patches["force_w_N"], axis=-1) > 0)
        self.hide()
        if not selected.any():
            return selected, 0
        points, candidate = patches["point_w_m"][selected], patches["candidate_index"][selected]
        transforms = arrow_transforms(points, patches["force_w_N"][selected], args.arrow_scale, args.arrow_max_length)
        for marker in self.groups.values():
            marker.set_visibility(True)
        self.groups["points"].visualize(translations=points, marker_indices=candidate)
        for group, prefix in (("shafts", "shaft"), ("heads", "head")):
            self.groups[group].visualize(translations=transforms[prefix + "_positions"],
                                         orientations=transforms["orientations"],
                                         scales=transforms[prefix + "_scales"], marker_indices=candidate)
        return selected, int(transforms["clipped"].sum())


class TraceBuffer:
    def __init__(self):
        self.samples, self.patches = defaultdict(list), defaultdict(list)
        self.offsets = [0]

    def append(self, sample, patches):
        for name, value in sample.items():
            self.samples[name].append(value)
        for name, value in patches.items():
            self.patches[name].append(value)
        self.offsets.append(self.offsets[-1] + len(patches["scalar_N"]))

    def save(self, path, collector_audit, termination_names):
        values = {name: np.stack(items) for name, items in self.samples.items()}
        values.update({"normal_" + name: np.concatenate(items, axis=0) for name, items in self.patches.items()})
        values.update(normal_patch_offsets=np.asarray(self.offsets, dtype=np.int64),
                      candidate_names=np.asarray(CANDIDATES), candidate_body_names=np.asarray(BODY_NAMES),
                      termination_names=np.asarray(termination_names),
                      collector_audit_json=np.asarray(json.dumps(collector_audit, sort_keys=True)))
        np.savez_compressed(path, **values)


def capture_rgb(raw):
    # Flush both the same-time Fabric robot pose and the newly edited USD
    # markers. Neither render advances physics. Do not use post-reset render().
    before = int(raw.sim.current_time_step_index)
    raw.sim.render()
    raw.sim.render()
    frame = raw.render(recompute=True)
    if int(raw.sim.current_time_step_index) != before:
        raise RuntimeError("Rendering advanced physics and invalidated contact/pose alignment")
    if frame is None or frame.size == 0 or not np.any(frame):
        raise RuntimeError("Renderer returned an empty or entirely black RGB frame")
    return np.ascontiguousarray(frame[:, :, :3], dtype=np.uint8)


class Recording:
    def __init__(self, raw, args, writer):
        from PIL import ImageFont
        self.raw, self.args, self.writer = raw, args, writer
        self.collector, self.robot = raw.contact9_collector, raw.scene["robot"]
        if list(self.collector.audit["candidate_names"]) != list(CANDIDATES):
            raise RuntimeError("Contact9 candidate-name order differs from the video legend")
        if list(self.collector.audit["candidate_body_names"]) != list(BODY_NAMES):
            raise RuntimeError("Contact9 rigid-link order differs from the expected capture model")
        if abs(raw.physics_dt - .005) > 1.e-10 or raw.cfg.decimation != 4:
            raise RuntimeError("Expected the production Contact9 5 ms x 4 timestep")
        self.body_ids = [self.robot.body_names.index(name) for name in BODY_NAMES]
        self.sensor_env, self.sensor_candidate = array(self.collector.sensor_env), array(self.collector.sensor_candidate)
        self.markers, self.trace = NormalMarkers(), TraceBuffer()
        self.termination_names = list(raw.termination_manager.active_terms)
        self.font = ImageFont.load_default(size=max(12, round(args.height / 45)))
        self.control_step, self.frames, self.episode_index = 0, 0, 0
        self.actions = None
        self.frame_metadata = []
        self.invalid_intervals, self.clipped_arrows, self.visible_arrows = 0, 0, 0
        self.contact_frames = 0
        self.visible_candidate_patch_counts = np.zeros(9, dtype=np.int64)
        self.raw_candidate_peak_normal_N = np.zeros(9, dtype=np.float64)
        self.start_physics_step = int(raw.sim.current_time_step_index)

    def caption(self, frame, metadata):
        from PIL import Image, ImageDraw
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        w, h = image.size
        top = max(62, round(h * .095))
        draw.rectangle((0, 0, w, top), fill=(15, 20, 27))
        title = f"Contact9 closed-loop policy | {self.args.task}"
        draw.text((12, 7), title, font=self.font, fill="white")
        detail = (f"t={metadata['time_s']:.2f}s  episode={metadata['episode_index']}  "
                  f"step={metadata['episode_step']}  normal patches={metadata['visible_arrows']}  "
                  f"100 N={100*self.args.arrow_scale:.2f}m  cap={self.args.arrow_max_length:g}m")
        draw.text((12, top // 2), detail, font=self.font, fill=(215, 225, 235))
        row_height = max(22, round(h * .035))
        draw.rectangle((0, h - row_height * 2, w, h), fill=(15, 20, 27))
        for i, (name, color) in enumerate(zip(CANDIDATES, COLORS)):
            x, y = 12 + (i % 5) * (w // 5), h - row_height * (2 - i // 5) + 3
            rgb = tuple(round(255 * c) for c in color)
            draw.line((x, y + 7, x + 18, y + 7), fill=rgb, width=3)
            draw.text((x + 24, y), name, font=self.font, fill=rgb)
        if metadata["terminal"]:
            draw.text((12, top + 8), "Terminal frame before normal automatic reset: " +
                      ", ".join(metadata["termination_flags"]), font=self.font,
                      fill=(255, 225, 150), stroke_width=1, stroke_fill=(0, 0, 0))
        return np.asarray(image)

    def capture(self, reset_flags):
        if self.frames != self.control_step - 1:
            raise RuntimeError("Expected exactly one pre-reset frame for every policy control step")
        raw, collector = self.raw, self.collector
        if collector.substep != 4:
            raise RuntimeError("Video capture preceded completion of the four physical substeps")
        expected_step = self.start_physics_step + 4 * self.control_step
        physics_step = int(raw.sim.current_time_step_index)
        if physics_step != expected_step:
            raise RuntimeError(f"Unexpected physics timestamp {physics_step}; expected {expected_step}")
        normal_data = [array(value) for value in collector.view.get_contact_data(dt=raw.physics_dt)]
        patches = unpack_normal_patches(*normal_data, self.sensor_env, self.sensor_candidate)
        valid = array(collector.interval_valid)
        self.invalid_intervals += int((~valid).sum())
        flags = np.asarray([bool(raw.termination_manager.get_term(name)[0].item()) for name in self.termination_names])
        terminal = bool(reset_flags[0].item())
        sample = {"control_step": np.int64(self.control_step), "frame_index": np.int64(self.frames),
                  "physics_step_index": np.int64(physics_step), "time_s": np.float64(self.control_step * raw.step_dt),
                  "episode_index": np.int64(self.episode_index), "episode_step": np.int64(raw.episode_length_buf[0].item()),
                  "terminal": np.bool_(terminal), "termination_flags": flags,
                  "interval_valid": valid, "interval_wrench_w": array(collector.interval_wrench_w),
                  "interval_root_quat_wxyz": array(collector.interval_root_quat_wxyz),
                  "endpoint_wrench_w": array(collector.latest_wrench_w),
                  "candidate_link_origin_w_m": array(self.robot.data.body_link_pos_w[0, self.body_ids]),
                  "root_pose_wxyz": np.concatenate((array(self.robot.data.root_link_pos_w[0]), array(self.robot.data.root_link_quat_w[0]))),
                  "joint_pos_rad": array(self.robot.data.joint_pos[0]), "policy_action": array(self.actions[0])}
        for name in ("interval_wrench_w", "endpoint_wrench_w", "candidate_link_origin_w_m", "root_pose_wxyz", "policy_action"):
            if not np.isfinite(sample[name]).all():
                raise RuntimeError("Non-finite recorded state: " + name)
        selected, clipped = self.markers.draw(patches, self.args)
        patches["displayed"] = selected
        visible = int(selected.sum())
        metadata = {"frame": self.frames, "control_step": self.control_step, "physics_step_index": physics_step,
                    "time_s": float(sample["time_s"]), "episode_index": self.episode_index,
                    "episode_step": int(sample["episode_step"]), "terminal": terminal,
                    "termination_flags": [name for name, enabled in zip(self.termination_names, flags) if enabled],
                    "raw_normal_patches": len(selected), "visible_arrows": visible, "clipped_arrows": clipped,
                    "captured_before_reset": True}
        try:
            frame = self.caption(capture_rgb(raw), metadata)
            self.writer.append_data(frame)
            if self.frames == 0:
                import imageio.v2 as imageio
                imageio.imwrite(self.args.output_dir / "preview_first.png", frame)
            if self.control_step == self.args.steps:
                import imageio.v2 as imageio
                imageio.imwrite(self.args.output_dir / "preview_last.png", frame)
        finally:
            # Hide before returning into the normal reset path. Even internal
            # reset renders cannot display the preceding episode's arrows.
            self.markers.hide()
        self.trace.append(sample, patches)
        self.frame_metadata.append(metadata)
        self.frames += 1
        self.visible_arrows += visible
        self.clipped_arrows += clipped
        self.contact_frames += int(visible > 0)
        self.visible_candidate_patch_counts += np.bincount(patches["candidate_index"][selected], minlength=9)
        np.maximum.at(self.raw_candidate_peak_normal_N, patches["candidate_index"], patches["scalar_N"])
        self.episode_index += int(terminal)


def run_recording(args, app, report):
    # AppLauncher has started before all Isaac/Omni/task imports.
    import gymnasium as gym
    import imageio.v2 as imageio
    import imageio_ffmpeg
    import torch
    from instinct_rl.runners import OnPolicyRunner
    from isaaclab.envs import ViewerCfg
    from isaaclab_tasks.utils import parse_env_cfg
    from isaaclab_tasks.utils.parse_cfg import load_cfg_from_registry
    from isaaclab.utils.io import load_yaml
    import instinctlab.tasks  # noqa: F401
    from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

    checkpoint = args.checkpoint.expanduser().resolve()
    report.update(checkpoint=str(checkpoint), checkpoint_sha256=digest(checkpoint))
    cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs, use_fabric=True)
    cfg.seed = args.seed
    # Inference videos show complete attempts, independent of the training
    # mixture of first-frame and random-reference initialization.
    cfg.contact9_first_frame_probability = 1.0
    summary = json.loads((Path(cfg.contact9_dataset_path) / "summary.json").read_text())
    eye = args.camera_eye or summary["review_camera_eye"]
    target = args.camera_target or summary["review_camera_target"]
    cfg.viewer = ViewerCfg(eye=tuple(eye), lookat=tuple(target), origin_type="env", env_index=0,
                           resolution=(args.width, args.height))
    saved_agent = checkpoint.parent / "params/agent.yaml"
    if saved_agent.is_file():
        agent, agent_origin = load_yaml(str(saved_agent)), str(saved_agent)
    else:
        agent = load_cfg_from_registry(args.task, "instinct_rl_cfg_entry_point").to_dict()
        agent_origin = "registered task runner configuration"
    agent["seed"], agent["device"] = args.seed, args.device
    agent.pop("ckpt_manipulator", None)
    agent.pop("ckpt_manipulator_kwargs", None)
    video_path, trace_path = args.output_dir / "policy_contact_normals.mp4", args.output_dir / "contact_force_trace.npz"
    robot_path = str(cfg.scene.robot.spawn.usd_path)
    report.update(robot_usd=robot_path, robot_usd_sha256=digest(robot_path),
                  agent_config_origin=agent_origin, include_wrench=bool(cfg.contact9_include_wrench),
                  expected_amp_feature_width=2830 if cfg.contact9_include_wrench else 670,
                  camera={"eye_env0_m": eye, "target_env0_m": target, "fixed": True,
                          "resolution": [args.width, args.height], "framing_source": "dataset capture review camera unless CLI override"},
                  video=str(video_path), force_trace=str(trace_path),
                  production_configuration_changes=["num_envs", "seed", "device", "viewer only",
                                                    "first-frame initialization forced for all recorded episodes (RSI disabled)"],
                  initialization={"first_frame_probability": cfg.contact9_first_frame_probability,
                                  "rsi_enabled": False, "evaluation_scope": "complete traversal from the expert first frame"},
                  production_reset_and_terminations_retained=False,
                  production_terminations_retained=True,
                  randomizations_and_observation_noise="Production first-frame jitter and observation noise retained; RNG seeded identically across variants.")
    env = raw = writer = recording = hook = None
    original_compute = None
    completed = 0
    try:
        env = InstinctRlVecEnvWrapper(gym.make(args.task, cfg=cfg, render_mode="rgb_array"))
        raw = env.unwrapped
        if type(raw).__module__ != "instinctlab.envs.contact9_amp_env" or type(raw).__name__ != "Contact9AmpEnv":
            raise RuntimeError("This recorder requires the registered production Contact9AmpEnv")
        runner = OnPolicyRunner(env, agent, log_dir=None, device=args.device)
        # Keep the real runner's model/normalizer loading path while avoiding
        # needless optimizer GPU allocations. Never rewrite the checkpoint.
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        omitted = [key for key in ("optimizer_state_dict", "discriminator_optimizer") if key in state]
        inference_state = {key: value for key, value in state.items() if key not in omitted}
        inference_state.setdefault("infos", None)
        with tempfile.TemporaryDirectory(prefix="contact9-video-") as temp:
            inference_path = Path(temp) / "inference.pt"
            torch.save(inference_state, inference_path)
            runner.load(str(inference_path))
        del inference_state, state
        if runner.alg.optimizer.state or (hasattr(runner.alg, "discriminator_optimizer") and runner.alg.discriminator_optimizer.state):
            raise RuntimeError("Inference runner unexpectedly loaded optimizer state")
        policy = runner.get_inference_policy(device=raw.device)
        fps = 1. / raw.step_dt
        writer = imageio.get_writer(str(video_path), format="FFMPEG", mode="I", fps=fps,
                                    codec="libx264", pixelformat="yuv420p", macro_block_size=1,
                                    ffmpeg_params=["-crf", "18", "-preset", "fast", "-movflags", "+faststart"])
        recording = Recording(raw, args, writer)
        original_compute = raw.termination_manager.compute
        hook = PreResetCaptureHook(raw, original_compute, recording.capture)
        raw.termination_manager.compute = hook
        # Allocate the RGB render product, then warm up without policy or time
        # advancement. Startup images are excluded from the MP4 and trace.
        raw.render()
        start = int(raw.sim.current_time_step_index)
        frame = None
        for _ in range(12):
            raw.sim.render()
            frame = raw.render(recompute=True)
        if int(raw.sim.current_time_step_index) != start or frame is None or not np.any(frame):
            raise RuntimeError("RGB warmup was blank or advanced physics")
        report.update(status="recording", loaded_iteration=runner.current_learning_iteration,
                      omitted_checkpoint_fields=omitted, optimizer_state_loaded=False,
                      physics_dt_s=raw.physics_dt, control_dt_s=raw.step_dt, video_fps=fps,
                      collector_audit=dict(recording.collector.audit),
                      robot_body_count=len(recording.robot.body_names), robot_joint_count=len(recording.robot.joint_names),
                      robot_collision_shape_count=int(recording.robot.root_physx_view.get_material_properties().shape[1]),
                      robot_joint_names=list(recording.robot.joint_names),
                      sensor_env_mapping=recording.sensor_env.tolist(), sensor_candidate_mapping=recording.sensor_candidate.tolist())
        write_report(args.output_dir, report)
        obs, _ = env.get_observations()
        hook.active = True
        for step in range(args.steps):
            if not app.is_running():
                raise RuntimeError("Simulation application closed before all requested frames were recorded")
            recording.control_step = step + 1
            with torch.inference_mode():
                recording.actions = policy(obs)
                if not torch.isfinite(recording.actions).all():
                    raise RuntimeError("Checkpoint produced non-finite policy actions")
                obs, _, dones, _ = env.step(recording.actions)
                runner.alg.actor_critic.reset(dones)
            completed += 1
            if completed % 100 == 0:
                report.update(completed_control_steps=completed, captured_frames=recording.frames)
                write_report(args.output_dir, report)
                print(json.dumps({"recorded_steps": completed, "requested_steps": args.steps,
                                  "terminal_frames": recording.episode_index}), flush=True)
    finally:
        cleanup_errors = []
        if hook is not None:
            hook.active = False
        if raw is not None and original_compute is not None:
            raw.termination_manager.compute = original_compute
        if recording is not None:
            recording.markers.hide()
            try:
                recording.trace.save(trace_path, recording.collector.audit, recording.termination_names)
            except BaseException as error:
                cleanup_errors.append("trace: " + repr(error))
            report.update(captured_frames=recording.frames, completed_control_steps=completed,
                          invalid_contact_intervals=recording.invalid_intervals,
                          terminal_frames=recording.episode_index, total_visible_arrows=recording.visible_arrows,
                          frames_with_visible_contact_arrows=recording.contact_frames,
                          total_length_clipped_arrows=recording.clipped_arrows, frame_metadata=recording.frame_metadata,
                          visible_patch_count_per_candidate=dict(zip(CANDIDATES, recording.visible_candidate_patch_counts.tolist())),
                          peak_raw_normal_scalar_N_per_candidate=dict(zip(CANDIDATES, recording.raw_candidate_peak_normal_N.tolist())))
        if writer is not None:
            try:
                writer.close()
                if video_path.is_file() and video_path.stat().st_size:
                    count, duration = imageio_ffmpeg.count_frames_and_secs(str(video_path))
                    report.update(encoded_frames=count, encoded_duration_s=duration)
            except BaseException as error:
                cleanup_errors.append("encoder: " + repr(error))
        if env is not None:
            try:
                env.close()
            except BaseException as error:
                cleanup_errors.append("environment close: " + repr(error))
        report.update(cleanup_errors=cleanup_errors, video_bytes=video_path.stat().st_size if video_path.exists() else 0,
                      checkpoint_unchanged=digest(checkpoint) == report["checkpoint_sha256"],
                      robot_usd_unchanged=digest(robot_path) == report["robot_usd_sha256"])
    if (cleanup_errors or completed != args.steps or recording is None or recording.frames != args.steps
            or report.get("encoded_frames") != args.steps or recording.invalid_intervals
            or recording.visible_arrows == 0
            or not report["checkpoint_unchanged"] or not report["robot_usd_unchanged"]):
        raise RuntimeError("Recording failed the explicit frame/contact/integrity result gate")


def write_report(output_dir, report):
    report["updated_at"] = datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()
    temporary = output_dir / "report.json.tmp"
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    temporary.replace(output_dir / "report.json")


def self_test():
    # Deliberately permuted rows, inactive NaNs, and unrelated env-1 contacts.
    mapping = np.array([3, 8, 0, 7, 1, 6, 2, 5, 4])
    scalar = np.array([10., 20., 999., np.nan])
    points = np.array([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.], [np.nan] * 3])
    normals = np.array([[0., 0., 1.], [0., 0., -1.], [1., 0., 0.], [np.nan] * 3])
    counts, starts = np.zeros(10, dtype=int), np.full(10, -100, dtype=int)
    counts[[0, 2, 9]], starts[[0, 2, 9]] = [1, 1, 1], [1, 0, 2]
    patches = unpack_normal_patches(scalar, points, normals, np.zeros(4), counts, starts,
                                     np.r_[np.zeros(9, dtype=int), 1], np.r_[mapping, 0])
    np.testing.assert_array_equal(patches["candidate_index"], [3, 0])
    np.testing.assert_array_equal(patches["force_w_N"], [[0., 0., -20.], [0., 0., 10.]])
    saved = patches["force_w_N"].copy()
    geometry = arrow_transforms(patches["point_w_m"], patches["force_w_N"], .01, .15)
    np.testing.assert_allclose(geometry["length_m"], [.15, .1])
    np.testing.assert_array_equal(geometry["clipped"], [True, False])
    # Rotate +Z by each wxyz quaternion and check the direction, including -Z.
    q = geometry["orientations"]
    vector = np.broadcast_to([0., 0., 1.], (2, 3))
    rotated = vector + 2 * np.cross(q[:, 1:], np.cross(q[:, 1:], vector) + q[:, :1] * vector)
    np.testing.assert_allclose(rotated, [[0., 0., -1.], [0., 0., 1.]], atol=1.e-6)
    direction = saved / np.linalg.norm(saved, axis=-1, keepdims=True)
    recovered_tail = geometry["shaft_positions"] - direction * geometry["shaft_scales"][:, 2:3] / 2
    recovered_tip = geometry["head_positions"] + direction * geometry["head_scales"][:, 2:3] / 2
    np.testing.assert_allclose(recovered_tail, patches["point_w_m"], atol=1.e-6)
    np.testing.assert_allclose(recovered_tip, patches["point_w_m"] + direction * geometry["length_m"][:, None], atol=1.e-6)
    np.testing.assert_array_equal(patches["force_w_N"], saved)
    events, captured = [], []
    raw = SimpleNamespace(_contact9_stepping=True, _contact9_finalized=False, live_force=75., pose="terminal")

    def production_compute():
        events.append("production_seal_and_termination")
        raw._contact9_finalized = True
        return [True]

    def capture(flags):
        events.append("render_and_capture")
        captured.append((raw.live_force, raw.pose, flags[0]))

    hook = PreResetCaptureHook(raw, production_compute, capture)
    hook.active = True
    result = hook()
    events.append("production_auto_reset")
    raw.live_force, raw.pose = 0., "next_episode"
    assert result == [True] and captured == [(75., "terminal", True)]
    assert events == ["production_seal_and_termination", "render_and_capture", "production_auto_reset"]
    raw._contact9_stepping = False
    hook()
    assert len(captured) == 1
    assert not any(name.startswith(("isaaclab", "omni", "torch")) for name in sys.modules)
    result = {"passed": True, "status": "complete", "isaac_or_gpu_launched": False,
              "checks": ["explicit permuted sensor mapping", "inactive NaNs excluded", "foreign environments excluded",
                         "Fn times raw normal", "antiparallel arrow quaternion", "exact contact tails",
                         "display length clipping preserves labels", "seal then capture then normal reset",
                         "no capture outside a policy physics step"]}
    print(json.dumps(result, indent=2), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--num_envs", "--num-envs", type=int, default=1)
    parser.add_argument("--steps", type=int, default=1250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--normal-threshold", type=float, default=2., help="Display only; all active patches remain in the NPZ.")
    parser.add_argument("--arrow-scale", type=float, default=.0015, help="Metres of displayed arrow per newton.")
    parser.add_argument("--arrow-max-length", type=float, default=.6, help="Display length cap in metres; labels are never clipped.")
    parser.add_argument("--camera-eye", nargs=3, type=float)
    parser.add_argument("--camera-target", nargs=3, type=float)
    parser.add_argument("--self-test", action="store_true")
    if "--self-test" in sys.argv[1:]:
        args = parser.parse_args()
        result = self_test()
        if args.output_dir is not None:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            (args.output_dir / "cpu_self_test.json").write_text(json.dumps(result, indent=2) + "\n")
        return 0
    from isaaclab.app import AppLauncher
    AppLauncher.add_app_launcher_args(parser)
    parser.set_defaults(headless=True, enable_cameras=True, device="cuda:0")
    args = parser.parse_args()
    if args.task is None or args.checkpoint is None or args.output_dir is None:
        parser.error("--task, --checkpoint and --output-dir are required for recording")
    if min(args.steps, args.num_envs, args.width, args.height) <= 0 or args.width % 2 or args.height % 2:
        parser.error("Steps/environments/dimensions must be positive and video dimensions must be even")
    if (not np.isfinite([args.normal_threshold, args.arrow_scale, args.arrow_max_length]).all()
            or args.normal_threshold < 0 or min(args.arrow_scale, args.arrow_max_length) <= 0):
        parser.error("Display threshold must be nonnegative and arrow scale/length must be positive finite values")
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {"passed": False, "status": "initializing", "task": args.task, "seed": args.seed,
              "checkpoint": str(args.checkpoint), "num_envs": args.num_envs, "recorded_env_index": 0,
              "requested_control_steps": args.steps, "training_invoked": False, "deterministic_policy": True,
              "rollout_source": "runner.get_inference_policy observations -> actions -> production env.step; no expert replay",
              "candidate_mapping": [{"index": i, "name": n, "rigid_link": b, "rgb": list(c)}
                                    for i, (n, b, c) in enumerate(zip(CANDIDATES, BODY_NAMES, COLORS))],
              "force_semantics": {
                  "video": "Each arrow starts at its actual endpoint normal contact point; vector=PhysX normal_scalar_N * raw normal_w, terrain force on robot. Net wrench is not used as a normal force.",
                  "normal_patch_sampling": "Final 5 ms substep of each completed 20 ms control interval, read at the same physical timestamp as the rendered links, before automatic reset.",
                  "full_wrench": "Unscaled [control_step,env,4,9,6], world axes, [Fx,Fy,Fz,Mx,My,Mz], N and N*m. Filtered Terrain-on-robot external point forces include normal plus friction; moment is about each link origin at that same physical substep. No pure couple is discarded (collector zero-torsional-radius audit).",
                  "npz_indexing": "normal_patch_offsets[k]:normal_patch_offsets[k+1] selects raw endpoint patches for frame k. Full wrench covers all envs; normal patches, actions and link origins cover env 0. Physics indices are absolute; time_s is elapsed rollout physics time.",
                  "terminal_frames": "All frames captured inside outer termination.compute after production interval seal, before normal auto-reset. Markers hidden before control returns to reset; no initial frame with fabricated force.",
                  "display": {"arrow_metres_per_N": args.arrow_scale, "maximum_arrow_length_m": args.arrow_max_length,
                              "minimum_normal_scalar_N": args.normal_threshold, "point_radius_m": .007,
                              "label_values_modified_by_display": False,
                              "caption": "100 N scale and cap apply only to rendered vector length; all patches retained in NPZ."}}}
    write_report(args.output_dir, report)
    app = None
    try:
        app = AppLauncher(args, fast_shutdown=True).app
        run_recording(args, app, report)
        report.update(passed=True, status="complete", error=None)
    except BaseException as error:
        report.update(passed=False, status="failed", error=f"{type(error).__name__}: {error}")
        traceback.print_exc()
    finally:
        write_report(args.output_dir, report)
        # Report and encoder are flushed before Isaac's native teardown.
        print(json.dumps({"passed": report["passed"], "status": report["status"],
                          "report": str(args.output_dir / "report.json"),
                          "captured_frames": report.get("captured_frames", 0),
                          "error": report.get("error")}), flush=True)
        if app is not None:
            try:
                app.close(wait_for_replicator=False)
            except BaseException as error:
                report.update(passed=False, status="failed", shutdown_error=repr(error))
                write_report(args.output_dir, report)
                traceback.print_exc()
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    code = 1
    try:
        code = main()
    except SystemExit as error:
        code = error.code if isinstance(error.code, int) else 1
    except BaseException:
        traceback.print_exc()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)
