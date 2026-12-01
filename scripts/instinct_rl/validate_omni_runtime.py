"""Validate the OmniRetarget task in Isaac Sim without training a policy.

Example (run with the dedicated Isaac Sim Python environment)::

    python scripts/instinct_rl/validate_omni_runtime.py --headless \
        --task Instinct-Parkour-Target-Amp-G1-Omni-v0 --num_envs 4 \
        --steps 350 --output /absolute/path/outputs/omni_runtime.json

Zero actions can cause falls and normal environment resets. A separate reference-only
probe exercises the configured dataset-exhaustion/resampling function across the clip
boundary; its ticks are reported separately from physics steps.
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
from pathlib import Path
import traceback
import xml.etree.ElementTree as ET


DEFAULT_USD = (
    "/home/renlab/.codex-zyh/worktrees/omniretarget-path-goal/perceptive_loco/"
    "legged_lab/assets/g1_omniretarget/g1_omniretarget.usd"
)


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def urdf_layout(path):
    robot = ET.parse(path).getroot()
    children = set()
    by_parent = defaultdict(list)
    for joint in robot.findall("joint"):
        by_parent[joint.find("parent").get("link")].append(joint)
        children.add(joint.find("child").get("link"))
    roots = {link.get("name") for link in robot.findall("link")} - children
    require(roots == {"pelvis"}, f"URDF root is {roots}, expected pelvis")
    queue, names, limits = deque(["pelvis"]), [], {}
    while queue:
        for joint in by_parent[queue.popleft()]:
            queue.append(joint.find("child").get("link"))
            if joint.get("type") != "fixed":
                name = joint.get("name")
                names.append(name)
                limits[name] = {key: float(value) for key, value in joint.find("limit").attrib.items()}
    require(len(names) == len(set(names)) == 29, "Source URDF must have 29 unique actuated joints")
    return names, limits


def tensor_summary(tensor):
    return {
        "shape": list(tensor.shape),
        "min": float(tensor.min().item()) if tensor.numel() else None,
        "max": float(tensor.max().item()) if tensor.numel() else None,
    }


def reference_snapshot(reference):
    snapshot = {"timestamp_s": reference._timestamp.detach().cpu().tolist(), "buffers": {}}
    for name, buffer in reference.motion_buffers.items():
        snapshot["buffers"][name] = {
            "motions": buffer.get_current_motion_identifiers(),
            "start_time_s": buffer._motion_buffer_start_time_s.detach().cpu().tolist(),
            "remaining_length_s": buffer.assigned_motion_lengths.detach().cpu().tolist(),
        }
    return snapshot


def validate_assets(raw, expected_usd, source_urdf, expected_hash, torch):
    import omni.usd

    robot = raw.scene["robot"]
    configured_usd = Path(robot.cfg.spawn.usd_path).expanduser().resolve()
    require(configured_usd == expected_usd, f"Configured USD {configured_usd} != requested USD {expected_usd}")
    asset_hash = sha256(configured_usd)
    if expected_hash:
        require(asset_hash == expected_hash.lower(), "Requested USD SHA-256 differs from the supplied manifest hash")
    used_layers = [layer.realPath or layer.identifier for layer in omni.usd.get_context().get_stage().GetUsedLayers()]
    require(
        str(expected_usd) in {str(Path(path).resolve()) for path in used_layers if not path.startswith("anon:")},
        "The requested USD is not present in the composed simulation stage's used layers",
    )
    names, limits = urdf_layout(source_urdf)
    require(list(robot.joint_names) == names, "PhysX joint order differs from the source URDF pelvis breadth-first order")
    require(robot.body_names[0] == "pelvis", f"PhysX root body is {robot.body_names[0]}, expected pelvis")
    require(raw.action_manager.total_action_dim == 29, "Expected 29 policy actions")
    expected_effort = torch.tensor([limits[name]["effort"] for name in names], device=robot.device)
    expected_velocity = torch.tensor([limits[name]["velocity"] for name in names], device=robot.device)
    expected_position = torch.tensor([[limits[name]["lower"], limits[name]["upper"]] for name in names], device=robot.device)
    checks = {
        "data_effort": (robot.data.joint_effort_limits, expected_effort),
        "data_velocity": (robot.data.joint_vel_limits, expected_velocity),
        "data_position": (robot.data.joint_pos_limits, expected_position),
        "physx_effort": (robot.root_physx_view.get_dof_max_forces(), expected_effort),
        "physx_velocity": (robot.root_physx_view.get_dof_max_velocities(), expected_velocity),
    }
    actual_limits = {}
    for label, (actual, expected) in checks.items():
        expected = expected.to(device=actual.device, dtype=actual.dtype).expand_as(actual)
        require(torch.allclose(actual, expected, rtol=1e-5, atol=1e-5), f"{label} differs from source URDF limits")
        actual_limits[label] = actual[0].detach().cpu().tolist()
    action_term = raw.action_manager.get_term("joint_pos")
    action_names = list(action_term._joint_names)
    require(action_names == names, "Joint-position action order differs from source URDF")
    kp = robot.data.joint_stiffness[:, action_term._joint_ids]
    require(bool((kp > 0).all()), "Nonpositive position-control stiffness")
    expected_scale = 0.25 * expected_effort.unsqueeze(0) / kp
    actual_scale = torch.as_tensor(action_term._scale, device=kp.device, dtype=kp.dtype).expand_as(kp)
    require(torch.allclose(actual_scale, expected_scale, rtol=1e-5, atol=1e-6), "Action scale is not 0.25 * source URDF effort / actual Kp")
    return {
        "usd_path": str(configured_usd), "usd_sha256": asset_hash,
        "urdf_path": str(source_urdf), "urdf_sha256": sha256(source_urdf),
        "usd_found_in_stage": True, "root_body": robot.body_names[0],
        "joint_names": names, "num_bodies": robot.num_bodies, "limits": actual_limits,
        "action_scale": actual_scale[0].detach().cpu().tolist(),
        "stiffness": kp[0].detach().cpu().tolist(),
    }


def validate_ray_targets(camera):
    import re
    import isaaclab.sim as sim_utils

    results = []
    cache = camera.meshes
    for target in camera._raycast_targets_cfg:
        prims = sim_utils.find_matching_prims(target.prim_expr)
        require(len(prims) > 0, f"Ray target expression matches no stage prims: {target.prim_expr}")
        for prim in prims:
            path = str(prim.GetPath())
            # Match the ray caster's own traversal, including USD instance proxies.
            # Usd.PrimRange's default traversal can miss valid instanceable visuals.
            geometry = sim_utils.get_all_matching_child_prims(
                prim.GetPath(),
                lambda child: child.GetTypeName() in {"Mesh", "Plane", "Cube", "Sphere", "Capsule", "Cylinder", "Cone"},
            )
            require(geometry, f"Ray target {path} has no geometric mesh prims")
            cache_path = path if path in cache else re.sub(r"env_\d+", "env_0", path)
            require(cache_path in cache, f"Ray target {path} has no initialized Warp mesh")
            mesh = cache[cache_path]
            require(mesh.points.shape[0] > 0 and mesh.indices.shape[0] > 0, f"Empty Warp mesh at {path}")
            results.append({"target": path, "warp_cache_path": cache_path, "geometry_count": len(geometry), "vertices": mesh.points.shape[0], "triangle_indices": mesh.indices.shape[0]})
    require(len(results) > 0, "Camera has no initialized ray targets")
    require(bool((camera._mesh_wp_ids != 0).all()), "Camera contains an uninitialized Warp mesh ID")
    return results


def check_observations(wrapper, extras, torch):
    pack = extras["observations"]
    for name, value in pack.items():
        require(isinstance(value, torch.Tensor), f"Observation group {name} was not flattened by the wrapper")
        require(value.numel() > 0 and bool(torch.isfinite(value).all()), f"Empty/non-finite observation group {name}")
    actor, expert = pack["amp_policy"], pack["amp_reference"]
    require(actor.shape == expert.shape == (wrapper.num_envs, 670), f"AMP shapes {actor.shape}, {expert.shape}; expected ({wrapper.num_envs}, 670)")
    offset = 0
    depth = None
    depth_shape = None
    for name, shape in wrapper.get_obs_format()["policy"].items():
        width = math.prod(shape)
        if name == "depth_image":
            depth, depth_shape = pack["policy"][:, offset:offset + width], list(shape)
        offset += width
    require(depth is not None and depth.numel() > 0, "Policy has no nonempty depth_image segment")
    require(bool(torch.isfinite(depth).all()), "Policy depth observation contains non-finite values")
    camera_outputs = wrapper.unwrapped.scene["camera"].data.output
    depth_outputs = {}
    for name, value in camera_outputs.items():
        if "distance_to_image_plane" in name:
            require(value.numel() > 0 and bool(torch.isfinite(value).all()), f"Camera output {name} is empty/non-finite")
            depth_outputs[name] = tensor_summary(value)
    require("distance_to_image_plane" in depth_outputs, "Raw camera depth output is missing")
    require(camera_outputs["distance_to_image_plane"].shape == (wrapper.num_envs, 36, 64, 1), "Raw depth shape differs from the requested 36x64 camera")
    return {"amp_policy": tensor_summary(actor), "amp_reference": tensor_summary(expert), "policy_depth_shape": depth_shape, "camera_outputs": depth_outputs}


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", default="Instinct-Parkour-Target-Amp-G1-Omni-v0")
    parser.add_argument("--num_envs", type=int, default=4)
    parser.add_argument("--steps", type=int, default=350)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expected-usd", type=Path, default=Path(DEFAULT_USD))
    parser.add_argument("--expected-usd-sha256", default=None)
    parser.add_argument("--source-urdf", type=Path, default=None)
    parser.add_argument("--output", required=True, type=Path)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    report = {"status": "failed", "task": args.task, "num_envs": args.num_envs, "requested_steps": args.steps, "started_utc": datetime.now(timezone.utc).isoformat(), "scope": "Runtime integration and numerical checks; zero actions do not assess locomotion quality."}
    app = raw = wrapper = reference = original_reset = None
    context = {"phase": "initialization", "step": 0}
    reset_counts = defaultdict(int)
    reset_events = []
    try:
        require("Omni" in args.task, "This validator requires a registered Omni task")
        require(args.num_envs > 0 and args.steps > 0, "num_envs and steps must be positive")
        expected_usd = args.expected_usd.expanduser().resolve()
        source_urdf = (args.source_urdf or expected_usd.with_suffix(".urdf")).expanduser().resolve()
        # Kit's default fast shutdown can terminate Python inside app.close().
        # Keep Python alive so failures retain their report and nonzero exit code.
        app = AppLauncher(args, fast_shutdown=False).app
        import gymnasium as gym
        import torch
        import instinctlab.tasks  # noqa: F401 -- registers tasks
        from isaaclab_tasks.utils import parse_env_cfg
        from instinctlab.utils.wrappers import InstinctRlVecEnvWrapper

        report["versions"] = {name: importlib.metadata.version(name) for name in ("isaacsim", "isaaclab", "instinctlab", "instinct_rl", "torch", "numpy")}
        cfg = parse_env_cfg(args.task, device=args.device, num_envs=args.num_envs)
        cfg.seed = args.seed
        raw = gym.make(args.task, cfg=cfg)
        raw = raw.unwrapped
        report["assets"] = validate_assets(raw, expected_usd, source_urdf, args.expected_usd_sha256, torch)
        reference = raw.scene["motion_reference"]
        original_reset = reference.reset

        def recorded_reset(env_ids=None):
            ids = list(range(raw.num_envs)) if env_ids is None else torch.as_tensor(env_ids).detach().cpu().tolist()
            before = reference_snapshot(reference) if ids else None
            result = original_reset(env_ids)
            if ids:
                reset_counts[context["phase"]] += len(ids)
                if len(reset_events) < 64:
                    reset_events.append({**context, "env_ids": ids, "before": before, "after": reference_snapshot(reference)})
            return result

        reference.reset = recorded_reset
        wrapper = InstinctRlVecEnvWrapper(raw)
        report["reference_initial"] = reference_snapshot(reference)
        require(all(buffer.num_trajectories == 1 for buffer in reference.motion_buffers.values()), "Expected one Sonic walking trajectory per reference buffer")
        require(list(reference.joint_names) == report["assets"]["joint_names"], "Reference PhysX joint order differs from robot/source URDF")
        report["ray_targets"] = validate_ray_targets(raw.scene["camera"])
        _, extras = wrapper.get_observations()
        report["observations_initial"] = check_observations(wrapper, extras, torch)
        dt = float(raw.step_dt)
        report["physics_step_dt_s"] = dt
        require(args.steps * dt > float(reference.complete_motion_lengths.max().item()), "Choose enough steps to exceed the complete reference duration")
        actions = torch.zeros((wrapper.num_envs, wrapper.num_actions), device=wrapper.device)
        dones_total = 0
        done_steps = []
        context["phase"] = "physics_rollout"
        with torch.inference_mode():
            for step in range(args.steps):
                context["step"] = step + 1
                _, rewards, dones, extras = wrapper.step(actions)
                require(bool(torch.isfinite(rewards).all()), f"Non-finite rewards at step {step + 1}")
                check_observations(wrapper, extras, torch)
                count = int(dones.sum().item())
                dones_total += count
                if count:
                    done_steps.append({"step": step + 1, "env_ids": dones.nonzero().flatten().cpu().tolist()})
                report["completed_physics_steps"] = step + 1
        report["rollout"] = {"action": "zero", "simulated_seconds": args.steps * dt, "done_count": dones_total, "done_steps": done_steps}
        report["observations_final"] = check_observations(wrapper, extras, torch)

        # This phase advances only the reference sensor, so falling cannot prevent
        # an actual clip-boundary/reset check. Invoke the same configured term.
        context.update(phase="reference_probe_setup", step=0)
        reference.reset()
        term = raw.termination_manager.get_term_cfg("dataset_exhausted")
        require(term.params.get("reset_without_notice") is True, "Expected the task's silent reference resampling mode")
        context["phase"] = "reference_boundary_probe"
        probe_start = reference_snapshot(reference)
        with torch.inference_mode():
            for step in range(args.steps):
                context["step"] = step + 1
                reference.update(dt, force_recompute=True)
                for name, value in vars(reference.data).items():
                    if isinstance(value, torch.Tensor):
                        require(bool(torch.isfinite(value).all()), f"Non-finite reference {name} at probe tick {step + 1}")
                exhausted = term.func(raw, **term.params)
                require(not bool(exhausted.any()), "Silent reference resampling unexpectedly terminates an environment")
        require(reset_counts["reference_boundary_probe"] > 0, "No reference resample observed across the clip boundary")
        report["reference_probe"] = {"ticks": args.steps, "advanced_reference_seconds": args.steps * dt, "additional_physics_steps": 0, "resampled_env_count": reset_counts["reference_boundary_probe"], "before": probe_start, "after": reference_snapshot(reference)}
        report["status"] = "passed"
    except BaseException as error:
        report["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
    finally:
        report["reference_reset_env_counts"] = dict(reset_counts)
        report["reference_reset_events_first_64"] = reset_events
        if reference is not None and original_reset is not None:
            reference.reset = original_reset
        cleanup_errors = []
        for label, resource in (("environment", wrapper if wrapper is not None else raw),):
            if resource is not None:
                try:
                    resource.close()
                except BaseException:
                    cleanup_errors.append({"resource": label, "traceback": traceback.format_exc()})
        if cleanup_errors:
            report["cleanup_errors"] = cleanup_errors
            report["status"] = "failed"
        report["finished_utc"] = datetime.now(timezone.utc).isoformat()
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temporary_output = args.output.with_suffix(args.output.suffix + ".tmp")
        temporary_output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        temporary_output.replace(args.output)
        print(f"[OmniRuntime] {report['status']}: {args.output.resolve()}", flush=True)
        if "error" in report:
            print(report["error"]["traceback"], flush=True)
        # Persist before Kit shutdown as well, so a native exit cannot erase the
        # evidence. Normally fast_shutdown=False lets this call return.
        if app is not None:
            try:
                app.close()
                report["application_shutdown"] = "completed"
            except BaseException:
                report["application_shutdown"] = traceback.format_exc()
                report["status"] = "failed"
            temporary_output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            temporary_output.replace(args.output)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    import os
    import sys

    exit_code = main()
    sys.stdout.flush()
    sys.stderr.flush()
    # Sim 5.1 native background threads can abort during CPython finalization
    # after graceful Kit shutdown. All resources/reports are closed above; exit
    # with our actual validation result without running that second teardown.
    os._exit(exit_code)
