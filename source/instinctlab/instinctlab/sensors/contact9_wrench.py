"""Batched PhysX point-force wrenches for the nine Contact9 support links.

The reduction function and history container are pure torch, allowing CPU
validation without starting Isaac. Production capture keeps patch data on GPU.
"""
from __future__ import annotations

import re
import torch


CANDIDATE_NAMES = (
    "left_foot", "right_foot", "left_hand", "right_hand", "left_knee",
    "right_knee", "left_elbow", "right_elbow", "pelvis",
)
CANDIDATE_BODY_NAMES = (
    "left_ankle_roll_link", "right_ankle_roll_link", "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_knee_link", "right_knee_link", "left_elbow_link", "right_elbow_link", "pelvis",
)


def reduce_contact_patches(force_buffer, point_buffer, counts, starts, origins, *, slots_per_pair,
                           sensor_env_origins=None, tile_half_extent_m=None):
    """Reduce separately located vector forces about SAME-TIME link origins.

    One filter per sensor is required. Invalid/uninitialized inactive slots are
    never multiplied by zero: ``where`` removes them before vector arithmetic.
    Return point-force sum, moment, and validity diagnostics entirely on device.
    """
    counts = counts.reshape(-1).to(dtype=torch.long)
    starts = starts.reshape(-1).to(dtype=torch.long)
    capacity = force_buffer.shape[0]
    if origins.shape != (counts.numel(), 3) or point_buffer.shape != force_buffer.shape:
        raise ValueError("Expected [sensor,3] origins and vector force/point buffers")
    slot = torch.arange(slots_per_pair, device=origins.device)
    index = starts[:, None] + slot[None]
    active = slot[None] < counts[:, None]
    in_bounds = (index >= 0) & (index < capacity)
    gather = index.clamp(0, capacity-1)
    force = force_buffer[gather]
    point = point_buffer[gather]
    finite = torch.isfinite(force).all(-1) & torch.isfinite(point).all(-1)
    foreign = torch.zeros_like(active)
    if sensor_env_origins is not None and tile_half_extent_m is not None:
        local_xy = point[..., :2] - sensor_env_origins[:, None, :2]
        foreign = (local_xy.abs() > tile_half_extent_m + .01).any(-1) & active & in_bounds
    mask = active & in_bounds & finite & ~foreign
    force = torch.where(mask[..., None], force, torch.zeros_like(force))
    point = torch.where(mask[..., None], point, origins[:, None])
    total = force.sum(1)
    moment = torch.cross(point-origins[:, None], force, dim=-1).sum(1)
    # At the exact packed-buffer capacity boundary clipping cannot be excluded.
    capacity_hit = (counts > slots_per_pair) | ((counts > 0) & (starts+counts >= capacity))
    bounds_bad = (counts < 0) | ((counts > 0) & ((starts < 0) | (starts+counts > capacity)))
    nonfinite = (active & in_bounds & ~finite).any(1) | ~torch.isfinite(origins).all(-1)
    foreign_pair = foreign.any(1)
    return total, moment, {
        "valid": ~(capacity_hit | bounds_bad | nonfinite | foreign_pair),
        "capacity_hit": capacity_hit, "bounds_bad": bounds_bad, "nonfinite": nonfinite,
        "foreign_point": foreign_pair, "counts": counts,
    }


class CompletedIntervalHistory:
    """Only completed measured intervals become valid discriminator windows."""

    def __init__(self, num_envs, length, *, device):
        if length != 10:
            raise ValueError("Contact9 feature schema currently requires exactly ten completed intervals")
        self.motion = torch.zeros(num_envs, length, 67, device=device)
        self.wrench = torch.zeros(num_envs, length, 216, device=device)
        self.valid_intervals = torch.zeros(num_envs, length, dtype=torch.bool, device=device)
        self.count = torch.zeros(num_envs, dtype=torch.long, device=device)
        self.length = length

    def append(self, motion, wrench, valid):
        self.motion.copy_(torch.roll(self.motion, -1, dims=1))
        self.wrench.copy_(torch.roll(self.wrench, -1, dims=1))
        self.valid_intervals.copy_(torch.roll(self.valid_intervals, -1, dims=1))
        self.motion[:, -1] = motion
        self.wrench[:, -1] = wrench
        self.valid_intervals[:, -1] = valid
        self.count.add_(1).clamp_(max=self.length)
        return (self.count == self.length) & self.valid_intervals.all(1)

    def reset(self, ids):
        self.motion[ids] = 0
        self.wrench[ids] = 0
        self.valid_intervals[ids] = False
        self.count[ids] = 0


def _flat_paths(value):
    if isinstance(value, str):
        return [value]
    return [path for item in value for path in _flat_paths(item)]


class Contact9WrenchCollector:
    """One batched contact view; O(envs*links*bounded slots) GPU reductions.

    Filter only the static terrain, excluding self-contact and other robots.
    The paired terrain is a common static mesh of non-overlapping 6 m tiles;
    active point coordinates also prove that each sensor stays in its own tile.
    """

    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        self.device = env.device
        self.num_envs = env.num_envs
        self.dt = float(env.physics_dt)
        if abs(self.dt-.005) > 1e-10 or env.cfg.decimation != 4:
            raise ValueError("Contact9 requires four measured 5 ms substeps per control interval")
        self.slots_per_pair = int(getattr(env.cfg, "contact9_patch_slots_per_pair", 128))
        if self.slots_per_pair < 32:
            raise ValueError("Contact9 patch capacity must allow at least 32 points per sensor/filter pair")
        terrain = str(getattr(env.cfg, "contact9_terrain_filter_pattern", "/World/ground/terrain"))
        patterns = ["/World/envs/env_*/Robot/"+name for name in CANDIDATE_BODY_NAMES]
        sim_view = env.scene["contact_forces"]._physics_sim_view
        self.view = sim_view.create_rigid_contact_view(
            patterns, filter_patterns=[[terrain] for _ in patterns],
            max_contact_data_count=self.num_envs*9*self.slots_per_pair,
        )
        if self.view.sensor_count != self.num_envs*9 or self.view.filter_count != 1:
            raise RuntimeError(f"Contact9 expected {self.num_envs*9} sensors x ONE terrain filter, got "
                               f"{self.view.sensor_count} x {self.view.filter_count}")
        paths = _flat_paths(self.view.sensor_paths)
        if len(paths) != self.view.sensor_count:
            raise RuntimeError("Contact9 sensor path table does not cover its view")
        rows = []
        for path in paths:
            match = re.fullmatch(r"/World/envs/env_(\d+)/Robot/([^/]+)", path)
            if not match or match[2] not in CANDIDATE_BODY_NAMES:
                raise RuntimeError("Unexpected Contact9 contact sensor path: "+path)
            rows.append((int(match[1]), CANDIDATE_BODY_NAMES.index(match[2])))
        if set(rows) != {(e, c) for e in range(self.num_envs) for c in range(9)}:
            raise RuntimeError("Contact9 sensor paths are not a bijection of environment/candidate pairs")
        filters = _flat_paths(self.view.filter_paths)
        if not filters or set(filters) != {terrain}:
            raise RuntimeError("Contact9 contact view includes an unexpected filter: "+str(set(filters)))
        self.sensor_env = torch.tensor([r[0] for r in rows], device=self.device, dtype=torch.long)
        self.sensor_candidate = torch.tensor([r[1] for r in rows], device=self.device, dtype=torch.long)
        self.body_ids = torch.tensor([self.robot.body_names.index(n) for n in CANDIDATE_BODY_NAMES],
                                     dtype=torch.long, device=self.device)
        self.sensor_origins = env.scene.env_origins[self.sensor_env]
        self.tile_half_extent_m = .5*float(getattr(env.cfg, "contact9_tile_size", 6.))
        self.latest_wrench_w = torch.zeros(self.num_envs, 9, 6, device=self.device)
        self.interval_wrench_w = torch.zeros(self.num_envs, 4, 9, 6, device=self.device)
        self.interval_root_quat_wxyz = torch.zeros(self.num_envs, 4, 4, device=self.device)
        self.interval_valid = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.health_flags = torch.zeros(self.num_envs, 4, dtype=torch.bool, device=self.device)
        self.max_reconstruction_error_N = torch.zeros((), device=self.device)
        self.max_normal_count = torch.zeros((), dtype=torch.long, device=self.device)
        self.max_friction_count = torch.zeros((), dtype=torch.long, device=self.device)
        self.substep = 0
        self._last_sim_step = None
        self.audit = {
            "sensor_count": self.view.sensor_count, "filter_count": self.view.filter_count,
            "terrain_filter": terrain, "sensor_environment_candidate_bijection": True,
            "self_and_other_robot_contacts_excluded_by_filter": True,
            "shared_terrain_ownership": "active point XY checked against own translated 6m tile",
            "slots_per_sensor_pair": self.slots_per_pair,
            "packed_capacity": self.view.max_contact_data_count,
            "candidate_names": list(CANDIDATE_NAMES), "candidate_body_names": list(CANDIDATE_BODY_NAMES),
            "moment_reference": "each rigid link origin at the same post-solve physical timestamp",
            "axes": "world", "force_unit": "N", "moment_unit": "N*m",
        }
        self._audit_no_unrepresented_couple(terrain)

    @property
    def latest_force_w(self):
        return self.latest_wrench_w[..., :3]

    def _audit_no_unrepresented_couple(self, terrain):
        from pxr import Usd, UsdGeom, UsdPhysics, PhysxSchema
        stage = self.env.sim.stage
        probe = Usd.Stage.CreateInMemory()
        prim = UsdGeom.Cube.Define(probe, "/Fallback").GetPrim()
        api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
        fallback = [api.GetTorsionalPatchRadiusAttr().Get(), api.GetMinTorsionalPatchRadiusAttr().Get()]
        if fallback != [0., 0.]:
            raise RuntimeError("Contact9 cannot establish zero default torsional contact couple")
        checked = 0
        for root in (stage.GetPrimAtPath("/World/envs/env_0/Robot"), stage.GetPrimAtPath(terrain)):
            if not root:
                raise RuntimeError("Contact9 audit could not locate robot/terrain prim")
            for collider in Usd.PrimRange(root, Usd.TraverseInstanceProxies()):
                if not collider.HasAPI(UsdPhysics.CollisionAPI):
                    continue
                for key, default in zip(("physxCollision:torsionalPatchRadius", "physxCollision:minTorsionalPatchRadius"), fallback):
                    attr = collider.GetAttribute(key)
                    value = attr.Get() if attr else None
                    if float(default if value is None else value) != 0.:
                        raise RuntimeError("Contact9 cannot discard a nonzero pure torsional couple at "+str(collider.GetPath()))
                checked += 1
        self.audit["prototype_and_terrain_colliders_torsion_audited"] = checked
        self.audit["additional_pure_couple_absent_by_zero_shape_radii"] = True

    def begin_interval(self):
        self.substep = 0
        self.interval_valid.fill_(True)
        self.health_flags.zero_()
        self.max_reconstruction_error_N.zero_()

    def capture_post_solve(self):
        step = int(self.env.sim.current_time_step_index)
        if self._last_sim_step is not None and step != self._last_sim_step+1:
            raise RuntimeError(f"Contact9 physical sample gap/duplicate: {step} after {self._last_sim_step}")
        if self.substep >= 4:
            raise RuntimeError("Contact9 received more than four physical samples in a control interval")
        self._last_sim_step = step
        origins = self.robot.data.body_link_pos_w[:, self.body_ids][self.sensor_env, self.sensor_candidate]
        forces, points, normals, _, counts, starts = self.view.get_contact_data(dt=self.dt)
        fn, mn, nd = reduce_contact_patches(
            forces*normals, points, counts, starts, origins, slots_per_pair=self.slots_per_pair,
            sensor_env_origins=self.sensor_origins, tile_half_extent_m=self.tile_half_extent_m,
        )
        frictions, friction_points, friction_counts, friction_starts = self.view.get_friction_data(dt=self.dt)
        ft, mt, fd = reduce_contact_patches(
            frictions, friction_points, friction_counts, friction_starts, origins, slots_per_pair=self.slots_per_pair,
            sensor_env_origins=self.sensor_origins, tile_half_extent_m=self.tile_half_extent_m,
        )
        normal_pair = self.view.get_contact_force_matrix(dt=self.dt).reshape(-1, 3)
        error = torch.linalg.vector_norm(fn-normal_pair, dim=-1)
        reconstruction_bad = (~torch.isfinite(normal_pair).all(-1)
                              | (error > .1+.005*torch.linalg.vector_norm(normal_pair, dim=-1)))
        flags = torch.stack((nd["capacity_hit"] | fd["capacity_hit"] | nd["bounds_bad"] | fd["bounds_bad"],
                             nd["nonfinite"] | fd["nonfinite"], nd["foreign_point"] | fd["foreign_point"],
                             reconstruction_bad), dim=-1)
        sensor_valid = nd["valid"] & fd["valid"] & ~reconstruction_bad
        per_env_valid = torch.ones(self.num_envs, 9, dtype=torch.bool, device=self.device)
        per_env_valid[self.sensor_env, self.sensor_candidate] = sensor_valid
        self.interval_valid &= per_env_valid.all(1)
        env_flags = torch.zeros(self.num_envs, 9, 4, dtype=torch.bool, device=self.device)
        env_flags[self.sensor_env, self.sensor_candidate] = flags
        self.health_flags |= env_flags.any(1)
        self.latest_wrench_w[self.sensor_env, self.sensor_candidate, :3] = fn+ft
        self.latest_wrench_w[self.sensor_env, self.sensor_candidate, 3:] = mn+mt
        self.interval_wrench_w[:, self.substep].copy_(self.latest_wrench_w)
        self.interval_root_quat_wxyz[:, self.substep].copy_(self.robot.data.root_link_quat_w)
        self.max_reconstruction_error_N.copy_(torch.maximum(self.max_reconstruction_error_N, error.max()))
        self.max_normal_count.copy_(torch.maximum(self.max_normal_count, nd["counts"].max()))
        self.max_friction_count.copy_(torch.maximum(self.max_friction_count, fd["counts"].max()))
        self.substep += 1

    def finish_interval(self):
        if self.substep != 4:
            raise RuntimeError(f"Contact9 expected four actual substeps, received {self.substep}")
        # One aggregate host check per control interval. No per-environment or
        # per-point transfers occur in the 200 Hz capture loop.
        if bool(self.health_flags.any().item()):
            flags = self.health_flags.any(0).detach().cpu().tolist()
            raise RuntimeError("Contact9 invalid contact capture [capacity/bounds, nonfinite, foreign tile, reconstruction]: "+str(flags))
        return self.interval_wrench_w, self.interval_root_quat_wxyz, self.interval_valid

    def reset(self, ids):
        self.latest_wrench_w[ids] = 0
        # Completed transition tensors are cloned before reset by the env.
        # Keep the physical-step counter: reset/forward does not step time.
