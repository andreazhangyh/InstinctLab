"""Head-only terrain termination for the unchanged Contact9 capture model.

The head collision mesh belongs to torso_link, not head_link. GPU PhysX reports
torso contact points without collider IDs. Attribute those points to the nearest
of the four *cooked* torso collision surfaces. This is geometric attribution,
not native per-shape force reporting; equal-distance neck contacts count as head.
No collision shape, mass, contact material or AMP feature is modified.
"""
from __future__ import annotations

import re
import numpy as np
import torch
import warp as wp


# These are collision prims of the validated capture asset, not visual meshes.
TORSO_SHAPES = ("source_torso_link_5", "source_torso_link_1",
                "source_torso_link_3", "source_torso_link_7")


def cooked_torso_surfaces(stage):
    """Cook resolved capture meshes with PhysX, in torso-link coordinates.

    This reproduces the source cooking inputs; it does not expose the live
    solver's collider IDs or modify its already bound collision shapes.
    """
    import omni.physx
    from pxr import Usd, UsdGeom, UsdPhysics, UsdUtils, PhysicsSchemaTools, Gf, Sdf
    from omni.physx.bindings._physx import PhysxCollisionRepresentationResult

    body_path = "/World/envs/env_0/Robot/torso_link"
    body = stage.GetPrimAtPath(body_path)
    colliders = {str(p.GetPath()) for p in Usd.PrimRange(body, Usd.TraverseInstanceProxies())
                 if p.HasAPI(UsdPhysics.CollisionAPI)}
    expected = {f"{body_path}/collisions/{name}/World" for name in TORSO_SHAPES}
    if colliders != expected:
        raise RuntimeError("Head termination requires the validated capture-model torso collision layout")
    body_inverse = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).GetInverse()
    # Capture colliders are Xform containers with instance-proxy Mesh children.
    # The cooking API accepts standalone Mesh prims. Copy resolved mesh/cooking
    # attributes into a detached stage, never altering the live asset or scene.
    cooking_stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(cooking_stage, UsdGeom.GetStageMetersPerUnit(stage))
    UsdGeom.SetStageUpAxis(cooking_stage, UsdGeom.GetStageUpAxis(stage))
    cooking_stage_id = UsdUtils.StageCache.Get().Insert(cooking_stage)
    stage_id = cooking_stage_id.ToLongInt()
    cooking = omni.physx.get_physx_cooking_interface()
    surfaces = []
    for name in TORSO_SHAPES:
        path = f"{body_path}/collisions/{name}/World"
        prim = stage.GetPrimAtPath(path)
        if UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() != "convexHull":
            raise RuntimeError("Head termination expects convexHull at " + path)
        vertices, triangles = [], []
        mesh_prims = [p for p in Usd.PrimRange(prim, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh)]
        if not mesh_prims:
            raise RuntimeError("No collision mesh under " + path)
        for mesh_idx, mesh_prim in enumerate(mesh_prims):
            cooking_prim = UsdGeom.Mesh.Define(cooking_stage, f"/{name}_{mesh_idx}").GetPrim()
            schemas = list(dict.fromkeys([*prim.GetAppliedSchemas(), *mesh_prim.GetAppliedSchemas()]))
            cooking_prim.SetMetadata("apiSchemas", Sdf.TokenListOp.CreateExplicit(schemas))
            # Geometry belongs to the child; resolved cooking settings may be
            # authored on the CollisionAPI container or on the child itself.
            for source in (prim, mesh_prim):
                for attr in source.GetAttributes():
                    key, value = attr.GetName(), attr.Get()
                    if value is None or key == "xformOpOrder" or key.startswith("xformOp:"):
                        continue
                    if source == prim and not key.startswith(("physics:", "physx")):
                        continue
                    cooking_prim.CreateAttribute(key, attr.GetTypeName(), attr.IsCustom(), attr.GetVariability()).Set(value)
            UsdPhysics.CollisionAPI.Apply(cooking_prim)
            UsdPhysics.MeshCollisionAPI.Apply(cooking_prim).CreateApproximationAttr("convexHull")
            received = []
            cooking.request_convex_collision_representation(
                stage_id=stage_id, collision_prim_id=PhysicsSchemaTools.sdfPathToInt(cooking_prim.GetPath()),
                run_asynchronously=False, on_result=lambda result, meshes: received.append((result, meshes)),
            )
            if len(received) != 1 or received[0][0] != PhysxCollisionRepresentationResult.RESULT_VALID:
                raise RuntimeError(f"Could not read cooked collision surface: {path}; status={[str(x[0]) for x in received]}")
            transform = UsdGeom.Xformable(mesh_prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()) * body_inverse
            for convex in received[0][1]:
                offset = len(vertices)
                vertices.extend([list(transform.Transform(Gf.Vec3d(float(v[0]), float(v[1]), float(v[2]))))
                                 for v in convex.vertices])
                for polygon in convex.polygons:
                    ids = list(convex.indices[polygon.index_base:polygon.index_base + polygon.num_vertices])
                    triangles.extend([[offset + int(ids[0]), offset + int(ids[i]), offset + int(ids[i+1])]
                                      for i in range(1, len(ids)-1)])
        if not vertices or not triangles:
            raise RuntimeError("Empty cooked collision surface: " + path)
        surfaces.append({"name": name, "vertices": np.asarray(vertices, dtype=np.float32),
                         "triangles": np.asarray(triangles, dtype=np.int32)})
    UsdUtils.StageCache.Get().Erase(cooking_stage_id)
    return surfaces


@wp.kernel
def _attribute_head_contacts(
    mesh_ids: wp.array(dtype=wp.uint64),
    points: wp.array(dtype=wp.vec3), normals: wp.array(dtype=wp.vec3), forces: wp.array(dtype=float),
    separations: wp.array(dtype=float),
    counts: wp.array(dtype=int), starts: wp.array(dtype=int),
    body_pos: wp.array(dtype=wp.vec3), body_quat: wp.array(dtype=wp.quat),
    capacity: int, slots: int,
    selected: wp.array2d(dtype=wp.vec3), distances: wp.array3d(dtype=float),
    owners: wp.array2d(dtype=int), invalid: wp.array(dtype=int),
):
    sensor, slot = wp.tid()
    selected[sensor, slot] = wp.vec3(0.0)
    owners[sensor, slot] = -1
    for shape in range(4):
        distances[sensor, slot, shape] = 0.0
    count = counts[sensor]
    start = starts[sensor]
    if count < 0 or count > slots or (count > 0 and (start < 0 or start + count >= capacity)):
        invalid[sensor] = 1
        return
    if slot >= count:
        return
    index = start + slot
    point = points[index]
    normal = normals[index]
    force = forces[index]
    separation = separations[index]
    if not wp.isfinite(point) or not wp.isfinite(normal) or not wp.isfinite(force) or not wp.isfinite(separation):
        invalid[sensor] = 1
        return
    # The filtered report point lies on the terrain side. Move to the robot
    # surface using the signed separation, before undoing the pre-solve pose.
    local = wp.quat_rotate_inv(body_quat[sensor], point + separation * normal - body_pos[sensor])
    nearest = float(1.0e6)
    owner = int(-1)
    for shape in range(4):
        query = wp.mesh_query_point_no_sign(mesh_ids[shape], local, 100.0)
        if not query.result:
            invalid[sensor] = 1
            return
        surface = wp.mesh_eval_position(mesh_ids[shape], query.face, query.u, query.v)
        distance = wp.length(local - surface)
        distances[sensor, slot, shape] = distance
        if distance < nearest:
            nearest = distance
            owner = shape
    # Head is mesh zero. Exact geometric ties at overlapping neck boundaries
    # are conservatively head contact (one micrometre for float32 roundoff).
    if distances[sensor, slot, 0] <= nearest + 1.0e-6:
        owner = 0
        selected[sensor, slot] = force * normal
    owners[sensor, slot] = owner


class HeadTerrainContactDetector:
    """Terrain-filtered normal force, retaining the previous 1 N / 3-step rule."""

    def __init__(self, env):
        self.env = env
        self.robot = env.scene["robot"]
        self.body_id = self.robot.body_names.index("torso_link")
        self.slots = int(getattr(env.cfg, "contact9_patch_slots_per_pair", 128))
        self.device = env.device
        self.surfaces = cooked_torso_surfaces(env.sim.stage)
        self.meshes = [wp.Mesh(points=wp.array(s["vertices"], dtype=wp.vec3, device=self.device),
                               indices=wp.array(s["triangles"].reshape(-1), dtype=wp.int32, device=self.device))
                       for s in self.surfaces]
        self.mesh_ids = wp.array([m.id for m in self.meshes], dtype=wp.uint64, device=self.device)
        terrain = env.cfg.contact9_terrain_filter_pattern
        self.view = env.scene["contact_forces"]._physics_sim_view.create_rigid_contact_view(
            "/World/envs/env_*/Robot/torso_link", filter_patterns=[terrain],
            max_contact_data_count=env.num_envs * self.slots,
        )
        if self.view.sensor_count != env.num_envs or self.view.filter_count != 1:
            raise RuntimeError("Head contact view must have exactly one torso and one terrain filter per environment")
        paths = self.view.sensor_paths
        rows = []
        for path in paths:
            match = re.fullmatch(r"/World/envs/env_(\d+)/Robot/torso_link", path)
            if match is None:
                raise RuntimeError("Unexpected head contact sensor path: " + path)
            rows.append(int(match[1]))
        if set(rows) != set(range(env.num_envs)) or len(rows) != env.num_envs:
            raise RuntimeError("Head contact sensor paths are not an environment bijection")
        filters = self.view.filter_paths
        while filters and isinstance(filters[0], list):
            filters = [p for group in filters for p in group]
        if set(filters) != {terrain}:
            raise RuntimeError("Head contact view must exclude self and other robot contacts")
        self.sensor_env = torch.tensor(rows, dtype=torch.long, device=self.device)
        n = env.num_envs
        self.selected = torch.zeros(n, self.slots, 3, device=self.device)
        self.distances = torch.zeros(n, self.slots, 4, device=self.device)
        self.owners = torch.full((n, self.slots), -1, dtype=torch.int32, device=self.device)
        self.invalid = torch.zeros(n, dtype=torch.int32, device=self.device)
        self.force_history_w = torch.zeros(n, 3, 3, device=self.device)
        self.pre_pos = torch.zeros(n, 3, device=self.device)
        self.pre_quat_xyzw = torch.zeros(n, 4, device=self.device)

    def capture_pre_solve(self):
        """Contact generation uses the pose before the solver integrates it."""
        self.pre_pos.copy_(self.robot.data.body_link_pos_w[self.sensor_env, self.body_id])
        quat = self.robot.data.body_link_quat_w[self.sensor_env, self.body_id]
        self.pre_quat_xyzw.copy_(quat[:, [1, 2, 3, 0]])

    def capture_post_solve(self):
        forces, points, normals, separations, counts, starts = self.view.get_contact_data(dt=self.env.physics_dt)
        wp.launch(_attribute_head_contacts, dim=(self.env.num_envs, self.slots), inputs=[
            self.mesh_ids, wp.from_torch(points, dtype=wp.vec3), wp.from_torch(normals, dtype=wp.vec3),
            wp.from_torch(forces.reshape(-1)), wp.from_torch(separations.reshape(-1)),
            wp.from_torch(counts.reshape(-1).to(torch.int32)),
            wp.from_torch(starts.reshape(-1).to(torch.int32)), wp.from_torch(self.pre_pos, dtype=wp.vec3),
            wp.from_torch(self.pre_quat_xyzw, dtype=wp.quat), len(forces), self.slots,
            wp.from_torch(self.selected, dtype=wp.vec3), wp.from_torch(self.distances),
            wp.from_torch(self.owners), wp.from_torch(self.invalid),
        ], device=self.device, stream=wp.stream_from_torch(torch.cuda.current_stream(self.device)))
        self.force_history_w.copy_(torch.roll(self.force_history_w, -1, dims=1))
        self.force_history_w[self.sensor_env, -1] = self.selected.sum(1)

    def terminated(self, threshold):
        if bool(self.invalid.any().item()):
            raise RuntimeError("Head terrain contact capture has invalid or truncated patches")
        return self.force_history_w.norm(dim=-1).amax(dim=1) > threshold

    def reset(self, ids):
        self.force_history_w[ids] = 0
