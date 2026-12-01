"""Pure-Torch, simulator-independent features shared by Contact9 AMP paths.

One completed 20 ms interval is represented by its right-end motion state and
the four chronological 5 ms external contact wrenches that produced it.  The
raw wrench uses world axes and each instantaneous rigid link origin as its
moment reference.  Heading removal below changes axes, not moment origins.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import lru_cache
import math

import torch


CONTACT9_BODY_NAMES = (
    "left_ankle_roll_link", "right_ankle_roll_link",
    "left_wrist_yaw_link", "right_wrist_yaw_link",
    "left_knee_link", "right_knee_link",
    "left_elbow_link", "right_elbow_link", "pelvis",
)
CONTACT9_HISTORY_LENGTH = 10
CONTACT9_SUBSTEPS = 4
CONTACT9_MOTION_DIM = 67
CONTACT9_WRENCH_DIM = 216
CONTACT9_MOTION_WINDOW_DIM = 670
CONTACT9_COMBINED_WINDOW_DIM = 2830
CONTACT9_MOMENT_LENGTH_M = 0.1


@lru_cache(maxsize=32)
def _joint_indices(source: tuple[str, ...], target: tuple[str, ...]) -> tuple[int, ...]:
    if len(source) != 29 or len(target) != 29 or len(set(source)) != 29 or len(set(target)) != 29:
        raise ValueError("Contact9 requires 29 unique explicitly named source and target joints")
    if set(source) != set(target):
        raise ValueError("Contact9 source and target joint-name sets differ")
    return tuple(source.index(name) for name in target)


def _inverse_rotate(quat_wxyz: torch.Tensor, vector: torch.Tensor) -> torch.Tensor:
    # Physical input quaternions must be finite and nonzero.  Normalization
    # removes ordinary simulator roundoff; clamping also keeps arithmetic safe.
    q = quat_wxyz / torch.linalg.vector_norm(quat_wxyz, dim=-1, keepdim=True).clamp_min(
        torch.finfo(quat_wxyz.dtype).eps
    )
    imaginary = q[..., 1:]
    cross = torch.linalg.cross(imaginary, vector, dim=-1)
    return vector - 2.0 * q[..., :1] * cross + 2.0 * torch.linalg.cross(imaginary, cross, dim=-1)


def build_motion_frame(
    q: torch.Tensor,
    qd: torch.Tensor,
    root_quat_wxyz: torch.Tensor,
    root_link_lin_vel_w: torch.Tensor,
    root_ang_vel_w: torch.Tensor,
    *,
    joint_names: Sequence[str],
    target_joint_names: Sequence[str],
    default_joint_pos: Mapping[str, float] | torch.Tensor,
) -> torch.Tensor:
    """Return [...,67]: gravity, q-default, .05*qd, local link v, local omega.

    ``q`` and ``qd`` follow ``joint_names``.  Defaults follow target names (or
    are a named mapping).  Root linear velocity is at the link origin, never
    its COM.  Motion vectors use the full inverse root rotation, including tilt.
    """
    if q.shape[-1:] != (29,) or qd.shape != q.shape or not q.is_floating_point():
        raise ValueError("q/qd must be floating [...,29] tensors of identical shape")
    leading = q.shape[:-1]
    if root_quat_wxyz.shape != (*leading, 4):
        raise ValueError("Root quaternion shape must match q leading dimensions and end in four wxyz values")
    if root_link_lin_vel_w.shape != (*leading, 3) or root_ang_vel_w.shape != (*leading, 3):
        raise ValueError("Root link velocities must match q leading dimensions and end in three world components")
    source, target = tuple(joint_names), tuple(target_joint_names)
    indices = _joint_indices(source, target)
    if source != target:
        index = torch.tensor(indices, device=q.device, dtype=torch.long)
        q = q.index_select(-1, index)
        qd = qd.index_select(-1, index)
    if isinstance(default_joint_pos, Mapping):
        missing = set(target).difference(default_joint_pos)
        if missing:
            raise ValueError(f"Missing explicitly named default joint positions: {sorted(missing)}")
        default = q.new_tensor([default_joint_pos[name] for name in target])
    else:
        default = torch.as_tensor(default_joint_pos, device=q.device, dtype=q.dtype)
    if default.shape != (29,):
        raise ValueError("Default joint positions must be a target-ordered [29] tensor or named mapping")
    quat = root_quat_wxyz.to(device=q.device, dtype=q.dtype)
    linear = root_link_lin_vel_w.to(device=q.device, dtype=q.dtype)
    angular = root_ang_vel_w.to(device=q.device, dtype=q.dtype)
    gravity = torch.zeros_like(linear)
    gravity[..., 2] = -1.0
    return torch.cat((
        _inverse_rotate(quat, gravity), q - default, 0.05 * qd,
        _inverse_rotate(quat, linear), _inverse_rotate(quat, angular),
    ), dim=-1)


def build_wrench_frame(
    wrench_w: torch.Tensor,
    substep_root_quat_wxyz: torch.Tensor,
    *,
    mass_kg: float | torch.Tensor,
    gravity_m_s2: float = 9.81,
    moment_length_m: float = CONTACT9_MOMENT_LENGTH_M,
) -> torch.Tensor:
    """Convert [...,4,9,6] raw world wrenches into [...,216] AMP features.

    Candidate order is ``CONTACT9_BODY_NAMES``.  Each substep uses its own root
    heading.  Force is divided by mg and moment by mg*0.1 m (by default), with
    no contact threshold, clipping, learned statistics or artificial moment.
    A batch mass tensor such as [N] broadcasts across following history axes.
    Both expert and policy should use the same fixed capture-model mass.
    """
    if wrench_w.shape[-3:] != (4, 9, 6) or not wrench_w.is_floating_point():
        raise ValueError("Contact9 raw wrench must be a floating [...,4,9,6] tensor")
    leading = wrench_w.shape[:-3]
    if substep_root_quat_wxyz.shape != (*leading, 4, 4):
        raise ValueError("Each of the four wrench substeps requires its same-time root wxyz quaternion")
    if not math.isfinite(gravity_m_s2) or not math.isfinite(moment_length_m) or gravity_m_s2 <= 0.0 or moment_length_m <= 0.0:
        raise ValueError("Gravity magnitude and wrench moment length must be positive")
    mass = torch.as_tensor(mass_kg, device=wrench_w.device, dtype=wrench_w.dtype)
    if not torch.isfinite(mass).all() or (mass <= 0.0).any():
        raise ValueError("Wrench normalization requires a finite positive mass")
    while mass.ndim < len(leading):
        mass = mass.unsqueeze(-1)
    try:
        mass = torch.broadcast_to(mass, leading)
    except RuntimeError as exc:
        raise ValueError("Mass cannot broadcast to the wrench batch/history dimensions") from exc
    quat = substep_root_quat_wxyz.to(device=wrench_w.device, dtype=wrench_w.dtype)
    quat = quat / torch.linalg.vector_norm(quat, dim=-1, keepdim=True).clamp_min(torch.finfo(quat.dtype).eps)
    w, x, y, z = quat.unbind(-1)
    # Normalize the horizontal forward projection directly.  This is equivalent
    # to cos/sin(atan2(...)), without batch-size-dependent transcendental roundoff.
    cosine = 1.0 - 2.0 * (y.square() + z.square())
    sine = 2.0 * (w * z + x * y)
    heading_norm = torch.sqrt(cosine.square() + sine.square())
    defined = heading_norm > torch.finfo(quat.dtype).eps
    denominator = heading_norm.clamp_min(torch.finfo(quat.dtype).eps)
    cosine = torch.where(defined, cosine / denominator, torch.ones_like(cosine)).unsqueeze(-1)
    sine = torch.where(defined, sine / denominator, torch.zeros_like(sine)).unsqueeze(-1)

    def heading_axes(vector):
        vx, vy, vz = vector.unbind(-1)
        return torch.stack((cosine * vx + sine * vy, -sine * vx + cosine * vy, vz), dim=-1)

    scale = (mass * gravity_m_s2)[..., None, None, None]
    force = heading_axes(wrench_w[..., :3]) / scale
    moment = heading_axes(wrench_w[..., 3:]) / (scale * moment_length_m)
    return torch.cat((force, moment), dim=-1).flatten(start_dim=-3)


def build_amp_window(
    motion: torch.Tensor,
    wrench: torch.Tensor | None = None,
    *,
    include_wrench: bool = True,
) -> torch.Tensor:
    """Flatten ten completed intervals oldest-first, with features per interval.

    Combined layout is ``[motion_0, wrench_0, ..., motion_9, wrench_9]``.
    Motion-only layout is ``[motion_0, ..., motion_9]``.  Neither layout exposes
    an episode-validity mask or a reference phase to the discriminator.
    """
    if motion.shape[-2:] != (CONTACT9_HISTORY_LENGTH, CONTACT9_MOTION_DIM):
        raise ValueError("Contact9 AMP requires ten chronological [...,10,67] completed motion frames")
    if not include_wrench:
        return motion.flatten(start_dim=-2)
    if wrench is None or wrench.shape != (*motion.shape[:-1], CONTACT9_WRENCH_DIM):
        raise ValueError("Combined Contact9 AMP requires matching [...,10,216] wrench frames")
    return torch.cat((motion, wrench.to(device=motion.device, dtype=motion.dtype)), dim=-1).flatten(start_dim=-2)
