"""Measured Contact9 expert windows, without simulator imports or interpolation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

import numpy as np
import torch

from instinctlab.utils.contact9_features import (
    CONTACT9_BODY_NAMES,
    CONTACT9_HISTORY_LENGTH,
    CONTACT9_MOMENT_LENGTH_M,
    build_amp_window,
    build_motion_frame,
    build_wrench_frame,
)


class Contact9Expert:
    """Sample fully observed, nonwrapping ten-interval physical expert windows.

    This loader consumes the accepted one-episode ``reference.npz`` and wrench
    sidecar.  It deliberately does not use the legacy 70-column text loader,
    finite differences, interpolated contact labels or a fabricated t=0 wrench.
    Sampled reference phases are independent of online task progress.  Mirror
    augmentation is disabled for this baseline.
    """

    def __init__(
        self,
        dataset_dir: str | Path,
        *,
        joint_names: Sequence[str],
        default_joint_pos: Mapping[str, float] | torch.Tensor,
        mass_kg: float | torch.Tensor | None = None,
        device: str | torch.device = "cpu",
        seed: int = 42,
        gravity_m_s2: float = 9.81,
        moment_length_m: float = CONTACT9_MOMENT_LENGTH_M,
        dtype: torch.dtype = torch.float32,
    ):
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.device = torch.device(device)
        self.history_length = CONTACT9_HISTORY_LENGTH
        self.joint_names = tuple(joint_names)
        self.dtype = dtype
        summary = json.loads((self.dataset_dir / "summary.json").read_text())
        if summary.get("episode_resets_during_recording") != 0:
            raise ValueError("This Contact9 schema requires one episode; reset recordings need explicit per-interval episode IDs")
        with np.load(self.dataset_dir / "reference.npz", allow_pickle=False) as reference:
            reference = {key: reference[key] for key in reference.files}
        with np.load(self.dataset_dir / "contact_wrench_50hz.npz", allow_pickle=False) as wrench:
            wrench = {key: wrench[key] for key in wrench.files}
        if not bool(wrench["complete_wrench_verified"].item()):
            raise ValueError("Expert contact wrench is not verified complete")
        self.num_intervals = len(wrench["time_interval_start"])
        if self.num_intervals < self.history_length:
            raise ValueError("Not enough completed Contact9 intervals for one AMP history")
        if self.num_intervals != int(summary["dataset_main_control_steps"]):
            raise ValueError("Contact9 interval count and accepted main-trajectory metadata disagree")
        if reference["joint_pos"].shape != (self.num_intervals + 1, 29):
            raise ValueError("Reference must contain t=0 followed by every completed interval's right-end state")
        self._validate_times(reference, wrench)
        source_joint_names = tuple(reference["joint_names"].tolist())
        candidates = tuple(wrench["candidate_body_names"].tolist())
        if len(set(candidates)) != 9 or set(candidates) != set(CONTACT9_BODY_NAMES):
            raise ValueError("Expert wrench must explicitly name the nine expected Contact9 rigid links")
        candidate_ids = [candidates.index(name) for name in CONTACT9_BODY_NAMES]
        raw_wrench = wrench["wrench_substeps_w"][:, :, candidate_ids]
        if raw_wrench.shape != (self.num_intervals, 4, 9, 6):
            raise ValueError("Expert wrench must retain every [interval,4,9,6] physical sample")
        if tuple(wrench["wrench_order"].tolist()) != ("Fx", "Fy", "Fz", "Mx", "My", "Mz"):
            raise ValueError("Expert wrench component order differs from the Contact9 schema")
        if str(wrench["force_unit"].item()) != "N" or str(wrench["moment_unit"].item()) != "N*m":
            raise ValueError("Expert wrench must use N and N*m before shared physical scaling")
        if not str(wrench["axes"].item()).lower().startswith("world"):
            raise ValueError("Expert raw wrench components must use world axes")
        reference_semantics = str(wrench["moment_reference"].item()).lower()
        if "link origin" not in reference_semantics or "same physical" not in reference_semantics:
            raise ValueError("Expert moments must refer to each link origin at the same physical sample")
        row_indices = wrench["physics_row_indices"]
        if not np.array_equal(row_indices, np.arange(self.num_intervals * 4).reshape(-1, 4)):
            raise ValueError("Expert wrench rows must be four consecutive native 5 ms samples without gaps or wrapping")
        with np.load(self.dataset_dir / "physics_200hz.npz", allow_pickle=False) as physics:
            substep_quat = physics["root_quat_wxyz"][row_indices]
            if not np.allclose(physics["time"][row_indices], wrench["substep_time"], atol=1e-9, rtol=0):
                raise ValueError("Wrench and same-time physical root quaternions use different clocks")
            self._validate_measured_reference(reference, physics, row_indices[:, -1])
        for key in ("joint_pos", "joint_vel", "root_quat_wxyz", "root_lin_vel_world", "root_ang_vel_world"):
            if not np.isfinite(reference[key]).all():
                raise ValueError(f"Non-finite measured expert state: {key}")
        if not np.isfinite(raw_wrench).all() or not np.isfinite(substep_quat).all():
            raise ValueError("Non-finite physical wrench or substep root quaternion")
        if not np.allclose(np.linalg.norm(reference["root_quat_wxyz"], axis=-1), 1.0, atol=1e-3, rtol=0):
            raise ValueError("Expert root quaternions are not finite unit wxyz values")
        if not np.allclose(np.linalg.norm(substep_quat, axis=-1), 1.0, atol=1e-3, rtol=0):
            raise ValueError("Expert physical substep root quaternions are not unit wxyz values")
        if mass_kg is None:
            parameters = json.loads((self.dataset_dir / "physics_parameters.json").read_text())
            mass_kg = parameters["physx_total_mass_kg"][0]
        mass = torch.as_tensor(mass_kg).detach()
        if mass.numel() != 1 or not torch.isfinite(mass).all() or mass.item() <= 0:
            raise ValueError("Expert normalization requires one finite positive fixed capture-model mass")
        self.mass_kg = float(mass.item())
        self.gravity_m_s2 = float(gravity_m_s2)
        self.moment_length_m = float(moment_length_m)

        def tensor(value):
            return torch.as_tensor(value, dtype=self.dtype, device=self.device)

        # Discard the unmeasured t=0 contact slot: motion[i] is s[i+1], paired
        # with the four raw wrench samples of interval i, never interval i+1.
        self.motion_frames = build_motion_frame(
            tensor(reference["joint_pos"][1:]), tensor(reference["joint_vel"][1:]),
            tensor(reference["root_quat_wxyz"][1:]), tensor(reference["root_lin_vel_world"][1:]),
            tensor(reference["root_ang_vel_world"][1:]), joint_names=source_joint_names,
            target_joint_names=self.joint_names, default_joint_pos=default_joint_pos,
        )
        self.wrench_frames = build_wrench_frame(
            tensor(raw_wrench), tensor(substep_quat), mass_kg=self.mass_kg,
            gravity_m_s2=self.gravity_m_s2, moment_length_m=self.moment_length_m,
        )
        if not torch.isfinite(self.motion_frames).all() or not torch.isfinite(self.wrench_frames).all():
            raise ValueError("Expert feature construction produced non-finite values")
        self.num_windows = self.num_intervals - self.history_length + 1
        self._offsets = torch.arange(self.history_length, device=self.device)
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(seed)
        self.metadata = {
            "dataset": str(self.dataset_dir), "intervals": self.num_intervals,
            "valid_windows": self.num_windows, "history_length": self.history_length,
            "motion_window_dim": 670, "combined_window_dim": 2830,
            "right_end_state_pairing": "feature block i = (s[i+1], W[i])",
            "history_order": "oldest completed interval first; motion then wrench within each interval",
            "mass_kg": self.mass_kg, "gravity_m_s2": self.gravity_m_s2,
            "moment_length_m": self.moment_length_m, "mirror_augmentation": False,
            "uses_measured_velocities": True, "interpolation": False,
            "has_fabricated_t0_wrench": False, "wraps_clip_end": False,
        }

    @staticmethod
    def _validate_times(reference, wrench):
        intervals = len(wrench["time_interval_start"])
        times = np.arange(intervals + 1, dtype=np.float64) * 0.02
        if float(reference["fps"].item()) != 50.0:
            raise ValueError("Contact9 AMP expects the unchanged 50 Hz control clock")
        checks = (
            (reference["times"], times),
            (wrench["time_interval_start"], times[:-1]),
            (wrench["time_interval_end"], times[1:]),
            (wrench["substep_time"], times[:-1, None] + np.arange(1, 5) * 0.005),
        )
        for actual, expected in checks:
            if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-9, rtol=0):
                raise ValueError("Contact9 state/action/wrench time alignment is inconsistent")

    @staticmethod
    def _validate_measured_reference(reference, physics, endpoint_indices):
        names = tuple(physics["joint_names"].tolist())
        reference_names = tuple(reference["joint_names"].tolist())
        if len(set(names)) != 29 or set(names) != set(reference_names):
            raise ValueError("Measured physics and reference joint mappings disagree")
        joint_ids = [names.index(name) for name in reference_names]
        for ref_key, physical_key in (
            ("joint_pos", "q"), ("joint_vel", "qd"),
            ("root_quat_wxyz", "root_quat_wxyz"),
            ("root_lin_vel_world", "root_lin_vel_w"), ("root_ang_vel_world", "root_ang_vel_w"),
        ):
            actual = physics[physical_key][endpoint_indices]
            if ref_key.startswith("joint_"):
                actual = actual[:, joint_ids]
            expected = reference[ref_key][1:]
            if actual.shape != expected.shape or not np.allclose(actual, expected, atol=1e-6, rtol=1e-6):
                raise ValueError(f"Reference {ref_key} is not its corresponding measured right-end physical state")

    def windows_at(self, start_indices, include_wrench: bool = True) -> torch.Tensor:
        """Return deterministic windows for validated integer interval starts."""
        starts = torch.as_tensor(start_indices, device=self.device)
        if starts.ndim != 1 or starts.is_floating_point() or starts.dtype == torch.bool:
            raise ValueError("Window starts must be a one-dimensional integer sequence")
        starts = starts.to(torch.long)
        if starts.numel() and ((starts < 0).any() or (starts >= self.num_windows).any()):
            raise ValueError("Expert window crosses an episode/clip boundary")
        rows = starts[:, None] + self._offsets
        return build_amp_window(
            self.motion_frames[rows], self.wrench_frames[rows] if include_wrench else None,
            include_wrench=include_wrench,
        )

    def sample(self, num_samples: int, include_wrench: bool = True) -> torch.Tensor:
        """Draw complete histories uniformly without wrapping or interpolation."""
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 0:
            raise ValueError("num_samples must be a nonnegative integer")
        starts = torch.randint(self.num_windows, (num_samples,), device=self.device, generator=self._generator)
        return self.windows_at(starts, include_wrench=include_wrench)
