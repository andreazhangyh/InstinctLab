"""Measured random-start states and task phases for the paired-box experiment.

This module intentionally has no simulator imports. Wrenches are used only to
reconstruct the historical task stage; sampled states never contain forces or
AMP history. Live contacts must be measured again after a reset.
"""
from __future__ import annotations

from collections.abc import Sequence
import json
from pathlib import Path

import numpy as np
import torch


class Contact9RsiStateBank:
    """Mix the existing first-frame reset with stratified exact expert states.

    The four RSI strata are approach, climb, box top, and descent. Strata have
    equal probability, independent of their duration. The terminal tail and
    frames invalid under the configured scalar termination limits are excluded.
    Head geometry validation is separate: use ``exclude_frames`` to install its
    findings, since the recorded head-link force does not identify head contact.
    """

    PHASE_NAMES = ("approach", "climb", "top", "descent")
    STATE_KEYS = (
        "root_pos", "root_quat_wxyz", "root_lin_vel_world", "root_ang_vel_world",
        "joint_pos", "joint_vel",
    )

    def __init__(
        self, dataset_dir: str | Path, *, joint_names: Sequence[str],
        device: str | torch.device = "cpu", seed: int = 42,
        min_remaining_s: float = 1.0, support_dwell_s: float = 0.5,
        minimum_root_height: float = 0.4, maximum_tilt: float = 1.4,
        maximum_radius: float = 2.5,
    ):
        self.dataset_dir = Path(dataset_dir).expanduser().resolve()
        self.device = torch.device(device)
        self.joint_names = tuple(joint_names)
        if not np.isfinite(min_remaining_s) or min_remaining_s < 0:
            raise ValueError("min_remaining_s must be finite and nonnegative")
        if not np.isfinite(support_dwell_s) or support_dwell_s <= 0:
            raise ValueError("support_dwell_s must be finite and positive")
        with np.load(self.dataset_dir / "reference.npz", allow_pickle=False) as data:
            reference = {key: data[key].copy() for key in data.files}
        with np.load(self.dataset_dir / "contact_wrench_50hz.npz", allow_pickle=False) as data:
            wrench = {key: data[key].copy() for key in data.files}
        summary = json.loads((self.dataset_dir / "summary.json").read_text())
        if summary.get("episode_resets_during_recording") != 0:
            raise ValueError("RSI requires one uninterrupted measured expert episode")
        self._validate_alignment(reference, wrench)
        self.num_frames = len(reference["times"])
        source_names = tuple(reference["joint_names"].tolist())
        if len(set(source_names)) != len(source_names) or len(set(self.joint_names)) != len(self.joint_names):
            raise ValueError("Joint names must be unique")
        if set(source_names) != set(self.joint_names):
            raise ValueError("RSI robot joints must exactly match the recorded robot joints")
        joint_order = [source_names.index(name) for name in self.joint_names]
        self.states = {}
        for key in self.STATE_KEYS:
            value = reference[key]
            if key.startswith("joint_"):
                value = value[:, joint_order]
            self.states[key] = torch.as_tensor(value, dtype=torch.float32, device=self.device)
        self.times = torch.as_tensor(reference["times"], dtype=torch.float64, device=self.device)
        stage, phase, top_supported, transitions = self._reconstruct_stages(
            reference, wrench, summary["contact_labels"]["surfaces"], support_dwell_s,
        )
        self.stages = stage.to(self.device)
        self.phases = phase.to(self.device)
        self.top_supported = top_supported.to(self.device)
        success = torch.nonzero(stage == 3).flatten()
        if not len(success):
            raise ValueError("The recorded trajectory never satisfies the configured traversal success rule")
        self.success_frame = int(success[0])
        self.success_time_s = float(reference["times"][self.success_frame])

        finite = torch.ones(self.num_frames, dtype=torch.bool, device=self.device)
        for value in self.states.values():
            finite &= torch.isfinite(value).flatten(1).all(dim=1)
        quat = self.states["root_quat_wxyz"]
        unit_quaternion = (torch.linalg.vector_norm(quat, dim=1) - 1.).abs() <= 1.e-3
        # Matches bad_orientation's angle to world vertical, without simulator
        # utilities. Quaternion order is explicitly the recorded wxyz order.
        up_z = 1. - 2. * (quat[:, 1].square() + quat[:, 2].square())
        tilt = torch.acos(up_z.clamp(-1., 1.))
        root = self.states["root_pos"]
        self.base_valid_mask = (
            finite & unit_quaternion & (root[:, 2] >= minimum_root_height)
            & (tilt <= maximum_tilt)
            & (torch.linalg.vector_norm(root[:, :2], dim=1) <= maximum_radius)
            & (self.stages < 3)
            & (self.times <= self.success_time_s - min_remaining_s + 1.e-9)
        )
        # Frame zero remains the existing reset branch, not an RSI sample with
        # measured initial velocity. No unmeasured t=0 contact is fabricated.
        self.base_valid_mask[0] = False
        self._generator = torch.Generator(device=self.device)
        self._generator.manual_seed(seed)
        self.metadata = {
            "dataset": str(self.dataset_dir), "num_frames": self.num_frames,
            "seed": seed, "control_dt_s": 0.02, "success_frame": self.success_frame,
            "success_time_s": self.success_time_s, "min_remaining_s": min_remaining_s,
            "support_dwell_s": support_dwell_s, "stage_transitions": transitions,
            "phase_names": list(self.PHASE_NAMES),
            "phase_sampling": "uniform over four phases, then uniform within phase",
            "descent_boundary": "first loss of double-foot top support after stage 2",
            "stage_force_source": "last native wrench sample of the same completed control interval",
            "state_values": "exact recorded state; joints reordered by name; no interpolation",
            "head_contact_status": "requires separate head-geometry validation; never inferred from head_link force",
            "minimum_root_height": minimum_root_height, "maximum_tilt": maximum_tilt,
            "maximum_radius": maximum_radius,
        }
        self.set_valid_frames(self.base_valid_mask)

    @staticmethod
    def _validate_alignment(reference, wrench):
        count = len(reference["times"])
        expected_times = np.arange(count, dtype=np.float64) * 0.02
        if count < 601 or float(reference["fps"].item()) != 50.:
            raise ValueError("RSI expects the paired-box 50 Hz trajectory and its waypoint frames")
        if not np.allclose(reference["times"], expected_times, atol=1.e-9, rtol=0):
            raise ValueError("Reference timestamps are not consecutive 50 Hz states")
        for key, expected in (("time_interval_start", expected_times[:-1]), ("time_interval_end", expected_times[1:])):
            if wrench[key].shape != expected.shape or not np.allclose(wrench[key], expected, atol=1.e-9, rtol=0):
                raise ValueError("Reference state and measured wrench endpoints are misaligned")
        if not bool(wrench["complete_wrench_verified"].item()):
            raise ValueError("RSI stage reconstruction requires verified measured wrenches")
        if not str(wrench["axes"].item()).lower().startswith("world") or str(wrench["force_unit"].item()) != "N":
            raise ValueError("RSI stage reconstruction requires world-axis forces in N")
        if tuple(wrench["wrench_order"].tolist()) != ("Fx", "Fy", "Fz", "Mx", "My", "Mz"):
            raise ValueError("Unexpected measured wrench component order")
        joints = len(reference["joint_names"])
        for key in Contact9RsiStateBank.STATE_KEYS:
            width = joints if key.startswith("joint_") else (4 if key == "root_quat_wxyz" else 3)
            if reference[key].shape != (count, width):
                raise ValueError(f"Malformed measured RSI state: {key}")
        candidates = len(wrench["candidate_body_names"])
        for key, width in (("wrench_substeps_w", 6), ("link_origin_substeps_w", 3)):
            if wrench[key].shape != (count - 1, 4, candidates, width):
                raise ValueError(f"Malformed measured RSI stage data: {key}")

    @staticmethod
    def _reconstruct_stages(reference, wrench, surfaces, support_dwell_s):
        """Replay Contact9TraversalCommand.refresh at exact 20 ms endpoints.

        Float32 counters match the live task's >= dwell comparison. Stage labels
        describe the state after the corresponding expert endpoint was observed.
        """
        root = torch.as_tensor(reference["root_pos"], dtype=torch.float32)
        names = tuple(wrench["candidate_body_names"].tolist())
        foot_ids = [names.index(name) for name in ("left_ankle_roll_link", "right_ankle_roll_link")]
        feet = torch.zeros(len(root), 2, 3)
        force_z = torch.zeros(len(root), 2)
        feet[1:] = torch.as_tensor(wrench["link_origin_substeps_w"][:, -1, foot_ids], dtype=torch.float32)
        force_z[1:] = torch.as_tensor(wrench["wrench_substeps_w"][:, -1, foot_ids, 2], dtype=torch.float32)
        origin = torch.tensor(surfaces["origin_xy"], dtype=torch.float32)
        inverse_basis = torch.tensor(np.linalg.inv(surfaces["basis_xy"]), dtype=torch.float32)
        box_top = float(surfaces["box_top_m"])
        goals = root[[125, 600, -1]]
        uv = (feet[:, :, :2] - origin) @ inverse_basis.T
        inside = ((uv >= -.015) & (uv <= 1.015)).all(dim=-1)
        outside = ((uv < -.025) | (uv > 1.025)).any(dim=-1)
        supported = force_z > 20.
        top = supported & inside & (feet[:, :, 2] > box_top + .01) & (feet[:, :, 2] < box_top + .17)
        floor = supported & outside & (feet[:, :, 2] > .01) & (feet[:, :, 2] < .17)
        top_supported = top.all(dim=1) & (root[:, 2] > box_top + .5)
        landing_close = torch.linalg.vector_norm(root[:, :2] - goals[2, :2], dim=1) < .35
        land_supported = floor.all(dim=1) & landing_close & (root[:, 2] < 1.)
        approach = torch.linalg.vector_norm(root[:, :2] - goals[0, :2], dim=1) < .20
        stages = torch.zeros(len(root), dtype=torch.long)
        phases = torch.zeros_like(stages)
        stage = 0
        descending = False
        top_dwell = torch.tensor(0., dtype=torch.float32)
        landing_dwell = torch.tensor(0., dtype=torch.float32)
        transitions = []
        for frame in range(1, len(root)):
            previous = stage
            if stage == 0 and approach[frame]:
                stage = 1
            top_dwell = top_dwell + .02 if stage == 1 and top_supported[frame] else torch.tensor(0.)
            if stage == 1 and top_dwell >= support_dwell_s:
                stage = 2
            landing_dwell = landing_dwell + .02 if stage == 2 and land_supported[frame] else torch.tensor(0.)
            if stage == 2 and landing_dwell >= support_dwell_s:
                stage = 3
            if stage == 2 and not top_supported[frame]:
                descending = True
            stages[frame] = stage
            phases[frame] = stage if stage < 2 else (3 if descending or stage == 3 else 2)
            if stage != previous:
                transitions.append({"frame": frame, "time_s": float(reference["times"][frame]), "stage": stage})
        return stages, phases, top_supported, transitions

    @property
    def valid_frames(self):
        return torch.nonzero(self.valid_mask).flatten()

    def set_valid_frames(self, frames):
        """Install an external allowlist, always intersecting built-in limits.

        Accept a full boolean mask or integer frame IDs. Empty phases raise an
        error instead of silently changing the proposed four-phase distribution.
        """
        values = torch.as_tensor(frames, device=self.device)
        if values.dtype == torch.bool:
            if values.shape != (self.num_frames,):
                raise ValueError("Valid-frame mask must cover every reference frame")
            mask = values.clone()
        else:
            ids = self._frame_ids(values)
            mask = torch.zeros(self.num_frames, dtype=torch.bool, device=self.device)
            mask[ids] = True
        mask &= self.base_valid_mask
        bins = [torch.nonzero(mask & (self.phases == phase)).flatten() for phase in range(4)]
        if any(len(frames) == 0 for frames in bins):
            raise ValueError("Every RSI phase must retain at least one valid start frame")
        self.valid_mask = mask
        self._phase_frames = bins
        # A padded table allows one GPU gather for arbitrary reset batches.
        self._phase_lengths = torch.tensor([len(frames) for frames in bins], device=self.device)
        self._phase_table = torch.zeros(4, max(map(len, bins)), dtype=torch.long, device=self.device)
        for phase, frames in enumerate(bins):
            self._phase_table[phase, :len(frames)] = frames
        self.metadata["valid_rsi_frames"] = int(mask.sum())
        self.metadata["additional_excluded_frames"] = torch.nonzero(self.base_valid_mask & ~mask).flatten().cpu().tolist()
        self.metadata["phases"] = [
            {"name": name, "count": len(frames), "first_frame": int(frames[0]), "last_frame": int(frames[-1]),
             "first_time_s": float(self.times[frames[0]]), "last_time_s": float(self.times[frames[-1]])}
            for name, frames in zip(self.PHASE_NAMES, bins)
        ]

    def exclude_frames(self, frame_indices):
        mask = self.valid_mask.clone()
        mask[self._frame_ids(frame_indices)] = False
        self.set_valid_frames(mask)

    def _frame_ids(self, values):
        ids = torch.as_tensor(values, device=self.device)
        if ids.ndim == 1 and ids.numel() == 0:
            return ids.to(torch.long)
        if ids.ndim != 1 or ids.dtype == torch.bool or ids.is_floating_point() or ids.is_complex():
            raise ValueError("Frame IDs must be a one-dimensional integer sequence")
        ids = ids.to(torch.long)
        if ids.numel() and ((ids < 0).any() or (ids >= self.num_frames).any()):
            raise ValueError("Frame ID lies outside the recorded episode")
        return ids

    def states_at(self, frame_indices, *, is_rsi=None):
        """Read exact states, including noneligible frames for validation probes.

        Frame zero is marked as the legacy first-frame reset by default. The
        environment, not this measured-state loader, owns that reset's jitter
        and zero-velocity behavior.
        """
        frames = self._frame_ids(frame_indices)
        rsi = frames != 0 if is_rsi is None else torch.as_tensor(is_rsi, dtype=torch.bool, device=self.device)
        if rsi.shape != frames.shape:
            raise ValueError("is_rsi must have one boolean per requested frame")
        result = {key: value[frames] for key, value in self.states.items()}
        result.update(
            frame_indices=frames, is_rsi=rsi, stage=torch.where(rsi, self.stages[frames], 0),
            phase=torch.where(rsi, self.phases[frames], -1),
        )
        return result

    def sample(self, num_samples: int, first_frame_probability: float = 0.3):
        """Draw a mixture with a private RNG; do not perturb AMP's RNG stream."""
        if not isinstance(num_samples, int) or isinstance(num_samples, bool) or num_samples < 0:
            raise ValueError("num_samples must be a nonnegative integer")
        if not np.isfinite(first_frame_probability) or not 0. <= first_frame_probability <= 1.:
            raise ValueError("first_frame_probability must lie in [0,1]")
        rsi = torch.rand(num_samples, device=self.device, generator=self._generator) >= first_frame_probability
        phases = torch.randint(4, (num_samples,), device=self.device, generator=self._generator)
        uniform = torch.rand(num_samples, device=self.device, generator=self._generator)
        offsets = (uniform * self._phase_lengths[phases]).to(torch.long)
        frames = self._phase_table[phases, offsets]
        frames = torch.where(rsi, frames, 0)
        return self.states_at(frames, is_rsi=rsi)
