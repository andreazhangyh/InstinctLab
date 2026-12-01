"""Verify a real SONIC conversion, and reject representative corrupt inputs.

Run after sonic_to_instinct.py. Requires NumPy only. This checks source-to-output
equality, integrity hashes, InstinctLab's actual file-key/joint-mapping contract,
and failures for column-order, quaternion-order and joint-limit mistakes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from sonic_to_instinct import (
    DEFAULT_OUT_DIR, SONIC_JOINT_NAMES, check_fk, convert, load_source,
    load_target_urdf, sha256,
)


def expect_rejection(call, description: str) -> None:
    try:
        call()
    except ValueError:
        return
    raise AssertionError(f"Invalid input accepted: {description}")


def verify(manifest_path: Path) -> dict:
    manifest = json.loads(manifest_path.read_text())
    source_path = Path(manifest["source"]["path"])
    urdf_path = Path(manifest["target"]["urdf_path"])
    motion_path = Path(manifest["output"]["path"])
    for path, expected in (
        (source_path, manifest["source"]["sha256"]),
        (urdf_path, manifest["target"]["urdf_sha256"]),
        (motion_path, manifest["output"]["sha256"]),
        (Path(manifest["output"]["selection_yaml"]), manifest["output"]["selection_yaml_sha256"]),
    ):
        assert sha256(path) == expected, f"Integrity mismatch: {path}"
    data, fps, _ = load_source(source_path)
    first, last = (manifest["segment"][key] for key in ("start_frame_inclusive", "end_frame_exclusive"))
    selected = {key: value[first:last] for key, value in data.items()}
    with np.load(motion_path, allow_pickle=False) as output:
        assert set(output.files) == {"joint_names", "joint_pos", "base_pos_w", "base_quat_w", "framerate"}
        assert output["joint_names"].tolist() == list(SONIC_JOINT_NAMES)
        assert float(output["framerate"].item()) == fps
        assert np.array_equal(output["joint_pos"], data["joint_pos"][first:last])
        assert np.array_equal(output["base_pos_w"], data["body_pos_w"][first:last, 0])
        dots = np.abs(np.sum(output["base_quat_w"] * data["body_quat_w"][first:last, 0], axis=-1))
        np.testing.assert_allclose(dots, 1, atol=1e-6)
        # Emulate the loader's name mapping with a deliberately different joint
        # order, so an accidental reliance on column order cannot pass.
        reverse_names = list(reversed(SONIC_JOINT_NAMES))
        mapping = [output["joint_names"].tolist().index(name) for name in reverse_names]
        assert np.array_equal(output["joint_pos"][:, mapping], selected["joint_pos"][:, ::-1])
    joints, _ = load_target_urdf(urdf_path)
    fk = check_fk(selected, joints, 0.03, 0.001)
    wrong_joints = {key: value.copy() for key, value in selected.items()}
    wrong_joints["joint_pos"][:, [0, 9]] = wrong_joints["joint_pos"][:, [9, 0]]
    expect_rejection(lambda: check_fk(wrong_joints, joints, 0.03, 0.001), "joint columns swapped")
    wrong_quat = {key: value.copy() for key, value in selected.items()}
    wrong_quat["body_quat_w"] = wrong_quat["body_quat_w"][..., [1, 2, 3, 0]]
    expect_rejection(lambda: check_fk(wrong_quat, joints, 0.03, 0.001), "xyzw used as wxyz")
    with TemporaryDirectory(prefix="instinct-sonic-audit-") as directory:
        temp = Path(directory)
        bad_limit = {key: value.copy() for key, value in data.items()}
        bad_limit["joint_pos"][first, 0] = 100
        np.savez(temp / "bad_limit.npz", **bad_limit, fps=np.asarray([fps]))
        expect_rejection(lambda: convert(temp / "bad_limit.npz", urdf_path, temp / "out", first/fps, last/fps), "joint limit violation")
        bad_nan = {key: value.copy() for key, value in data.items()}
        bad_nan["body_pos_w"][first, 0, 0] = np.nan
        np.savez(temp / "bad_nan.npz", **bad_nan, fps=np.asarray([fps]))
        expect_rejection(lambda: load_source(temp / "bad_nan.npz"), "nonfinite source")
        expect_rejection(lambda: convert(source_path, urdf_path, temp / "out", 100, 101), "out-of-range trim")
        assert not (temp / "out").exists(), "Rejected conversions must not write output"
    return {"status": "passed", "frames": last-first, "framerate": fps,
            "checks": ["four integrity hashes", "exact source crop", "five-key loader schema",
                       "joint mapping independent of target order", "all-frame target FK",
                       "reject swapped joints", "reject xyzw", "reject limit violation",
                       "reject NaN", "reject invalid trim", "no output on failure"],
            "max_fk_position_error_m": fk["maximum_position_error_m"],
            "max_fk_rotation_error_rad": fk["maximum_rotation_error_rad"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_OUT_DIR / "manifest.json")
    args = parser.parse_args()
    print(json.dumps(verify(args.manifest), indent=2))
