"""Measured paired-box geometry shared by the Contact9 task and its audits."""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=4)
def load_contact9_layout(dataset_path: str):
    path = Path(dataset_path)
    summary = json.loads((path / "summary.json").read_text())
    with np.load(path / "terrain_mesh.npz", allow_pickle=False) as data:
        vertices, faces = data["vertices"].copy(), data["faces"].copy()
    with np.load(path / "reference.npz", allow_pickle=False) as data:
        root = data["root_pos"].copy()
    with np.load(path / "initial_state.npz", allow_pickle=False) as data:
        initial = {name: data[name].copy() for name in ("root_pos", "root_quat_wxyz", "q")}
        joint_names = data["joint_names"].tolist()
    surface = summary["contact_labels"]["surfaces"]
    if vertices.shape != (12, 3) or faces.shape != (14, 3):
        raise ValueError("Contact9 requires the measured box plus 6 m floor mesh")
    basis = np.asarray(surface["basis_xy"], dtype=np.float64)
    # The approach waypoint is on the floor before the recorded box. The top
    # and landing goals are measured root positions, not random flat patches.
    goals = root[[125, 600, -1]].astype(np.float64)
    return {
        "vertices": vertices, "faces": faces, "initial": initial,
        "joint_names": joint_names, "goals": goals,
        "box_origin_xy": np.asarray(surface["origin_xy"], dtype=np.float64),
        "box_basis_xy": basis, "box_inverse_basis_xy": np.linalg.inv(basis),
        "box_top": float(surface["box_top_m"]),
    }


def tile_contact9_mesh(vertices, faces, origins):
    """Copy exact measured triangles once per environment without rescaling."""
    origins = np.asarray(origins, dtype=np.float64)
    tiled_vertices = (np.asarray(vertices)[None] + origins[:, None]).reshape(-1, 3)
    tiled_faces = (np.asarray(faces)[None] + np.arange(len(origins))[:, None, None] * len(vertices)).reshape(-1, 3)
    return tiled_vertices, tiled_faces
