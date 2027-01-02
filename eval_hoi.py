"""Compute 3D hand and object HOI metrics from .npz produced by infer_hoi.py

Usage:
    python eval_hoi.py predictions/hoi-<run-id>/test.npz --models-dir /path/to/DexYCB/models --out results_hoi.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh

from eval_hamer import evaluate_results as evaluate_hand_results
from hamer_dataset import YCB_CLASSES

OBJ_TRANS_KEYS = ("pred_object_translation", "gt_object_translation")
OBJ_QUAT_KEYS = ("pred_object_rotation", "gt_object_rotation")

HOI_ARRAY_KEYS = ("pred_verts", "object_id") + OBJ_TRANS_KEYS + OBJ_QUAT_KEYS

def quats_wxyz_to_rotmats(quats: np.ndarray) -> np.ndarray:
    """Converts unit quaternions [N, 4] (wxyz) to rotation matrices [N, 3, 3]"""
    q = quats.astype(np.float64)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3] # Extract quaternion components
    
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    # Init and fill rot matrix
    rot = np.empty((len(q), 3, 3), dtype=np.float64)
    rot[:, 0, 0] = 1.0 - 2.0 * (yy + zz)
    rot[:, 0, 1] = 2.0 * (xy - wz)
    rot[:, 0, 2] = 2.0 * (xz + wy)
    rot[:, 1, 0] = 2.0 * (xy + wz)
    rot[:, 1, 1] = 1.0 - 2.0 * (xx + zz)
    rot[:, 1, 2] = 2.0 * (yz - wx)
    rot[:, 2, 0] = 2.0 * (xz - wy)
    rot[:, 2, 1] = 2.0 * (yz + wx)
    rot[:, 2, 2] = 1.0 - 2.0 * (xx + yy)

    return rot

def _load_hoi_arrays(results_path: Path, n_samples: int, object_id_offset: int) -> dict[str, np.ndarray]:
    """Function to load HOI arrays from .npz file and validate them"""
    # load HOI arrays from .npz file
    with np.load(results_path, allow_pickle=False) as results:
        missing = sorted(set(HOI_ARRAY_KEYS) - set(results.files))
        if missing:
            raise ValueError(
                f"{results_path} is missing required HOI arrays: {', '.join(missing)}"
            )

        arrays = {key: np.asarray(results[key]) for key in HOI_ARRAY_KEYS}

    # Validate loaded translation arrays
    for key in OBJ_TRANS_KEYS:
        array = arrays[key]
        if array.shape != (n_samples, 3):
            raise ValueError(f"{key} must have shape ({n_samples}, 3), got {array.shape}")
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"{key} must contain only finite numeric coordinates")

    # Validate loaded quaternion arrays
    for key in OBJ_QUAT_KEYS:
        array = arrays[key]
        if array.shape != (n_samples, 4):
            raise ValueError(f"{key} must have shape ({n_samples}, 4), got {array.shape}")
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"{key} must contain only finite numeric values")
        if np.any(np.linalg.norm(array.astype(np.float64), axis=-1) == 0):
            raise ValueError(f"{key} contains zero-norm quaternions")

    # Validate loaded object ids array
    obj_ids = arrays["object_id"]
    if obj_ids.shape != (n_samples,) or not np.issubdtype(obj_ids.dtype, np.integer):
        raise ValueError(
            f"object_id must be an integer array of shape ({n_samples},), "
            f"got dtype={obj_ids.dtype}, shape={obj_ids.shape}"
        )

    # Validate object ids to be sure the indexing is right
    mapped_ids = obj_ids.astype(np.int64) + object_id_offset
    invalid = sorted(set(mapped_ids.tolist()) - set(YCB_CLASSES.keys()))
    if invalid:
        msg = (" (object_id is probably 0-indexed [0..20], pass --object-id-offset 1 as additional argument to the script)" if 0 in invalid and object_id_offset == 0 else "")
        raise ValueError(f"Unknown YCB object_id values after offset: {invalid}{msg}")
    arrays["object_id"] = mapped_ids

    # If all validations pass, return the loaded arrays
    return arrays

def _load_ycb_mesh(obj_id: int, models_dir: Path) -> trimesh.Trimesh:
    """Load a YCB .obj mesh"""
    name = YCB_CLASSES[obj_id]
    for file in ("textured_simple.obj", "textured.obj"):
        mesh_path = models_dir / name / file
        if mesh_path.is_file():
            mesh = trimesh.load(str(mesh_path), force="mesh", process=True)
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.vertices) == 0 or len(mesh.faces) == 0:
                raise ValueError(f"Invalid mesh loaded from {mesh_path}")

            return mesh
    raise FileNotFoundError(f"No YCB mesh found for {name} in {models_dir / name} (expected textured_simple.obj or textured.obj)")

def compute_add_for_object(model_verts: np.ndarray, pred_rot: np.ndarray, pred_trans: np.ndarray, gt_rot: np.ndarray, gt_trans: np.ndarray, chunk_size: int = 256) -> np.ndarray:
    """Compute per-sample ADD (mm): mean ||(R_pred x + t_pred) - (R_gt x + t_gt)||_2"""
    n = len(pred_trans)
    add = np.empty(n, dtype=np.float64) # array containing per-sample Average Distance of Model Points 

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dR = pred_rot[start:end] - gt_rot[start:end]    # [C, 3, 3]
        dt = pred_trans[start:end] - gt_trans[start:end]    # [C, 3]
        diff = np.einsum("cji,mi->cmj", dR, model_verts) + dt[:, None, :]
        add[start:end] = np.linalg.norm(diff, axis=-1).mean(axis=1) * 1000.0 # *1000.0 to convert meters to mm

    return add

def compute_pd_for_object(mesh: trimesh.Trimesh, pred_hand_verts_cam: np.ndarray, pred_obj_rot: np.ndarray, pred_obj_trans: np.ndarray) -> np.ndarray:
    """Compute per-sample max hand-into-object Penetration Depth (mm)"""
    bounds_min, bounds_max = mesh.bounds[0], mesh.bounds[1] # axis-aligned bounding box of the mesh
    n = len(pred_hand_verts_cam)    # number of samples
    pd = np.zeros(n, dtype=np.float64)  # (sample, max penetration depth) array

    for i in range(n):
        hand_local = (pred_hand_verts_cam[i] - pred_obj_trans[i]) @ pred_obj_rot[i] # move the hand to the object, instead of moving the object to the hand
        in_bbox = np.all((hand_local >= bounds_min) & (hand_local <= bounds_max), axis=1)   # check if x,y,z of hand vertices are inside bounding box of the object mesh
        if not in_bbox.any():   # discard sample if no hand vertices are inside the bounding of the object
            continue

        pts = hand_local[in_bbox]   # hand vertices inside the bbox
        inside = mesh.contains(pts) # hand vertices inside the mesh
        if not inside.any():
            continue

        _, distance, _ = mesh.nearest.on_surface(pts[inside])
        pd[i] = float(distance.max()) * 1000.0  # convert in mm

    return pd

def evaluate_hoi_results(results_path: Path, models_dir: Path, object_id_offset: int = 0) -> dict[str, float | int]:
    """Evaluate an HOI .npz: hand metrics via eval_hamer.py + object ADD and PD (mm)"""
    # Evaluate hand metrics and load hoi result arrays
    hand_metrics = evaluate_hand_results(results_path)
    n_samples = int(hand_metrics["n_samples"])
    arrays = _load_hoi_arrays(results_path, n_samples, object_id_offset)

    pred_verts = arrays["pred_verts"].astype(np.float64)
    pred_t = arrays["pred_object_translation"].astype(np.float64)
    gt_t = arrays["gt_object_translation"].astype(np.float64)
    pred_R = quats_wxyz_to_rotmats(arrays["pred_object_rotation"])
    gt_R = quats_wxyz_to_rotmats(arrays["gt_object_rotation"])
    object_ids = arrays["object_id"]

    add_per_sample = np.empty(n_samples, dtype=np.float64)
    pd_per_sample = np.empty(n_samples, dtype=np.float64)

    for oid in np.unique(object_ids):
        idx = np.flatnonzero(object_ids == oid) # indices of samples with the current object id
        mesh = _load_ycb_mesh(int(oid), models_dir)

        model_verts = np.asarray(mesh.vertices, dtype=np.float64)

        add_per_sample[idx] = compute_add_for_object(model_verts, pred_R[idx], pred_t[idx], gt_R[idx], gt_t[idx])
        pd_per_sample[idx] = compute_pd_for_object(mesh, pred_verts[idx], pred_R[idx], pred_t[idx])

    return {
        **{k: v for k, v in hand_metrics.items() if k != "n_samples"},
        "ADD": float(add_per_sample.mean()),
        "PD": float(pd_per_sample.mean()),
        "n_samples": n_samples
    }

def main() -> None:
    # Custom arguments for the script
    parser = argparse.ArgumentParser(description="Compute 3D hand and object HOI metrics from .npz produced by infer_hoi.py")
    parser.add_argument("results", type=Path, help=".npz file produced by infer_hoi.py")
    parser.add_argument("--models-dir", type=Path, required=True, help="Path to DexYCB models/ folder")
    parser.add_argument("--object-id-offset", type=int, default=0, help="Add to object_id to fix misaligned indices")
    parser.add_argument("--out", type=Path, help="optional path to save the JSON metrics")
    args = parser.parse_args()

    # Metrics evaluation and print
    metrics = evaluate_hoi_results(args.results, models_dir=args.models_dir, object_id_offset=args.object_id_offset)
    output = json.dumps(metrics, indent=2)
    print(output)

    # Save metrics to out path
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(output + "\n", encoding="utf-8")
        print(f"saved metrics to {args.out}")

if __name__ == "__main__":
    main()