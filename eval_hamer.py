"""Compute 3D hand metrics from an NPZ produced by infer_hamer.py."""

import argparse
import json
from pathlib import Path

import numpy as np

THRESHOLDS_MM = np.linspace(0, 50, 101, dtype=np.float64)
ARRAY_KEYS = ("pred_verts", "pred_joints", "gt_verts", "gt_joints")


def procrustes_align(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Similarity-align each predicted point set to its ground truth."""
    pred_center = pred.mean(axis=1, keepdims=True)
    gt_center = gt.mean(axis=1, keepdims=True)
    pred_centered = pred - pred_center
    gt_centered = gt - gt_center

    variance = np.square(pred_centered).sum(axis=(1, 2))
    if np.any(variance == 0):
        raise ValueError("Cannot Procrustes-align a point set with zero variance")

    covariance = pred_centered.transpose(0, 2, 1) @ gt_centered
    u, singular_values, vh = np.linalg.svd(covariance)
    determinant = np.linalg.det(u @ vh)
    correction = np.zeros((len(pred), 3, 3), dtype=pred.dtype)
    correction[:, 0, 0] = 1
    correction[:, 1, 1] = 1
    correction[:, 2, 2] = np.where(determinant < 0, -1, 1)
    rotation = u @ correction @ vh
    scale = (
        singular_values[:, 0]
        + singular_values[:, 1]
        + singular_values[:, 2] * correction[:, 2, 2]
    ) / variance
    return scale[:, None, None] * (pred_centered @ rotation) + gt_center


def _auc(error: np.ndarray) -> float:
    """Return normalized area under the PCK curve for pointwise errors in mm."""
    bins = np.searchsorted(THRESHOLDS_MM, error.ravel(), side="left")
    counts = np.bincount(bins, minlength=len(THRESHOLDS_MM) + 1)
    pck = np.cumsum(counts[: len(THRESHOLDS_MM)]) / error.size
    return float(np.trapezoid(pck, THRESHOLDS_MM) / THRESHOLDS_MM[-1])


def compute_metrics(
    pred: np.ndarray,
    gt: np.ndarray,
    pred_root: np.ndarray,
    gt_root: np.ndarray,
    suffix: str,
) -> dict[str, float]:
    """Compute absolute, root-relative, Procrustes, and PCK-AUC metrics."""
    errors = {
        "abs": np.linalg.norm(pred - gt, axis=-1),
        "rr": np.linalg.norm(
            (pred - pred_root) - (gt - gt_root), axis=-1
        ),
        "pa": np.linalg.norm(procrustes_align(pred, gt) - gt, axis=-1),
    }
    return {
        "MPVPE" if suffix == "V" else "MPJPE": float(errors["abs"].mean()),
        f"RR{suffix}": float(errors["rr"].mean()),
        f"PA{suffix}": float(errors["pa"].mean()),
        f"AUC{suffix}": _auc(errors["abs"]),
        f"AUC{suffix}_pa": _auc(errors["pa"]),
    }


def _load_arrays(results_path: Path) -> dict[str, np.ndarray]:
    with np.load(results_path, allow_pickle=False) as results:
        missing = sorted(set(ARRAY_KEYS) - set(results.files))
        if missing:
            raise ValueError(f"{results_path} is missing required arrays: {', '.join(missing)}")

        arrays = {key: np.asarray(results[key]) for key in ARRAY_KEYS}

    for key, array in arrays.items():
        if array.ndim != 3 or array.shape[-1] != 3:
            raise ValueError(f"{key} must have shape [N, points, 3], got {array.shape}")
        if not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"{key} must contain only finite numeric coordinates")
        if array.shape[0] == 0 or array.shape[1] == 0:
            raise ValueError(f"{key} must contain at least one sample and point")

    for pred_key, gt_key in (("pred_verts", "gt_verts"), ("pred_joints", "gt_joints")):
        if arrays[pred_key].shape != arrays[gt_key].shape:
            raise ValueError(
                f"{pred_key} and {gt_key} must have matching shapes, "
                f"got {arrays[pred_key].shape} and {arrays[gt_key].shape}"
            )
    if arrays["pred_verts"].shape[0] != arrays["pred_joints"].shape[0]:
        raise ValueError("Vertex and joint arrays must have the same sample count")
    return arrays


def evaluate_results(results_path: Path) -> dict[str, float | int]:
    """Evaluate an inference NPZ; input coordinates are meters, results are mm."""
    arrays = _load_arrays(results_path)
    pred_verts, pred_joints, gt_verts, gt_joints = (
        arrays[key].astype(np.float64) * 1000 for key in ARRAY_KEYS
    )

    pred_wrist, gt_wrist = pred_joints[:, :1], gt_joints[:, :1]
    return {
        **compute_metrics(pred_verts, gt_verts, pred_wrist, gt_wrist, "V"),
        **compute_metrics(pred_joints, gt_joints, pred_wrist, gt_wrist, "J"),
        "n_samples": int(len(pred_joints)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute MPJPE/MPVPE, root-relative, Procrustes, and AUC metrics."
    )
    parser.add_argument("results", type=Path, help="NPZ file produced by infer_hamer.py")
    parser.add_argument("--out", type=Path, help="optional path to save the JSON metrics")
    args = parser.parse_args()

    metrics = evaluate_results(args.results)
    output = json.dumps(metrics, indent=2)
    print(output)
    if args.out is not None:
        args.out.write_text(output + "\n", encoding="utf-8")
        print(f"saved metrics to {args.out}")


if __name__ == "__main__":
    main()
