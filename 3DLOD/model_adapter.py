"""Load the PointPillars prototype trained by pointpillars_csv_cpu.ipynb.

The notebook stores a full training checkpoint whose weights live under the
``model_state`` key. The ROS package carries the same model implementation so
inference does not depend on a hard-coded checkout or ambiguous top-level
Python imports.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .pointpillars_model import make_model, pillarize
from .pointpillars_train import decode
from .training_data import CLASSES, PILLAR_SIZE, RANGE


def _load_checkpoint(path: Path, device: torch.device):
    """Load a local checkpoint while supporting current and older run formats."""
    try:
        checkpoint = torch.load(path, map_location=device, weights_only=True)
    except TypeError:  # PyTorch before the weights_only argument was added.
        checkpoint = torch.load(path, map_location=device)

    if not isinstance(checkpoint, dict):
        raise ValueError(
            f"Unsupported checkpoint object in {path}: {type(checkpoint).__name__}"
        )

    if "model_state" in checkpoint:
        state_dict = checkpoint["model_state"]
    elif "model" in checkpoint:
        state_dict = checkpoint["model"]
    elif any(str(key).startswith("pfn.") for key in checkpoint):
        state_dict = checkpoint
    else:
        raise ValueError(
            f"Checkpoint {path} does not contain model_state, model, "
            "or raw PointPillars weights"
        )

    expected_metadata = {
        "classes": tuple(CLASSES),
        "range": tuple(RANGE),
        "pillar_size": float(PILLAR_SIZE),
    }
    for key, expected in expected_metadata.items():
        if key not in checkpoint:
            continue
        actual = checkpoint[key]
        if key in ("classes", "range"):
            actual = tuple(actual)
        else:
            actual = float(actual)
        if actual != expected:
            raise ValueError(
                f"Checkpoint {key}={actual!r} does not match the ROS model {expected!r}"
            )

    return state_dict, checkpoint


def load_predictor(checkpoint_path):
    """Load a checkpoint and return ``predict(XYZI) -> (boxes, scores)``.

    Boxes use ``[x, y, z, dx, dy, dz, yaw]`` in the incoming cloud frame.
    Scores are deliberately not filtered here. This model was evaluated with
    its top 100 candidates, and its raw focal-loss scores are not calibrated to
    conventional 0.5 probability thresholds. The ROS node applies the chosen
    display threshold after decoding.
    """
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    device = torch.device("cpu")
    model = make_model().to(device)
    state_dict, checkpoint = _load_checkpoint(path, device)
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    def predict(points):
        points = np.asarray(points, dtype=np.float32)
        if points.ndim != 2 or points.shape[1] != 4:
            raise ValueError(f"Expected (N, 4) XYZI points, got {points.shape}")

        points = points[np.isfinite(points).all(axis=1)]
        if len(points) == 0:
            return np.empty((0, 7), dtype=np.float32), np.empty((0,), dtype=np.float32)

        features, coords, shape = pillarize(points)
        tensors = [torch.from_numpy(feature).to(device) for feature in features]
        sample = (tensors, coords, shape)
        with torch.inference_mode():
            heat_logits, regression = model([sample])
            predictions = decode(
                heat_logits[0].sigmoid().cpu(),
                regression[0].cpu(),
                threshold=0.0,
                topk=100,
            )

        if not predictions:
            return np.empty((0, 7), dtype=np.float32), np.empty((0,), dtype=np.float32)

        boxes = np.asarray(
            [
                [*item["center"], *item["dimensions"], item["yaw"]]
                for item in predictions
            ],
            dtype=np.float32,
        )
        scores = np.asarray(
            [item["score"] for item in predictions], dtype=np.float32
        )
        return boxes, scores

    predict.checkpoint_path = str(path)
    predict.checkpoint_epoch = checkpoint.get("epoch")
    predict.classes = tuple(checkpoint.get("classes", CLASSES))
    return predict
