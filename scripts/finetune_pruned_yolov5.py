"""Fine-tune a structurally pruned YOLOv5 checkpoint without rebuilding its shape.

Stock YOLOv5 training reconstructs the model from its YAML before loading a
checkpoint. That is correct for ordinary checkpoints, but it would recreate the
unpruned channel dimensions. This wrapper supplies the serialized pruned model
to the existing YOLOv5 training pipeline while leaving train.py unchanged.
"""

from copy import deepcopy
from pathlib import Path
import sys

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLOV5_DIR = PROJECT_ROOT / "yolov5"
sys.path.insert(0, str(YOLOV5_DIR))

import train as yolov5_train  # noqa: E402


def main() -> None:
    opt = yolov5_train.parse_opt()
    weights = Path(opt.weights).resolve()

    if not weights.exists():
        raise FileNotFoundError(f"Pruned checkpoint not found: {weights}")

    checkpoint = torch.load(weights, map_location="cpu", weights_only=False)
    metadata = checkpoint.get("pruning_metadata")
    if not metadata:
        raise RuntimeError(
            "Checkpoint has no pruning_metadata; refusing architecture-preserving "
            "fine-tuning because this wrapper is only for structurally pruned models."
        )

    serialized_model = checkpoint.get("model")
    if serialized_model is None:
        raise RuntimeError("Checkpoint does not contain a serialized model.")

    before_parameters = sum(p.numel() for p in serialized_model.parameters())
    expected_parameters = 4_248_264
    if before_parameters != expected_parameters:
        raise RuntimeError(
            f"Unexpected pruned parameter count: {before_parameters:,}; "
            f"expected {expected_parameters:,}. Fine-tuning was cancelled."
        )

    # train.train() calls Model(...) once when loading pretrained weights.
    # Return a fresh copy of the serialized pruned graph instead of rebuilding
    # the original unpruned architecture from model.yaml.
    def preserved_model_factory(*args, **kwargs):
        del args, kwargs
        return deepcopy(serialized_model).float()

    yolov5_train.Model = preserved_model_factory

    print(f"Architecture-preserving fine-tuning checkpoint: {weights}")
    print(f"Pruned parameters supplied to trainer: {before_parameters:,}")
    print(
        "Requested pruning ratio: "
        f"{metadata.get('requested_pruning_ratio', 'unknown')}"
    )

    yolov5_train.main(opt)


if __name__ == "__main__":
    main()
