"""Safely apply structured channel pruning to the trained YOLOv5s baseline."""

from copy import deepcopy
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch_pruning as tp


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLOV5_DIR = PROJECT_ROOT / "yolov5"
BASELINE_WEIGHTS = (
    YOLOV5_DIR
    / "runs"
    / "train"
    / "Baseline_50Epoch"
    / "weights"
    / "best.pt"
)
OUTPUT_DIR = PROJECT_ROOT / "Outputs" / "pruning"
PRUNED_WEIGHTS = OUTPUT_DIR / "yolov5s_kitti_structured_pruned_20pct.pt"
TEMP_WEIGHTS = PRUNED_WEIGHTS.with_suffix(".tmp")

PRUNING_RATIO = 0.20
INPUT_SIZE = 640

sys.path.insert(0, str(YOLOV5_DIR))

# Imported after adding YOLOv5 to sys.path because checkpoints contain this class.
from models.yolo import Detect  # noqa: E402


def count_parameters(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def count_macs_and_parameters(
    model: nn.Module, example_input: torch.Tensor
) -> tuple[float, int]:
    """Return MACs and parameters using Torch-Pruning's graph counter."""
    macs, parameters = tp.utils.count_ops_and_params(model, example_input)
    return float(macs), int(parameters)


def forward_pass(model: nn.Module, example_input: torch.Tensor) -> None:
    """Fail immediately if the model no longer produces a valid prediction."""
    model.eval()
    with torch.no_grad():
        output = model(example_input)

    if output is None:
        raise RuntimeError("The model returned no output after pruning.")


def detection_layers_to_protect(model: nn.Module) -> list[nn.Module]:
    """Protect the Detect output convolutions from output-channel pruning.

    Their input channels may still be adjusted by Torch-Pruning's dependency
    graph when an upstream channel is removed, but their detection outputs
    (anchors * [classes + 5]) must remain unchanged.
    """
    protected: list[nn.Module] = []
    detect_modules = [module for module in model.modules() if isinstance(module, Detect)]

    if not detect_modules:
        raise RuntimeError("No YOLO Detect module was found; pruning was cancelled.")

    for detect in detect_modules:
        # Do not ignore the Detect container itself: doing so can suppress every
        # upstream pruning group that eventually feeds the detection head.
        protected.extend(list(detect.m))

    return protected


def build_pruner(
    model: nn.Module,
    example_input: torch.Tensor,
    protected_layers: list[nn.Module],
) -> tp.pruner.MetaPruner:
    importance = tp.importance.MagnitudeImportance(p=2)
    return tp.pruner.MetaPruner(
        model=model,
        example_inputs=example_input,
        importance=importance,
        pruning_ratio=PRUNING_RATIO,
        iterative_steps=1,
        ignored_layers=protected_layers,
        round_to=8,
    )


def save_checkpoint_atomically(checkpoint: dict, model: nn.Module) -> None:
    """Save a new checkpoint without modifying or replacing the baseline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if PRUNED_WEIGHTS.resolve() == BASELINE_WEIGHTS.resolve():
        raise RuntimeError("Refusing to overwrite the baseline checkpoint.")

    pruned_checkpoint = deepcopy(checkpoint)
    pruned_checkpoint["model"] = deepcopy(model).half().cpu()
    pruned_checkpoint["ema"] = None
    pruned_checkpoint["optimizer"] = None
    pruned_checkpoint["epoch"] = -1
    pruned_checkpoint["pruning_metadata"] = {
        "method": "global L2-magnitude structured channel pruning",
        "torch_pruning_version": tp.__version__,
        "requested_pruning_ratio": PRUNING_RATIO,
        "input_size": INPUT_SIZE,
        "baseline_checkpoint": str(BASELINE_WEIGHTS),
    }

    torch.save(pruned_checkpoint, TEMP_WEIGHTS)
    TEMP_WEIGHTS.replace(PRUNED_WEIGHTS)


def main() -> None:
    if not BASELINE_WEIGHTS.exists():
        raise FileNotFoundError(f"Baseline weights not found: {BASELINE_WEIGHTS}")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(
        BASELINE_WEIGHTS,
        map_location=device,
        weights_only=False,
    )

    # Work on an independent in-memory copy. The source checkpoint is read only.
    model = deepcopy(checkpoint["model"]).float().to(device).eval()
    # YOLOv5 strips optimizer state and disables gradients in final checkpoints.
    # Torch-Pruning discovers eligible roots from trainable parameters, so
    # restore gradients only on this independent in-memory model copy.
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    example_input = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE, device=device)

    forward_pass(model, example_input)
    before_macs, before_parameters = count_macs_and_parameters(model, example_input)

    protected_layers = detection_layers_to_protect(model)
    pruner = build_pruner(model, example_input, protected_layers)

    print(f"Device: {device}")
    print(f"Torch-Pruning: {tp.__version__}")
    print(f"Requested channel-pruning ratio: {PRUNING_RATIO:.0%}")
    print(f"Protected Detect/output layers: {len(protected_layers)}")
    print(f"Parameters before pruning: {before_parameters:,}")
    print(f"MACs before pruning: {before_macs / 1e9:.3f} GMACs")
    print(f"Approx. FLOPs before pruning: {2 * before_macs / 1e9:.3f} GFLOPs")

    applied_groups = 0
    for pruning_group in pruner.step(interactive=True):
        pruning_group.prune()
        applied_groups += 1

    print(f"Dependency-safe pruning groups applied: {applied_groups}")

    if applied_groups == 0:
        raise RuntimeError("Torch-Pruning produced no eligible pruning groups; not saving.")

    # Re-run both prediction and profiling after architecture modification.
    forward_pass(model, example_input)
    after_macs, after_parameters = count_macs_and_parameters(model, example_input)

    parameter_reduction = 1 - (after_parameters / before_parameters)
    mac_reduction = 1 - (after_macs / before_macs)

    print("Forward pass after pruning: successful")
    print(f"Parameters after pruning: {after_parameters:,}")
    print(f"Parameter reduction: {parameter_reduction:.2%}")
    print(f"MACs after pruning: {after_macs / 1e9:.3f} GMACs")
    print(f"MAC reduction: {mac_reduction:.2%}")
    print(f"Approx. FLOPs after pruning: {2 * after_macs / 1e9:.3f} GFLOPs")

    if after_parameters >= before_parameters or after_macs >= before_macs:
        raise RuntimeError("Pruning did not reduce both parameters and MACs; not saving.")

    save_checkpoint_atomically(checkpoint, model)

    # Reload the serialized artifact and verify it independently.
    saved = torch.load(PRUNED_WEIGHTS, map_location=device, weights_only=False)
    saved_model = saved["model"].float().to(device).eval()
    forward_pass(saved_model, example_input)

    print("Reloaded checkpoint forward pass: successful")
    print(f"Saved checkpoint: {PRUNED_WEIGHTS}")
    print(f"Saved size: {PRUNED_WEIGHTS.stat().st_size / (1024 ** 2):.2f} MiB")
    print(f"Baseline remains unchanged at: {BASELINE_WEIGHTS}")


if __name__ == "__main__":
    main()
