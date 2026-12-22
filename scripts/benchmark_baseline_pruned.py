"""Reproducibly benchmark baseline and structurally pruned YOLOv5 models."""

from copy import deepcopy
import csv
from datetime import datetime
from pathlib import Path
import statistics
import sys
import time

import torch


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLOV5_DIR = PROJECT_ROOT / "yolov5"
sys.path.insert(0, str(YOLOV5_DIR))

BASELINE = (
    YOLOV5_DIR / "runs" / "train" / "Baseline_50Epoch" / "weights" / "best.pt"
)
PRUNED = (
    YOLOV5_DIR
    / "runs"
    / "train"
    / "Pruned_20pct_50Epoch"
    / "weights"
    / "best.pt"
)
OUTPUT_DIR = PROJECT_ROOT / "Outputs" / "benchmarks"
OUTPUT_CSV = OUTPUT_DIR / "baseline_vs_pruned_forward_latency.csv"

IMAGE_SIZE = 640
BATCH_SIZE = 1
WARMUP_RUNS = 30
TIMED_RUNS = 200
SEED = 42


def load_model(path: Path) -> torch.nn.Module:
    if not path.exists():
        raise FileNotFoundError(path)
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model = deepcopy(checkpoint["model"]).float().eval()
    # Match YOLOv5 inference by fusing Conv+BatchNorm where supported.
    if hasattr(model, "fuse"):
        model = model.fuse()
    return model.eval()


def percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    index = min(round((len(ordered) - 1) * fraction), len(ordered) - 1)
    return ordered[index]


def benchmark(
    name: str,
    source_model: torch.nn.Module,
    device: torch.device,
    precision: str,
) -> dict[str, object]:
    model = deepcopy(source_model).to(device).eval()
    use_fp16 = precision == "fp16"
    model = model.half() if use_fp16 else model.float()

    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    sample = torch.randn(
        BATCH_SIZE,
        3,
        IMAGE_SIZE,
        IMAGE_SIZE,
        generator=generator,
        device=device,
        dtype=torch.float16 if use_fp16 else torch.float32,
    )

    with torch.inference_mode():
        for _ in range(WARMUP_RUNS):
            model(sample)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        timings_ms: list[float] = []
        for _ in range(TIMED_RUNS):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            start = time.perf_counter()
            model(sample)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            timings_ms.append((time.perf_counter() - start) * 1000)

    mean_ms = statistics.fmean(timings_ms)
    return {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": name,
        "checkpoint": str(BASELINE if name == "baseline" else PRUNED),
        "device": str(device),
        "device_name": (
            torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else "AMD Ryzen 7 7700X"
        ),
        "precision": precision,
        "batch_size": BATCH_SIZE,
        "image_size": IMAGE_SIZE,
        "warmup_runs": WARMUP_RUNS,
        "timed_runs": TIMED_RUNS,
        "parameters": sum(p.numel() for p in model.parameters()),
        "mean_ms": mean_ms,
        "median_ms": statistics.median(timings_ms),
        "p95_ms": percentile(timings_ms, 0.95),
        "std_ms": statistics.pstdev(timings_ms),
        "fps_from_mean": 1000.0 / mean_ms,
    }


def main() -> None:
    torch.manual_seed(SEED)
    baseline = load_model(BASELINE)
    pruned = load_model(PRUNED)

    configurations = [(torch.device("cpu"), "fp32")]
    if torch.cuda.is_available():
        configurations.extend(
            [
                (torch.device("cuda:0"), "fp32"),
                (torch.device("cuda:0"), "fp16"),
            ]
        )

    rows: list[dict[str, object]] = []
    for device, precision in configurations:
        for name, model in (("baseline", baseline), ("pruned", pruned)):
            print(f"Benchmarking {name}: {device}, {precision}...")
            result = benchmark(name, model, device, precision)
            rows.append(result)
            print(
                f"  mean={result['mean_ms']:.3f} ms, "
                f"median={result['median_ms']:.3f} ms, "
                f"p95={result['p95_ms']:.3f} ms, "
                f"FPS={result['fps_from_mean']:.2f}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved benchmark CSV: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
