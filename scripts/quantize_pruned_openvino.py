"""Post-training INT8 quantization of the fine-tuned pruned YOLOv5 model."""

import json
from pathlib import Path
import random
import shutil
import sys

import cv2
import nncf
import numpy as np
import openvino as ov


PROJECT_ROOT = Path(__file__).resolve().parents[1]
YOLOV5_DIR = PROJECT_ROOT / "yolov5"
sys.path.insert(0, str(YOLOV5_DIR))

from utils.augmentations import letterbox  # noqa: E402


FP32_MODEL_DIR = (
    YOLOV5_DIR
    / "runs"
    / "train"
    / "Pruned_20pct_50Epoch"
    / "weights"
    / "best_openvino_model"
)
FP32_XML = FP32_MODEL_DIR / "best.xml"
FP32_YAML = FP32_MODEL_DIR / "best.yaml"
CALIBRATION_IMAGES = (
    PROJECT_ROOT / "Dataset" / "KITTI_YOLO" / "images" / "train"
)
OUTPUT_DIR = (
    PROJECT_ROOT
    / "Outputs"
    / "quantization"
    / "pruned_20pct_int8_openvino_model"
)
OUTPUT_XML = OUTPUT_DIR / "yolov5s_kitti_pruned_20pct_int8.xml"
OUTPUT_YAML = OUTPUT_DIR / "yolov5s_kitti_pruned_20pct_int8.yaml"
METADATA_JSON = OUTPUT_DIR / "quantization_metadata.json"

IMAGE_SIZE = 640
CALIBRATION_SAMPLES = 300
RANDOM_SEED = 42


def preprocess(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path))
    if image is None:
        raise RuntimeError(f"Unable to read calibration image: {image_path}")
    image = letterbox(
        image,
        new_shape=(IMAGE_SIZE, IMAGE_SIZE),
        auto=False,
        stride=32,
    )[0]
    image = image[:, :, ::-1].transpose(2, 0, 1)
    image = np.ascontiguousarray(image, dtype=np.float32) / 255.0
    return image[None, ...]


def main() -> None:
    if not FP32_XML.exists():
        raise FileNotFoundError(f"Pruned FP32 OpenVINO model not found: {FP32_XML}")
    if not FP32_YAML.exists():
        raise FileNotFoundError(f"OpenVINO class metadata not found: {FP32_YAML}")

    image_paths = sorted(CALIBRATION_IMAGES.glob("*.png"))
    if len(image_paths) < CALIBRATION_SAMPLES:
        raise RuntimeError("Insufficient calibration images.")

    selected = random.Random(RANDOM_SEED).sample(
        image_paths, CALIBRATION_SAMPLES
    )
    core = ov.Core()
    model = core.read_model(FP32_XML)
    input_name = model.input(0).get_any_name()

    calibration_dataset = nncf.Dataset(
        selected,
        lambda path: {input_name: preprocess(path)},
    )
    quantized_model = nncf.quantize(
        model,
        calibration_dataset,
        subset_size=CALIBRATION_SAMPLES,
        preset=nncf.QuantizationPreset.PERFORMANCE,
    )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ov.save_model(quantized_model, OUTPUT_XML, compress_to_fp16=False)
    shutil.copy2(FP32_YAML, OUTPUT_YAML)

    reloaded = core.read_model(OUTPUT_XML)
    compiled = core.compile_model(reloaded, "CPU")
    result = compiled({compiled.input(0): preprocess(selected[0])})
    output = next(iter(result.values()))

    model_files = [
        OUTPUT_XML,
        OUTPUT_XML.with_suffix(".bin"),
        OUTPUT_YAML,
    ]
    total_bytes = sum(path.stat().st_size for path in model_files)
    metadata = {
        "configuration": "20% structured pruning plus INT8 quantization",
        "method": "NNCF post-training static quantization",
        "preset": "PERFORMANCE",
        "source_model": str(FP32_XML),
        "output_model": str(OUTPUT_XML),
        "calibration_samples": CALIBRATION_SAMPLES,
        "random_seed": RANDOM_SEED,
        "image_size": IMAGE_SIZE,
        "openvino_version": ov.__version__,
        "nncf_version": nncf.__version__,
        "output_shape": list(output.shape),
        "artifact_size_mib": total_bytes / (1024 ** 2),
        "calibration_files": [path.name for path in selected],
    }
    METADATA_JSON.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("Combined pruning + INT8 quantization completed successfully.")
    print(f"Calibration samples: {CALIBRATION_SAMPLES}")
    print(f"Random seed: {RANDOM_SEED}")
    print(f"Verified output shape: {tuple(output.shape)}")
    print(f"Combined model directory: {OUTPUT_DIR}")
    print(f"Combined model files total: {total_bytes / (1024 ** 2):.2f} MiB")
    print(f"Metadata: {METADATA_JSON}")


if __name__ == "__main__":
    main()
