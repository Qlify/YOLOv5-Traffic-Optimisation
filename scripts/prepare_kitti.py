from pathlib import Path
import random
import shutil
from PIL import Image


# Original KITTI paths
ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "Dataset" / "KITTI" / "data_object_image_2" / "training" / "image_2"
LABEL_DIR = ROOT / "Dataset" / "KITTI" / "data_object_label_2" / "training" / "label_2"

# New YOLO dataset path
OUTPUT_DIR = ROOT / "Dataset" / "KITTI_YOLO"

# Classes used in the dissertation
CLASS_MAPPING = {
    "Car": 0,
    "Pedestrian": 1,
    "Cyclist": 2,
}

TRAIN_RATIO = 0.8
RANDOM_SEED = 42


def convert_bbox(
    xmin: float,
    ymin: float,
    xmax: float,
    ymax: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    """Convert KITTI pixel coordinates into normalized YOLO coordinates."""

    x_center = ((xmin + xmax) / 2) / image_width
    y_center = ((ymin + ymax) / 2) / image_height
    width = (xmax - xmin) / image_width
    height = (ymax - ymin) / image_height

    return x_center, y_center, width, height


def convert_label_file(
    source_label: Path,
    destination_label: Path,
    image_width: int,
    image_height: int,
) -> int:
    """Convert one KITTI annotation file into YOLO format."""

    converted_labels = []

    with source_label.open("r", encoding="utf-8") as file:
        for line in file:
            values = line.strip().split()

            if len(values) < 8:
                continue

            class_name = values[0]

            if class_name not in CLASS_MAPPING:
                continue

            xmin = float(values[4])
            ymin = float(values[5])
            xmax = float(values[6])
            ymax = float(values[7])

            x_center, y_center, width, height = convert_bbox(
                xmin,
                ymin,
                xmax,
                ymax,
                image_width,
                image_height,
            )

            class_id = CLASS_MAPPING[class_name]

            converted_labels.append(
                f"{class_id} "
                f"{x_center:.6f} "
                f"{y_center:.6f} "
                f"{width:.6f} "
                f"{height:.6f}"
            )

    destination_label.write_text(
        "\n".join(converted_labels),
        encoding="utf-8",
    )

    return len(converted_labels)


def prepare_directories() -> None:
    """Create the YOLO dataset directory structure."""

    for split in ("train", "val"):
        (OUTPUT_DIR / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_DIR / "labels" / split).mkdir(parents=True, exist_ok=True)


def main() -> None:
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f"Image directory not found: {IMAGE_DIR}")

    if not LABEL_DIR.exists():
        raise FileNotFoundError(f"Label directory not found: {LABEL_DIR}")

    prepare_directories()

    image_files = sorted(IMAGE_DIR.glob("*.png"))

    if not image_files:
        raise RuntimeError(f"No PNG images found in: {IMAGE_DIR}")

    random.seed(RANDOM_SEED)
    random.shuffle(image_files)

    split_index = int(len(image_files) * TRAIN_RATIO)

    dataset_split = {
        "train": image_files[:split_index],
        "val": image_files[split_index:],
    }

    total_objects = 0

    for split_name, split_images in dataset_split.items():
        print(f"\nPreparing {split_name}: {len(split_images)} images")

        for index, image_path in enumerate(split_images, start=1):
            source_label = LABEL_DIR / f"{image_path.stem}.txt"

            if not source_label.exists():
                print(f"Missing label: {source_label.name}")
                continue

            destination_image = OUTPUT_DIR / "images" / split_name / image_path.name
            destination_label = OUTPUT_DIR / "labels" / split_name / source_label.name

            shutil.copy2(image_path, destination_image)

            with Image.open(image_path) as image:
                image_width, image_height = image.size

            total_objects += convert_label_file(
                source_label,
                destination_label,
                image_width,
                image_height,
            )

            if index % 500 == 0:
                print(f"Processed {index}/{len(split_images)}")

    print("\nConversion complete.")
    print(f"Training images: {len(dataset_split['train'])}")
    print(f"Validation images: {len(dataset_split['val'])}")
    print(f"Converted objects: {total_objects}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()