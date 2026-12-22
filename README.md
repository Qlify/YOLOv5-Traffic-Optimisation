# YOLOv5 Traffic Detection Optimisation

**MSc Computer Science dissertation, 2026** — Adyan Zurganov, University of Wolverhampton (delivered through STC Higher Education, Malta).

My research investigated how structured channel pruning and post-training INT8 quantization can reduce the inference cost and model size of YOLOv5s for traffic-object detection while preserving detection accuracy.

## Results at a glance

The combined model reduced OpenVINO CPU inference latency by approximately **50%** and deployment size by **82%**, with mAP@0.5 decreasing from 0.909 to 0.900 (0.9 percentage points).

| Configuration | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Latency (ms/image) | Size (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline FP32 | 0.927 | 0.838 | 0.909 | 0.628 | 42.5 | 27.36 |
| Pruned FP32 | 0.911 | 0.834 | 0.903 | 0.624 | 29.9 | 16.76 |
| Baseline INT8 | 0.914 | 0.849 | 0.907 | 0.616 | 27.0 | 7.56 |
| Pruned + INT8 | 0.913 | 0.828 | 0.900 | 0.610 | 21.3 | 4.89 |

Source: final dissertation deployment comparison table, also provided as [CSV](results/openvino_cpu_comparison.csv). All four were evaluated using OpenVINO on an AMD Ryzen 7 7700X CPU, on 1,497 held-out validation images at 640x640, batch size 1. This was a desktop CPU experiment, not a physical edge-device benchmark; GPU pruning did not produce consistent speed gains. The [separate PyTorch benchmark](results/pytorch_forward_latency.csv) measures forward-pass latency and should not be directly compared with the OpenVINO evaluation results.

![Deployment comparison chart](results/deployment_comparison.png)

## Experimental design

1. **Dataset preparation:** KITTI object detection dataset; 7,481 images split 80:20 with seed 42 (5,984 training, 1,497 validation). Retained car, pedestrian and cyclist classes and converted bounding boxes into YOLO format.
2. **Baseline:** YOLOv5s trained for 50 epochs, 640x640, batch size 8.
3. **Pruning:** Requested 20% structured channel pruning using Torch-Pruning, preserving detection-head outputs. The pruned architecture was fine-tuned for 50 epochs; the wrapper guards against rebuilding an unpruned model.
4. **Quantization:** OpenVINO FP32 exports of the baseline and recovered pruned model were quantized using NNCF static post-training INT8 quantization with 300 seeded calibration images.
5. **Evaluation:** Compared precision, recall, mAP, latency, parameters and model size, with controlled settings across variants.

## Repository contents

- [scripts/](scripts/) — annotation conversion, pruning, architecture-preserving fine-tuning, repeated-run latency benchmarking, and the two quantization scripts.
- [Dataset/KITTI_YOLO/dataset.yaml](Dataset/KITTI_YOLO/dataset.yaml) — portable dataset configuration.
- [results/](results/) — aggregate results, training CSVs, quantization metadata and validation curves/confusion matrices. No raw image data or trained weights are redistributed.

## Reproduction notes

The original experiments used Windows, Python 3.11.9, RTX 4070 (12 GB) for training, Ryzen 7 7700X for CPU evaluation, PyTorch 2.13.0 with CUDA 12.6, YOLOv5 v7.0-517, Torch-Pruning 1.6.0 (reported in dissertation), OpenVINO 2026.2.1 and NNCF 3.2.0. Exact availability varies by platform.

Clone the [upstream YOLOv5 repository](https://github.com/ultralytics/yolov5) into the project as yolov5/ and check out commit 0f56a767994788f69b06e7ad2674314391816aaa. Install its requirements along with compatible PyTorch/CUDA, Torch-Pruning, Pillow, OpenVINO and NNCF. Obtain KITTI images and labels directly from the [KITTI dataset](https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=2d), respecting its terms. Extract into Dataset/KITTI/data_object_image_2/training/image_2 and Dataset/KITTI/data_object_label_2/training/label_2.

From the project root, run python scripts/prepare_kitti.py, then train the baseline with YOLOv5 train.py using Dataset/KITTI_YOLO/dataset.yaml (50 epochs, 640 image size, batch 8, run name Baseline_50Epoch). Run python scripts/prune_yolov5.py and fine-tune using scripts/finetune_pruned_yolov5.py with the resulting checkpoint, same data and training settings, and run name Pruned_20pct_50Epoch. Export the best baseline and pruned checkpoints to OpenVINO FP32 using YOLOv5 export.py, then run each quantization script. Validate the four models on CPU using YOLOv5 val.py, and use the forward latency script for the separate CPU/GPU experiment.

The scripts are a curated research snapshot, not a turnkey deployment. They require the dataset, environment, and trained/exported checkpoints. The original dissertation PDF, institutional records, private experiment notes, raw KITTI images, weights, vendor checkout and virtual environment are intentionally excluded.

## Acknowledgements

This research builds on [Ultralytics YOLOv5](https://github.com/ultralytics/yolov5) (AGPL-3.0 at the referenced commit), [Torch-Pruning](https://github.com/VainF/Torch-Pruning), [OpenVINO](https://github.com/openvinotoolkit/openvino), [NNCF](https://github.com/openvinotoolkit/nncf), and the KITTI dataset. Their respective licenses and data terms apply; the upstream source and models are not bundled here.
