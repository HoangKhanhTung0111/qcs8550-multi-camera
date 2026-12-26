# Model Selection Ablation — QCS8550 Hexagon NPU (HTP v73, W8A8)

- **Device:** `aarch64` / `Linux-5.15.170-qki-consolidate-android13-8-gc89036d1e64a-dirty-aarch64-with-glibc2.35`
- **SDK / Runtime:** QAIRT `2.48.0.260626` (HTP `v73`)
- **Protocol:** `20` warmup + `150` timed iterations (`HTP BURST`, `qnn_runner_infer_u8` for Split-Head detectors)
- **Eval Data:** `48` indoor frames (`EPFL 6p`), `15` same-person + `30` diff-person isolated crop pairs
- **Timestamp (UTC):** `2026-12-26T15:16:49.194030+00:00`

## 1. Detector Ablation — Split-Head `W8A8` (`640×640`)

| Model | Status | Size (MB) | VTCM Spill | Raw Mean (ms) | E2E Mean (ms) | E2E FPS | Est. 4-Cam Sync FPS | P vs YOLOv8s FP32 | R vs YOLOv8s FP32 | IoU vs YOLOv8s FP32 | P/R/IoU vs YOLOv8n FP32 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **YOLOv8n (Split W8A8)** | `ok` | 3.59 | 0.00 MB | 3.92 | 3.40 | 294.5 | **54.4** | 0.9756 | 0.9357 | 0.8646 | 0.994 / 0.988 / 0.878 |
| **YOLO11n (Split W8A8)** | `ok` | 3.09 | 0.00 MB | 4.34 | 3.78 | 264.7 | **50.2** | 0.9820 | 0.9591 | 0.8681 | 0.970 / 0.982 / 0.868 |
| **YOLOv8s (Split W8A8)** | `ok` | 11.15 | 0.00 MB | 4.81 | 4.10 | 243.7 | **47.1** | 0.9942 | 0.9942 | 0.8934 | 0.942 / 0.976 / 0.875 |

> Note: `est_4cam_sync_fps = 1000 / (4 * e2e_mean_ms + 4.8)` (4.8 ms covers GStreamer decode + ByteTrack + adaptive ReID + Homography association measured on QCS8550).

## 2. ReID Backbone Ablation — `W8A8` (`256×128`, 512-d L2-norm)

| Model (Pretrain) | Status | Size (MB) | VTCM Spill | Raw Mean (ms) | E2E Mean (ms) | E2E FPS | Same-Person Cos | Diff-Person Cos | Margin | ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OSNet-x0.25 (MSMT17, W8A8)** | `ok` | 0.59 | 0.00 MB | 0.69 | 1.75 | 570.3 | 0.8130 | 0.5584 | **+0.2546** | **0.9667** |
| **OSNet-x1.0 (Market-1501, W8A8)** | `ok` | 2.67 | 0.00 MB | 0.83 | 2.17 | 462.0 | 0.8481 | 0.5159 | **+0.3322** | **0.9689** |
| **ResNet18 (ImageNet-1K, W8A8)** | `ok` | 10.77 | 0.00 MB | 0.71 | 1.58 | 632.6 | 0.8427 | 0.7375 | **+0.1052** | **0.8978** |

## 3. End-to-End 4-Camera MTMCT Impact (`EPFL 6p`, `2,955` sync frames, GStreamer + Homography)

| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Pred IDs (GT=6) | Sync FPS | Agg FPS | ReID ms/step | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLOv8n W8A8 + OSNet-x0.25 W8A8 (MSMT17)** | **31.53** | 60.24 | 16.58 | **35.66** | 75.42 | 49 | 22 | 48.7 | 194.9 | 1.18 | 438.1 |
| **YOLOv8n W8A8 + OSNet-x1.0 W8A8 (Market-1501)** | **35.42** | 60.24 | 20.92 | **44.82** | 75.42 | 49 | 28 | 47.4 | 189.7 | 1.34 | 499.1 |
| **YOLOv8n W8A8 + ResNet18 W8A8 (ImageNet-1K)** | **33.08** | 60.24 | 18.25 | **39.44** | 74.37 | 54 | 20 | 47.8 | 191.4 | 1.25 | 531.7 |
| **YOLO11n W8A8 + OSNet-x1.0 W8A8 (Market-1501)** | **43.13** | 63.55 | 29.28 | **55.60** | 78.78 | 41 | 29 | 45.0 | 180.2 | 1.33 | 210.6 |
| **YOLOv8s W8A8 + OSNet-x1.0 W8A8 (Market-1501)** | **33.20** | 60.62 | 18.24 | **40.28** | 77.52 | 42 | 27 | 41.2 | 165.0 | 1.37 | 275.2 |

> **Scheduler Note:** Single-model microbenchmarks are pinned to `cpu5` (Prime 3.19 GHz) to eliminate `walt` governor migration to LITTLE cores (`557 MHz`). Full 4-camera GStreamer MTMCT runs use default OS scheduling across all 6 cores.
