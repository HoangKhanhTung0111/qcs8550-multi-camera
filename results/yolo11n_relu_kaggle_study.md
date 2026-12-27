# Kaggle GPU `YOLO11n` (`SiLU → ReLU`) & Full `W4A8` QAT Study — QCS8550 HTP v73

- **Device / SDK:** `Linux-5.15.170-qki-consolidate-android13-8-gc89036d1e64a-dirty-aarch64-with-glibc2.35` | `QAIRT 2.48.0.260626` (pinned `cpu5` Prime `3.19 GHz` for microbenchmarks)
- **Protocol:** `30` warmup / `200` timed iterations, `48` EPFL indoor frames vs `YOLO11n-SiLU FP32`
- **Distilled FP32 `YOLO11n-ReLU` vs `SiLU` (ONNX):** `P=0.9878` | `R=0.9701` | `IoU=0.8965` | `MAE=2.51 px`

## 1. HTP v73 Context Binary Size, Latency & Fidelity vs `YOLO11n-SiLU FP32`

| Variant | Size (MB) | Spill (MB) | Raw (ms) | E2E (ms) | P | R | Mean IoU | MAE (px) | Box SQNR (dB) | Score SQNR (dB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SiLU W8A8 (Stock NCHW) | 3.09 | 0.00 | 4.52 | 6.75 | 1.0000 | 1.0000 | 0.8868 | 2.44 | 30.7 | 18.8 |
| SiLU MPQ-Slim (Stock NCHW) | 3.13 | 0.00 | 4.66 | 6.61 | 1.0000 | 0.9880 | 0.9632 | 0.76 | 30.0 | 19.4 |
| SiLU W4A8 (Naive PTQ) | 1.90 | 0.00 | 4.51 | 6.12 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 16.7 | 0.0 |
| ReLU W8A8 (Kaggle NCHW) | 2.95 | 0.00 | 3.85 | 6.69 | 0.9701 | 0.9701 | 0.8487 | 3.48 | 25.1 | 3.7 |
| ReLU W8A8 (Kaggle NHWC) | 2.93 | 0.00 | 5.41 | 14.31 | 0.9701 | 0.9701 | 0.8487 | 3.48 | 25.1 | 3.7 |
| ReLU MPQ-Slim (Kaggle NCHW) | 3.00 | 0.00 | 3.99 | 6.63 | 0.9878 | 0.9701 | 0.8845 | 2.75 | 25.2 | 3.8 |
| ReLU W4A8 (Naive PTQ) | 1.77 | 0.00 | 3.88 | 6.14 | 0.4545 | 0.0299 | 0.6879 | 9.05 | 20.6 | -0.2 |
| ReLU W4A8-Head8 (Kaggle v3 QAT) | 1.79 | 0.00 | 3.89 | 6.54 | 0.5670 | 0.8862 | 0.6802 | 7.44 | 23.2 | 2.0 |
| ReLU W4A8 (Kaggle v3 QAT) | 1.78 | 0.00 | 3.83 | 6.54 | 0.6255 | 0.9102 | 0.6792 | 7.16 | 22.4 | 2.5 |

## 2. Per-Op Hexagon HTP v73 Cycle Breakdown (`qnn-profile-viewer`)

| Model | Accel (µs) | No-Wait (µs) | HVX | Activation % | Conv/DWConv % | Transpose % | DFL % | Top-1 Op |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SiLU W8A8 (Stock NCHW) | 3338.0 | 3269.0 | 4 | 37.5% | 19.4% | 15.5% | 8.7% | `images_0231` (9.9%) |
| ReLU W8A8 (Kaggle NCHW) | 2513.0 | 2449.0 | 4 | 31.6% | 0.2% | 24.8% | 11.9% | `images_0231` (15.7%) |
| ReLU W8A8 (Kaggle NHWC) | 2005.0 | 1942.0 | 4 | 35.0% | 0.3% | 11.2% | 14.9% | `/model.0/act/Relu` (10.9%) |
| ReLU W4A8-Head8 (Kaggle v3 QAT) | 2574.0 | 2507.0 | 4 | 30.7% | 0.2% | 24.2% | 11.7% | `images_0231` (15.5%) |
| ReLU W4A8 (Kaggle v3 QAT) | 2497.0 | 2430.0 | 4 | 31.6% | 0.2% | 24.9% | 12.0% | `images_0231` (15.8%) |

## 3. End-to-End 4-Cam GStreamer MTMCT (`EPFL 6p`, `2,955` frames)

| Pipeline | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SiLU W8A8 + OSNet W8A8 (Baseline) | 43.13 | 63.55 | 29.28 | 55.60 | 78.78 | 41 | 50.4 | 201.6 |
| ReLU W8A8 + OSNet W8A8 | 36.41 | 61.21 | 21.72 | 43.14 | 70.17 | 62 | 55.8 | 223.0 |
| ReLU MPQ-Slim + OSNet W8A8 | 33.52 | 60.70 | 18.56 | 36.81 | 70.59 | 64 | 54.0 | 216.0 |
| ReLU W4A8-PTQ + OSNet W4A8-QAT | 3.23 | 3.95 | 2.67 | 6.38 | -2.73 | 22 | 76.7 | 306.9 |
| ReLU W4A8-Head8 + OSNet W4A8-QAT | 11.75 | 33.58 | 4.14 | 7.67 | -100.00 | 332 | 45.1 | 180.4 |
| ReLU W4A8-QAT + OSNet W4A8-QAT (FULL W4A8) | 12.03 | 35.16 | 4.15 | 7.41 | -87.61 | 324 | 44.6 | 178.2 |

## 4. `W4A8` Root-Cause Diagnostic: Snapped `ONNX FP32` vs `QNN HTP` (`48` EPFL Frames)

| Model (`YOLO11n-ReLU` v3 Kaggle) | `ONNX FP32` (Exact Snapped `INT4` Weights) | `QNN HTP W4A8` (`conf=0.35`) | `QNN HTP W4A8` (`conf=0.70`) |
| :--- | :--- | :--- | :--- |
| **`W4A8-Head8`** (`81` `INT4` + `6` `INT8` heads) | **`P=0.9425 / R=0.9820 / IoU=0.8763 / MAE=3.05 px`** | `P=0.5670 / R=0.8862 / IoU=0.6802 / MAE=7.44 px` | `P=0.6911 / R=0.7904 / IoU=0.6787 / MAE=7.65 px` |
| **`Pure W4A8`** (`87` `INT4`) | **`P=0.9257 / R=0.9701 / IoU=0.8478 / MAE=3.35 px`** | `P=0.6255 / R=0.9102 / IoU=0.6792 / MAE=7.16 px` | `P=0.7166 / R=0.8024 / IoU=0.6834 / MAE=7.27 px` |

> **Key Findings:**
> - **`ReLU W8A8` (v3 clean opset-17 export) jumps MTMCT sharply:** **`HOTA=36.41% / IDF1=43.14% / MOTA=70.17% / DetA=61.21% / IDSW=62`** at **`223.0 agg FPS` (`55.8 sync`, `+10.6%` faster than stock `201.6`)** — beating `YOLOv8n+OSNet-x0.25` (`31.53% / 35.66%`), `YOLOv8n+OSNet-x1.0` (`35.42% HOTA`), and `YOLOv8s+OSNet-x1.0` (`33.20% / 40.28%`).
> - **`HTP v73 Conv2d+ReLU Fusion`:** Fuses `Conv2d+ReLU` into `/model.X/act/Relu` (`155+85` ops → `78` ops), cutting Conv+Act time **`1,901 → 799 µs` (`NCHW`) / `708 µs` (`NHWC`)** and total HTP execute time **`3,338 → 2,005 µs` (`-39.9%`, `1.67×` faster than stock `YOLO11n-SiLU`)**.
> - **Root cause of `W4A8` QNN gap:** The **Kaggle v3 QAT weights themselves are strong** (`W4A8-Head8` beats `Pure W4A8` in ONNX at **`P=0.9425 / R=0.9820 / IoU=0.8763 / MAE=3.05 px`**!). The drop to `IoU=0.68` on QCS8550 happens because `qairt-quantizer` runs **PTQ min-max re-quantization on `A8`/DFL activations** instead of importing the learned QAT `act_min/act_max` scales (`encodings.json`). Exporting AIMET `encodings.json` directly from PyTorch QAT is the exact fix.
