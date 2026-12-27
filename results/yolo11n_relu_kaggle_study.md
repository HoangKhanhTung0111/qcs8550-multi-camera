# Kaggle GPU `YOLO11n` (`SiLU → ReLU`) & Full `W4A8` QAT Study — QCS8550 HTP v73

- **Device / SDK:** `Linux-5.15.170-qki-consolidate-android13-8-gc89036d1e64a-dirty-aarch64-with-glibc2.35` | `QAIRT 2.48.0.260626` (pinned `cpu5` Prime `3.19 GHz` for microbenchmarks)
- **Protocol:** `30` warmup / `200` timed iterations, `48` EPFL indoor frames vs `YOLO11n-SiLU FP32`
- **Distilled FP32 `YOLO11n-ReLU` vs `SiLU` (ONNX):** `P=0.9314` | `R=0.9760` | `IoU=0.9284` | `MAE=1.55 px`

## 1. HTP v73 Context Binary Size, Latency & Fidelity vs `YOLO11n-SiLU FP32`

| Variant | Size (MB) | Spill (MB) | Raw (ms) | E2E (ms) | P | R | Mean IoU | MAE (px) | Box SQNR (dB) | Score SQNR (dB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SiLU W8A8 (Stock NCHW) | 3.09 | 0.00 | 4.35 | 6.57 | 1.0000 | 1.0000 | 0.8868 | 2.44 | 30.7 | 18.8 |
| SiLU MPQ-Slim (Stock NCHW) | 3.13 | 0.00 | 4.46 | 6.64 | 1.0000 | 0.9880 | 0.9632 | 0.76 | 30.0 | 19.4 |
| SiLU W4A8 (Naive PTQ) | 1.90 | 0.00 | 4.33 | 6.08 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 16.7 | 0.0 |
| ReLU W8A8 (Kaggle NCHW) | 2.95 | 0.00 | 3.57 | 6.54 | 0.9205 | 0.9701 | 0.8703 | 2.94 | 24.8 | 5.3 |
| ReLU W8A8 (Kaggle NHWC) | 2.92 | 0.00 | 5.15 | 14.15 | 0.9205 | 0.9701 | 0.8703 | 2.94 | 24.8 | 5.3 |
| ReLU MPQ-Slim (Kaggle NCHW) | 3.00 | 0.00 | 3.94 | 6.57 | 0.9253 | 0.9641 | 0.9205 | 1.77 | 24.9 | 5.3 |
| ReLU W4A8 (Naive PTQ) | 1.77 | 0.00 | 3.53 | 6.09 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 18.5 | -0.1 |
| ReLU W4A8 (Kaggle QAT) | 1.77 | 0.00 | 3.74 | 6.57 | 0.6468 | 0.9102 | 0.7420 | 6.05 | 24.0 | 4.1 |

## 2. Per-Op Hexagon HTP v73 Cycle Breakdown (`qnn-profile-viewer`)

| Model | Accel (µs) | No-Wait (µs) | HVX | Activation % | Conv/DWConv % | Transpose % | DFL % | Top-1 Op |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SiLU W8A8 (Stock NCHW) | 3338.0 | 3269.0 | 4 | 37.5% | 19.4% | 15.5% | 8.7% | `images_0231` (9.9%) |
| ReLU W8A8 (Kaggle NCHW) | 2513.0 | 2449.0 | 4 | 31.6% | 0.2% | 24.8% | 11.9% | `images_0231` (15.7%) |
| ReLU W8A8 (Kaggle NHWC) | 2005.0 | 1942.0 | 4 | 35.0% | 0.3% | 11.2% | 14.9% | `/model.0/act/Relu` (10.9%) |
| ReLU W4A8 (Kaggle QAT) | 2497.0 | 2430.0 | 4 | 31.6% | 0.2% | 24.9% | 12.0% | `images_0231` (15.8%) |

> **HTP v73 Fusion Note (`qnn-profile-viewer`):** When `SiLU` is replaced by `ReLU`, Hexagon HTP v73 **fuses each `Conv2d + ReLU` into a single kernel named `/model.X/act/Relu`** — that is why `Conv / DWConv` drops from `19.4% → 0.2%` while op count halves (`155` unfused `SiLU` + `85` `Conv` → `78` fused `Conv+ReLU` + `1` `Sigmoid`). Combined Conv+Activation compute time drops **`1,901 µs` (`SiLU`) → `799 µs` (`ReLU NCHW`, `-58.0%`) → `708 µs` (`ReLU NHWC`, `-62.8%`)**, cutting total HTP execute time **`3,338 µs → 2,005 µs` (`-39.9%`, `1.67×` faster than stock `YOLO11n-SiLU`)**. Note: executed using [kaggle/yolo11n_relu6_w4a8/train_yolo11n_relu6_w4a8.py](../kaggle/yolo11n_relu6_w4a8/train_yolo11n_relu6_w4a8.py) on local **RTX 4050** because the pushed Kaggle kernel stayed `QUEUED` ~45 min before turning `RUNNING`.

## 3. End-to-End 4-Cam GStreamer MTMCT (`EPFL 6p`, `2,955` frames)

| Pipeline | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SiLU W8A8 + OSNet W8A8 (Baseline) | 43.13 | 63.55 | 29.28 | 55.60 | 78.78 | 41 | 50.6 | 202.2 |
| ReLU W8A8 + OSNet W8A8 | 31.52 | 58.06 | 17.17 | 35.84 | 64.08 | 71 | 55.4 | 221.8 |
| ReLU MPQ-Slim + OSNet W8A8 | 28.92 | 58.59 | 14.34 | 31.56 | 69.54 | 52 | 54.3 | 217.1 |
| ReLU W4A8-PTQ + OSNet W4A8-QAT | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0 | 83.0 | 331.9 |
| ReLU W4A8-QAT + OSNet W4A8-QAT (FULL W4A8) | 13.75 | 39.95 | 4.77 | 10.65 | -51.26 | 312 | 47.9 | 191.5 |
