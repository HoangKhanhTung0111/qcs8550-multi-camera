# Kaggle GPU `YOLO11n` (`SiLU → ReLU`) & Full `W4A8` QAT Study — QCS8550 HTP v73

- **Device / SDK:** `Linux-5.15.170-qki-consolidate-android13-8-gc89036d1e64a-dirty-aarch64-with-glibc2.35` | `QAIRT 2.48.0.260626` (pinned `cpu5` Prime `3.19 GHz` for microbenchmarks)
- **Protocol:** `30` warmup / `200` timed iterations, `48` EPFL indoor frames vs `YOLO11n-SiLU FP32`
- **Distilled FP32 `YOLO11n-ReLU` vs `SiLU` (ONNX):** `P=0.9878` | `R=0.9701` | `IoU=0.8965` | `MAE=2.51 px`

## 1. HTP v73 Context Binary Size, Latency & Fidelity vs `YOLO11n-SiLU FP32`

| Variant | Size (MB) | Spill (MB) | Raw (ms) | E2E (ms) | P | R | Mean IoU | MAE (px) | Box SQNR (dB) | Score SQNR (dB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SiLU W8A8 (Stock NCHW) | 3.09 | 0.00 | 4.30 | 6.54 | 1.0000 | 1.0000 | 0.8868 | 2.44 | 30.7 | 18.8 |
| SiLU MPQ-Slim (Stock NCHW) | 3.13 | 0.00 | 4.48 | 6.58 | 1.0000 | 0.9880 | 0.9632 | 0.76 | 30.0 | 19.4 |
| SiLU W4A8 (Naive PTQ) | 1.90 | 0.00 | 4.37 | 6.12 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 16.7 | 0.0 |
| ReLU W8A8 (Kaggle NCHW) | 2.95 | 0.00 | 3.69 | 6.61 | 0.9759 | 0.9701 | 0.8456 | 3.63 | 25.1 | 3.7 |
| ReLU W8A8 (Kaggle NHWC) | 2.92 | 0.00 | 5.18 | 13.79 | 0.9759 | 0.9701 | 0.8456 | 3.63 | 25.1 | 3.7 |
| ReLU MPQ-Slim (Kaggle NCHW) | 3.00 | 0.00 | 3.86 | 6.58 | 0.9878 | 0.9701 | 0.8826 | 2.79 | 25.3 | 3.9 |
| ReLU W4A8 (Naive PTQ) | 1.77 | 0.00 | 3.78 | 6.12 | 0.3077 | 0.0240 | 0.6727 | 8.54 | 20.7 | -0.2 |
| ReLU W4A8 (Kaggle QAT) | 1.77 | 0.00 | 3.75 | 6.57 | 0.6468 | 0.9102 | 0.7420 | 6.05 | 24.0 | 4.1 |

## 2. Per-Op Hexagon HTP v73 Cycle Breakdown (`qnn-profile-viewer`)

| Model | Accel (µs) | No-Wait (µs) | HVX | Activation % | Conv/DWConv % | Transpose % | DFL % | Top-1 Op |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| SiLU W8A8 (Stock NCHW) | 3338.0 | 3269.0 | 4 | 37.5% | 19.4% | 15.5% | 8.7% | `images_0231` (9.9%) |
| ReLU W8A8 (Kaggle NCHW) | 2513.0 | 2449.0 | 4 | 31.6% | 0.2% | 24.8% | 11.9% | `images_0231` (15.7%) |
| ReLU W8A8 (Kaggle NHWC) | 2005.0 | 1942.0 | 4 | 35.0% | 0.3% | 11.2% | 14.9% | `/model.0/act/Relu` (10.9%) |
| ReLU W4A8 (Kaggle QAT) | 2497.0 | 2430.0 | 4 | 31.6% | 0.2% | 24.9% | 12.0% | `images_0231` (15.8%) |

## 3. End-to-End 4-Cam GStreamer MTMCT (`EPFL 6p`, `2,955` frames)

| Pipeline | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SiLU W8A8 + OSNet W8A8 (Baseline) | 43.13 | 63.55 | 29.28 | 55.60 | 78.78 | 41 | 50.5 | 201.8 |
| ReLU W8A8 + OSNet W8A8 | 30.81 | 60.93 | 15.64 | 34.31 | 67.86 | 73 | 56.4 | 225.5 |
| ReLU MPQ-Slim + OSNet W8A8 | 29.22 | 60.51 | 14.19 | 31.24 | 70.80 | 61 | 55.0 | 219.8 |
| ReLU W4A8-PTQ + OSNet W4A8-QAT | 2.97 | 3.79 | 2.37 | 4.89 | -1.47 | 17 | 77.8 | 311.1 |
| ReLU W4A8-QAT + OSNet W4A8-QAT (FULL W4A8) | 13.75 | 39.95 | 4.77 | 10.65 | -51.26 | 312 | 47.8 | 191.2 |

> **Provenance & HTP v73 Fusion Notes:**
> - **Stage 1 (`ReLU W8A8`, `ReLU MPQ-Slim`, `ReLU W4A8-PTQ`):** Trained on **Kaggle Tesla T4 (v2)** across `30,263` mounted `COCO train2017` images (`25` epochs, `l_person_logit` alignment, `500` fixed `val2017`: `P=0.847 / R=0.872 / F1=0.859 / IoU=0.860 / MAE=4.79 px / cos=0.9976`). Exported with `num_outputs` stripped and re-exported with `dynamo=False` (bit-exact `0.00e+00` diff).
> - **vs v1 RTX 4050 (`4,800` `val2017`):** Indoor `EPFL` `ReLU W8A8` Precision jumped **`0.9205 → 0.9759` (`+5.54 pp`)**, `MPQ-Slim` **`0.9253 → 0.9878`**, `DetA` **`58.06% → 60.93%`**, `MOTA` **`64.08% → 67.86%`** (`MPQ-Slim`: `69.54% → 70.80%`), and Agg FPS reached **`225.5` (`56.4` sync)**; naive `W4A8-PTQ` also lifted from `0.00%` to `P=0.3077 / R=0.0240 / Box SQNR 20.7 dB`.
> - **`ReLU W4A8 (Kaggle QAT)` row:** Still reflects v1 RTX 4050 `W4A8-QAT` weights pending **Kaggle v3** (`Stage 2A W4A8-Head8` + `Stage 2B Pure W4A8`).
> - **HTP v73 `Conv2d+ReLU` Fusion (`qnn-profile-viewer`):** HTP v73 fuses each `Conv2d+ReLU` into `/model.X/act/Relu` (`155+85` unfused `SiLU`+`Conv` ops → `78` fused ops), slashing combined Conv+Activation time **`1,901 µs → 799 µs` (`NCHW`) / `708 µs` (`NHWC`)** and total HTP execute time **`3,338 µs → 2,005 µs` (`-39.9%`, `1.67×` faster than stock `YOLO11n-SiLU`)**.
