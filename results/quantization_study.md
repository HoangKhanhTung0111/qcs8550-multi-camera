# Qualcomm QCS8550 (HTP v73) Quantization Research Study

- **Device:** `aarch64` / QCS8550 Hexagon NPU (HTP `v73`)
- **SDK:** QAIRT `2.48.0.260626` (`qairt-converter` + `qairt-quantizer` + `qnn-context-binary-generator` + `qnn-profile-viewer`)
- **Protocol:** Single-model latencies pinned to `cpu5` (Prime `3.19 GHz`, `20` warmup + `150` timed); `48` indoor EPFL frames (`YOLO11n`) & `100` crops + `15/30` isolated ByteTrack pairs (`OSNet-x1.0`).
- **Timestamp (UTC):** `2026-12-26T17:01:43.981565+00:00`

## 1. YOLO11n Split-Head (`640×640`) — PTQ Calibration & Granularity Ablation (`W8A8`)

| Variant | Status | Size | Spill | Raw (ms) | E2E (ms) | P / R / IoU vs FP32 | Box MAE (px) | Box SQNR (dB) | Score SQNR (dB) |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| **W8A8 Per-Tensor (min-max)** | `ok` | 3.08 MB | 0.00 MB | 4.47 | 3.73 | 0.9940 / 0.9880 / **0.8736** | **2.68** | 23.7 | 12.5 |
| **W8A8 Per-Channel (min-max)** | `ok` | 3.09 MB | 0.00 MB | 4.50 | 3.72 | 1.0000 / 1.0000 / **0.8868** | **2.44** | 30.7 | 18.8 |
| **W8A8 Per-Channel (sqnr)** | `ok` | 3.08 MB | 0.00 MB | 4.57 | 3.76 | 1.0000 / 0.9880 / **0.8855** | **2.56** | 30.4 | 17.5 |
| **W8A8 Per-Channel (mse)** | `ok` | 3.09 MB | 0.00 MB | 4.38 | 3.74 | 1.0000 / 0.9880 / **0.8772** | **2.66** | 31.7 | 12.4 |
| **W8A8 Per-Channel (pct 99.9%)** | `ok` | 3.09 MB | 0.00 MB | 4.51 | 3.68 | 0.0000 / 0.0000 / **0.0000** | **0.00** | 29.7 | 0.1 |
| **W8A8 Per-Channel (entropy)** | `ok` | 3.09 MB | 0.00 MB | 4.50 | 3.74 | 1.0000 / 0.9880 / **0.8878** | **2.40** | 31.4 | 15.5 |

## 2. OSNet-x1.0 (`256×128`) — PTQ Calibration & Granularity Ablation (`W8A8`)

| Variant | Status | Size | Spill | Raw (ms) | Mean Cos vs FP32 | Min Cos | Emb SQNR (dB) | Margin | ROC-AUC |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **W8A8 Per-Tensor (min-max)** | `ok` | 2.67 MB | 0.00 MB | 0.91 | **0.9666** | 0.8599 | **11.8** | +0.3427 | **0.9644** |
| **W8A8 Per-Channel (min-max)** | `ok` | 2.67 MB | 0.00 MB | 0.92 | **0.9850** | 0.9045 | **15.2** | +0.3368 | **0.9800** |
| **W8A8 Per-Channel (sqnr)** | `ok` | 2.67 MB | 0.00 MB | 0.91 | **0.9844** | 0.9091 | **15.1** | +0.3356 | **0.9667** |
| **W8A8 Per-Channel (mse)** | `ok` | 2.67 MB | 0.00 MB | 0.86 | **0.6510** | 0.5512 | **1.6** | +0.1684 | **0.9511** |
| **W8A8 Per-Channel (pct 99.9%)** | `ok` | 2.66 MB | 0.00 MB | 0.90 | **0.9371** | 0.8897 | **9.0** | +0.2881 | **0.9333** |

## 3. Precision Pareto Frontier (`FP16` vs `W8A16` vs Selective `MPQ W8A8+A16` vs `W8A8` vs `W4A8`)

| Model & Precision | Status | Size | Spill | Raw (ms) | E2E (ms) | P / R / IoU (or Cos / AUC) | MAE / SQNR |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |
| **YOLO11n FP16** | `ok` | 6.60 MB | 19.49 MB | **7.94** | **9.18** | 1.0000 / 1.0000 / **0.9938** | 0.15 px / 45.3 dB |
| **YOLO11n W8A16 (per-ch)** | `ok` | 3.28 MB | 2.73 MB | **8.53** | **8.73** | 1.0000 / 0.9940 / **0.9701** | 0.54 px / 35.0 dB |
| **YOLO11n MPQ (W8A8+A16 DFL)** | `ok` | 3.13 MB | 0.00 MB | **4.82** | **4.02** | 1.0000 / 0.9880 / **0.9659** | 0.68 px / 30.1 dB |
| **YOLO11n W8A8 (per-ch min-max)** | `ok` | 3.09 MB | 0.00 MB | **4.50** | **3.72** | 1.0000 / 1.0000 / **0.8868** | 2.44 px / 30.7 dB |
| **YOLO11n W4A8 (per-ch)** | `ok` | 1.90 MB | 0.00 MB | **4.49** | **3.65** | 0.0000 / 0.0000 / **0.0000** | 0.00 px / 16.7 dB |
| **OSNet-x1.0 FP16** | `ok` | 4.77 MB | 0.00 MB | **1.89** | — | Cos 0.9980 / AUC 0.9689 | Margin +0.3327 / 24.1 dB |
| **OSNet-x1.0 W8A8 (per-ch min-max)** | `ok` | 2.67 MB | 0.00 MB | **0.92** | — | Cos 0.9850 / AUC 0.9800 | Margin +0.3368 / 15.2 dB |
| **OSNet-x1.0 W4A8 (per-ch)** | `ok` | 1.85 MB | 0.00 MB | **0.85** | — | Cos 0.5650 / AUC 0.9911 | Margin +0.1853 / 0.6 dB |

## 4. End-to-End 4-Cam MTMCT Error Propagation (`EPFL 6p`, `2,955` sync frames, GStreamer)

| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n FP16 + OSNet-x1.0 W8A8** | **44.74** | 62.82 | 31.87 | **58.58** | 80.67 | 35 | 21.5 | **86.1** |
| **YOLO11n MPQ (W8A8+A16 DFL) + OSNet-x1.0 W8A8** | **40.74** | 63.12 | 26.32 | **46.08** | 80.25 | 40 | 42.7 | **170.9** |
| **YOLO11n W8A8 (per-ch min-max) + OSNet-x1.0 W8A8** | **43.13** | 63.55 | 29.28 | **55.60** | 78.78 | 41 | 43.9 | **175.6** |
| **YOLO11n W8A8 (per-ch sqnr) + OSNet-x1.0 W8A8** | **37.78** | 63.80 | 22.43 | **43.11** | 81.09 | 28 | 43.4 | **173.8** |

## 5. Per-Op Hexagon HTP v73 Hardware Profiling (`qnn-net-run --profiling_level detailed`)

| Model | Accel Time (`µs`) | No-Wait (`µs`) | Total Sub-Event Cycles | HVX Threads | `NCHW→NHWC` Input | `C2PSA` (`model.10`) | `DFL` Box Decode |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`yolov8n_int8_w8a8`** | **2794** | 2728 | 7,773,888 | 4 | **11.2%** | 0.5% | 8.3% |
| **`yolo11n_int8_w8a8`** | **3403** | 3325 | 8,937,542 | 4 | **9.8%** | 9.3% | 8.6% |
| **`y11_mpq_dfl16`** | **3885** | 3805 | 10,429,746 | 4 | **8.4%** | 7.7% | 22.1% |
| **`osnet_x1_0_int8`** | **719** | 668 | 1,077,525 | 4 | **5.2%** | 0.0% | 0.0% |

### `yolov8n_int8_w8a8` Breakdown by Op Category

| Category | Op Count | HTP Cycles | Share (%) |
| :--- | ---: | ---: | ---: |
| `Activation (SiLU/ReLU/Sigmoid)` | 115 | 2,978,988 | **38.3%** |
| `Conv / DWConv` | 64 | 1,678,005 | **21.6%** |
| `Transpose / Layout` | 4 | 1,323,189 | **17.0%** |
| `DataMove (Split/Slice/Concat/Reshape)` | 35 | 976,938 | **12.6%** |
| `Attention / Softmax / MatMul` | 1 | 443,094 | **5.7%** |
| `ElementWise (Add/Mul/Sub/Div)` | 12 | 189,355 | **2.4%** |
| `Resize (Upsample)` | 2 | 108,927 | **1.4%** |
| `Pooling` | 3 | 56,577 | **0.7%** |
| `Graph I/O` | 2 | 18,815 | **0.2%** |

*Top 3 slowest ops:* `images_0231` (11.2%), `/model.0/conv/Conv` (8.8%), `/model.0/act/Mul` (6.1%)

### `yolo11n_int8_w8a8` Breakdown by Op Category

| Category | Op Count | HTP Cycles | Share (%) |
| :--- | ---: | ---: | ---: |
| `Activation (SiLU/ReLU/Sigmoid)` | 155 | 3,349,191 | **37.5%** |
| `Conv / DWConv` | 85 | 1,736,631 | **19.4%** |
| `Transpose / Layout` | 9 | 1,371,225 | **15.3%** |
| `Attention / Softmax / MatMul` | 13 | 1,140,518 | **12.8%** |
| `DataMove (Split/Slice/Concat/Reshape)` | 40 | 959,956 | **10.7%** |
| `ElementWise (Add/Mul/Sub/Div)` | 19 | 185,875 | **2.1%** |
| `Resize (Upsample)` | 2 | 115,800 | **1.3%** |
| `Pooling` | 3 | 60,926 | **0.7%** |
| `Graph I/O` | 2 | 17,420 | **0.2%** |

*Top 3 slowest ops:* `images_0231` (9.8%), `/model.0/conv/Conv` (7.7%), `/model.0/act/Mul` (5.4%)

### `y11_mpq_dfl16` Breakdown by Op Category

| Category | Op Count | HTP Cycles | Share (%) |
| :--- | ---: | ---: | ---: |
| `Activation (SiLU/ReLU/Sigmoid)` | 155 | 3,324,295 | **31.9%** |
| `Conv / DWConv` | 85 | 1,958,843 | **18.8%** |
| `Attention / Softmax / MatMul` | 13 | 1,951,539 | **18.7%** |
| `Transpose / Layout` | 10 | 1,534,707 | **14.7%** |
| `DataMove (Split/Slice/Concat/Reshape)` | 40 | 971,730 | **9.3%** |
| `ElementWise (Add/Mul/Sub/Div)` | 19 | 483,120 | **4.6%** |
| `Resize (Upsample)` | 2 | 113,622 | **1.1%** |
| `Pooling` | 3 | 58,759 | **0.6%** |
| `Graph I/O` | 2 | 33,131 | **0.3%** |

*Top 3 slowest ops:* `/model.23/dfl/Softmax` (12.7%), `images_0231` (8.4%), `/model.0/conv/Conv` (6.7%)

### `osnet_x1_0_int8` Breakdown by Op Category

| Category | Op Count | HTP Cycles | Share (%) |
| :--- | ---: | ---: | ---: |
| `Conv / DWConv` | 385 | 952,012 | **88.3%** |
| `Pooling` | 2 | 61,615 | **5.7%** |
| `Transpose / Layout` | 2 | 55,487 | **5.2%** |
| `Other` | 2 | 3,147 | **0.3%** |
| `Activation (SiLU/ReLU/Sigmoid)` | 1 | 2,881 | **0.3%** |
| `Graph I/O` | 2 | 2,383 | **0.2%** |

*Top 3 slowest ops:* `/conv1/relu/Relu` (10.9%), `image_0231` (5.2%), `/maxpool/MaxPool` (5.1%)

## 6. Silicon-Level Optimizations: Native `NHWC` Input & Surgical `MPQ-Slim`

### 6.1 Single-Model Before → After (Pinned `cpu5` Prime `3.19 GHz`, `30` warmup + `200` timed)

| Model Variant | Size | Spill | `NHWC` | Raw (ms) | E2E (ms) | P / R / IoU vs FP32 | Box MAE | Box SQNR |
| :--- | ---: | ---: | :---: | ---: | ---: | :--- | ---: | ---: |
| **YOLOv8n W8A8 (NCHW, before)** | 3.59 MB | 0.00 MB | NO | **4.01** | **3.42** | 0.9939 / 0.9879 / **0.8778** | **2.53 px** | 30.6 dB |
| **YOLOv8n W8A8 (NHWC, after)** | 3.56 MB | 0.00 MB | YES | **5.85** | **4.70** | 0.9939 / 0.9879 / **0.8778** | **2.53 px** | 30.6 dB |
| **YOLO11n W8A8 (NCHW, before)** | 3.09 MB | 0.00 MB | NO | **4.42** | **3.73** | 1.0000 / 1.0000 / **0.8868** | **2.44 px** | 30.7 dB |
| **YOLO11n W8A8 (NHWC, after)** | 3.06 MB | 0.00 MB | YES | **7.25** | **4.91** | 1.0000 / 1.0000 / **0.8868** | **2.44 px** | 30.7 dB |
| **YOLO11n MPQ-Full (NCHW, before)** | 3.13 MB | 0.00 MB | NO | **4.82** | **4.00** | 1.0000 / 0.9880 / **0.9659** | **0.68 px** | 30.1 dB |
| **YOLO11n MPQ-Slim (NCHW)** | 3.13 MB | 0.00 MB | NO | **4.68** | **3.89** | 1.0000 / 0.9880 / **0.9632** | **0.76 px** | 30.0 dB |
| **YOLO11n MPQ-Slim (NHWC, after)** | 3.10 MB | 0.00 MB | YES | **7.77** | **4.89** | 1.0000 / 0.9880 / **0.9632** | **0.76 px** | 30.0 dB |

| ReID Variant | Size | Spill | Raw (ms) | Mean Cos | Emb SQNR | Margin | AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **OSNet-x1.0 W8A8 (NCHW, before)** | 2.67 MB | 0.00 MB | **0.90** | 0.9850 | 15.2 dB | +0.3368 | 0.9800 |
| **OSNet-x1.0 W8A8 (NHWC, after)** | 2.67 MB | 0.00 MB | **1.36** | 0.9850 | 15.2 dB | +0.3368 | 0.9800 |

### 6.2 Per-Op HTP v73 Cycle Verification (Confirming `images_0231` & `dfl/Softmax` Elimination)

| Model | Accel Time (`µs`) | No-Wait (`µs`) | Total Cycles | `NCHW→NHWC` Input | `DFL` Box Decode | Top-1 Slowest Op |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **`yolov8n_w8a8_nhwc`** | **2303** | 2239 | 6,735,131 | **0.0%** | **9.6%** | `/model.0/conv/Conv` (7.4%) |
| **`yolo11n_w8a8_nhwc`** | **2898** | 2832 | 7,793,245 | **0.0%** | **9.9%** | `/model.0/conv/Conv` (6.4%) |
| **`yolo11n_mpq_slim_nchw`** | **3622** | 3525 | 9,596,256 | **9.1%** | **14.9%** | `images_0231` (9.1%) |
| **`yolo11n_mpq_slim_nhwc`** | **3091** | 3020 | 8,415,503 | **0.0%** | **16.6%** | `/model.0/conv/Conv` (6.0%) |
| **`osnet_x1_0_w8a8_nhwc`** | **653** | 592 | 1,074,139 | **0.0%** | **0.0%** | `/conv1/relu/Relu` (14.1%) |

### 6.3 End-to-End 4-Camera GStreamer MTMCT (`EPFL 6p`, `2,955` frames)

| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLOv8n W8A8 NHWC + OSNet-x1.0 W8A8 NHWC** | **35.42** | 60.24 | 20.92 | **44.82** | 75.42 | 49 | 38.0 | **152.1** |
| **YOLO11n W8A8 NHWC + OSNet-x1.0 W8A8 NHWC** | **43.13** | 63.55 | 29.28 | **55.60** | 78.78 | 41 | 35.5 | **142.2** |
| **YOLO11n MPQ-Slim NHWC + OSNet-x1.0 W8A8 NHWC** | **38.10** | 63.43 | 22.94 | **43.71** | 80.25 | 41 | 34.5 | **138.2** |
