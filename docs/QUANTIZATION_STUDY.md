# Quantization Research Study — Qualcomm QCS8550 Hexagon HTP v73 (`QAIRT 2.48`)

A hardware-in-the-loop quantization study on the **Qualcomm QCS8550 (`HTP v73`, `QAIRT 2.48.0.260626`)** investigating **Split-Head dual-scale `W8A8`**, **PTQ calibration & granularity**, **selective mixed-precision (`W8A8 + A16 DFL`)**, **extreme `W4A8` failure modes**, **downstream MTMCT error propagation**, and **silicon-level per-op HTP cycle profiling**.

Raw data & reproducible runner: [results/quantization_study.md](../results/quantization_study.md) | [results/quantization_study.json](../results/quantization_study.json) | [scripts/run_quantization_study.py](../scripts/run_quantization_study.py).

---

## Executive Findings (Headline Numbers on QCS8550)

1. **Selective Mixed-Precision (`YOLO11n W8A8 + 14× INT16 DFL overrides`) recovers 73.8% of the `FP16 → W8A8` Box IoU gap for `+0.04 MB` and `+0.30 ms`:**
   - Box IoU vs FP32 jumps **`0.8868 → 0.9659` (`+0.0791`)**, Box MAE drops **`2.44 px → 0.68 px` (`3.59×` tighter)**, **`0.00 MB` VTCM spill** (vs `19.49 MB` `FP16`, `2.73 MB` `W8A16`), running **`2.28×` faster than `FP16`** (`4.02 ms` vs `9.18 ms` E2E; **`170.9 agg FPS`** end-to-end across 4 GStreamer cameras).
2. **Calibration Failure Modes Are Task-Specific (Not One-Size-Fits-All):**
   - `YOLO11n` **`Percentile 99.9%` collapses completely (`P=0.00 / R=0.00`, `Score SQNR = 0.1 dB`)** because rare high-confidence person cells occupy `< 0.1%` of the `80 × 8,400 = 672,000`-element score tensor — clipping real detections to `0`.
   - `OSNet-x1.0` **`MSE` calibration collapses (`cos = 0.6510`, `SQNR = 1.6 dB`)**, while **`Per-Channel Min-Max`** preserves **`cos = 0.9850` / `SQNR = 15.2 dB` / `AUC = 0.9800`** (`+3.4 dB` SQNR over Per-Tensor).
3. **Why `YOLO11n` (`3.29G MACs`) Is `21.8%` Slower Than `YOLOv8n` (`4.3G MACs`) on HTP v73 (Exact Cycle Counters):**
   - `Conv/DWConv` takes only **`19.4–21.6%`** of HTP cycles (`HMX` saturates convolutions efficiently).
   - **`SiLU` activations (`Sigmoid + Mul`)** consume **`37.5–38.3%`** on `HVX` (`155` ops in `YOLO11n` vs `115` in `YOLOv8n`).
   - **`C2PSA` (`model.10`) Attention/Softmax/MatMul** rises from **`0.5%` → `9.33%`**, and **`images_0231` (`NCHW → NHWC` input transpose)** alone burns **`9.8–11.2%` of the entire graph**.
   - By contrast, **`OSNet-x1.0`** uses pure `ReLU` fused into `Conv/DWConv` (**`88.3%` HMX Conv**, **`0.3%` activation cycles**), executing in just **`719 µs`** (`1,391 NPU FPS`).

---

## 1. PTQ Calibration & Granularity Ablation (`W8A8`, Pinned `cpu5` Prime `3.19 GHz`)

### 1.1 `YOLO11n` Split-Head (`640×640`, `48` indoor EPFL frames vs FP32)

| Variant | Size | Spill | E2E (ms) | P / R / Mean IoU | Box MAE | Box SQNR | Score SQNR |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | ---: |
| `W8A8` Per-Tensor (`min-max`) | 3.08 MB | 0.00 MB | 3.73 | 0.9940 / 0.9880 / 0.8736 | 2.68 px | 23.7 dB | 12.5 dB |
| **`W8A8` Per-Channel (`min-max`)** | **3.09 MB** | **0.00 MB** | **3.72** | **1.0000 / 1.0000 / 0.8868** | **2.44 px** | 30.7 dB | **18.8 dB** |
| `W8A8` Per-Channel (`sqnr`) | 3.08 MB | 0.00 MB | 3.76 | 1.0000 / 0.9880 / 0.8855 | 2.56 px | 30.4 dB | 17.5 dB |
| `W8A8` Per-Channel (`mse`) | 3.09 MB | 0.00 MB | 3.74 | 1.0000 / 0.9880 / 0.8772 | 2.66 px | **31.7 dB** | 12.4 dB |
| `W8A8` Per-Channel (`pct 99.9%`) | 3.09 MB | 0.00 MB | 3.68 | **0.0000 / 0.0000 / 0.0000** | — | 29.7 dB | **0.1 dB** |
| **`W8A8` Per-Channel (`entropy`)** | **3.09 MB** | **0.00 MB** | **3.74** | **1.0000 / 0.9880 / 0.8878** | **2.40 px** | 31.4 dB | 15.5 dB |

### 1.2 `OSNet-x1.0` (`256×128`, `90` crops + `15/30` isolated ByteTrack pairs vs FP32)

| Variant | Size | Spill | Raw (ms) | Mean Cos | Min Cos | Emb SQNR | Margin | ROC-AUC |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `W8A8` Per-Tensor (`min-max`) | 2.67 MB | 0.00 MB | 0.91 | 0.9666 | 0.8599 | 11.8 dB | +0.3427 | 0.9644 |
| **`W8A8` Per-Channel (`min-max`)** | **2.67 MB** | **0.00 MB** | **0.92** | **0.9850** | 0.9045 | **15.2 dB** | **+0.3368** | **0.9800** |
| `W8A8` Per-Channel (`sqnr`) | 2.67 MB | 0.00 MB | 0.91 | 0.9844 | **0.9091** | 15.1 dB | +0.3356 | 0.9667 |
| `W8A8` Per-Channel (`mse`) | 2.67 MB | 0.00 MB | 0.86 | **0.6510** | 0.5512 | **1.6 dB** | +0.1684 | 0.9511 |
| `W8A8` Per-Channel (`pct 99.9%`) | 2.66 MB | 0.00 MB | 0.90 | 0.9371 | 0.8897 | 9.0 dB | +0.2881 | 0.9333 |

---

## 2. Precision Pareto Frontier (`FP16` → `W8A16` → `MPQ` → `W8A8` → `W4A8`)

| Model & Precision | Size | VTCM Spill | Raw (ms) | E2E (ms) | Fidelity vs FP32 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `YOLO11n FP16` | 6.60 MB | 19.49 MB | 7.94 | 9.18 | IoU `0.9938`, MAE `0.15 px`, SQNR `45.3 dB` |
| `YOLO11n W8A16` (per-ch) | 3.28 MB | 2.73 MB | 8.53 | 8.73 | IoU `0.9701`, MAE `0.54 px`, SQNR `35.0 dB` |
| **`YOLO11n MPQ (W8A8 + 14× A16 DFL)`** | **3.13 MB** | **0.00 MB** | **4.82** | **4.02** | **IoU `0.9659`, MAE `0.68 px`, SQNR `30.1 dB`** |
| `YOLO11n W8A8` (per-ch `min-max`) | 3.09 MB | 0.00 MB | 4.50 | 3.72 | IoU `0.8868`, MAE `2.44 px`, SQNR `30.7 dB` |
| `YOLO11n W4A8` (per-ch, naive PTQ) | 1.90 MB | 0.00 MB | 4.49 | 3.65 | **Collapsed (`P=0.00 / R=0.00`)** — needs AIMET AdaRound/QAT |
| `OSNet-x1.0 FP16` | 4.77 MB | 0.00 MB | 1.89 | — | Cos `0.9980`, SQNR `24.1 dB`, AUC `0.9689` |
| **`OSNet-x1.0 W8A8`** (per-ch `min-max`) | **2.67 MB** | **0.00 MB** | **0.92** | — | **Cos `0.9850`, SQNR `15.2 dB`, AUC `0.9800`** |
| `OSNet-x1.0 W4A8` (per-ch, naive PTQ) | 1.85 MB | 0.00 MB | 0.85 | — | Cos `0.5650`, SQNR `0.6 dB`, Margin `+0.1853`, AUC `0.9911` |

> **Key `W4A8` Insight:** Weight-only 4-bit naive PTQ destroys dense detection thresholds (`YOLO11n W4A8`: `0.00` P/R), whereas the metric-learning backbone (`OSNet-x1.0 W4A8`) rotates heavily in absolute vector space (`cos = 0.5650`, `SQNR = 0.6 dB`) yet preserves **pairwise ranking (`AUC = 0.9911`, `margin = +0.1853`)**. This motivates **AIMET `AdaRound` / `QAT`** specifically for the detector and **cosine-distillation QAT** for `W4` ReID.

---

## 3. End-to-End 4-Cam MTMCT Error Propagation (`EPFL 6p`, `2,955` sync frames, GStreamer)

| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLO11n FP16` + `OSNet-x1.0 W8A8` | **44.74** | 62.82 | 31.87 | **58.58** | 80.67 | 35 | 86.1 |
| `YOLO11n MPQ (W8A8+A16 DFL)` + `OSNet-x1.0 W8A8` | 40.74 | 63.12 | 26.32 | 46.08 | 80.25 | 40 | **170.9** |
| **`YOLO11n W8A8 (per-ch min-max)` + `OSNet-x1.0 W8A8`** | **43.13** | **63.55** | **29.28** | **55.60** | 78.78 | 41 | **175.6** |
| `YOLO11n W8A8 (per-ch sqnr)` + `OSNet-x1.0 W8A8` | 37.78 | **63.80** | 22.43 | 43.11 | **81.09** | **28** | 173.8 |

> **Subtle System-Level Finding:** Higher **local detection precision** (`MPQ`: `MOTA 80.25%` vs `78.78%`, `SQNR`: `MOTA 81.09%`, `IDSW 28`!) does **not** automatically maximize global `IDF1`/`HOTA` — small box jitter shifts which frame triggers adaptive ReID keyframes, causing cascade sensitivity in downstream long-horizon tracking. Evaluating quantization solely by single-frame `IoU`/`SQNR` hides this system-level coupling.

---

## 4. Per-Op Hexagon HTP v73 Hardware Profiling (`qnn-net-run --profiling_level detailed`)

| Model | Accel Time (`µs`) | No-Wait (`µs`) | Sub-Event Cycles | `NCHW→NHWC` Input | `C2PSA` (`model.10`) | `DFL` Box Decode | Conv/DWConv | Activations |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`yolov8n_int8_w8a8`** | **2,794** | 2,728 | 7,773,888 | **11.2%** | 0.5% | 8.3% | 21.6% | **38.3%** (`SiLU`) |
| **`yolo11n_int8_w8a8`** | **3,403** | 3,325 | 8,937,542 | **9.8%** | **9.3%** | 8.6% | 19.4% | **37.5%** (`SiLU`) |
| **`y11_mpq_dfl16`** | **3,885** | 3,805 | 10,429,746 | 8.5% | 7.7% | **22.1%** | 18.8% | 31.9% (`SiLU`) |
| **`osnet_x1_0_int8`** | **719** | 668 | 1,077,525 | 5.2% | 0.0% | 0.0% | **88.3%** | **0.3%** (`ReLU` fused) |

**Three Actionable Hardware Optimizations Discovered Directly From Cycle Counters:**
1. **Export native `NHWC` input** (`--input_layout NHWC` / move RGB transpose to host NEON): eliminates `images_0231` (**`9.8–11.2%` of total NPU cycles**).
2. **Replace `SiLU` with `ReLU6` / `HardSwish` during fine-tuning**: unfused `SiLU` (`Sigmoid + Mul`) is nearly **2× more expensive than all Conv/DWConv layers combined** on HTP v73 (`38%` vs `20%`), whereas `OSNet`'s fused `ReLU` costs **`0.3%`**.
3. **Note on `MPQ DFL16` overhead (`+482 µs`):** `/model.23/dfl/Softmax` alone becomes the **#1 slowest op (`12.68%`)** when promoted to `INT16`. Keeping `dfl/Softmax` in `INT8` while promoting only `dfl/conv` + post-slice decode to `INT16` is the next surgical refinement.

---

## 5. Silicon-Level Fixes Verified on QCS8550 (`NHWC` + Surgical `MPQ-Slim`)

Following the Section 4 cycle breakdown, we implemented and profiled both graph-level fixes directly on QCS8550 (see Section 6 of [results/quantization_study.md](../results/quantization_study.md)):

### 5.1 HTP v73 Silicon Execution Time (`qnn-net-run --profiling_level detailed`)

| Model | Before (`NCHW` / `MPQ-Full`) | After (`NHWC` / `MPQ-Slim`) | `NCHW→NHWC` | `DFL` Share | NPU Speedup |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **`yolov8n_w8a8`** | `2,794 µs` (`7.77M` cyc) | **`2,303 µs`** (`6.74M` cyc) | `11.2% →` **`0.0%`** | 9.6% | **`-17.6%` (`-491 µs`)** |
| **`yolo11n_w8a8`** | `3,403 µs` (`8.94M` cyc) | **`2,898 µs`** (`7.79M` cyc) | `9.8% →` **`0.0%`** | 9.9% | **`-14.8%` (`-505 µs`)** |
| **`yolo11n_mpq_slim` (`NCHW`)** | `3,885 µs` (`MPQ-Full`) | **`3,622 µs`** (`9.60M` cyc) | 9.1% | `22.1% →` **`14.9%`** | **`-6.8%` (`-263 µs`)** |
| **`yolo11n_mpq_slim` (`NHWC`)** | `3,885 µs` (`MPQ-Full`) | **`3,091 µs`** (`8.42M` cyc) | `8.4% →` **`0.0%`** | **`16.6%`** | **`-20.4%` (`-794 µs`)** |
| **`osnet_x1_0_w8a8`** | `719 µs` (`1.08M` cyc) | **`653 µs`** (`1.07M` cyc) | `5.2% →` **`0.0%`** | 0.0% | **`-9.2%` (`-66 µs`)** |

### 5.2 Host-vs-NPU Amdahl's Law Discovery (Why `MPQ-Slim NCHW` Wins Python E2E)

| Detector Variant | Size | Spill | E2E (ms, `cpu5`) | Box IoU vs FP32 | Box MAE | 4-Cam Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLO11n W8A8` (`NCHW`) | 3.09 MB | 0.00 MB | **3.73** | 0.8868 | 2.44 px | **175.6** |
| **`YOLO11n MPQ-Slim` (`NCHW`)** ⭐ | **3.13 MB** | **0.00 MB** | **3.89** | **0.9632** | **0.76 px** | **~173** |
| `YOLO11n MPQ-Full` (`NCHW`) | 3.13 MB | 0.00 MB | 4.00 | 0.9659 | 0.68 px | 170.9 |
| `YOLO11n W8A8` (`NHWC`, Python) | 3.06 MB | 0.00 MB | 4.91 | 0.8868 | 2.44 px | 142.2 |

> **Key Systems Insight:** Native `NHWC` **genuinely accelerated HTP v73 silicon by `14.8–17.6%`** (`images_0231 = 0.0%`, top-1 op became `/model.0/conv/Conv`), yet **Python E2E slowed down** (`3.73 → 4.91 ms`, `175.6 → 142.2 agg FPS`) because `rgb = lb[:, :, ::-1]` + `np.ascontiguousarray` triggers a scalar negative-stride copy on CPU, plus `NHWC` quantization/host buffer layout added overhead. **This is pure Amdahl's Law:** removing a `0.5 ms` NPU op while adding `>1.2 ms` of Python host copy hurts system throughput unless BGR→RGB runs inside C++/NEON or GStreamer `videoconvert` outputs RGB directly. Meanwhile **`YOLO11n MPQ-Slim (NCHW)`** is a **free end-to-end win**: keeping `/model.23/dfl/Softmax` in `INT8` cuts `DFL` share **`22.1% → 14.9%`**, reduces E2E to **`3.89 ms` (`+0.16 ms` vs `W8A8`)**, and preserves **`Box IoU = 0.9632` (`MAE = 0.76 px`, `3.2×` tighter than `W8A8`)** with **`0.00 MB` VTCM spill**.

---

## 6. `OSNet-x1.0 W4A8` Recovery: Data-Free CLE + Cosine-Distillation QAT (`RTX 4050 → QCS8550 HTP v73`)

Full raw logs & evaluation script: [results/w4a8_qat_study.md](../results/w4a8_qat_study.md) | [scripts/qat_osnet_w4a8.py](../scripts/qat_osnet_w4a8.py).

To eliminate any train/test leakage, we extracted `1,800` distillation crops **strictly from `EPFL 6p` frames `1850..2950`** on a local **`NVIDIA GeForce RTX 4050 Laptop GPU`** (`BN-fold max_diff = 1.45e-07`, `CLE 60 LightConv3x3 blocks max_diff = 1.27e-07`, 15-epoch Cosine + MSE distillation with STE per-channel symmetric `INT4` weights / asymmetric `INT8` activations, followed by exact snapping of all `152` Conv/Linear layers onto `[-7..+7] * s_c`), then compiled with `QAIRT 2.48` and evaluated on:
- **Held-out `EPFL 6p` (`frames 400..1799`)**, and
- **100% Out-of-Distribution (`OOD`) `Wildtrack 1080p` outdoor crops** (`90` crops).

| Model (`256×128`, `0.00 MB` spill) | Size | Raw (ms) | Held-Out EPFL Cos | EPFL SQNR | Margin | **OOD Wildtrack Cos** | **OOD SQNR** | 4-Cam MTMCT (`MOTA / IDSW / Agg FPS`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `OSNet-x1.0 W8A8` (ref) | 2.67 MB | 0.82 | 0.9850 | 15.2 dB | +0.3368 | 0.9854 | 15.3 dB | `78.78%` / `41` / `186.8 FPS` |
| `OSNet-x1.0 W4A8` (Naive PTQ) | 1.85 MB | 0.81 | 0.5650 | 0.6 dB | +0.1853 | 0.6216 | 1.2 dB | `79.20%` / `41` / `187.6 FPS` |
| `OSNet-x1.0 W4A8` (Data-Free CLE) | 1.84 MB | 0.82 | 0.5725 | 0.7 dB | +0.1813 | 0.6245 | 1.2 dB | `79.41%` / `40` / `181.6 FPS` |
| **`OSNet-x1.0 W4A8` (CLE + Cosine-QAT)** ⭐ | **1.85 MB** | **0.82** | **`0.9016` (+0.3366)** | **`7.1 dB` (+6.5)** | **`+0.2881`** | **`0.8752` (+0.2536)** | **`6.0 dB` (+4.8)** | **`79.62%` / `38` / `181.9 FPS`** |

> **Key Research Takeaway:** Data-free CLE alone barely moves `W4A8` (`0.6 → 0.7 dB`), because 4-bit quantization noise in pointwise `1×1` weights dominates over inter-channel range imbalance. Adding **15 epochs of Cosine+MSE Distillation QAT with exact `INT4` grid snapping on RTX 4050** recovers **`+0.3366` held-out cosine** (`0.5650 → 0.9016`, **`+6.5 dB` SQNR**), generalizes to **100% unseen outdoor `Wildtrack 1080p`** (**`0.6216 → 0.8752`, `+4.8 dB` SQNR**), cuts binary size **`-30.7%`** (`2.67 → 1.85 MB`), and achieves the **best `MOTA` (`79.62%`) and lowest `IDSW` (`38`)** of all 4 models in end-to-end 4-camera GStreamer MTMCT.

---

## 7. `YOLO11n` (`SiLU → ReLU`) Distillation & `W4A8-Head8` QAT Verified on QCS8550

To eliminate the **`37.5%` unfused `SiLU` HVX bottleneck** discovered in Section 4, we swapped all `77` shared `nn.SiLU` instances in `YOLO11n` with HTP-fusable `nn.ReLU` (avoiding `QAIRT 2.48` `Clip v13` warnings on `ReLU6`), ran **Stage 1 distillation on Kaggle Tesla T4 (v2: `30,263` mounted `COCO train2017` images, `25` ep, `l_person_logit` alignment)** followed by **Kaggle v3 Stage 2A `W4A8-Head8` (`10` ep, `81` `INT4` + `6` `INT8` final head convs) and Stage 2B `Pure W4A8` (`6` ep, all `87` convs `INT4`)**, and verified all `6` compiled binaries directly on **QCS8550 HTP v73 (`QAIRT 2.48`)**. Raw data: [results/yolo11n_relu_kaggle_study.md](../results/yolo11n_relu_kaggle_study.md) | [results/yolo11n_relu_kaggle_study.json](../results/yolo11n_relu_kaggle_study.json).

### 7.1 Kaggle v2/v3 Distillation & `W4A8` QAT Fidelity (`500` `COCO val2017` & `48` `EPFL` Indoor Frames)
- **Stage 1 (`SiLU → ReLU` FP32, `25` ep `30.3k` imgs):** Zero-shot `P=0.000 / R=0.000 / F1=0.000` → `500` `COCO val2017` **`P=0.8467 / R=0.8722 / F1=0.8593 / IoU=0.8604 / MAE=4.79 px / cos=0.9976`**; `EPFL 6p` FP32 **`P=0.9878 / R=0.9701 / IoU=0.8965 / MAE=2.51 px`** (`dynamo=False` opset-17, `Relu=77, Sigmoid=1, Clip=0`).
- **Stage 2A (`W4A8-Head8`, `10` ep × `20k` imgs):** Pre-QAT `P=0.847 / R=0.295 / F1=0.438` → `COCO val` **`P=0.7885 / R=0.8618 / F1=0.8235 / IoU=0.8398 / MAE=5.69 px / cos=0.9971`**; `EPFL` snapped ONNX FP32 **`P=0.9425 / R=0.9820 / IoU=0.8763 / MAE=3.05 px`**.
- **Stage 2B (`Pure W4A8`, `6` ep × `20k` imgs):** Pre-QAT `P=0.870 / R=0.280 / F1=0.424` → `COCO val` **`P=0.7633 / R=0.8351 / F1=0.7976 / IoU=0.8242 / MAE=6.20 px / cos=0.9972`**; `EPFL` snapped ONNX FP32 **`P=0.9257 / R=0.9701 / IoU=0.8478 / MAE=3.35 px`**.

### 7.2 QCS8550 HTP v73 Before → After (`qnn-profile-viewer`, Pinned `cpu5`)

| Variant | Size | Spill | HTP Accel (`µs`) | Fused Conv+Act (`µs`) | Raw (ms) | P / R / IoU vs `SiLU FP32` | Box MAE | `EPFL 6p` MTMCT (`Agg FPS`) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: | :--- |
| `SiLU W8A8` (Stock NCHW) | 3.09 MB | 0.00 MB | 3,338 | 1,901 (`155+85` ops) | 4.52 | `1.0000 / 1.0000 / 0.8868` | 2.44 px | `HOTA 43.13% / IDF1 55.60%` (`201.6`) |
| **`ReLU W8A8` (Kaggle v3 NCHW)** | **2.95 MB** | **0.00 MB** | **2,513 (`-24.7%`)** | **799 (`-58.0%`, `78` ops)** | **3.85** | **`0.9701 / 0.9701 / 0.8487`** | 3.48 px | **`HOTA 36.41% / IDF1 43.14% / MOTA 70.17%` (`223.0`)** |
| **`ReLU W8A8` (Kaggle v3 NHWC)** ⭐ | **2.93 MB** | **0.00 MB** | **2,005 (`-39.9%`)** | **708 (`-62.8%`, `0.0%` `images_0231`)** | 5.41\* | **`0.9701 / 0.9701 / 0.8487`** | 3.48 px | — |
| `ReLU MPQ-Slim` (Kaggle v3 NCHW) | 3.00 MB | 0.00 MB | — | — | 3.99 | **`0.9878 / 0.9701 / 0.8845`** | 2.75 px | `HOTA 33.52% / MOTA 70.59%` (`216.0`) |
| `SiLU W4A8` (Naive PTQ) | 1.90 MB | 0.00 MB | — | — | 4.51 | `0.0000 / 0.0000 / 0.0000` | — | — (collapse) |
| `ReLU W4A8` (Naive PTQ) | 1.77 MB | 0.00 MB | — | — | 3.88 | `0.4545 / 0.0299 / 0.6879` | 9.05 px | `HOTA 3.23%` (`306.9`) |
| `ReLU W4A8-Head8` (Kaggle v3 QAT) | 1.79 MB | 0.00 MB | 2,574 | 790 (`78` ops) | 3.89 | `0.5670 / 0.8862 / 0.6802`† | 7.44 px | `HOTA 11.75% / MOTA -100.0%` (`180.4`) |
| **`ReLU W4A8` (Kaggle v3 QAT)** | **1.78 MB (`-42.4%`)** | **0.00 MB** | **2,497 (`-25.2%`)** | **794 (`78` ops)** | **3.83** | **`0.6255 / 0.9102 / 0.6792`**† | 7.16 px | `HOTA 12.03% / MOTA -87.6%` (`178.2`) |

> \*`NHWC` achieves **`2,005 µs` (`1,942 µs` no-wait) on HTP v73** — **`1.67×` faster than stock `YOLO11n-SiLU` (`3,338 µs`) and faster than `YOLOv8n-SiLU` (`2,303 µs`)**, while Python raw/E2E overhead reflects NumPy `lb[:, :, ::-1]` channel-reversal copy. `qnn-profile-viewer` confirms HTP v73 **fuses `Conv2d + ReLU` into a single node named `/model.X/act/Relu`** (`Conv/DWConv` drops `19.4% → 0.2%`).
>
> †**Root-Cause Finding on `W4A8` (`qairt-dlc-info -d`):** Inspecting `y11_relu_w4a8_head8.dlc` revealed **four compiler-level bugs** — NOT weak QAT weights: (1) `dfl.conv.weight` (`[0..15]`) was crushed to signed `INT4` (`scale=2.143`); (2) `INT4` QAT weights shifted by `7/8` (`scale=|min|/8` vs `max_abs/7`); (3) the `6` `INT8` head convs dropped to per-tensor `uFxp_8`; and (4) `/cv3.0/cv3.0.2/Conv_output_0` clipped at `max=0.000`.

### 7.3 Exact AIMET `encodings.json` Compiler Fix (Zero Re-Training, `QCS8550 HTP v73`)

Exporting exact per-channel symmetric `param_encodings` (`dfl.conv` `INT8 s=15/127`, `81`× `INT4 s=max_abs/7`, `6`× `INT8` head `s=max_abs/127`) + optional `19`× `INT16` head/DFL activations via [scripts/export_aimet_w4a8_encodings.py](../scripts/export_aimet_w4a8_encodings.py) passed **100% of `qairt-dlc-info -d` assertions** (`model.0` ch0 `1.1863` exact match, `cv3.0.2` `80ch` per-channel `INT8`, `dfl.conv` `bw8`, `0.00 MB` spill) and closed almost the entire ONNX → QNN gap. Raw data: [results/w4a8_aimet_encodings_study.md](../results/w4a8_aimet_encodings_study.md) | [results/w4a8_aimet_encodings_study.json](../results/w4a8_aimet_encodings_study.json).

| Full-`W4A8` Pipeline (`+ OSNet-x1.0 W4A8-QAT`, `1.85 MB`) | Det Size | HTP (`µs`) | P / R / Mean IoU | MAE | HOTA | IDF1 | MOTA | IDSW | Agg FPS |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `ReLU W4A8-Head8` (Old Override) | 1.79 MB | 2,574 | `0.5670 / 0.8862 / 0.6802` | 7.44 px | 11.75% | 7.67% | -100.00% | 332 | 180.4 |
| **`ReLU W4A8-Head8` (`AIMET A8`, pure `A8`)** | **1.79 MB** | **2,579** | **`0.9314 / 0.9760 / 0.8308`** | **4.14 px** | **27.45%** | **29.31%** | **+61.55%** | **76** | **219.9** |
| **`ReLU W4A8-Head8` (`AIMET+MPQ16`)** ⭐ | **1.85 MB** | 3,247 | **`0.9368 / 0.9760 / 0.8715`** | **3.21 px** | **30.70%** | **36.15%** | **+64.50%** | **71** | **199.5** |
| **`ReLU Pure-W4A8` (`AIMET+MPQ16`, `87× INT4`)** | **1.83 MB** | 3,224 | **`0.9205 / 0.9701 / 0.8455`** | **3.44 px** | **27.91%** | **27.15%** | **+67.44%** | **73** | **200.1** |

> **Zero-Retraining Silicon Recovery:** **`MOTA -100.00% → +64.50%` (`+164.50 pp`)**, **`IDF1 7.67% → 36.15%` (`+28.48 pp`)**, **`HOTA 11.75% → 30.70%` (`+18.95 pp`)**, **`IDSW 332 → 71`** — within **`0.0048 IoU` / `0.16 px MAE`** of its snapped ONNX FP32 ceiling (`0.8763 / 3.05 px`)! Total **detector + ReID binary footprint = `3.70 MB`** (`1.85 + 1.85 MB`, `0.00 MB` spill), running **`199.5 agg FPS` (`49.9 sync FPS`)** end-to-end with GStreamer — surpassing our earlier `YOLOv8n W8A8 + OSNet-x0.25 W8A8` baseline (`IDF1 35.66%`) at **`4`-bit weights on both networks**.
