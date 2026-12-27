# Real-Time Indoor Multi-Camera Tracking & ReID on Qualcomm QCS8550

![Platform](https://img.shields.io/badge/Platform-Qualcomm%20QCS8550%20(HTP%20v73)-blue)
![SDK](https://img.shields.io/badge/SDK-QAIRT%202.48-00A67E)
![Precision](https://img.shields.io/badge/NPU-Full%20INT8%20(W8A8)-brightgreen)
![Throughput](https://img.shields.io/badge/4--Cam%20End--to--End-189.8%20Agg%20FPS-orange)

End-to-end **Full-INT8 (`W8A8`) Edge Multi-Camera Person Tracking and Cross-Camera Re-identification (ReID)** running **4 synchronized indoor cameras well beyond real-time (`47.4 FPS/cam`, `189.8 Aggregate FPS`)** directly on the **Qualcomm QCS8550 Hexagon NPU (HTP v73)** — built with a native **C++ QNN runtime (NEON + direct `uint8` fast-path)**, **Split-Head YOLOv8n ONNX**, **GStreamer multi-stream ingestion**, **Adaptive Keyframe ReID**, **Multi-View Floor-Plane Fusion**, and a **queryable Unified Trajectory Timeline (JSON + SQLite)**.

<p align="center">
  <img src="docs/assets/demo_2x2.gif" alt="4-Camera Indoor Tracking and Cross-Camera ReID on QCS8550" width="760" />
</p>

## Highlights (Measured on QCS8550 Hardware)

- **189.8 Aggregate FPS (47.4 Sync FPS × 4 cameras)** in **Full-INT8 (`W8A8` Split-Head YOLOv8n + `W8A8` OSNet-x0.25)** end-to-end with GStreamer in **`193.6 MB` peak RSS** and **`0.00 MB` VTCM spill** on both models (`2.09×` faster than `FP16`).
- **17.55× YOLOv8n Raw Speedup / `4.00 ms` E2E (`250 FPS`)** on HTP v73 via **Split-Head ONNX + direct `uint8` C++ fast-path** (`127.93 ms` CPU FP32 → **`7.29 ms` raw / `4.00 ms` E2E**, `P=0.9939 / R=0.9879 / IoU=0.8778`, `3.59 MB`).
- **747.3 FPS OSNet-x0.25 `W8A8` (`1.34 ms` raw / `1.67 ms` E2E)**, **`0.59 MB`**, **`0.00 MB` VTCM spill**, preserving **`0.9927` mean cosine similarity** vs FP32.
- **92.5% Fewer ReID NPU Calls** via **Adaptive Keyframe ReID** (extract only on track birth, post-occlusion reappearance, or every `K=15` frames → **`1.21 ms` total across 4 cameras**).
- **+109.45 MOTA / Strong Multi-View Gain** vs Appearance-Only (`MOTA: -34.03% → +75.42%` Full-INT8 / `+72.48%` FP16, `IDSW: 168 → 49` Full-INT8; **`82.52%` MOTA / `63.79%` IDF1 / `48.19%` HOTA** on moderate density frames `100..1500`).
- **Structured Trajectory Timeline:** Exports structured `timeline.json` and indexed `timeline.db` (SQLite) storing `global_id`, `camera_id`, timestamps, bounding boxes, floor coordinates, and 512-d L2-normalized embeddings for instant queries like *"all appearances of person #1"*.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Streams["4 Indoor Cameras (File / RTSP)"]
        C0["Cam 0"] & C1["Cam 1"] & C2["Cam 2"] & C3["Cam 3"]
    end

    GST["GStreamer Multi-Stream Reader<br/>(decodebin → appsink BGR)"]

    subgraph NPU["QCS8550 Hexagon NPU (HTP v73 / C++ libqnn_runner.so)"]
        DET["YOLOv8n Split-Head (640×640)<br/>Full W8A8 (3.59 MB, 0 MB spill)<br/>Direct uint8 fast-path"]
        REID["OSNet-x0.25 (256×128)<br/>W8A8 (0.59 MB, 0 MB spill)"]
    end

    subgraph Core["Tracking & Cross-Camera Association"]
        BT["4× ByteTrack<br/>(Kalman + Pure-NumPy Hungarian)"]
        ADAPT["Adaptive ReID Trigger<br/>(92.5% NPU calls skipped)"]
        GAL["GlobalReIDManager<br/>(Multi-View Clustering + EMA Gallery)"]
    end

    subgraph Out["Structured Outputs"]
        TL["timeline.json + timeline.db<br/>(Indexed SQLite)"]
        VIS["demo_2x2.mp4 / GIF<br/>(Live Floor-Plan Mini-Map)"]
    end

    C0 & C1 & C2 & C3 --> GST --> DET --> BT
    BT --> ADAPT --> REID --> GAL
    BT --> GAL
    GAL --> TL
    GAL --> VIS
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module contracts, timeline JSON schema, and [AGENTS.md](AGENTS.md) for engineering conventions.

---

## Benchmarks on Qualcomm QCS8550 (`QAIRT 2.48.0.260626`, HTP `v73`)

### 1. Single-Model Inference: CPU (`ONNX Runtime FP32`) vs Hexagon NPU (`FP16` / `W8A16` / `W8A8`)

Protocol: `20` warmup + `200` timed iterations (`HTP BURST` mode). Fidelity measured against CPU FP32 reference across `48` indoor frames (`YOLOv8n`) and `100` real person crops (`OSNet-x0.25`). Raw data: [results/day1_npu_benchmark.json](results/day1_npu_benchmark.json) | [results/day1_npu_benchmark.md](results/day1_npu_benchmark.md).

**YOLOv8n Person Detection (`640×640`)**

| Backend | Precision | Size | VTCM Spill | Raw Mean | Raw FPS | Speedup | E2E Mean | P / R / Mean IoU vs FP32 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `onnx_cpu` | `fp32` | 12.26 MB | 0.00 MB | 127.93 ms | 7.8 | 1.00× | 139.79 ms | 1.0000 / 1.0000 / 1.0000 |
| `qnn_htp_fp16` | `fp16` | 7.71 MB | 7.47 MB | 10.46 ms | 95.6 | 12.23× | 19.34 ms | **1.0000 / 1.0000 / 0.9936** |
| `qnn_htp_w8a16` | `w8a16` | 3.75 MB | **0.00 MB** | 18.16 ms | 55.1 | 7.04× | 21.27 ms | **1.0000 / 0.9939 / 0.9738** |
| **`qnn_htp_int8`** | **`w8a8_split_head`** | **3.59 MB** | **0.00 MB** | **7.29 ms** | **137.2** | **17.55×** | **4.00 ms\*** | **0.9939 / 0.9879 / 0.8778** |

> \*`E2E Mean (4.00 ms / 250 FPS)` beats `Raw Mean (7.29 ms)` because `detect()` uses our zero-overhead **`qnn_runner_infer_u8`** fast-path (passing raw `uint8` pixels directly to QNN since `scale=1/255, offset=0`), eliminating the redundant `float32 → uint8` host quantization loop over 1.23M elements.

**OSNet-x0.25 Person ReID (`256×128`, 512-d embedding)**

| Backend | Precision | Size | VTCM Spill | Raw Mean | Raw FPS | Speedup | E2E Mean | Mean Cos / Min Cos / Margin |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `onnx_cpu` | `fp32` | 0.85 MB | 0.00 MB | 5.18 ms | 192.9 | 1.00× | 6.00 ms | 1.0000 / 1.0000 / +0.3792 |
| `qnn_htp_fp16` | `fp16` | 1.16 MB | **0.00 MB** | 1.43 ms | 701.1 | 3.63× | 3.28 ms | **0.9979 / 0.9951 / +0.3828** |
| **`qnn_htp_int8`** | **`w8a8`** | **0.59 MB** | **0.00 MB** | **1.34 ms** | **747.3** | **3.87×** | **1.67 ms** | **0.9927 / 0.9796 / +0.3780** |

### 2. Full-Sequence 4-Camera MTMCT Evaluation (`EPFL Laboratory 6p`)

Evaluated across **all `2,955` synchronized frames (`11,820` camera frames)**, `115` ground-truth keyframes (`56×56` floor grid, `max_dist = 6.0` cells). Raw data: [results/day3_mtmct_eval.json](results/day3_mtmct_eval.json) | [results/day3_mtmct_eval.md](results/day3_mtmct_eval.md).

| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS (4-cam) | ReID Skip (%) | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Full-INT8 (`W8A8` Split Det + `W8A8` ReID) + Homography** | 31.53 | 60.24 | 16.58 | 35.66 | **75.42** | **49** | **47.4** | **189.8** | **92.5%** | **193.6 MB** |
| **FP16 Det + `W8A8` ReID + Homography** | **34.83** | **60.48** | **20.10** | **42.06** | 72.48 | 61 | 22.7 | 90.8 | **92.5%** | 270.8 MB |
| FP16 Det + `W8A8` ReID (Appearance Only) | 16.47 | 32.65 | 8.37 | 19.47 | -34.03 | 168 | 23.5 | 93.9 | 92.5% | 303.2 MB |

**Per-Stage Latency Breakdown (4 cameras combined, Full-INT8 flagship):**
`GStreamer Decode: 0.51 ms` | `4× YOLOv8n W8A8 Split: 16.18 ms (4.05 ms/cam)` | `4× ByteTrack: 1.57 ms` | `Adaptive OSNet W8A8: 1.21 ms` | `Hungarian + EMA + Geo: 1.49 ms` | **Total: `21.08 ms` (`47.4 sync FPS` / `189.8 agg FPS`)**

*(Note: FP16 Det + W8A8 ReID diagnostic breakdown: on moderate density frames `100..1500` with 1–4 people, achieves **`82.52%` MOTA / `63.79%` IDF1 / `48.19%` HOTA / `8` IDSW**; Oracle-ID upper bound on `0..2954` is `93.06%` IDF1 / `64.66%` HOTA / `85.29%` MOTA with `98.53%` Recall.)*

### 3. Model Selection Ablation (All `W8A8`, `0.00 MB` VTCM Spill)

Empirically evaluated **3 Split-Head detectors** (`YOLOv8n`, `YOLO11n`, `YOLOv8s`) and **3 ReID backbones** (`OSNet-x0.25`, `OSNet-x1.0`, `ResNet18`) directly on QCS8550 (`EPFL 6p`, `2,955` sync frames, GStreamer + Homography). Full analysis & design trade-offs: [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md) | [results/model_ablation.md](results/model_ablation.md).

| Configuration (All `W8A8`, `0 MB` Spill) | Total Size | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLOv8n` + `OSNet-x0.25` (`MSMT17`, default) | **4.18 MB** | 31.53 | 60.24 | 16.58 | 35.66 | 75.42 | 49 | **48.7** | **194.9** |
| `YOLOv8n` + `ResNet18` (`ImageNet-1K`) | 14.36 MB | 33.08 | 60.24 | 18.25 | 39.44 | 74.37 | 54 | 47.8 | 191.4 |
| `YOLOv8n` + `OSNet-x1.0` (`Market-1501`) | 6.26 MB | 35.42 | 60.24 | 20.92 | 44.82 | 75.42 | 49 | 47.4 | 189.7 |
| **`YOLO11n` + `OSNet-x1.0` (`Market-1501`)** ⭐ | **5.76 MB** | **43.13** | **63.55** | **29.28** | **55.60** | **78.78** | **41** | **45.0** | **180.2** |
| `YOLOv8s` + `OSNet-x1.0` (`Market-1501`) | 13.82 MB | 33.20 | 60.62 | 18.24 | 40.28 | 77.52 | 42 | 41.2 | 165.0 |

> ⭐ **Pareto-Optimal Discovery:** **`YOLO11n W8A8 + OSNet-x1.0 W8A8`** (`5.76 MB` total, `0.00 MB` spill, `210.6 MB` RSS) beats our `YOLOv8n + OSNet-x0.25` baseline by **`+11.60 pp HOTA` / `+19.94 pp IDF1`** and beats our earlier `FP16` flagship by **`+8.30 pp HOTA` / `+13.54 pp IDF1`** at **`1.98×` the FPS (`180.2` vs `90.8 agg FPS`)**. On isolated ReID pairs, domain-specific `OSNet-x1.0` achieves a **`+0.3322` cosine margin** (`AUC 0.9689`) vs `ResNet18`'s `+0.1052` (`AUC 0.8978`).

### 4. Scalability, High-Density Wildtrack (`7-Cam 1080p`) & Failure Analysis

Stress-tested on **Wildtrack (`50` timesteps × `7` HD `1080p` cameras = `350` frames, avg `23.3` / max `40` people, `70` unique GT IDs, calibration `mean_err = 0.109 m`)** and synthetic galleries up to **`G = 2,000` IDs** on QCS8550. Full report: [results/scale_and_failure_analysis.md](results/scale_and_failure_analysis.md) | [docs/DESIGN_DECISIONS.md](docs/DESIGN_DECISIONS.md).

| Test / Subset | Key Result on QCS8550 (`YOLO11n W8A8 + OSNet-x1.0 W8A8`) | Engineering Insight |
| :--- | :--- | :--- |
| **`EPFL 6p` Low Density (`1–3` people)** | **`HOTA 68.77%` / `IDF1 91.01%` / `MOTA 91.95%` / `IDSW 1`** | Near-production accuracy in sparse indoor scenes |
| **`EPFL 6p` High Density (`4–6` people)** | `HOTA 39.94%` / `IDF1 49.64%` / `MOTA 75.84%` / `IDSW 40` | **97.6% of `IDSW`** happen when `≥4` people interact |
| **`Wildtrack` 7-Cam `1080p` (Before)** | `HOTA 17.54%` / `IDF1 24.05%` / `MOTA -3.10%` (`IDSW 225`, `reid 32.9 ms`, `84.7 agg FPS`) | Per-view ReID + wide gate bottlenecked dense `1080p` |
| **`Wildtrack` 7-Cam `1080p` (After)** ⭐ | **`HOTA 23.65%` / `IDF1 33.86%` / `MOTA +19.09%`** (`IDSW 162`, **`reid 11.2 ms`**, **`131.1 agg FPS`**, `skip 88.2%`) | **Best-View-1 ReID + Scale-Aware Gate + Strict ROI** (`+22.19 pp MOTA`, `2.9×` faster ReID/assoc) |
| **Gallery Stress (`G = 2,000`, `3.91 MB`)** | Naive Hungarian **`56.10 ms` → Top-K (`K=10`) + Cap `4.20 ms`** | **`13.36×` speedup** keeping association real-time |
| **Projected 1× QCS8550 Capacity** | **`12` cams @ `15.5 FPS`** (`360×288` indoor) / **`8` cams @ `16.4 FPS`** (`1080p` dense) | Full real-time CCTV headroom across **7–8 HD cameras** |

### 5. Quantization Research Study (`QAIRT 2.48` / HTP `v73`)

Deep-dive ablation across **17 compiled QNN binaries** covering PTQ calibration (`min-max`, `sqnr`, `mse`, `percentile`, `entropy`), **Selective Mixed-Precision (`W8A8 + 14× INT16 DFL`)**, extreme **`W4A8`**, 4-camera MTMCT error propagation, and **per-op HTP v73 cycle profiling**. Full study: [docs/QUANTIZATION_STUDY.md](docs/QUANTIZATION_STUDY.md) | [results/quantization_study.md](results/quantization_study.md).

- **Selective `MPQ (W8A8 + A16 DFL)` (`3.13 MB`, `0.00 MB` spill):** Recovers **73.8% of the `FP16 → W8A8` Box IoU gap** (`0.8868 → 0.9659`, MAE `2.44 → 0.68 px`, **`3.59×` tighter**) at **`4.02 ms` E2E (`2.28×` faster than `FP16`, `170.9 agg FPS`)**.
- **Per-Op HTP v73 Cycle Profiling:** Explains why `YOLO11n` (`3.29G MACs`) runs `21.8%` slower than `YOLOv8n` (`4.3G MACs`): unfused **`SiLU` activations take `37.5–38.3%`** on HVX, **`C2PSA` attention adds `9.3%`**, and **`NCHW→NHWC` input transpose burns `9.8–11.2%`** — while `OSNet-x1.0`'s fused `ReLU` runs **`88.3%` Conv on HMX (`719 µs`, `0.3%` activations)**.
- **Task-Specific Calibration Failure Modes:** `YOLO11n` `Percentile 99.9%` collapses (`Score SQNR 0.1 dB`, `P/R=0.00`); `OSNet-x1.0` `MSE` collapses (`cos=0.6510`), whereas `Per-Channel Min-Max` achieves `cos=0.9850 / SQNR=15.2 dB / AUC=0.9800`.
- **Silicon-Level Fixes (`NHWC` + Surgical `MPQ-Slim`):** Native `NHWC` eliminated `images_0231` (`0.0%` cycles), cutting NPU execute time **`-17.6%` (`YOLOv8n: 2,794 → 2,303 µs`)**, **`-14.8%` (`YOLO11n: 3,403 → 2,898 µs`)**, and **`-9.2%` (`OSNet-x1.0: 719 → 653 µs`)** *(while revealing Python `lb[:, :, ::-1]` negative-stride copy overhead in E2E)*. **`MPQ-Slim` (`NCHW`)** keeps `dfl/Softmax` in `INT8` (`DFL: 22.1% → 14.9%`, **`3.89 ms` E2E**, **`IoU 0.9632`**, **`MAE 0.76 px`**, `0.00 MB` spill).
- **`OSNet-x1.0 W4A8` Recovery (`RTX 4050 → QCS8550 HTP v73`):** **BN-Fold + Data-Free CLE + 15-epoch Cosine-Distillation QAT** (`1.85 MB`, **`-30.7%` vs `W8A8`**, `0.00 MB` spill) jumped held-out EPFL cosine **`0.5650 → 0.9016` (`SQNR 0.6 → 7.1 dB`)**, generalized to **100% OOD `Wildtrack 1080p`** (**`0.6216 → 0.8752`, `SQNR 1.2 → 6.0 dB`**), and hit best 4-cam MTMCT **`MOTA 79.62%` / `IDSW 38` @ `181.9 agg FPS`** ([results/w4a8_qat_study.md](results/w4a8_qat_study.md)).
- **`YOLO11n` (`SiLU → ReLU`) HTP Fusion & Full-`W4A8` AIMET Recovery (`QCS8550 HTP v73`):** Replacing `77` shared `SiLU` → HTP-fusable `ReLU` + `COCO train2017` distillation (`30.3k` imgs) fused `Conv2d+ReLU` into single kernels (`1,901 → 799 µs` `NCHW` / **`708 µs` `NHWC`**), cutting HTP execute time **`3,338 → 2,513 µs` (`-24.7%`)** and **`2,005 µs` `NHWC` (`-39.9%`, `1.67×` faster — beating `YOLOv8n` `2,303 µs`)**, hitting **`HOTA 36.41% / IDF1 43.14% / MOTA 70.17%` @ `223.0 agg FPS`**. Fixing 4 `qairt-quantizer` bugs via exact per-channel **AIMET `encodings.json`** (zero retraining!) recovered **Full-`W4A8` (`YOLO11n-ReLU W4A8-Head8 + OSNet-x1.0 W4A8-QAT`, `3.70 MB` total, `0 MB` spill)** from `MOTA -100.00% / IDF1 7.67%` → **`MOTA +64.50% (+164.50 pp) / IDF1 36.15% / HOTA 30.70% / IoU 0.8715 / MAE 3.21 px` @ `199.5 agg FPS`** (`AIMET A8`: **`2,579 µs`, `219.9 agg FPS`, `MOTA +61.55%`**) ([results/w4a8_aimet_encodings_study.md](results/w4a8_aimet_encodings_study.md)).

---

## Key Engineering Deep-Dives

1. **Unlocking True Full-INT8 (`W8A8`) YOLOv8n via Split-Head ONNX:** Standard fused `YOLOv8n` collapsed `output0` class scores to `0` under `W8A8` because `[0..640]` box coordinates shared a single 8-bit scale (`~2.51`) with `[0..1]` class probabilities. Removing the final `Concat` node (`/model.22/Concat_3`) exposed two independent outputs — `boxes [1,4,8400]` (`scale=2.539`) and `scores [1,80,8400]` (`scale=0.00367`) — with **`0.00e+00` FP32 equivalence error**, eliminating VTCM spill (`7.47 MB → 0.00 MB`) and slashing binary size (`7.71 MB → 3.59 MB`).
2. **Eliminating the `float32 ↔ uint8` Host Bottleneck (`qnn_runner_infer_u8`):** Profiling revealed `W8A8` NPU inference was already `2.61 ms` (`2.58×` faster than `FP16`), while Python/C++ wasted `8.66 ms` converting `uint8` images to `float32 / 255` and right back to `uint8`. Adding a direct `uint8` C ABI fast-path (`qnn_runner_infer_u8`) + ARMv8.2 NEON auto-vectorization (`-O3 -ffast-math -ftree-vectorize -march=armv8.2-a`) doubled end-to-end 4-camera throughput from **`90.8` → `189.8 Aggregate FPS`**.
3. **On-Device QAIRT 2.48 Compilation:** Handled the SDK version gap between Qualcomm AI Hub (`2.51–2.53`) and QCS8550 (`2.48`, error `0x1388`) by building a fully reproducible on-device pipeline (`qairt-converter → qairt-quantizer → qnn-context-binary-generator`).
4. **Adaptive Keyframe ReID & Pure-NumPy Hungarian:** Skips **92.5%** of redundant ReID calls (`1.21 ms` total for 4 cameras). Implements an exact O(n³) Hungarian solver with zero `SciPy` dependency.
5. **Calibrated Multi-View Fusion & Trajectory Indexing:** Scales EPFL `H_ground` (`360×360 → 56×56`, `1.56` cell error), runs per-frame multi-view clustering + velocity gating + OSNet ReID re-entry, and exports indexed SQLite/JSON timelines. Compatible with NVIDIA Jetson/DeepStream via static ONNX IR and [scripts/export_tensorrt.sh](scripts/export_tensorrt.sh).

---

## Repository Structure

```text
qcs8550-multi-camera/
├── AGENTS.md                   # Engineering & hardware-in-the-loop conventions
├── docs/
│   ├── ARCHITECTURE.md         # System design & trajectory timeline schema
│   ├── DESIGN_DECISIONS.md     # Model ablations, scale stress-test & failure modes
│   ├── QUANTIZATION_STUDY.md   # QAIRT 2.48 PTQ, MPQ, W4A8 & HTP v73 op-profiling study
│   └── assets/demo_2x2.gif     # 4-camera QCS8550 demo with live floor-plan mini-map
├── configs/pipeline.yaml       # Unified camera, model, runtime, tracker & ReID config
├── cpp/qnn_engine/             # Native C++17 QNN HTP v73 runner (NEON + u8 fast-path)
├── src/
│   ├── models/osnet.py         # Self-contained OSNet-x0.25 (MSMT17 pretrained)
│   ├── inference/              # Abstract backends: onnx_backend.py & qnn_backend.py
│   ├── tracking/               # Kalman filter, ByteTrack & pure-NumPy Hungarian
│   ├── reid/                   # Homography projector, Adaptive ReID & GlobalReIDManager
│   ├── eval/metrics.py         # Pure-NumPy HOTA, DetA, AssA, LocA, IDF1, MOTA, IDSW
│   └── pipeline/               # GStreamer reader, MultiCameraEngine & JSON/SQLite store
├── scripts/                    # Dataset, ONNX/Split-Head export, QNN compile, QAT, eval & demo
├── kaggle/yolo11n_relu6_w4a8/  # Ready-to-push Kaggle GPU job (YOLO11n SiLU->ReLU6 Split-Head)
└── results/                    # Reproducible JSON & Markdown benchmark reports
```

---

## Quickstart (Reproduce on QCS8550)

```bash
# 1. Download EPFL Laboratory 4-camera indoor dataset + GT + calibration
python3 scripts/prepare_dataset.py

# 2. (Host PC) Export static ONNX models (including Split-Head YOLOv8n)
python scripts/export_onnx.py

# 3. (On QCS8550) Build C++ QNN HTP runner & compile W8A8 / FP16 / W8A16 binaries
cmake -S cpp/qnn_engine -B cpp/qnn_engine/build -G Ninja && cmake --build cpp/qnn_engine/build
export LD_LIBRARY_PATH=/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/aarch64-oe-linux-gcc11.2
export ADSP_LIBRARY_PATH="/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/hexagon-v73/unsigned;/usr/lib/rfsa/adsp;/dsp"
python3 scripts/compile_qnn.py
python3 scripts/compile_qnn.py --only-yolo-split-w8a8

# 4. Run 4-precision single-model CPU vs NPU benchmark
python3 scripts/benchmark_npu.py --warmup 20 --timed 200 --eval-frames 50 --eval-crops 100

# 5. Run Full-INT8 4-camera GStreamer pipeline & export unified timeline (JSON + SQLite)
python3 scripts/run_pipeline.py --stream-backend gstreamer --det-backend qnn_htp_int8 --reid-backend qnn_htp_int8

# 6. Run full-sequence MTMCT evaluation (Full-INT8 vs FP16 vs Appearance-Only)
python3 scripts/evaluate_mtmct.py --stream-backend gstreamer --start-frame 0 --max-frames 2955

# 7. Render 2x2 demo video (MP4) + animated GIF
python3 scripts/render_demo.py --stream-backend gstreamer --start-frame 1100 --num-frames 300
```

> **Switch precision instantly:** Edit `runtime.detector_backend` in `configs/pipeline.yaml` (`qnn_htp_int8` for **189.8 agg FPS / 0 MB spill**, or `qnn_htp_fp16` for slightly higher `HOTA`/`IDF1`).
> **Simulating live IP cameras:** Run `bash scripts/simulate_rtsp.sh` with `mediamtx` and replace file paths with `rtsp://127.0.0.1:8554/cam_c{0..3}`.
