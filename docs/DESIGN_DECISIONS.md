# Design Decisions & Model Selection Trade-Offs (QCS8550 HTP v73)

This document answers the five core architectural questions behind our **Real-Time Indoor Multi-Camera Person Tracking & Cross-Camera ReID** pipeline using reproducible, hardware-in-the-loop ablations on the **Qualcomm QCS8550 Hexagon NPU (HTP v73, QAIRT `2.48.0.260626`)**.

Raw ablation logs and JSON artifacts: [results/model_ablation.md](../results/model_ablation.md) | [results/model_ablation.json](../results/model_ablation.json) | [results/day1_npu_benchmark.md](../results/day1_npu_benchmark.md) | [results/day3_mtmct_eval.md](../results/day3_mtmct_eval.md).

---

## Executive Summary: Two Pareto-Optimal Operating Points

| Profile | Models (All `W8A8`, `0.00 MB` VTCM spill) | Total Size | HOTA | IDF1 | MOTA | IDSW | 4-Cam Agg FPS |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Ultra-Fast Baseline** (`configs/pipeline.yaml` default) | `YOLOv8n` Split + `OSNet-x0.25` (`MSMT17`) | **4.18 MB** | 31.53% | 35.66% | 75.42% | 49 | **194.9 FPS** (`48.7` sync) |
| **Pareto-Optimal Upgrade** (Recommended) | **`YOLO11n` Split + `OSNet-x1.0` (`Market-1501`)** | **5.76 MB** | **43.13%** | **55.60%** | **78.78%** | **41** | **180.2 FPS** (`45.0` sync) |

> Switching from the baseline to **`YOLO11n W8A8 + OSNet-x1.0 W8A8`** adds **+11.60 pp HOTA**, **+19.94 pp IDF1**, and **+3.36 pp MOTA** while reducing ID switches (`49 → 41`), staying **`1.98×` faster** than our earlier `YOLOv8n FP16` flagship (`90.8 agg FPS`) and **`7.2×` above** 25 FPS/stream real-time.

---

## Q1: Why `YOLOv8n` / `YOLO11n` Split-Head `W8A8` over `YOLOv8s`, `RT-DETR`, or `Faster R-CNN`?

We compiled all three Ultralytics detectors to **Split-Head `W8A8`** on QAIRT 2.48 (`60` indoor calibration frames, per-channel quantization). All three achieved **`0.00 MB` VTCM spill**.

### Single-Model Latency & Fidelity (Pinned `cpu5` Prime 3.19 GHz, `30` warmup + `200` timed)

| Detector (`640×640`, Split `W8A8`) | Size | VTCM Spill | Raw Mean | E2E Mean | E2E FPS | P / R / IoU vs `YOLOv8s` FP32 | P / R / IoU vs `YOLOv8n` FP32 |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- | :--- |
| **`YOLOv8n`** | 3.59 MB | **0.00 MB** | **3.92 ms** | **3.40 ms** | **294.5** | 0.9756 / 0.9357 / 0.8646 | 0.994 / 0.988 / 0.878 |
| **`YOLO11n`** | **3.09 MB** | **0.00 MB** | 4.34 ms | 3.78 ms | 264.7 | **0.9820 / 0.9591 / 0.8681** | 0.970 / 0.982 / 0.868 |
| `YOLOv8s` | 11.15 MB | **0.00 MB** | 4.81 ms | 4.10 ms | 243.7 | **0.9942 / 0.9942 / 0.8934** | 0.942 / 0.976 / 0.875 |

### End-to-End 4-Camera MTMCT Impact (Paired with `OSNet-x1.0 W8A8`, `2,955` sync frames)

| Detector | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLOv8n` (`3.59 MB`) | 35.42 | 60.24 | 20.92 | 44.82 | 75.42 | 49 | **47.4** | **189.7** | —\* |
| **`YOLO11n` (`3.09 MB`)** | **43.13** | **63.55** | **29.28** | **55.60** | **78.78** | **41** | **45.0** | **180.2** | **210.6 MB** |
| `YOLOv8s` (`11.15 MB`) | 33.20 | 60.62 | 18.24 | 40.28 | 77.52 | 42 | 41.2 | 165.0 | 275.2 MB |

*\*Note: `YOLOv8n + OSNet-x1.0` ran inside the multi-model benchmark process after loading FP32 ONNX reference detectors, so its RSS (`499.1 MB`) reflects the cumulative high-water mark rather than standalone runtime RSS (`193.6–210.6 MB` for standalone `W8A8` runs).*

**Key Takeaways:**
- **`YOLOv8n` wins pure raw throughput:** Its pure-convolutional `C2f` backbone avoids self-attention overhead, achieving `3.92 ms` raw / `3.40 ms` E2E (`10.7%` faster raw than `YOLO11n`, `22.7%` faster than `YOLOv8s`).
- **`YOLO11n` is the Pareto-optimal winner:** Despite compiling with QAIRT 2.48 `C2PSA` attention blocks (`+0.38 ms` E2E per frame), `YOLO11n` is **actually smaller** (`3.09 MB` vs `3.59 MB`), achieves higher recall vs `YOLOv8s FP32` (`0.9591` vs `0.9357`), and delivers a massive **`+7.71 pp HOTA` (`35.42% → 43.13%`)** and **`+10.78 pp IDF1` (`44.82% → 55.60%`)** on full 4-camera MTMCT. Tighter detections under occlusion directly improve `DetA` (`+3.31 pp`) and stop downstream track fragmentation (`AssA: 20.92% → 29.28%`, `IDSW: 49 → 41`).
- **Why `YOLOv8s` didn't win MTMCT:** It is `3.6×` larger than `YOLO11n` (`11.15 MB`), slower (`165.0` vs `180.2 agg FPS`), and while its higher raw recall raised `MOTA` over `YOLOv8n` (`77.52%` vs `75.42%`), extra low-angle partial detections under indoor crowding hurt cross-camera association (`HOTA 33.20%`, `IDF1 40.28%`).
- **Why not `RT-DETR` or `Faster R-CNN`?**
  - `RT-DETR` relies on multi-scale global transformer encoder-decoder attention with heavy `Softmax`/`MatMul` graphs that quantize poorly to `W8A8` and incur large latency penalties on mobile NPUs (`HTP v73`) compared to dense convolutions.
  - `Faster R-CNN` is a two-stage detector with dynamic region proposal networks (`RPN`) and `RoIAlign` ops that force CPU/GPU fallback or graph breaks on static-shape QNN HTP context binaries, disqualifying it from 4-stream real-time edge inference.

---

## Q2: Why `OSNet` (`x0.25` / `x1.0`) `W8A8` over `ResNet18 (ImageNet)` or `CLIP`?

We quantized three `256×128 → 512-d` L2-normalized embedding backbones to `W8A8` (`100` indoor person crop calibration samples, all **`0.00 MB` VTCM spill**) and evaluated discriminability on **15 same-person pairs** (same isolated `ByteTrack` ID spaced `Δt = 15–35` frames apart) and **30 different-person pairs** (distinct isolated tracks in the same frame) from `EPFL 6p`.

| ReID Backbone (Pretrain, `W8A8`) | Size | Raw Mean | E2E Mean | Same Cos | Diff Cos | Margin (Same−Diff) | ROC-AUC | 4-Cam MTMCT (`+ YOLOv8n`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **`OSNet-x0.25` (`MSMT17`)** | **0.59 MB** | **0.69 ms** | 1.75 ms | 0.8130 | 0.5584 | **+0.2546** | **0.9667** | `HOTA 31.53%` / `IDF1 35.66%` / `194.9 agg FPS` |
| **`OSNet-x1.0` (`Market-1501`)** | 2.67 MB | 0.83 ms | 2.17 ms | **0.8481** | **0.5159** | **+0.3322** | **0.9689** | **`HOTA 35.42%` / `IDF1 44.82%` / `189.7 agg FPS`** |
| `ResNet18` (`ImageNet-1K`) | 10.77 MB | 0.71 ms | **1.58 ms** | 0.8427 | 0.7375 | `+0.1052` | `0.8978` | `HOTA 33.08%` / `IDF1 39.44%` / `191.4 agg FPS` |

**Why domain-specific Omni-Scale ReID beats generic CNNs & VLMs:**
1. **ImageNet collapse (`ResNet18`):** Trained to separate *"person vs car vs dog"*, `ResNet18` maps **different people to `0.7375` cosine similarity** — yielding a weak `+0.1052` margin (`3.16×` narrower than `OSNet-x1.0`!) and `0.8978` AUC while consuming **`10.77 MB`** (`18×` larger than `OSNet-x0.25`, `4×` larger than `OSNet-x1.0`).
2. **Omni-Scale multi-branch inductive bias (`OSNet`):** Each `OSBlock` aggregates parallel `1×`, `2×`, `3×`, and `4×` depthwise-separable receptive fields with dynamic `ChannelGate` weighting — capturing both **global clothing layout** and **fine-grained local cues** (shoes, bags, stripes) in a fraction of the parameters.
3. **`OSNet-x1.0` vs `OSNet-x0.25` trade-off:** Upgrading from `x0.25` (`0.59 MB`) to `x1.0` (`2.67 MB`) costs only **`+0.16 ms` per 4-camera step** (`1.18 → 1.34 ms`, `-2.7%` aggregate FPS) because adaptive keyframe gating skips `92.5%` of crops — yet it widens the margin from `+0.2546 → +0.3322` and boosts **`IDF1` by `+9.16 pp` (`35.66% → 44.82%`)** and **`HOTA` by `+3.89 pp` (`31.53% → 35.42%`)**.
4. **Why not `CLIP` / ViT-B/16?** Vision-language models are ~`100–350 MB`, orders of magnitude slower on edge NPUs, and designed for **semantic text-image alignment** (open-vocabulary attribute search), NOT instance-level ReID across camera angles. In a modular video-analytics stack, **OSNet handles real-time instance tracking on the edge NPU**, while **VLM/CLIP runs asynchronously for offline semantic indexing**.

---

## Q3: Why Cosine Similarity + L2-Norm + EMA + Ring Buffer (not Euclidean or FAISS)?

- **Cosine vs Euclidean (`L2`):** For L2-normalized embeddings ($\|\mathbf{a}\|_2 = \|\mathbf{b}\|_2 = 1$), Euclidean distance is strictly monotonic with cosine similarity:
  $$\|\mathbf{a} - \mathbf{b}\|_2^2 = 2 - 2(\mathbf{a}^\top \mathbf{b})$$
  Explicitly normalizing embeddings to the unit hypersphere (`F.normalize` inside the graph + `l2_normalize` post-dequant) makes matching invariant to residual `W8A8` output scale jitter and lighting brightness shifts.
- **EMA Gallery + Velocity-Gated Update:** Instead of storing one noisy frame crop, each `global_id` maintains an Exponential Moving Average prototype (`ema_alpha = 0.25`) re-normalized after updates — smoothing out transient motion blur and partial occlusion while gradually adapting to lighting changes across cameras.
- **Exact NumPy MatMul vs `FAISS` / `HNSW`:** Indoor scenes typically hold $G \le 100$ active identities and $M \le 20$ active tracks per frame. Exact similarity computation $M \times G \times 512$ is $< 1\text{M}$ FLOPs (**`< 0.05 ms`** in pure NumPy) with zero index-build overhead, zero C++ vector-DB dependency, and exact scores. `FAISS` / `Qdrant` / `Milvus` belongs in an **offline archive / historical search service**, where queries scan over **tens of thousands to millions** of historical clips and VLM text embeddings.

---

## Q4: Why `ByteTrack` + Adaptive Keyframe ReID + Multi-View Floor Fusion (not `DeepSORT` or Appearance-Only)?

1. **Two-stage association (`ByteTrack` vs `DeepSORT`):** `DeepSORT` invokes the ReID CNN on **every detection in every frame**, saturating edge NPUs during crowded scenes. `ByteTrack` recovers low-confidence occluded detections purely via Kalman + IoU (`1.57 ms` total across 4 cameras, exact pure-NumPy $O(n^3)$ Hungarian solver — zero `SciPy` dependency).
2. **Adaptive Keyframe ReID (`92.5%` NPU calls skipped):** ReID only fires on (a) new track birth, (b) post-occlusion reappearance, or (c) every `K = 15` frames per active track. Across 4 cameras, total ReID compute drops to just **`1.18–1.34 ms` per synchronized step**.
3. **Calibrated Homography Multi-View Fusion:** On `EPFL 6p` (`2,955` sync frames), **Appearance-Only** ReID suffers severe cross-view collapse (**`MOTA -34.03%`**, **`IDF1 19.47%`**, **`IDSW 168`**) because back-views and side-views share ambiguous dark clothing. Adding scaled floor-plane homography (`360×360 → 56×56`, `1.56` cell error) + multi-view clustering raises **`MOTA` to `+75.42%..+78.78%` (`+109–113 pp`)** and cuts `IDSW` by **`3.4–4.1×`** (`168 → 41–49`).

---

## Q5: Hardware-Aware QNN Deployment — Split-Head ONNX, `uint8` Fast-Path & `walt` Scheduler Pitfall

1. **Split-Head ONNX unlocks true `W8A8`:** Fused YOLO `output0 [1,84,8400]` puts `[0..640]` pixel boxes and `[0..1]` class probabilities on a single 8-bit scale (`~2.51`), rounding person confidence scores to `0`. Removing only the final `Concat` node (`/model.22/Concat_3`) creates two independent tensors — `boxes [1,4,8400]` (`scale ≈ 2.54`) and `scores [1,80,8400]` (`scale ≈ 0.00367`) — with **`0.00e+00` FP32 equivalence error**. Result on `YOLOv8n`: VTCM spill drops **`7.47 MB → 0.00 MB`**, binary shrinks **`7.71 MB → 3.59 MB`**, and raw latency drops **`10.46 ms → 7.29 ms`** (`3.92 ms` pinned `cpu5`).
2. **Direct `uint8` C ABI Fast-Path (`qnn_runner_infer_u8`):** Profiling revealed `W8A8` graphs accept `UFIXED_POINT_8` with `scale = 1/255, offset = 0`. Passing raw `uint8` RGB frames directly into `libqnn_runner.so` eliminates a redundant `uint8 → float32/255 → ×255 → uint8` round-trip over `1.23M` elements per frame, doubling end-to-end 4-camera throughput (**`90.8 → 189.8 agg FPS`** vs `FP16`).
3. **QCS8550 `walt` Scheduler Finding (Benchmark Integrity):** During initial unpinned single-model microbenchmarks, `YOLOv8n` intermittently measured `7.04 ms` E2E while `YOLO11n` measured `4.04 ms` — switching randomly on repeat runs (`4.05 ms` vs `7.25 ms`). Pinning single-threaded microbenchmarks to **`cpu5` (Prime 3.19 GHz)** exposed the root cause: the Linux `walt` governor migrated the Python host preprocessing thread onto **`cpu0-2` (LITTLE 557 MHz)**. Pinning **only** the single-model microbenchmark (never the multi-threaded GStreamer decoder pipeline) produced clean monotonic latencies (`std = 0.03–0.29 ms`) matching full 4-camera throughput order (`YOLOv8n 189.7 > YOLO11n 180.2 > YOLOv8s 165.0 agg FPS`).

---

## 6. Scalability & High-Density Stress-Test (`Wildtrack` 7-Cam `1080p` + `G = 2,000` IDs)

Raw data: [results/scale_and_failure_analysis.md](../results/scale_and_failure_analysis.md) | [results/scale_and_failure_analysis.json](../results/scale_and_failure_analysis.json).

### 6.1 Wildtrack 7-Camera `1920×1080` Unscripted Plaza (`50` timesteps = `350` HD frames)

We streamed `50` synchronized timesteps (`2 FPS` cadence, `1920×1080` PNGs) across all **7 calibrated cameras (`C1..C7`)** from EPFL's official Wildtrack archive (`calibration sanity check: mean_err = 0.109 m / 10.9 cm` across `141` GT bounding boxes). Scene density averages **`23.26` people/frame** (peak **`40`**, **`70` unique GT IDs** — **`11.7×` more identities** than `EPFL 6p`).

| Configuration (All `W8A8`, `0 MB` Spill) | HOTA @0.5m / @1.0m | IDF1 @0.5m / @1.0m | MOTA @0.5m / @1.0m | IDSW @1.0m | ReID (`7×`) | Assoc | Total (excl. PNG) | Skip | Agg FPS |
| :--- | :---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `YOLO11n` + `OSNet-x1.0` (**Before**: Unoptimized) | 10.77% / 17.54% | 19.47% / 24.05% | -28.89% / -3.10% | 225 | 32.85 ms | 14.06 ms | 82.63 ms | 57.0% | 84.7 FPS |
| **`YOLO11n` + `OSNet-x1.0` (After: Best-View-1 + ROI + Gate)** | **14.27% / 23.65%** | **28.43% / 33.86%** | **-4.99% / +19.09%** | **162** | **11.24 ms** | **4.80 ms** | **53.41 ms** | **88.2%** | **131.1 FPS** |
| **`YOLOv8n` + `OSNet-x0.25` (After: Best-View-1 + ROI + Gate)** | 13.75% / 23.46% | 28.74% / **34.63%** | -5.76% / **+22.18%** | **160** | **10.78 ms** | **5.35 ms** | **49.78 ms** | **89.7%** | **140.6 FPS** |

**What Caused the Before → After Jump (`YOLO11n + OSNet-x1.0`):**
1. **Cluster-Level Best-View-1 ReID (`reid: 32.85 → 11.24 ms`, `skip: 57.0% → 88.2%`):** Instead of running `OSNet` independently on 4–7 camera views of the same person, we cluster floor projections first and invoke `OSNet` **only on the single sharpest/largest crop per cluster** every `K=4` timesteps (`mark_cluster_extracted` shares recency across sibling views).
2. **Scale-Aware Spatial Gate + Vectorized BLAS/Top-K Association (`assoc: 14.06 → 4.80 ms`, `IDSW: 225 → 162`):** Replaced the hardcoded EPFL cell-scale gate (`4.0–10.0`, which became a `5.5 m` plaza-wide gate on Wildtrack) with metric-aware `base_gate = 0.80 m / max_gate = 2.20 m`, single BLAS `cl_embs @ id_embs.T` matmuls, and exact multi-prototype `recent_embeddings` re-entry in Stage B (**zero regression on `EPFL 6p`**: exact `43.13% HOTA / 55.60% IDF1 / 78.78% MOTA / 41 IDSW`).
3. **Strict Plaza ROI + Multi-View Consensus (`FP: 613 → 331`, `MOTA @1.0m: -3.10% → +19.09%`):** Tightening `margin_m = 0.0`, `det_conf = 0.45`, and requiring `min_confirm_views = 2` (`allow_single_view_spawn = False`) eliminated `46.0%` of false positives (`multiview_split_duplicate: 287 → 140`, `far_ghost: 326 → 191`).

### 6.2 Gallery Scalability Stress-Test on QCS8550 (`M = 20` active tracks, `512-d` L2-norm)

| Gallery Size `G` | Embedding RAM | Naive Hungarian Mean (p95) | Top-K (`K=10`) + Cap (`60`) Mean (p95) | Speedup |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 0.02 MB | 0.23 ms (`0.25`) | **0.23 ms** (`0.25`) | 0.98× |
| 100 | 0.20 MB | 1.66 ms (`1.72`) | **1.07 ms** (`1.13`) | 1.54× |
| 500 | 0.98 MB | 12.25 ms (`25.26`) | **1.97 ms** (`6.18`) | **6.24×** |
| 1,000 | 1.95 MB | 26.34 ms (`35.46`) | **2.80 ms** (`6.94`) | **9.42×** |
| **2,000** | **3.91 MB** | 56.10 ms (`68.53`) | **4.20 ms** (`7.50`) | **13.36×** |

### 6.3 Projected Multi-Camera Capacity (Single QCS8550, Measured Compute Budget)

- **Indoor `360×288` (`1–6` people, `YOLO11n + OSNet-x1.0`):** `4` cams @ **`46.5 FPS`** | `7` cams @ **`26.6 FPS`** | `8` cams @ `23.3 FPS` | **`12` cams @ `15.5 FPS` (≥15 FPS CCTV)**.
- **Dense HD `1080p` (`15–35` people, `YOLO11n + OSNet-x1.0`, Optimized):** **`4` cams @ `32.8 FPS` (≥25 FPS Live)** | **`7` cams @ `18.7 FPS` (≥15 FPS CCTV)** | **`8` cams @ `16.4 FPS` (≥15 FPS CCTV)**.

---

## 7. Quantitative Failure Mode Analysis & Engineering Roadmap

### 7.1 `EPFL 6p` Density Split (`YOLO11n W8A8 + OSNet-x1.0 W8A8`, `115` GT keyframes)

| Density Subset | Keyframes | HOTA | IDF1 | MOTA | Precision | Recall | IDSW |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Low / Moderate (`1–3` people)** | 43 | **68.77%** | **91.01%** | **91.95%** | **94.51%** | **98.85%** | **1** |
| High (`4–6` people) | 72 | 39.94% | 49.64% | 75.84% | 88.68% | 98.71% | 40 |
| **Overall (`0..2954`)** | 115 | **43.13%** | **55.60%** | **78.78%** | 89.69% | 98.74% | 41 |

> **97.6% of all `IDSW` (`40 / 41`) occur during high-density periods (`4–6` people).** In low-to-moderate scenes (`1–3` people), the exact same Full-INT8 pipeline achieves **`91.01% IDF1` / `91.95% MOTA` / `1 IDSW`**.

### 7.2 Root-Cause Breakdown (`IDSW`, `FN`, `FP`)

| Dataset | Error | Total | Root-Cause Breakdown | Primary Fix |
| :--- | :--- | ---: | :--- | :--- |
| **EPFL `6p`** (`max_dist=6.0` cells) | `IDSW` | 41 | `other_drift=37`, `crowd_crossing=2`, `post_fn_reappear=2` | Higher-quality ReID gallery (multi-prototype bank instead of single EMA) + tighter velocity/appearance gating when `≥4` tracks overlap |
| **EPFL `6p`** | `FN` | 6 | `isolated_miss=6`, `occluded_crowded=0` | `Recall=98.74%` — detector is already near ceiling |
| **EPFL `6p`** | `FP` | 54 | `far_ghost=31`, `multiview_split_duplicate=23` | Require `≥2`-camera consensus before confirming new `global_id` inside overlapping ROI |
| **Wildtrack `1080p` (After)** (`max_dist=1.0 m`) | `IDSW` | 162 | **`crowd_crossing=109 (67.3%)`**, `other_drift=22`, `post_fn_reappear=20`, `boundary_reentry=11` | 2D→3D ground-plane joint assignment (appearance + motion) + multi-prototype ReID bank fine-tuned with Triplet/ArcFace loss |
| **Wildtrack `1080p` (After)** | `FN` | 448 | **`occluded_crowded=273 (60.9%)`**, `isolated_miss=175 (39.1%)` | Higher detector resolution / tiled `1080p` inference (since `640×640` letterbox shrinks `1080p` people `3×`) |
| **Wildtrack `1080p` (After)** | `FP` | 331 | `far_ghost=191 (57.7%)` (down from `326`), **`multiview_split_duplicate=140 (42.3%)`** (down from `287`) | Learn automatic plaza polygon ROI mask + batched ReID fine-tuning to collapse remaining duplicates |

