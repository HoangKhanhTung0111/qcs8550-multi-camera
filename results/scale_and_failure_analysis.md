# Scalability, High-Density Wildtrack (7-Cam 1080p) & Failure Mode Analysis

- **Device:** `aarch64` / QCS8550 Hexagon NPU (HTP v73, QAIRT `2.48.0.260626`)
- **Timestamp (UTC):** `2026-12-26T16:13:39.836378+00:00`

## 1. Wildtrack 7-Camera `1920×1080` High-Density Benchmark (`W8A8`, `0 MB` VTCM Spill)

- **Dataset:** `50` synchronized timesteps (`2 FPS` cadence) × `7` HD cameras (`1920x1080` = `350` frames)
- **Scene Density:** Avg **`23.26`** / Max **`40`** people per frame (**`70` unique GT IDs**, ~`10.33` detections/cam)

| Configuration | HOTA @0.5m | IDF1 @0.5m | MOTA @0.5m | HOTA @1.0m | IDF1 @1.0m | MOTA @1.0m | IDSW @1.0m | ReID Skip | Sync FPS | Agg FPS (7-cam) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n W8A8 + OSNet-x1.0 W8A8** | 10.77% | 19.47% | -28.89% | **17.54%** | **24.05%** | **-3.10%** | 225 | 57.0% | 10.8 | **75.9** |
| **YOLOv8n W8A8 + OSNet-x0.25 W8A8** | 10.34% | 20.59% | -31.38% | **17.07%** | **24.07%** | **-5.50%** | 247 | 57.8% | 11.2 | **78.3** |

### Wildtrack 7-Cam `1080p` Compute Stage Breakdown (ms, excl. PNG disk read)

| Configuration | Detect (7× 1080p) | Track (7× ByteTrack) | Adaptive ReID | Assoc (Cluster+Hung) | Compute Total | PNG Disk Read (ref) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n W8A8 + OSNet-x1.0 W8A8** | 32.08 | 5.16 | 33.86 | 21.14 | **92.24** | 212.52 |
| **YOLOv8n W8A8 + OSNet-x0.25 W8A8** | 28.90 | 6.09 | 32.74 | 21.68 | **89.42** | 210.43 |

## 2. Gallery Scalability Stress-Test (`M = 20` active tracks, `512-d` L2-norm embeddings)

| Gallery Size `G` | Embedding RAM | Naive Hungarian Mean (ms) | Naive p95 (ms) | Top-K (`K=10`) + Cap (`60`) Mean (ms) | Gated p95 (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.02 MB | 0.24 | 0.28 | **0.23** | 0.23 | **1.05×** |
| 50 | 0.10 MB | 0.79 | 0.84 | **0.81** | 0.89 | **0.97×** |
| 100 | 0.20 MB | 1.58 | 1.65 | **1.03** | 1.07 | **1.53×** |
| 250 | 0.49 MB | 6.21 | 18.50 | **2.13** | 7.19 | **2.92×** |
| 500 | 0.98 MB | 10.95 | 23.64 | **2.92** | 6.34 | **3.75×** |
| 1,000 | 1.95 MB | 29.93 | 36.31 | **2.56** | 7.04 | **11.70×** |
| 2,000 | 3.91 MB | 63.05 | 72.98 | **3.15** | 7.47 | **19.99×** |

## 3. Projected Multi-Camera Capacity on Single QCS8550 (Measured Compute Budget)

| Workload | Cameras | Est. Step (ms) | Max FPS / Cam | ≥15 FPS CCTV | ≥25 FPS Live |
| :--- | ---: | ---: | ---: | :---: | :---: |
| EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0) | 4 | 21.4 | **46.7** | YES | YES |
| EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0) | 7 | 37.5 | **26.7** | YES | YES |
| EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0) | 8 | 42.8 | **23.4** | YES | NO |
| EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0) | 12 | 64.2 | **15.6** | YES | NO |
| Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0) | 4 | 52.7 | **19.0** | YES | NO |
| Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0) | 7 | 92.2 | **10.8** | NO | NO |
| Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0) | 8 | 105.4 | **9.5** | NO | NO |
| Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0) | 12 | 158.1 | **6.3** | NO | NO |

## 4. Quantitative Failure Mode Analysis (`YOLO11n W8A8 + OSNet-x1.0 W8A8`)

### EPFL `6p` Density Split (`2,955` sync frames, `115` GT keyframes)

| Subset | Keyframes | HOTA | IDF1 | MOTA | Precision | Recall | IDSW |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Low/Moderate Density (`1–3` GT) | 43 | **68.77%** | **91.01%** | **91.95%** | 94.51% | 98.85% | 1 |
| High Density (`4–6` GT) | 72 | 39.94% | 49.64% | 75.84% | 88.68% | 98.71% | 40 |
| **Overall (`0..2954`)** | 115 | **43.13%** | **55.60%** | **78.78%** | 89.69% | 98.74% | 41 |

### Root-Cause Breakdown (`IDSW`, `FN`, `FP`)

| Dataset | Metric | Total | Breakdown |
| :--- | :--- | ---: | :--- |
| **EPFL `6p`** (`max_dist=6.0` cells) | `IDSW` | 41 | `post_fn_reappear=2`, `crowd_crossing=2`, `boundary_reentry=0`, `other_drift=37` |
| **EPFL `6p`** (`max_dist=6.0` cells) | `FN` | 6 | `occluded_crowded=0`, `isolated_miss=6` |
| **EPFL `6p`** (`max_dist=6.0` cells) | `FP` | 54 | `multiview_split_duplicate=23`, `far_ghost=31` |
| **Wildtrack `1080p`** (`max_dist=1.0 m`) | `IDSW` | 225 | `post_fn_reappear=33`, `crowd_crossing=131`, `boundary_reentry=25`, `other_drift=36` |
| **Wildtrack `1080p`** (`max_dist=1.0 m`) | `FN` | 361 | `occluded_crowded=221`, `isolated_miss=140` |
| **Wildtrack `1080p`** (`max_dist=1.0 m`) | `FP` | 613 | `multiview_split_duplicate=287`, `far_ghost=326` |
