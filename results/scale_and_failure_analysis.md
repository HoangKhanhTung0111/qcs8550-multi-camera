# Scalability, High-Density Wildtrack (7-Cam 1080p) & Failure Mode Analysis

- **Device:** `aarch64` / QCS8550 Hexagon NPU (HTP v73, QAIRT `2.48.0.260626`)
- **Timestamp (UTC):** `2026-12-26T16:32:52.420345+00:00`

## 1. Wildtrack 7-Camera `1920×1080` High-Density Benchmark (`W8A8`, `0 MB` VTCM Spill)

- **Dataset:** `50` synchronized timesteps (`2 FPS` cadence) × `7` HD cameras (`1920x1080` = `350` frames)
- **Scene Density:** Avg **`23.26`** / Max **`40`** people per frame (**`70` unique GT IDs**, ~`10.33` detections/cam)

| Configuration | HOTA @0.5m | IDF1 @0.5m | MOTA @0.5m | HOTA @1.0m | IDF1 @1.0m | MOTA @1.0m | IDSW @1.0m | ReID Skip | Sync FPS | Agg FPS (7-cam) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n + OSNet-x1.0 (Before: Unoptimized)** | 10.77% | 19.47% | -28.89% | **17.54%** | **24.05%** | **-3.10%** | 225 | 57.0% | 12.1 | **84.7** |
| **YOLO11n + OSNet-x1.0 (After: Best-View-1 + ROI + Gate)** | 14.27% | 28.43% | -4.99% | **23.65%** | **33.86%** | **19.09%** | 162 | 88.2% | 18.7 | **131.1** |
| **YOLOv8n + OSNet-x0.25 (After: Best-View-1 + ROI + Gate)** | 13.75% | 28.74% | -5.76% | **23.46%** | **34.63%** | **22.18%** | 160 | 89.7% | 20.1 | **140.6** |

### Wildtrack 7-Cam `1080p` Compute Stage Breakdown (ms, excl. PNG disk read)

| Configuration | Detect (7× 1080p) | Track (7× ByteTrack) | Adaptive ReID | Assoc (Cluster+Hung) | Compute Total | PNG Disk Read (ref) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **YOLO11n + OSNet-x1.0 (Before: Unoptimized)** | 30.85 | 4.87 | 32.85 | 14.06 | **82.63** | 227.22 |
| **YOLO11n + OSNet-x1.0 (After: Best-View-1 + ROI + Gate)** | 32.51 | 4.87 | 11.24 | 4.80 | **53.41** | 220.14 |
| **YOLOv8n + OSNet-x0.25 (After: Best-View-1 + ROI + Gate)** | 27.72 | 5.94 | 10.78 | 5.35 | **49.78** | 217.73 |

## 2. Gallery Scalability Stress-Test (`M = 20` active tracks, `512-d` L2-norm embeddings)

| Gallery Size `G` | Embedding RAM | Naive Hungarian Mean (ms) | Naive p95 (ms) | Top-K (`K=10`) + Cap (`60`) Mean (ms) | Gated p95 (ms) | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 | 0.02 MB | 0.23 | 0.25 | **0.23** | 0.25 | **0.98×** |
| 50 | 0.10 MB | 0.86 | 0.90 | **0.86** | 0.91 | **1.01×** |
| 100 | 0.20 MB | 1.66 | 1.72 | **1.07** | 1.13 | **1.54×** |
| 250 | 0.49 MB | 7.86 | 19.44 | **2.63** | 7.08 | **2.99×** |
| 500 | 0.98 MB | 12.25 | 25.26 | **1.97** | 6.18 | **6.24×** |
| 1,000 | 1.95 MB | 26.34 | 35.46 | **2.80** | 6.94 | **9.42×** |
| 2,000 | 3.91 MB | 56.10 | 68.53 | **4.20** | 7.50 | **13.36×** |

## 3. Projected Multi-Camera Capacity on Single QCS8550 (Measured Compute Budget)

| Workload | Cameras | Est. Step (ms) | Max FPS / Cam | ≥15 FPS CCTV | ≥25 FPS Live |
| :--- | ---: | ---: | ---: | :---: | :---: |
| EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0) | 4 | 21.5 | **46.5** | YES | YES |
| EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0) | 7 | 37.6 | **26.6** | YES | YES |
| EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0) | 8 | 43.0 | **23.3** | YES | NO |
| EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0) | 12 | 64.5 | **15.5** | YES | NO |
| Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0) | 4 | 30.5 | **32.8** | YES | YES |
| Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0) | 7 | 53.4 | **18.7** | YES | NO |
| Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0) | 8 | 61.0 | **16.4** | YES | NO |
| Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0) | 12 | 91.6 | **10.9** | NO | NO |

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
| **Wildtrack `1080p` (Optimized)** (`max_dist=1.0 m`) | `IDSW` | 162 | `post_fn_reappear=20`, `crowd_crossing=109`, `boundary_reentry=11`, `other_drift=22` |
| **Wildtrack `1080p` (Optimized)** (`max_dist=1.0 m`) | `FN` | 448 | `occluded_crowded=273`, `isolated_miss=175` |
| **Wildtrack `1080p` (Optimized)** (`max_dist=1.0 m`) | `FP` | 331 | `multiview_split_duplicate=140`, `far_ghost=191` |
