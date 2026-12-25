# Day 3 MTMCT Evaluation — EPFL Laboratory (4 Indoor Cameras, Full Sequence)

- **Dataset:** `epfl_lab_6p` (`frames 0..2954`, `115` GT keyframes @ step 25, 6 real people)
- **Stream Backend:** `gstreamer` (4 synchronized indoor streams)
- **Ground-Plane Match Radius:** `6.0` grid cells (out of `56×56` room grid)
- **Timestamp (UTC):** `2026-12-25T15:14:31.226121+00:00`

## Cross-Camera Tracking Accuracy & Real-Time Throughput (QCS8550 Hexagon NPU HTP v73)

| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Pred IDs (GT=6) | Cross-Cam IDs | Sync FPS | Agg FPS (4-cam) | ReID Skip (%) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NPU FP16 Det + W8A8 ReID + Homography** | **34.83** | 60.48 | 20.10 | **42.06** | 72.48 | 61 | 25 | 29 | 22.6 | 90.3 | 92.5 | 208.5 |
| **NPU FP16 Det + W8A8 ReID (Appearance Only)** | **16.47** | 32.65 | 8.37 | **19.47** | -34.03 | 168 | 38 | 23 | 23.5 | 93.9 | 92.5 | 275.4 |

## Stage Breakdown per Synchronized 4-Camera Step (ms)

| Configuration | Decode (GStreamer) | Detect (4× YOLOv8n) | Track (4× ByteTrack) | Adaptive ReID (OSNet) | Assoc (Hungarian+EMA) | Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NPU FP16 Det + W8A8 ReID + Homography** | 0.63 | 38.14 | 1.84 | 1.52 | 1.98 | **44.28** |
| **NPU FP16 Det + W8A8 ReID (Appearance Only)** | 0.60 | 38.05 | 1.87 | 1.54 | 0.35 | **42.59** |

## Diagnostic Breakdown (Flagship Config: NPU FP16 Det + W8A8 ReID + Homography)

| Evaluation Scope | HOTA (%) | DetA (%) | AssA (%) | LocA (%) | IDF1 (%) | MOTA (%) | IDSW | Precision / Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Full Sequence (`0..2954`, up to 6 people crossing)** | 34.83 | 60.48 | 20.10 | 80.31 | 42.06 | 72.48 | 61 | 88.16% / 98.53% |
| **Moderate Density (`100..1500`, 1–4 people)** | **48.19** | **64.86** | **35.83** | — | **63.79** | **82.52** | **8** | — |
| **Oracle-ID Upper Bound (`0..2954`, same QCS8550 dets)** | 64.66 | 60.48 | 69.13 | 80.31 | 93.06 | 85.29 | 0 | 88.16% / 98.53% |

## Key Notes
- Calibration fix: `calibration-6p.txt` `H_ground` projects onto a `360×360` canvas, scaled by `56/360` to align with `gt_lab_6p.txt`'s `56×56` room grid (**1.56 cells** mean localization error across all 4 cameras, **98.53% Recall**).
- Multi-view floor-plane fusion vs Appearance-Only raises **MOTA from `-34.03%` to `+72.48%`**, more than doubles **HOTA (`16.47% → 34.83%`)** and **IDF1 (`19.47% → 42.06%`)**, and cuts **IDSW by 2.75× (`168 → 61`)** at **90.3 aggregate FPS**.
- Evaluation follows CVPR/AI City Track 1 methodology: detections from all 4 cameras are fused per `global_id` onto the room floor plane, so split identities across cameras directly incur FP/IDSW penalties. The Oracle-ID check shows detection & localization are already strong (`98.53%` recall); future gains come primarily from upgrading the lightweight `OSNet-x0.25` backbone (e.g., `OSNet-AIN` or part-based ReID) for dense 6-person crossings in low-res `360×288` footage.
- **Note on `Cross-Cam IDs`:** `num_pred_ids` counts predicted IDs appearing on annotated GT keyframes (`25`), while `cross_cam_ids` counts all tracklets observed across `>=2` cameras over the full 2,955 frames (`29`, including short unannotated-frame segments).
