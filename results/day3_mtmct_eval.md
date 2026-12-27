# Day 3 MTMCT Evaluation — EPFL Laboratory (4 Indoor Cameras, Full Sequence)

- **Dataset:** `epfl_lab_6p` (`frames 0..2954`, `115` GT keyframes @ step 25, 6 real people)
- **Stream Backend:** `gstreamer` (4 synchronized indoor streams)
- **Ground-Plane Match Radius:** `6.0` grid cells (out of `56×56` room grid)
- **Timestamp (UTC):** `2026-12-25T18:18:53.195773+00:00`

## Cross-Camera Tracking Accuracy & Real-Time Throughput (QCS8550 Hexagon NPU HTP v73)

| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Pred IDs (GT=6) | Cross-Cam IDs | Sync FPS | Agg FPS (4-cam) | ReID Skip (%) | Peak RSS (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NPU Full-INT8 (W8A8 Split Det + W8A8 ReID) + Homography** | **31.53** | 60.24 | 16.58 | **35.66** | 75.42 | 49 | 22 | 30 | 47.4 | 189.8 | 92.5 | 193.6 |
| **NPU FP16 Det + W8A8 ReID + Homography** | **34.83** | 60.48 | 20.10 | **42.06** | 72.48 | 61 | 25 | 29 | 22.7 | 90.8 | 92.5 | 270.8 |
| **NPU FP16 Det + W8A8 ReID (Appearance Only)** | **16.47** | 32.65 | 8.37 | **19.47** | -34.03 | 168 | 38 | 23 | 23.5 | 93.9 | 92.5 | 303.2 |

## Stage Breakdown per Synchronized 4-Camera Step (ms)

| Configuration | Decode (GStreamer) | Detect (4× YOLOv8n) | Track (4× ByteTrack) | Adaptive ReID (OSNet) | Assoc (Hungarian+EMA) | Total |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **NPU Full-INT8 (W8A8 Split Det + W8A8 ReID) + Homography** | 0.51 | 16.18 | 1.57 | 1.21 | 1.49 | **21.08** |
| **NPU FP16 Det + W8A8 ReID + Homography** | 0.60 | 38.03 | 1.81 | 1.46 | 2.01 | **44.07** |
| **NPU FP16 Det + W8A8 ReID (Appearance Only)** | 0.62 | 38.15 | 1.86 | 1.47 | 0.35 | **42.61** |

## Key Notes
- **Full-INT8 (`W8A8` Split-Head + `W8A8` ReID + `u8` fast-path):** Total 4-camera step drops from **`44.07 ms` → `21.08 ms`** (**`47.4 sync FPS / 189.8 agg FPS`** — **`2.09×` faster** than FP16 and **`1.58×` above 30 FPS/cam real-time!**), reduces peak RSS from `270.8 MB` → **`193.6 MB`**, achieves **`0.00 MB` VTCM spill** on both models, and improves **MOTA (`72.48% → 75.42%`)** and **IDSW (`61 → 49`)**.
- **Calibration fix:** `calibration-6p.txt` `H_ground` projects onto a `360×360` canvas, scaled by `56/360` to align with `gt_lab_6p.txt`'s `56×56` room grid (**`1.56–1.57 cells`** mean localization error across all 4 cameras).
- **Trade-off note:** `FP16 Det + W8A8 ReID` keeps slightly higher `HOTA` (`34.83%` vs `31.53%`) and `IDF1` (`42.06%` vs `35.66%`) because FP16 detection box IoU is `0.9936` vs `0.8778` for W8A8 Split-Head. Switch anytime via `runtime.detector_backend` in `configs/pipeline.yaml`.
- Evaluation follows standard Multi-Camera Tracking (MTMCT) evaluation methodology: detections from all 4 cameras are fused per `global_id` onto the room floor plane, so split identities across cameras directly incur FP/IDSW penalties in **HOTA**, **IDF1**, and **MOTA**.
