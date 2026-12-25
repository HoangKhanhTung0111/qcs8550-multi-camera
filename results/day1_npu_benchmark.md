# Day 1 Benchmark — CPU (ONNX Runtime FP32) vs QCS8550 Hexagon NPU (QNN HTP v73)

- **Device:** `aarch64` / `Linux-5.15.170-qki-consolidate-android13-8-gc89036d1e64a-dirty-aarch64-with-glibc2.35`
- **SDK / Runtime:** QAIRT `2.48.0.260626` (HTP `v73`), ONNX Runtime `1.23.2`
- **Protocol:** `20` warmup + `200` timed iterations (`HTP BURST` mode)
- **Timestamp (UTC):** `2026-12-25T18:13:30.533813+00:00`

## 1. YOLOv8n Person Detection (`640×640`)

| Backend | Precision | Size (MB) | VTCM Spill | Raw Mean (ms) | p50 (ms) | p95 (ms) | Raw FPS | Speedup vs CPU | E2E Mean (ms) | Precision vs FP32 | Recall vs FP32 | Mean Box IoU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx_cpu` | `fp32` | 12.26 | 0.00 MB | 127.93 | 127.97 | 130.23 | 7.8 | **1.00×** | 139.79 | 1.0000 | 1.0000 | 1.0000 |
| `qnn_htp_fp16` | `fp16` | 7.71 | 7.47 MB | 10.46 | 10.69 | 11.52 | 95.6 | **12.23×** | 19.34 | 1.0000 | 1.0000 | 0.9936 |
| `qnn_htp_w8a16` | `w8a16` | 3.75 | 0.00 MB | 18.16 | 18.14 | 20.44 | 55.1 | **7.04×** | 21.27 | 1.0000 | 0.9939 | 0.9738 |
| `qnn_htp_int8` | `w8a8_split_head` | 3.59 | 0.00 MB | 7.29 | 7.52 | 8.06 | 137.2 | **17.55×** | 4.00 | 0.9939 | 0.9879 | 0.8778 |

## 2. OSNet-x0.25 Person ReID (`256×128`, 512-d embedding)

| Backend | Precision | Size (MB) | VTCM Spill | Raw Mean (ms) | p50 (ms) | p95 (ms) | Raw FPS | Speedup vs CPU | E2E Mean (ms) | Mean Cos vs FP32 | Min Cos vs FP32 | Same vs Diff Margin |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx_cpu` | `fp32` | 0.85 | 0.00 MB | 5.18 | 5.23 | 5.54 | 192.9 | **1.00×** | 6.00 | 1.0000 | 1.0000 | +0.3792 |
| `qnn_htp_fp16` | `fp16` | 1.16 | 0.00 MB | 1.43 | 1.39 | 1.70 | 701.1 | **3.63×** | 3.28 | 0.9979 | 0.9951 | +0.3828 |
| `qnn_htp_int8` | `w8a8` | 0.59 | 0.00 MB | 1.34 | 1.29 | 1.72 | 747.3 | **3.87×** | 1.67 | 0.9927 | 0.9796 | +0.3780 |

## Key Engineering Findings
- **Full-INT8 (`W8A8`) YOLOv8n Unlocked via Split-Head ONNX:** Fused `YOLOv8n` `W8A8` collapsed `output0` confidence scores to `0` because `[0..640]` box coordinates shared one 8-bit scale (`~2.51`) with `[0..1]` class probabilities. Removing the final `Concat` node into separate `boxes [1,4,8400]` (`scale=2.54`) and `scores [1,80,8400]` (`scale=0.00367`) outputs unlocks **0.00 MB VTCM spill**, **`17.55×` raw speedup**, and **`4.00 ms` E2E (`250 FPS`)** using `qnn_runner_infer_u8`!
- **Why E2E (`4.00 ms`) beats Raw (`7.29 ms`) on `W8A8`:** `detect()` uses the zero-overhead **`qnn_runner_infer_u8`** fast path (passing raw `uint8` RGB pixels directly to QNN since `scale=1/255, offset=0`), skipping the redundant `float32 → uint8` host quantization loop that `predict_raw()` runs over 1.23M elements.
- **ARM NEON Host I/O Optimization:** Replaced scalar `std::lrintf` in `qnn_runner.cpp` with auto-vectorizable float math (`-O3 -ffast-math -ftree-vectorize -march=armv8.2-a`).
- **OSNet-x0.25 W8A8:** Fits completely in Hexagon VTCM (`0.00 MB` spill, `0.59 MB` binary), runs at **`1.34 ms` raw (`747.3 FPS`) / `1.67 ms` E2E**, and preserves **`0.9927`** mean cosine similarity vs FP32.
- **Peak Process RSS:** `191.8 MB`
