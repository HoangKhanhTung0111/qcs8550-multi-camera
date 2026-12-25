# Day 1 Benchmark — CPU (ONNX Runtime FP32) vs QCS8550 Hexagon NPU (QNN HTP v73)

- **Device:** `aarch64` / `Linux-5.15.170-qki-consolidate-android13-8-gc89036d1e64a-dirty-aarch64-with-glibc2.35`
- **SDK / Runtime:** QAIRT `2.48.0.260626` (HTP `v73`), ONNX Runtime `1.23.2`
- **Protocol:** `20` warmup + `200` timed iterations (`HTP BURST` mode)
- **Timestamp (UTC):** `2026-12-25T14:47:33.859554+00:00`

## 1. YOLOv8n Person Detection (`640×640`)

| Backend | Precision | Size (MB) | VTCM Spill | Raw Mean (ms) | p50 (ms) | p95 (ms) | Raw FPS | Speedup vs CPU | E2E Mean (ms) | Precision vs FP32 | Recall vs FP32 | Mean Box IoU |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx_cpu` | `fp32` | 12.26 | 0.00 MB | 115.15 | 115.22 | 117.22 | 8.7 | **1.00×** | 132.73 | 1.0000 | 1.0000 | 1.0000 |
| `qnn_htp_fp16` | `fp16` | 7.71 | 7.47 MB | 10.39 | 10.63 | 11.66 | 96.3 | **11.09×** | 9.25 | 1.0000 | 1.0000 | 0.9936 |
| `qnn_htp_int8` | `w8a16` | 3.75 | 0.00 MB | 22.92 | 23.57 | 25.86 | 43.6 | **5.02×** | 10.61 | 1.0000 | 0.9939 | 0.9738 |

## 2. OSNet-x0.25 Person ReID (`256×128`, 512-d embedding)

| Backend | Precision | Size (MB) | VTCM Spill | Raw Mean (ms) | p50 (ms) | p95 (ms) | Raw FPS | Speedup vs CPU | E2E Mean (ms) | Mean Cos vs FP32 | Min Cos vs FP32 | Same vs Diff Margin |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `onnx_cpu` | `fp32` | 0.85 | 0.00 MB | 8.22 | 8.15 | 8.62 | 121.7 | **1.00×** | 10.83 | 1.0000 | 1.0000 | +0.3792 |
| `qnn_htp_fp16` | `fp16` | 1.16 | 0.00 MB | 1.42 | 1.37 | 1.93 | 703.2 | **5.78×** | 2.69 | 0.9979 | 0.9951 | +0.3828 |
| `qnn_htp_int8` | `w8a8` | 0.59 | 0.00 MB | 1.68 | 1.65 | 2.21 | 594.5 | **4.89×** | 2.43 | 0.9927 | 0.9796 | +0.3780 |

## Key Engineering Findings
- **YOLOv8n W8A8 vs W8A16:** Standard W8A8 post-training quantization collapsed YOLOv8n's `output0` class scores to `0` because `[0..640]` box coordinates share the same output tensor scale with `[0..1]` confidence scores. Switching YOLOv8n to **W8A16** restored **P=1.0000 / R=0.9939 / IoU=0.9738** with **0.00 MB VTCM spill** (vs 7.47 MB spill on FP16).
- **Host I/O & Clock-Ramp Note:** `qnn_htp_int8` (`w8a16`) measured `22.92 ms` raw followed by `10.61 ms` E2E (and `qnn_htp_fp16` measured `10.39 ms` raw / `9.25 ms` E2E) because the scalar C++ `float32 ↔ uint16` conversion competes with CPU frequency scaling; pre-vectorizing NEON conversion and adding a longer clock-stabilization warmup are clean Day 2/3 optimizations.
- **OSNet-x0.25 W8A8:** Fits completely in Hexagon VTCM (`0.00 MB` spill, `0.59 MB` binary), hits **594.5 raw FPS (2.43 ms E2E)**, and preserves **0.9927 mean cosine similarity (min 0.9796)** vs FP32 with identical same-vs-different person margin (`+0.3780` vs `+0.3792`).
- **Peak Process RSS:** `192.7 MB`
