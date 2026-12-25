# Real-Time Indoor Multi-Camera Tracking & ReID on Qualcomm QCS8550

![Platform](https://img.shields.io/badge/Platform-Qualcomm%20QCS8550%20(HTP%20v73)-blue)
![SDK](https://img.shields.io/badge/SDK-QAIRT%202.48-00A67E)
![Pipeline](https://img.shields.io/badge/Pipeline-GStreamer%20%7C%20C%2B%2B17%20%7C%20Python-orange)
![Task](https://img.shields.io/badge/Track%201-MTMCT%20%26%20Person%20ReID-purple)

End-to-end **Edge Multi-Camera Person Tracking and Cross-Camera Re-identification (ReID)** running **4 synchronized indoor cameras in real time** directly on the **Qualcomm QCS8550 Hexagon NPU (HTP v73)** — built with a native **C++ QNN runtime**, **GStreamer multi-stream ingestion**, **Adaptive Keyframe ReID**, **Multi-View Floor-Plane Fusion**, and a **Track-2-ready Unified Trajectory Timeline (JSON + SQLite)** for downstream VLM/RAG semantic search.

<p align="center">
  <img src="docs/assets/demo_2x2.gif" alt="4-Camera Indoor Tracking and Cross-Camera ReID on QCS8550" width="760" />
</p>

## Highlights (Measured on QCS8550 Hardware)

- **90.3 Aggregate FPS (22.6 Sync FPS × 4 cameras)** end-to-end with **GStreamer**, **YOLOv8n FP16**, **ByteTrack**, **OSNet-x0.25 W8A8**, and cross-camera association in **`208.5 MB` peak RSS** (full 2,955-frame / 11,820-camera-frame evaluation).
- **11.09× YOLOv8n NPU Speedup** (`115.15 ms` CPU ONNX FP32 → **`10.39 ms` raw / `9.25 ms` E2E** on HTP v73 FP16, `IoU = 0.9936`) and **5.78× / 4.89× OSNet-x0.25 Speedup** (**`1.42 ms` FP16 / `1.68 ms` W8A8**, `mean cosine = 0.9927`, **`0.00 MB` VTCM spill**).
- **92.5% Fewer ReID NPU Calls** via **Adaptive Keyframe ReID** (extract only on track birth, post-occlusion reappearance, or every `K=15` frames → **`1.52 ms` total across 4 cameras**).
- **+106.5 MOTA / >2× HOTA & IDF1 Gain** from Multi-View Floor-Plane Fusion vs Appearance-Only (`MOTA: -34.03% → +72.48%`, `IDF1: 19.47% → 42.06%`, `HOTA: 16.47% → 34.83%`, `IDSW: 168 → 61`; **`82.52%` MOTA / `63.79%` IDF1 / `48.19%` HOTA** on moderate density frames `100..1500`).
- **Track-2 Ready Output:** Exports structured `timeline.json` and indexed `timeline.db` (SQLite) storing `global_id`, `camera_id`, timestamps, bounding boxes, floor coordinates, and 512-d L2-normalized embeddings for instant queries like *"all appearances of person #1"*.

---

## System Architecture

```mermaid
flowchart LR
    subgraph Streams["4 Indoor Cameras (File / RTSP)"]
        C0["Cam 0"] & C1["Cam 1"] & C2["Cam 2"] & C3["Cam 3"]
    end

    GST["GStreamer Multi-Stream Reader<br/>(decodebin → appsink BGR)"]

    subgraph NPU["QCS8550 Hexagon NPU (HTP v73 / C++ libqnn_runner.so)"]
        DET["YOLOv8n (640×640)<br/>FP16 / W8A16"]
        REID["OSNet-x0.25 (256×128)<br/>W8A8 (0.59 MB, 0 MB spill)"]
    end

    subgraph Core["Tracking & Cross-Camera Association"]
        BT["4× ByteTrack<br/>(Kalman + Pure-NumPy Hungarian)"]
        ADAPT["Adaptive ReID Trigger<br/>(92.5% NPU calls skipped)"]
        GAL["GlobalReIDManager<br/>(Multi-View Clustering + EMA Gallery)"]
    end

    subgraph Out["Track-2 Ready Outputs"]
        TL["timeline.json + timeline.db<br/>(Indexed SQLite)"]
        VIS["demo_2x2.mp4 / GIF<br/>(Live Floor-Plan Mini-Map)"]
    end

    C0 & C1 & C2 & C3 --> GST --> DET --> BT
    BT --> ADAPT --> REID --> GAL
    BT --> GAL
    GAL --> TL
    GAL --> VIS
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module contracts, Track-2 JSON schema, and [AGENTS.md](AGENTS.md) for engineering conventions.

---

## Benchmarks on Qualcomm QCS8550 (`QAIRT 2.48.0.260626`, HTP `v73`)

### 1. Single-Model Inference: CPU (`ONNX Runtime FP32`) vs Hexagon NPU (`QNN HTP v73`)

Protocol: `20` warmup + `200` timed iterations (`HTP BURST` mode). Fidelity measured against CPU FP32 reference across `48` indoor frames (`YOLOv8n`) and `100` real person crops (`OSNet-x0.25`). Raw data: [results/day1_npu_benchmark.json](results/day1_npu_benchmark.json) | [results/day1_npu_benchmark.md](results/day1_npu_benchmark.md).

**YOLOv8n Person Detection (`640×640`)**

| Backend | Precision | Size | VTCM Spill | Raw Mean | Raw FPS | Speedup | E2E Mean | Precision / Recall / IoU vs FP32 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `onnx_cpu` | `fp32` | 12.26 MB | 0.00 MB | 115.15 ms | 8.7 | 1.00× | 132.73 ms | 1.0000 / 1.0000 / 1.0000 |
| `qnn_htp_fp16` | `fp16` | 7.71 MB | 7.47 MB | **10.39 ms** | **96.3** | **11.09×** | **9.25 ms** | **1.0000 / 1.0000 / 0.9936** |
| `qnn_htp_int8` | `w8a16` | 3.75 MB | **0.00 MB** | 22.92 ms | 43.6 | 5.02× | 10.61 ms | **1.0000 / 0.9939 / 0.9738** |

**OSNet-x0.25 Person ReID (`256×128`, 512-d embedding)**

| Backend | Precision | Size | VTCM Spill | Raw Mean | Raw FPS | Speedup | E2E Mean | Mean Cos / Min Cos / Margin |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `onnx_cpu` | `fp32` | 0.85 MB | 0.00 MB | 8.22 ms | 121.7 | 1.00× | 10.83 ms | 1.0000 / 1.0000 / +0.3792 |
| `qnn_htp_fp16` | `fp16` | 1.16 MB | **0.00 MB** | **1.42 ms** | **703.2** | **5.78×** | 2.69 ms | **0.9979 / 0.9951 / +0.3828** |
| `qnn_htp_int8` | `w8a8` | **0.59 MB** | **0.00 MB** | 1.68 ms | 594.5 | 4.89× | **2.43 ms** | **0.9927 / 0.9796 / +0.3780** |

### 2. Full-Sequence 4-Camera MTMCT Evaluation (`EPFL Laboratory 6p`)

Evaluated across **all `2,955` synchronized frames (`11,820` camera frames)**, `115` ground-truth keyframes (`56×56` floor grid, `max_dist = 6.0` cells). Raw data: [results/day3_mtmct_eval.json](results/day3_mtmct_eval.json) | [results/day3_mtmct_eval.md](results/day3_mtmct_eval.md).

| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS (4-cam) | ReID Skip (%) | Peak RSS |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **NPU FP16 Det + W8A8 ReID + Homography** | **34.83** | **60.48** | **20.10** | **42.06** | **72.48** | **61** | 22.6 | **90.3** | **92.5%** | **208.5 MB** |
| NPU FP16 Det + W8A8 ReID (Appearance Only) | 16.47 | 32.65 | 8.37 | 19.47 | -34.03 | 168 | 23.5 | 93.9 | 92.5% | 275.4 MB |

| Diagnostic Scope (Flagship Config) | HOTA (%) | DetA (%) | AssA (%) | LocA (%) | IDF1 (%) | MOTA (%) | IDSW | Precision / Recall |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Full Sequence (`0..2954`, up to 6 people crossing) | 34.83 | 60.48 | 20.10 | 80.31 | 42.06 | 72.48 | 61 | 88.16% / 98.53% |
| Moderate Density (`100..1500`, 1–4 people) | **48.19** | **64.86** | **35.83** | — | **63.79** | **82.52** | **8** | — |
| Oracle-ID Upper Bound (`0..2954`, same QCS8550 dets) | 64.66 | 60.48 | 69.13 | 80.31 | 93.06 | 85.29 | 0 | 88.16% / 98.53% |

**Per-Stage Latency Breakdown (4 cameras combined, flagship config):**
`GStreamer Decode: 0.63 ms` | `4× YOLOv8n FP16: 38.14 ms` | `4× ByteTrack: 1.84 ms` | `Adaptive OSNet W8A8: 1.52 ms` | `Hungarian + EMA + Geo: 1.98 ms` | **Total: `44.28 ms`**

---

## Key Engineering Deep-Dives

1. **On-Device QAIRT 2.48 Compilation & Quantization Debugging:** Qualcomm AI Hub cloud currently targets QAIRT `2.51–2.53` while our QCS8550 runs QAIRT `2.48` (`contextCreateFromBinary` error `0x1388`). Switched to a fully reproducible on-device QAIRT 2.48 pipeline (`qairt-converter → qairt-quantizer → qnn-context-binary-generator`). During real-frame sanity checks, **YOLOv8n W8A8** collapsed confidence scores to `0` because `[0..640]` box coordinates share the same `output0` tensor scale as `[0..1]` class probabilities. Upgrading YOLOv8n to **W8A16** restored **P=1.0000 / R=0.9939 / IoU=0.9738** with **0.00 MB VTCM spill**.
2. **Minimal-Overhead C++ QNN Runtime:** `cpp/qnn_engine/src/qnn_runner.cpp` dynamically loads `libQnnHtp.so` and `libQnnSystem.so`, pre-allocates persistent tensor buffers outside the per-frame loop, votes HTP `BURST` performance mode, handles automatic float32 ↔ quantized conversions (`fp16`, `ufixed8/16`, `sfixed8/16`), and exposes a clean C ABI (`libqnn_runner.so`) consumed via Python `ctypes`.
3. **Adaptive Keyframe ReID & Pure-NumPy Hungarian:** Avoids redundant ReID passes on stationary/continuous tracks (`92.5%` calls skipped), while `src/tracking/matching.py` implements an exact O(n³) Hungarian solver with zero `SciPy` dependency on embedded Linux.
4. **Calibrated Multi-View Fusion & Honest Ablation:** `calibration-6p.txt` `H_ground` projects onto a `360×360` canvas scaled by `56/360` onto the `56×56` GT grid (`1.56 cells` mean error, `98.53%` recall). Replacing one-shot local-to-global ID locking with per-frame multi-view clustering + velocity gating raised **MOTA from `-34.03%` to `+72.48%`**.
5. **NVIDIA Jetson / DeepStream Portability:** All models export to static opset-17 ONNX and sit behind `BaseDetector` / `BaseReIDExtractor` (`src/inference/base.py`), with GStreamer ingestion matching DeepStream architecture and [scripts/export_tensorrt.sh](scripts/export_tensorrt.sh) provided for TensorRT engine generation.

---

## Repository Structure

```text
qcs8550-multi-camera/
├── AGENTS.md                   # Engineering & hardware-in-the-loop conventions
├── docs/
│   ├── ARCHITECTURE.md         # System design & Track-2 timeline schema
│   └── assets/demo_2x2.gif     # 4-camera QCS8550 demo with live floor-plan mini-map
├── configs/pipeline.yaml       # Unified camera, model, runtime, tracker & ReID config
├── cpp/qnn_engine/             # Native C++17 QNN HTP v73 runner -> libqnn_runner.so
├── src/
│   ├── models/osnet.py         # Self-contained OSNet-x0.25 (MSMT17 pretrained)
│   ├── inference/              # Abstract backends: onnx_backend.py & qnn_backend.py
│   ├── tracking/               # Kalman filter, ByteTrack & pure-NumPy Hungarian
│   ├── reid/                   # Homography projector, Adaptive ReID & GlobalReIDManager
│   ├── eval/metrics.py         # Pure-NumPy HOTA, DetA, AssA, LocA, IDF1, MOTA, IDSW
│   └── pipeline/               # GStreamer reader, MultiCameraEngine & JSON/SQLite store
├── scripts/                    # Dataset, ONNX export, QNN compile, eval, benchmark & demo
└── results/                    # Reproducible JSON & Markdown benchmark reports
```

---

## Quickstart (Reproduce on QCS8550)

```bash
# 1. Download EPFL Laboratory 4-camera indoor dataset + GT + calibration
python3 scripts/prepare_dataset.py

# 2. (Host PC with PyTorch/Ultralytics) Export static ONNX models
python scripts/export_onnx.py

# 3. (On QCS8550) Build C++ QNN HTP runner & compile FP16 / W8A16 / W8A8 context binaries
cmake -S cpp/qnn_engine -B cpp/qnn_engine/build -G Ninja && cmake --build cpp/qnn_engine/build
export LD_LIBRARY_PATH=/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/aarch64-oe-linux-gcc11.2
export ADSP_LIBRARY_PATH="/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/hexagon-v73/unsigned;/usr/lib/rfsa/adsp;/dsp"
python3 scripts/compile_qnn.py

# 4. Run single-model CPU vs NPU benchmark
python3 scripts/benchmark_npu.py --warmup 20 --timed 200 --eval-frames 50 --eval-crops 100

# 5. Run 4-camera GStreamer pipeline & export Track-2 timeline (JSON + SQLite)
python3 scripts/run_pipeline.py --stream-backend gstreamer --start-frame 500 --max-frames 500

# 6. Run full-sequence MTMCT evaluation (HOTA / IDF1 / MOTA / IDSW)
python3 scripts/evaluate_mtmct.py --stream-backend gstreamer --start-frame 0 --max-frames 2955

# 7. Render 2x2 demo video (MP4) + animated GIF
python3 scripts/render_demo.py --stream-backend gstreamer --start-frame 1100 --num-frames 300
```

> **Simulating live IP cameras:** Run `bash scripts/simulate_rtsp.sh` with `mediamtx` and replace file paths in `configs/pipeline.yaml` with `rtsp://127.0.0.1:8554/cam_c{0..3}`.

## Next Steps / Future Work
- Upgrade lightweight `OSNet-x0.25` to `OSNet-AIN` or a quantized part-based ReID model to close the gap toward the `93.06%` Oracle-ID IDF1 bound during dense 6-person crossings.
- Vectorize C++ `float32 ↔ uint16` host conversions with ARM NEON to bring `YOLOv8n W8A16` latency on par with `FP16` while keeping `0.00 MB` VTCM spill.
- Plug `outputs/timeline.db` directly into a Track-2 VLM + hybrid multimodal RAG indexer.
