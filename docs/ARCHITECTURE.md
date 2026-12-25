# Architecture Overview

Real-Time Indoor Multi-Camera Person Tracking & Re-identification (ReID) Engine designed for **Qualcomm QCS8550 (Hexagon HTP v73)** and architected for seamless portability to NVIDIA Edge stacks (**TensorRT / DeepStream**).

## System Pipeline

```mermaid
flowchart LR
    subgraph Streams["Multi-Camera Input (2–4 Indoor Streams)"]
        C0["Cam 0 (File / RTSP)"]
        C1["Cam 1 (File / RTSP)"]
        C2["Cam 2 (File / RTSP)"]
        C3["Cam 3 (File / RTSP)"]
    end

    subgraph Ingest["GStreamer Multi-Stream Reader"]
        GST["appsink BGR Frames<br/>(Synced Frame ID + Timestamp)"]
    end

    subgraph NPU["Edge AI Inference (QCS8550 Hexagon HTP v73 / C++ libqnn_runner.so)"]
        DET["YOLOv8n Split-Head (640x640)<br/>W8A8 (0 MB spill) / FP16 / W8A16"]
        REID["OSNet-x0.25 (256x128)<br/>W8A8 (512-d, 0 MB spill)"]
    end

    subgraph Tracking["Tracking & Cross-Camera ReID"]
        BT["Per-Camera ByteTrack<br/>(Kalman + 2-Stage IoU)"]
        ADAPT["Adaptive Keyframe Trigger<br/>(New ID / Post-Occlusion / Every K)"]
        GAL["GlobalReIDManager<br/>(Cosine + EMA Gallery + ST Gating)"]
    end

    subgraph Out["Track-2 Ready Outputs"]
        JSON["Unified Trajectory Timeline<br/>(JSON / SQLite)"]
        DEMO["2x2 Multi-Cam Video<br/>(Global ID + HUD)"]
    end

    C0 & C1 & C2 & C3 --> GST
    GST --> DET --> BT
    BT --> ADAPT --> REID --> GAL
    BT --> GAL
    GAL --> JSON
    GAL --> DEMO
```

## Module Contracts

| Module | Path | Responsibility |
| :--- | :--- | :--- |
| Stream Reader | `src/pipeline/stream_reader.py` | GStreamer (`filesrc`/`rtspsrc` → `decodebin` → `appsink`) with OpenCV fallback; yields `(frame_idx, timestamp_s, {cam_id: frame})`. |
| Inference Base | `src/inference/base.py` | Defines `BaseDetector` and `BaseReIDExtractor` ABCs plus shared letterbox, YOLOv8 NMS (class 0 = person), ReID preprocessing, and L2 normalization. |
| ONNX Backend | `src/inference/onnx_backend.py` | CPU FP32 reference backend using `onnxruntime`. |
| QNN Backend | `src/inference/qnn_backend.py` | `ctypes` wrapper around `cpp/qnn_engine/build/libqnn_runner.so` executing QNN HTP v73 context binaries (`.bin`). |
| C++ QNN Engine | `cpp/qnn_engine/` | Dynamic `dlopen` loader for `libQnnHtp.so` & `libQnnSystem.so`, persistent I/O buffers, HTP `BURST` mode, ARM NEON auto-vectorized quant/dequant, and zero-overhead `qnn_runner_infer_u8` fast-path for quantized image inputs. |
| Single-Cam Tracker | `src/tracking/` | Per-camera `ByteTrack` maintaining local track IDs with Kalman filtering and pure-NumPy Hungarian solver. |
| Cross-Cam ReID | `src/reid/` | `GlobalReIDManager` with multi-view floor-plane clustering, velocity gating, EMA embedding gallery, and adaptive extraction trigger. |
| Eval Metrics | `src/eval/metrics.py` | Pure-NumPy HOTA, DetA, AssA, LocA, IDF1, MOTA, and IDSW evaluator. |
| Timeline Export | `src/pipeline/timeline_store.py` | Produces unified cross-camera trajectories (JSON + indexed SQLite) ready for Track 2 VLM/RAG search. |

## Track-2 Ready Unified Trajectory Timeline Schema

Each track segment emitted to `outputs/timeline.json` (and optional SQLite store) follows this schema so a downstream VLM/RAG module can answer queries like *"all appearances of person #102"*:

```json
{
  "dataset": "epfl_lab_6p",
  "generated_at": "2026-12-26T00:00:00Z",
  "cameras": ["c0", "c1", "c2", "c3"],
  "global_tracks": [
    {
      "global_id": 102,
      "camera_id": "c0",
      "local_track_id": 7,
      "start_frame": 120,
      "end_frame": 284,
      "start_ts": 4.8,
      "end_ts": 11.36,
      "bboxes": [
        {"frame": 120, "ts": 4.8, "xyxy": [112.4, 84.1, 168.9, 241.3], "conf": 0.87}
      ],
      "embedding": [0.012, -0.044, "... 512 float32 L2-normalized values ..."]
    }
  ]
}
```

## Edge Runtime Portability (Qualcomm ↔ NVIDIA)

| Layer | Qualcomm QCS8550 (This Repo) | NVIDIA Jetson Equivalent |
| :--- | :--- | :--- |
| Media Ingestion | GStreamer (`filesrc`/`rtspsrc` → `decodebin` → `appsink`) | GStreamer / DeepStream (`nvstreammux`, `nvv4l2decoder`) |
| Model IR | ONNX (opset 17, static shapes) | ONNX (opset 17, static shapes) |
| Compiler / Quantizer | QAI Hub / QAIRT → QNN HTP v73 Context Binary (FP16 / INT8) | `trtexec` → TensorRT Engine (FP16 / INT8, see `scripts/export_tensorrt.sh`) |
| Runtime | C++ `libqnn_runner.so` (`libQnnHtp.so`, HTP `BURST`) | DeepStream `nvinfer` / TensorRT C++ API |
| Tracking & ReID | Identical `ByteTrack` + `GlobalReIDManager` | Identical logic (or `nvtracker` + custom ReID plugin) |
