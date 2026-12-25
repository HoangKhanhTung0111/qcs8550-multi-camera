# AGENTS.md — Engineering Conventions

This repository implements **Real-Time Indoor Multi-Camera Person Tracking & Cross-Camera ReID** on the **Qualcomm QCS8550 (Hexagon NPU HTP v73)**, aligned with Track 1 of Edge Multi-Camera Video Understanding.

## 1. Workflow & Verification Rules
- **Spec-Driven & Hardware-in-the-Loop:** Always follow `docs/ARCHITECTURE.md` and `configs/pipeline.yaml`. Every inference, quantization, or pipeline change must be verified directly on the target QCS8550 device (`root@100.66.59.65`, working dir `/root/qcs8550-multi-camera`).
- **Do Not Modify Shared Host Folders:** Never write into `/home/hkt/` on the QCS8550. Only read from existing SDK paths (`/opt/qcom/qairt-new/qairt/2.48.0.260626`, fallback `/home/hkt/qnn_2.47_lib`).
- **Reproducible Benchmarks:** Store raw benchmark outputs in `results/*.json` and human-readable tables in `results/*.md`. Always record warmup iterations, timed iterations, precision (`fp32`, `fp16`, `int8`), and SDK/backend versions.
- **Honest Sanity Checks:** Never ship random/placeholder weights or unverified quantized binaries. Verify person detections on real indoor frames and check same-person vs. different-person cosine similarity separation for ReID models.

## 2. Architecture Rules
- **Backend Abstraction:** Inference code must sit behind `BaseDetector` and `BaseReIDExtractor` (`src/inference/base.py`) so switching between `onnx_cpu`, `qnn_htp_fp16`, `qnn_htp_int8`, or NVIDIA `tensorrt` requires only config changes.
- **Minimal-Overhead C++ Core:** QNN HTP context binary execution lives in `cpp/qnn_engine/` and exposes a clean C ABI (`libqnn_runner.so`) consumed by Python via `ctypes`. Keep tensor allocation outside the per-frame hot loop.
- **Stream Ingestion:** Use GStreamer (`gi.repository.Gst`) on Linux/QCS8550 for both local files and `rtsp://` IP cameras, with OpenCV `VideoCapture` fallback for local dev/debugging.
- **Track-2 Readiness:** Timeline exports must strictly adhere to the JSON schema in `docs/ARCHITECTURE.md` so downstream VLM/RAG indexing can query global IDs, cameras, timestamps, bounding boxes, and embeddings.

## 3. Git Commit Conventions
- Make **atomic, single-concern commits** using **Conventional Commits** (`chore:`, `feat(scope):`, `perf(scope):`, `fix(scope):`, `docs:`).
- Verify each commit runs cleanly before committing and pushing to `origin main`.
- Never commit large datasets, raw videos, model weights, compiled `.bin` files, or build directories (enforced via `.gitignore`).
