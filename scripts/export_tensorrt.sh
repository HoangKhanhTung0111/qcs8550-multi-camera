#!/usr/bin/env bash
# Reference TensorRT engine export script for NVIDIA Jetson parity (e.g., DeepStream / nvinfer).
# Both Qualcomm QNN HTP (this repo) and NVIDIA TensorRT consume the exact same static ONNX IR.
set -euo pipefail

MODELS_DIR="${1:-models}"
PRECISION="${2:-fp16}"  # fp16 | int8

if ! command -v trtexec >/dev/null 2>&1; then
  echo "[ERROR] trtexec not found. Run this script on an NVIDIA Jetson / TensorRT host." >&2
  exit 1
fi

EXTRA_FLAGS=""
if [[ "${PRECISION}" == "fp16" ]]; then
  EXTRA_FLAGS="--fp16"
elif [[ "${PRECISION}" == "int8" ]]; then
  EXTRA_FLAGS="--int8 --fp16"
else
  echo "[ERROR] Unsupported precision: ${PRECISION} (use fp16 or int8)" >&2
  exit 1
fi

echo "[TRT] Building YOLOv8n ${PRECISION} engine..."
trtexec \
  --onnx="${MODELS_DIR}/yolov8n_640.onnx" \
  --saveEngine="${MODELS_DIR}/yolov8n_${PRECISION}.engine" \
  --shapes=images:1x3x640x640 \
  ${EXTRA_FLAGS}

echo "[TRT] Building OSNet-x0.25 ${PRECISION} engine..."
trtexec \
  --onnx="${MODELS_DIR}/osnet_x0_25_256x128.onnx" \
  --saveEngine="${MODELS_DIR}/osnet_x0_25_${PRECISION}.engine" \
  --shapes=image:1x3x256x128 \
  ${EXTRA_FLAGS}

echo "[OK] TensorRT engines saved under ${MODELS_DIR}/"
