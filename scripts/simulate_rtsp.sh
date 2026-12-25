#!/usr/bin/env bash
# Simulate 4 live IP camera RTSP streams from the EPFL Laboratory (6p) video files.
# Requires mediamtx (or rtsp-simple-server) listening on rtsp://127.0.0.1:8554.
set -euo pipefail

DATA_DIR="${1:-data/epfl_lab_6p}"
RTSP_HOST="${RTSP_HOST:-rtsp://127.0.0.1:8554}"

for cam in c0 c1 c2 c3; do
  VIDEO="${DATA_DIR}/6p-${cam}.avi"
  if [[ ! -f "${VIDEO}" ]]; then
    echo "[ERROR] Missing video: ${VIDEO}" >&2
    exit 1
  fi
  echo "[START] Streaming ${VIDEO} -> ${RTSP_HOST}/cam_${cam}"
  ffmpeg -re -stream_loop -1 -i "${VIDEO}" \
    -c:v libx264 -preset ultrafast -tune zerolatency -g 25 \
    -f rtsp -rtsp_transport tcp "${RTSP_HOST}/cam_${cam}" >/dev/null 2>&1 &
done

echo "[INFO] All 4 simulated RTSP streams launched. Press Ctrl+C to stop."
trap 'echo "[STOP] Terminating ffmpeg streams..."; kill 0' INT TERM
wait
