"""Verify pure-NumPy Hungarian solver and ByteTrack on real EPFL indoor video + QCS8550 NPU detector."""

from __future__ import annotations

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.onnx_backend import ONNXDetector
from src.inference.qnn_backend import QNNDetector
from src.tracking.bytetrack import ByteTracker
from src.tracking.matching import linear_sum_assignment


def test_hungarian() -> None:
    # 3x3 known optimum: 6.0 (e.g., (0,1)=1 + (1,0)=2 + (2,2)=3)
    c1 = np.array([[4, 1, 3], [2, 0, 5], [3, 2, 3]], dtype=np.float64)
    r, c = linear_sum_assignment(c1)
    assert list(r) == [0, 1, 2]
    assert np.isclose(c1[r, c].sum(), 6.0), f"Expected 6.0, got {c1[r, c].sum()} {(r, c)}"

    # Rectangular 2x4
    c2 = np.array([[10, 1, 9, 8], [7, 6, 2, 5]], dtype=np.float64)
    r, c = linear_sum_assignment(c2)
    assert list(zip(r, c)) == [(0, 1), (1, 2)]

    # Rectangular 4x2
    c3 = c2.T
    r, c = linear_sum_assignment(c3)
    assert list(zip(r, c)) == [(1, 0), (2, 1)]

    # Empty matrix
    r, c = linear_sum_assignment(np.empty((0, 3)))
    assert len(r) == 0 and len(c) == 0
    print("[OK] Hungarian unit tests passed (3x3, 2x4, 4x2, empty).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify ByteTracker on EPFL 6p-c0.avi.")
    parser.add_argument("--video", type=Path, default=Path("data/epfl_lab_6p/6p-c0.avi"))
    parser.add_argument("--backend", type=str, default="qnn_htp_fp16", choices=["qnn_htp_fp16", "onnx_cpu"])
    parser.add_argument("--start-frame", type=int, default=500)
    parser.add_argument("--num-frames", type=int, default=300)
    args = parser.parse_args()

    test_hungarian()

    if args.backend == "qnn_htp_fp16":
        detector = QNNDetector("models/yolov8n_fp16.bin", conf_thresh=0.35, iou_thresh=0.45)
    else:
        detector = ONNXDetector("models/yolov8n_640.onnx", conf_thresh=0.35, iou_thresh=0.45)

    tracker = ByteTracker()
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {args.video}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.start_frame)

    track_lengths = defaultdict(int)
    track_times_ms = []
    det_times_ms = []
    processed = 0
    active_counts = []

    for _ in range(args.num_frames):
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        t0 = time.perf_counter()
        dets = detector.detect(frame)
        det_times_ms.append((time.perf_counter() - t0) * 1000.0)

        t1 = time.perf_counter()
        tracks = tracker.update(dets)
        track_times_ms.append((time.perf_counter() - t1) * 1000.0)

        active_counts.append(len(tracks))
        for tr in tracks:
            assert np.all(np.isfinite(tr.tlbr)), f"Non-finite bbox for track {tr.track_id}: {tr.tlbr}"
            track_lengths[tr.track_id] += 1
        processed += 1

    cap.release()
    detector.close()

    lengths = list(track_lengths.values())
    avg_len = float(np.mean(lengths)) if lengths else 0.0
    max_len = max(lengths) if lengths else 0
    print(f"[OK] Processed {processed} frames ({args.start_frame}..{args.start_frame + processed - 1}) on {args.video.name}")
    print(f"     Backend={args.backend} | Det mean={np.mean(det_times_ms):.2f} ms | ByteTrack mean={np.mean(track_times_ms):.3f} ms/frame")
    print(f"     Unique local IDs={len(lengths)} | Avg track len={avg_len:.1f} frames | Max track len={max_len} frames | Avg active={np.mean(active_counts):.2f}")
    assert np.mean(track_times_ms) < 2.0, f"ByteTrack too slow: {np.mean(track_times_ms):.3f} ms"
    assert len(lengths) >= 2 and max_len >= 50, f"Unexpected tracking output: {track_lengths}"
    return 0


if __name__ == "__main__":
    sys.exit(main())
