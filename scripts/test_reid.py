"""Verify cross-camera GlobalReIDManager + AdaptiveReIDPolicy on QCS8550 across 4 indoor cameras."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.qnn_backend import QNNDetector, QNNReIDExtractor
from src.pipeline.stream_reader import MultiCameraStreamReader
from src.reid.gallery import AdaptiveReIDPolicy, GlobalReIDManager
from src.reid.geometry import HomographyProjector
from src.tracking.bytetrack import ByteTracker


def run_mode(
    name: str,
    use_homography: bool,
    detector: QNNDetector,
    reid: QNNReIDExtractor,
    projector: HomographyProjector,
    start_frame: int,
    num_frames: int,
    cosine_thresh: float,
    interval: int,
) -> dict:
    cams = [{"id": f"c{i}", "source": f"data/epfl_lab_6p/6p-c{i}.avi"} for i in range(4)]
    trackers = {f"c{i}": ByteTracker() for i in range(4)}
    policy = AdaptiveReIDPolicy(adaptive_interval_frames=interval)
    manager = GlobalReIDManager(
        cosine_match_thresh=cosine_thresh,
        use_homography=use_homography,
        projector=projector if use_homography else None,
        homography_max_dist_cells=12.0,
    )

    t0 = time.perf_counter()
    processed = 0
    with MultiCameraStreamReader(cams, backend="opencv", fps=25.0, max_frames=start_frame + num_frames) as reader:
        for frame_idx, ts, frames in reader:
            if frame_idx < start_frame:
                continue
            tracks_by_cam = {}
            new_embs = {}
            for cam_id, frame in frames.items():
                dets = detector.detect(frame)
                tracks = trackers[cam_id].update(dets)
                tracks_by_cam[cam_id] = tracks
                h_img, w_img = frame.shape[:2]
                for tr in tracks:
                    if policy.should_extract(cam_id, tr, frame_idx):
                        x1, y1, x2, y2 = tr.tlbr
                        x1i, y1i = max(0, int(x1)), max(0, int(y1))
                        x2i, y2i = min(w_img, int(x2)), min(h_img, int(y2))
                        if x2i > x1i and y2i > y1i:
                            crop = frame[y1i:y2i, x1i:x2i]
                            new_embs[(cam_id, tr.track_id)] = reid.extract(crop)
                            policy.mark_extracted(cam_id, tr.track_id, frame_idx)
            manager.update_frame(ts, tracks_by_cam, new_embs)
            processed += 1

    elapsed = time.perf_counter() - t0
    stats = manager.get_stats(policy)
    stats["elapsed_s"] = round(elapsed, 2)
    stats["processed_sync_frames"] = processed
    print(f"\n[{name}] use_homography={use_homography} | {processed} sync frames ({processed*4} cam frames) in {elapsed:.2f}s")
    print(f"       Global IDs={stats['num_global_ids']} | Cross-cam IDs={stats['cross_cam_ids']} | Collisions={stats['same_cam_collisions']}")
    print(f"       Adaptive ReID: {stats['reid_extractions']}/{stats['total_observations']} extracted (skip={stats['reid_skip_ratio']*100:.1f}%)")
    print(f"       Cameras per ID: {stats['cameras_per_id']}")
    return stats


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start-frame", type=int, default=550)
    parser.add_argument("--num-frames", type=int, default=300)
    parser.add_argument("--cosine-thresh", type=float, default=0.62)
    parser.add_argument("--interval", type=int, default=15)
    args = parser.parse_args()

    projector = HomographyProjector.from_file("data/epfl_lab_6p/calibration-6p.txt")
    print(f"[INFO] Loaded homography calibration for cameras: {sorted(projector.calibrations.keys())}")

    detector = QNNDetector("models/yolov8n_fp16.bin", conf_thresh=0.35, iou_thresh=0.45)
    reid = QNNReIDExtractor("models/osnet_x0_25_int8.bin")
    try:
        s_app = run_mode("Mode A (Appearance Only)", False, detector, reid, projector, args.start_frame, args.num_frames, args.cosine_thresh, args.interval)
        s_geo = run_mode("Mode B (Appearance + Homography)", True, detector, reid, projector, args.start_frame, args.num_frames, args.cosine_thresh, args.interval)
    finally:
        detector.close()
        reid.close()

    for name, s in [("Mode A", s_app), ("Mode B", s_geo)]:
        assert s["same_cam_collisions"] == 0, f"{name}: same-camera collision detected!"
        assert s["cross_cam_ids"] >= 2, f"{name}: expected >=2 cross-camera IDs, got {s['cross_cam_ids']}"
        assert s["reid_skip_ratio"] >= 0.75, f"{name}: expected skip ratio >= 0.75, got {s['reid_skip_ratio']}"

    print("\n[OK] Both Mode A and Mode B passed all Cross-Camera ReID assertions!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
