"""CLI runner for the full indoor multi-camera tracking & ReID pipeline on QCS8550."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.multi_cam_engine import MultiCameraEngine
from src.pipeline.timeline_store import query_person_appearances


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 4-camera tracking, ReID, and Unified Timeline export.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--det-backend", type=str, default=None, choices=["onnx_cpu", "qnn_htp_fp16", "qnn_htp_int8"])
    parser.add_argument("--reid-backend", type=str, default=None, choices=["onnx_cpu", "qnn_htp_fp16", "qnn_htp_int8"])
    parser.add_argument("--stream-backend", type=str, default=None, choices=["auto", "gstreamer", "opencv"])
    parser.add_argument("--start-frame", type=int, default=500)
    parser.add_argument("--max-frames", type=int, default=500)
    parser.add_argument("--no-homography", action="store_true")
    parser.add_argument("--save-timeline", type=Path, default=None)
    parser.add_argument("--save-db", type=Path, default=None)
    parser.add_argument("--save-summary", type=Path, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    timeline_json = args.save_timeline or Path(cfg["output"].get("timeline_json", "outputs/timeline.json"))
    timeline_db = args.save_db or Path(cfg["output"].get("timeline_db", "outputs/timeline.db"))

    engine = MultiCameraEngine(
        cfg=cfg,
        det_backend=args.det_backend,
        reid_backend=args.reid_backend,
        stream_backend=args.stream_backend,
        use_homography=False if args.no_homography else None,
    )
    try:
        summary = engine.run(start_frame=args.start_frame, max_frames=args.max_frames)
    finally:
        engine.close()

    payload = engine.timeline.export_json(timeline_json, cfg["dataset"]["name"], engine.cam_ids)
    engine.timeline.export_sqlite(timeline_db, payload)

    # Timeline query demonstration on the top cross-camera global ID
    cross_ids = [
        gid for gid, ident in sorted(engine.reid_manager.identities.items()) if len(ident.cameras_seen) >= 2
    ]
    sample_gid = cross_ids[0] if cross_ids else 1
    sample_appearances = query_person_appearances(timeline_db, sample_gid)
    summary["outputs"] = {
        "timeline_json": str(timeline_json),
        "timeline_db": str(timeline_db),
        "num_segments": len(payload["global_tracks"]),
        "sample_query_global_id": sample_gid,
        "sample_query_appearances": sample_appearances,
    }

    if args.save_summary:
        args.save_summary.parent.mkdir(parents=True, exist_ok=True)
        args.save_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    tp = summary["timings_per_sync_step_ms"]
    print(f"\n[DONE] Stream={summary['stream_backend']} | Det={summary['detector_backend']} | ReID={summary['reid_backend']} | Homography={summary['use_homography']}")
    print(f"       Processed: {summary['processed_sync_frames']} synced frames ({summary['processed_camera_frames']} camera frames) in {summary['wall_elapsed_s']:.2f}s")
    print(f"       Timings/step (4 cams): decode={tp['decode_ms']:.2f} | det={tp['detect_4cam_ms']:.2f} | track={tp['track_4cam_ms']:.2f} | reid={tp['reid_adaptive_ms']:.2f} | assoc={tp['assoc_ms']:.2f} | TOTAL={tp['total_ms']:.2f} ms")
    print(f"       Throughput: {summary['throughput']['sync_fps']:.1f} sync FPS | {summary['throughput']['aggregate_stream_fps']:.1f} aggregate FPS | Peak RSS={summary['peak_rss_mb']:.1f} MB")
    rs = summary["reid_stats"]
    print(f"       Global IDs={rs['num_global_ids']} | Cross-cam={rs['cross_cam_ids']} | Collisions={rs['same_cam_collisions']} | ReID skip={rs['reid_skip_ratio']*100:.1f}%")
    print(f"       Timeline: {timeline_json} ({len(payload['global_tracks'])} segments) | SQLite: {timeline_db}")
    print(f"       Timeline query 'person #{sample_gid}': {sample_appearances}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
