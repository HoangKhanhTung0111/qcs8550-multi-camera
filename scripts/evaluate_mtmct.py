"""Full-sequence MTMCT evaluation on EPFL Laboratory (4 cameras, 2955 synced frames, 115 GT keyframes)."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import evaluate_mtmct, fuse_multicam_predictions, load_epfl_gt
from src.pipeline.multi_cam_engine import MultiCameraEngine


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Day 3 MTMCT Evaluation — EPFL Laboratory (4 Indoor Cameras, Full Sequence)",
        "",
        f"- **Dataset:** `epfl_lab_6p` (`frames {report['start_frame']}..{report['end_frame']}`, `{report['num_gt_keyframes']}` GT keyframes @ step 25, 6 real people)",
        f"- **Stream Backend:** `{report['stream_backend']}` (4 synchronized indoor streams)",
        f"- **Ground-Plane Match Radius:** `{report['max_dist_cells']:.1f}` grid cells (out of `56×56` room grid)",
        f"- **Timestamp (UTC):** `{report['generated_at']}`",
        "",
        "## Cross-Camera Tracking Accuracy & Real-Time Throughput (QCS8550 Hexagon NPU HTP v73)",
        "",
        "| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Pred IDs (GT=6) | Cross-Cam IDs | Sync FPS | Agg FPS (4-cam) | ReID Skip (%) | Peak RSS (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in report["runs"]:
        m = r["metrics"]
        p = r["pipeline"]
        lines.append(
            f"| **{r['label']}** | **{m['HOTA']:.2f}** | {m['DetA']:.2f} | {m['AssA']:.2f} | "
            f"**{m['IDF1']:.2f}** | {m['MOTA']:.2f} | {m['IDSW']} | {m['num_pred_ids']} | "
            f"{m['cross_cam_ids']} | {p['throughput']['sync_fps']:.1f} | "
            f"{p['throughput']['aggregate_stream_fps']:.1f} | "
            f"{p['reid_stats']['reid_skip_ratio']*100:.1f} | {p['peak_rss_mb']:.1f} |"
        )

    lines.extend([
        "",
        "## Stage Breakdown per Synchronized 4-Camera Step (ms)",
        "",
        "| Configuration | Decode (GStreamer) | Detect (4× YOLOv8n) | Track (4× ByteTrack) | Adaptive ReID (OSNet) | Assoc (Hungarian+EMA) | Total |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["runs"]:
        t = r["pipeline"]["timings_per_sync_step_ms"]
        lines.append(
            f"| **{r['label']}** | {t['decode_ms']:.2f} | {t['detect_4cam_ms']:.2f} | "
            f"{t['track_4cam_ms']:.2f} | {t['reid_adaptive_ms']:.2f} | {t['assoc_ms']:.2f} | **{t['total_ms']:.2f}** |"
        )

    lines.extend([
        "",
        "## Key Notes",
        "- Calibration fix: `calibration-6p.txt` `H_ground` projects onto a `360×360` canvas, scaled by `56/360` to align with `gt_lab_6p.txt`'s `56×56` room grid (~1–2 cell mean localization error across all 4 cameras).",
        "- Evaluation follows standard Multi-Camera Tracking (MTMCT) evaluation methodology: detections from all 4 cameras are fused per `global_id` onto the room floor plane, so split identities across cameras directly incur FP/IDSW penalties in **HOTA**, **IDF1**, and **MOTA**.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate 4-camera tracking configs on EPFL Laboratory GT.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--stream-backend", type=str, default="gstreamer", choices=["auto", "gstreamer", "opencv"])
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=2955)
    parser.add_argument("--max-dist", type=float, default=6.0)
    parser.add_argument("--include-w8a16", action="store_true")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gt_all, gt_meta = load_epfl_gt(cfg["dataset"]["gt_file"])
    end_frame = args.start_frame + args.max_frames - 1
    gt_sub = {f: v for f, v in gt_all.items() if args.start_frame <= f <= end_frame}
    print(f"[GT] Loaded {len(gt_sub)} annotated keyframes in frames {args.start_frame}..{end_frame} (meta={gt_meta})")

    configs: List[Dict[str, Any]] = [
        {
            "key": "npu_w8a8_split_reid_w8a8_geo",
            "label": "NPU Full-INT8 (W8A8 Split Det + W8A8 ReID) + Homography",
            "det_backend": "qnn_htp_int8",
            "reid_backend": "qnn_htp_int8",
            "use_homography": True,
        },
        {
            "key": "npu_fp16_reid_w8a8_geo",
            "label": "NPU FP16 Det + W8A8 ReID + Homography",
            "det_backend": "qnn_htp_fp16",
            "reid_backend": "qnn_htp_int8",
            "use_homography": True,
        },
        {
            "key": "npu_fp16_reid_w8a8_app_only",
            "label": "NPU FP16 Det + W8A8 ReID (Appearance Only)",
            "det_backend": "qnn_htp_fp16",
            "reid_backend": "qnn_htp_int8",
            "use_homography": False,
        },
    ]
    if args.include_w8a16:
        configs.append({
            "key": "npu_w8a16_reid_w8a8_geo",
            "label": "NPU W8A16 Det + W8A8 ReID + Homography",
            "det_backend": "qnn_htp_int8",
            "reid_backend": "qnn_htp_int8",
            "use_homography": True,
        })

    runs = []
    for c in configs:
        print(f"\n[EVAL] Running: {c['label']} ({args.max_frames} synced frames × 4 cams)...")
        engine = MultiCameraEngine(
            cfg=cfg,
            det_backend=c["det_backend"],
            reid_backend=c["reid_backend"],
            stream_backend=args.stream_backend,
            use_homography=True,  # Always compute ground_xy for evaluation!
        )
        # Override manager's use_homography flag independently so Appearance-Only still outputs ground_xy for GT scoring
        engine.reid_manager.use_homography = bool(c["use_homography"])
        try:
            pipe_summary = engine.run(start_frame=args.start_frame, max_frames=args.max_frames)
        finally:
            engine.close()
        pipe_summary["use_homography"] = bool(c["use_homography"])

        payload = engine.timeline.finalize(cfg["dataset"]["name"], engine.cam_ids)
        fused_pred, cams_per_gid = fuse_multicam_predictions(payload)
        metrics = evaluate_mtmct(gt_sub, fused_pred, cams_per_gid=cams_per_gid, max_dist=args.max_dist)

        if c["key"] == "npu_fp16_reid_w8a8_geo":
            out_dir = Path(cfg["output"].get("dir", "outputs"))
            out_dir.mkdir(parents=True, exist_ok=True)
            tl_path = out_dir / "timeline_full.json"
            tl_path.write_text(json.dumps(payload), encoding="utf-8")
            db_path = out_dir / "timeline_full.db"
            engine.timeline.export_sqlite(db_path, payload)
            print(f"       Saved flagship full-sequence timeline -> {tl_path} & {db_path}")

        print(
            f"       HOTA={metrics['HOTA']:.2f}% (DetA={metrics['DetA']:.2f}, AssA={metrics['AssA']:.2f}, LocA={metrics['LocA']:.2f}) "
            f"| IDF1={metrics['IDF1']:.2f}% | MOTA={metrics['MOTA']:.2f}% | IDSW={metrics['IDSW']} "
            f"| PredIDs={metrics['num_pred_ids']} (GT={metrics['num_gt_ids']}) | Err={metrics['mean_loc_err_cells']:.2f} cells"
        )
        print(
            f"       Speed={pipe_summary['throughput']['sync_fps']:.1f} sync FPS ({pipe_summary['throughput']['aggregate_stream_fps']:.1f} agg FPS) "
            f"| ReID skip={pipe_summary['reid_stats']['reid_skip_ratio']*100:.1f}% | RSS={pipe_summary['peak_rss_mb']:.1f} MB"
        )
        runs.append({
            "key": c["key"],
            "label": c["label"],
            "metrics": metrics,
            "pipeline": pipe_summary,
        })

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "dataset": cfg["dataset"]["name"],
        "stream_backend": args.stream_backend,
        "start_frame": args.start_frame,
        "end_frame": end_frame,
        "num_gt_keyframes": len(gt_sub),
        "max_dist_cells": args.max_dist,
        "runs": runs,
    }
    args.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.results_dir / "day3_mtmct_eval.json"
    md_path = args.results_dir / "day3_mtmct_eval.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"\n[DONE] Saved {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
