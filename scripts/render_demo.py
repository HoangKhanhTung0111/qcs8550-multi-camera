"""Render a polished 2x2 synchronized multi-camera demo video (MP4) and compact GitHub GIF with live HUD & floor minimap."""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Tuple

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.multi_cam_engine import MultiCameraEngine

PALETTE = [
    (66, 214, 164),   # mint green
    (255, 169, 77),   # orange
    (116, 192, 252),  # sky blue
    (247, 131, 172),  # pink
    (177, 151, 252),  # violet
    (255, 224, 102),  # yellow
    (99, 230, 190),   # teal
    (255, 135, 135),  # coral
]


def color_for_gid(gid: int) -> Tuple[int, int, int]:
    r, g, b = PALETTE[(gid - 1) % len(PALETTE)]
    return (b, g, r)  # BGR for OpenCV


def draw_minimap(
    size: int,
    trails: Dict[int, deque],
    current_pts: Dict[int, Tuple[float, float]],
    grid_size: float = 56.0,
) -> np.ndarray:
    canvas = np.full((size, size, 3), (26, 28, 34), dtype=np.uint8)
    # Subtle grid lines
    for step in range(0, int(grid_size) + 1, 14):
        p = int(step * (size - 16) / grid_size) + 8
        cv2.line(canvas, (p, 8), (p, size - 8), (44, 48, 58), 1)
        cv2.line(canvas, (8, p), (size - 8, p), (44, 48, 58), 1)
    cv2.rectangle(canvas, (8, 8), (size - 8, size - 8), (85, 92, 110), 1)
    cv2.putText(canvas, "FLOOR PLAN", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (190, 198, 212), 1, cv2.LINE_AA)

    def to_px(gx: float, gy: float) -> Tuple[int, int]:
        x = int(np.clip(gx, 0, grid_size) * (size - 16) / grid_size) + 8
        y = int(np.clip(gy, 0, grid_size) * (size - 16) / grid_size) + 8
        return x, y

    for gid, pts in trails.items():
        col = color_for_gid(gid)
        if len(pts) >= 2:
            arr = np.array([to_px(x, y) for x, y in pts], dtype=np.int32)
            cv2.polylines(canvas, [arr], False, col, 2, cv2.LINE_AA)

    for gid, (gx, gy) in current_pts.items():
        col = color_for_gid(gid)
        px, py = to_px(gx, gy)
        cv2.circle(canvas, (px, py), 6, col, -1, cv2.LINE_AA)
        cv2.circle(canvas, (px, py), 6, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, str(gid), (px + 7, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 2x2 multi-camera demo MP4 and GIF from QCS8550 NPU pipeline.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--stream-backend", type=str, default="gstreamer", choices=["auto", "gstreamer", "opencv"])
    parser.add_argument("--det-backend", type=str, default="qnn_htp_fp16")
    parser.add_argument("--reid-backend", type=str, default="qnn_htp_int8")
    parser.add_argument("--start-frame", type=int, default=1400)
    parser.add_argument("--num-frames", type=int, default=300)
    parser.add_argument("--out-mp4", type=Path, default=Path("outputs/demo_2x2.mp4"))
    parser.add_argument("--out-gif", type=Path, default=Path("docs/assets/demo_2x2.gif"))
    parser.add_argument("--gif-fps", type=int, default=8)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    args.out_mp4.parent.mkdir(parents=True, exist_ok=True)
    args.out_gif.parent.mkdir(parents=True, exist_ok=True)

    pw, ph = 360, 288
    hud_h = 46
    sidebar_w = 188
    canvas_w = pw * 2 + sidebar_w
    canvas_h = ph * 2 + hud_h

    raw_mp4 = args.out_mp4.with_name(args.out_mp4.stem + "_raw.mp4")
    writer = cv2.VideoWriter(str(raw_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 25.0, (canvas_w, canvas_h))
    if not writer.isOpened():
        raise RuntimeError(f"Failed to open VideoWriter: {raw_mp4}")

    trails: Dict[int, deque] = defaultdict(lambda: deque(maxlen=45))
    cam_pos = {"c0": (0, 0), "c1": (1, 0), "c2": (0, 1), "c3": (1, 1)}

    engine = MultiCameraEngine(
        cfg=cfg,
        det_backend=args.det_backend,
        reid_backend=args.reid_backend,
        stream_backend=args.stream_backend,
        use_homography=True,
    )

    def on_frame(frame_idx, ts, frames, tracks_by_cam, gid_map):
        canvas = np.full((canvas_h, canvas_w, 3), (18, 20, 26), dtype=np.uint8)
        active_gids = set()
        gid_pts_accum = defaultdict(list)

        for cid, (gx_i, gy_i) in cam_pos.items():
            panel = frames[cid].copy()
            for tr in tracks_by_cam[cid]:
                key = (cid, tr.track_id)
                gid = gid_map.get(key)
                if gid is None:
                    continue
                active_gids.add(gid)
                col = color_for_gid(gid)
                x1, y1, x2, y2 = [int(v) for v in tr.tlbr]
                cv2.rectangle(panel, (x1, y1), (x2, y2), col, 2)
                label = f"ID #{gid}"
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
                ly = max(th + 4, y1)
                cv2.rectangle(panel, (x1, ly - th - 5), (x1 + tw + 8, ly + 1), col, -1)
                cv2.putText(panel, label, (x1 + 4, ly - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (12, 14, 18), 2, cv2.LINE_AA)

                if engine.reid_manager.projector is not None:
                    gp = engine.reid_manager.projector.project_footpoint(cid, tr.tlbr)
                    if gp is not None:
                        gid_pts_accum[gid].append((float(gp[0]), float(gp[1])))

            # Camera badge
            cv2.rectangle(panel, (6, 6), (68, 28), (18, 20, 26), -1)
            cv2.putText(panel, f"CAM {cid[-1]}", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 240, 248), 1, cv2.LINE_AA)
            ox = gx_i * pw
            oy = hud_h + gy_i * ph
            canvas[oy : oy + ph, ox : ox + pw] = panel

        # Subtle grid dividers
        cv2.line(canvas, (pw, hud_h), (pw, canvas_h), (55, 60, 72), 2)
        cv2.line(canvas, (0, hud_h + ph), (pw * 2, hud_h + ph), (55, 60, 72), 2)
        cv2.line(canvas, (pw * 2, hud_h), (pw * 2, canvas_h), (55, 60, 72), 2)

        # Update floor-plan minimap
        current_pts = {}
        for gid, pts in gid_pts_accum.items():
            arr = np.array(pts, dtype=np.float32)
            mx, my = float(np.median(arr[:, 0])), float(np.median(arr[:, 1]))
            current_pts[gid] = (mx, my)
            trails[gid].append((mx, my))

        minimap = draw_minimap(sidebar_w - 16, trails, current_pts)
        sx = pw * 2 + 8
        sy = hud_h + 12
        canvas[sy : sy + minimap.shape[0], sx : sx + minimap.shape[1]] = minimap

        # Sidebar live metrics
        info_y = sy + minimap.shape[0] + 28
        stats_lines = [
            ("PLATFORM", "QCS8550 HTP v73"),
            ("DETECTOR", "YOLOv8n FP16"),
            ("REID", "OSNet W8A8"),
            ("ACTIVE IDS", f"{len(active_gids)}"),
            ("TOTAL GIDS", f"{len(engine.reid_manager.identities)}"),
            ("REID SKIP", f"{engine.policy.skip_ratio * 100:.1f}%"),
            ("FRAME", f"{frame_idx}"),
            ("TIME", f"{ts:.1f}s"),
        ]
        for k, v in stats_lines:
            cv2.putText(canvas, k, (sx + 4, info_y), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (130, 140, 160), 1, cv2.LINE_AA)
            cv2.putText(canvas, v, (sx + 4, info_y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 242, 250), 1, cv2.LINE_AA)
            info_y += 42

        # Top HUD header bar
        cv2.rectangle(canvas, (0, 0), (canvas_w, hud_h), (24, 28, 36), -1)
        cv2.line(canvas, (0, hud_h - 1), (canvas_w, hud_h - 1), (70, 130, 210), 2)
        cv2.putText(
            canvas,
            "QCS8550 Multi-Camera Tracking & Cross-Camera ReID (EPFL Indoor Lab)",
            (14, 29),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.58,
            (240, 246, 255),
            1,
            cv2.LINE_AA,
        )
        writer.write(canvas)

    try:
        summary = engine.run(start_frame=args.start_frame, max_frames=args.num_frames, on_frame=on_frame)
    finally:
        writer.release()
        engine.close()

    # Re-encode to H.264 MP4 and create compact high-quality GIF via ffmpeg
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_mp4),
            "-c:v", "libx264", "-preset", "fast", "-crf", "24", "-pix_fmt", "yuv420p",
            str(args.out_mp4),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    raw_mp4.unlink(missing_ok=True)

    # Compact GIF (< 4 MB for fast GitHub README rendering)
    vf = f"fps={args.gif_fps},scale=720:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3"
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(args.out_mp4), "-vf", vf, "-loop", "0", str(args.out_gif)],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    mp4_mb = args.out_mp4.stat().st_size / (1024 * 1024)
    gif_mb = args.out_gif.stat().st_size / (1024 * 1024)
    print(f"[OK] Rendered {args.out_mp4} ({mp4_mb:.2f} MB) and {args.out_gif} ({gif_mb:.2f} MB)")
    print(f"     Pipeline speed during render: {summary['throughput']['sync_fps']:.1f} sync FPS | {summary['throughput']['aggregate_stream_fps']:.1f} agg FPS")
    print(f"     ReID stats: {summary['reid_stats']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
