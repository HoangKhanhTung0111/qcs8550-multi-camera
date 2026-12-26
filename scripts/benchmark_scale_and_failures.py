"""Scale & high-density benchmark (Wildtrack 7-cam 1080p), Gallery stress-test, and Failure Mode Analysis.

Runs on QCS8550 Hexagon NPU (HTP v73, QAIRT 2.48) and outputs:
  - results/scale_and_failure_analysis.json
  - results/scale_and_failure_analysis.md
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import platform
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.eval.metrics import evaluate_mtmct, fuse_multicam_predictions, load_epfl_gt
from src.inference.qnn_backend import QNNDetector, QNNReIDExtractor
from src.pipeline.multi_cam_engine import MultiCameraEngine
from src.reid.gallery import AdaptiveReIDPolicy, GlobalReIDManager
from src.reid.geometry import HomographyProjector
from src.tracking.bytetrack import ByteTracker
from src.tracking.matching import linear_sum_assignment

GRID_W = 480


def get_rss_mb() -> float:
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)


def load_wildtrack_gt(ann_dir: Path, num_frames: int) -> Dict[int, Dict[int, Tuple[float, float]]]:
    """Load Wildtrack JSON annotations as step_idx -> {personID: (X_m, Y_m)}."""
    gt: Dict[int, Dict[int, Tuple[float, float]]] = {}
    for step_idx in range(num_frames):
        fpath = ann_dir / f"{step_idx * 5:08d}.json"
        if not fpath.exists():
            continue
        items = json.loads(fpath.read_text(encoding="utf-8"))
        frame_map: Dict[int, Tuple[float, float]] = {}
        for p in items:
            pid = int(p["personID"])
            pos_id = int(p["positionID"])
            xm = -3.0 + 0.025 * (pos_id % GRID_W)
            ym = -9.0 + 0.025 * (pos_id // GRID_W)
            frame_map[pid] = (xm, ym)
        if frame_map:
            gt[step_idx] = frame_map
    return gt


def analyze_failure_modes(
    gt_by_frame: Dict[int, Dict[int, Tuple[float, float]]],
    pred_by_frame: Dict[int, Dict[int, Tuple[float, float]]],
    max_dist: float,
    crowd_dist: float,
    dup_dist: float,
    border_bounds: Tuple[float, float, float, float] | None = None,
    border_margin: float = 0.0,
) -> Dict[str, Any]:
    """Categorize IDSW, FN, and FP events into actionable root causes."""
    frames = sorted(gt_by_frame.keys())
    BIG = 1e6

    idsw_cats = {"crowd_crossing": 0, "post_fn_reappear": 0, "boundary_reentry": 0, "other_drift": 0}
    fn_cats = {"occluded_crowded": 0, "isolated_miss": 0}
    fp_cats = {"multiview_split_duplicate": 0, "far_ghost": 0}

    last_match: Dict[int, int] = {}
    prev_matched_gt: Set[int] = set()

    for f in frames:
        g_map = gt_by_frame[f]
        p_map = pred_by_frame.get(f, {})
        g_ids = sorted(g_map.keys())
        p_ids = sorted(p_map.keys())

        if g_ids and p_ids:
            g_pts = np.array([g_map[g] for g in g_ids], dtype=np.float64)
            p_pts = np.array([p_map[p] for p in p_ids], dtype=np.float64)
            dmat = np.sqrt(np.sum((g_pts[:, None, :] - p_pts[None, :, :]) ** 2, axis=-1))
            cost = np.where(dmat <= max_dist, dmat, BIG)
            rows, cols = linear_sum_assignment(cost)
        else:
            g_pts = np.array([g_map[g] for g in g_ids], dtype=np.float64) if g_ids else np.empty((0, 2))
            p_pts = np.array([p_map[p] for p in p_ids], dtype=np.float64) if p_ids else np.empty((0, 2))
            rows, cols = np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)

        cur_matched_gt: Set[int] = set()
        cur_matched_pr: Set[int] = set()

        for r, c in zip(rows, cols):
            if dmat[r, c] > max_dist:
                continue
            gid = g_ids[int(r)]
            pid = p_ids[int(c)]
            cur_matched_gt.add(gid)
            cur_matched_pr.add(pid)

            if gid in last_match and last_match[gid] != pid:
                gx, gy = g_map[gid]
                near_other = any(
                    og != gid and np.hypot(g_map[og][0] - gx, g_map[og][1] - gy) <= crowd_dist
                    for og in g_ids
                )
                was_missed = gid not in prev_matched_gt
                near_border = False
                if border_bounds is not None and border_margin > 0:
                    xmin, xmax, ymin, ymax = border_bounds
                    near_border = (
                        gx - xmin <= border_margin
                        or xmax - gx <= border_margin
                        or gy - ymin <= border_margin
                        or ymax - gy <= border_margin
                    )
                if was_missed:
                    idsw_cats["post_fn_reappear"] += 1
                elif near_other:
                    idsw_cats["crowd_crossing"] += 1
                elif near_border:
                    idsw_cats["boundary_reentry"] += 1
                else:
                    idsw_cats["other_drift"] += 1
            last_match[gid] = pid

        for gid in g_ids:
            if gid not in cur_matched_gt:
                gx, gy = g_map[gid]
                crowded = any(
                    og != gid and np.hypot(g_map[og][0] - gx, g_map[og][1] - gy) <= crowd_dist
                    for og in g_ids
                )
                if crowded:
                    fn_cats["occluded_crowded"] += 1
                else:
                    fn_cats["isolated_miss"] += 1

        matched_g_pts = [g_map[gid] for gid in cur_matched_gt]
        for pid in p_ids:
            if pid not in cur_matched_pr:
                px, py = p_map[pid]
                is_dup = any(np.hypot(px - gx, py - gy) <= dup_dist for gx, gy in matched_g_pts)
                if is_dup:
                    fp_cats["multiview_split_duplicate"] += 1
                else:
                    fp_cats["far_ghost"] += 1

        prev_matched_gt = cur_matched_gt

    return {
        "total_idsw": sum(idsw_cats.values()),
        "idsw_breakdown": idsw_cats,
        "total_fn": sum(fn_cats.values()),
        "fn_breakdown": fn_cats,
        "total_fp": sum(fp_cats.values()),
        "fp_breakdown": fp_cats,
    }


def run_wildtrack_eval(
    label: str,
    det_bin: Path,
    reid_bin: Path,
    wildtrack_dir: Path,
    gt_sub: Dict[int, Dict[int, Tuple[float, float]]],
    num_frames: int,
    qnn_lib_dir: str,
    runner_lib: str,
    optimized: bool = True,
    max_views_per_cluster: int = 2,
) -> Dict[str, Any]:
    print(f"\n[WILDTRACK] {label} (optimized={optimized}, {num_frames} timesteps x 7 cams @ 1920x1080)...")
    margin_m = 0.0 if optimized else 1.0
    projector = HomographyProjector.from_wildtrack(wildtrack_dir / "calibrations", margin_m=margin_m)
    cam_ids = [f"c{i}" for i in range(7)]

    det_conf = 0.45 if optimized else 0.35
    detector = QNNDetector(
        det_bin, qnn_lib_dir=qnn_lib_dir, runner_lib_path=runner_lib, conf_thresh=det_conf, iou_thresh=0.45
    )
    reid_ext = QNNReIDExtractor(reid_bin, qnn_lib_dir=qnn_lib_dir, runner_lib_path=runner_lib)

    # Tuned for 2 FPS (0.5 s between consecutive annotated frames)
    trackers = {
        cid: ByteTracker(
            track_high_thresh=0.45,
            track_low_thresh=0.20 if optimized else 0.15,
            new_track_thresh=0.45 if optimized else 0.50,
            match_thresh=0.95,
            track_buffer=6,
            min_box_area=300.0 if optimized else 200.0,
        )
        for cid in cam_ids
    }
    policy = AdaptiveReIDPolicy(
        adaptive_interval_frames=4 if optimized else 3,
        reextract_on_new_track=True,
        reextract_on_reappear=True,
        min_crop_height=40,
        min_crop_width=18,
    )
    if optimized:
        manager = GlobalReIDManager(
            cosine_match_thresh=0.55,
            ema_alpha=0.25,
            max_gallery_age_sec=60.0,
            use_homography=True,
            homography_max_dist_cells=1.20,
            projector=projector,
            max_speed_cells_per_sec=2.5,
            active_window_sec=2.5,
            reentry_cosine_thresh=0.65,
            base_gate=0.80,
            max_gate=2.20,
            min_confirm_views=2,
            min_confirm_tracklet_len=2,
            allow_single_view_spawn=False,
        )
    else:
        manager = GlobalReIDManager(
            cosine_match_thresh=0.55,
            ema_alpha=0.25,
            max_gallery_age_sec=60.0,
            use_homography=True,
            homography_max_dist_cells=0.85,
            projector=projector,
            max_speed_cells_per_sec=3.0,
            active_window_sec=2.5,
            reentry_cosine_thresh=0.65,
            base_gate=4.0,
            max_gate=10.0,
            min_confirm_views=2,
            min_confirm_tracklet_len=2,
            allow_single_view_spawn=True,
        )

    t_decode, t_detect, t_track, t_reid, t_assoc = [], [], [], [], []
    pred_by_frame: Dict[int, Dict[int, Tuple[float, float]]] = {}
    cams_per_gid: Dict[int, Set[str]] = defaultdict(set)
    det_counts_per_cam_step: List[int] = []

    try:
        for step_idx in range(num_frames):
            fid = f"{step_idx * 5:08d}"
            ts = step_idx * 0.5  # 2 FPS Wildtrack cadence

            t0 = time.perf_counter()
            frames = {}
            for ci, cid in enumerate(cam_ids):
                img_path = wildtrack_dir / "Image_subsets" / f"C{ci + 1}" / f"{fid}.png"
                img = cv2.imread(str(img_path))
                if img is None:
                    raise RuntimeError(f"Failed to read {img_path}")
                frames[cid] = img
            t1 = time.perf_counter()

            dets_by_cam = {}
            for cid in cam_ids:
                dets_by_cam[cid] = detector.detect(frames[cid])
                det_counts_per_cam_step.append(len(dets_by_cam[cid]))
            t2 = time.perf_counter()

            tracks_by_cam = {cid: trackers[cid].update(dets_by_cam[cid]) for cid in cam_ids}
            t3 = time.perf_counter()

            new_embs: Dict[Tuple[str, int], np.ndarray] = {}
            if optimized:
                reid_targets, member_map = manager.select_best_view_reid_targets(
                    tracks_by_cam, policy, step_idx, max_views_per_cluster=max_views_per_cluster
                )
                for cid in cam_ids:
                    img = frames[cid]
                    h, w = img.shape[:2]
                    for tr in tracks_by_cam[cid]:
                        skey = (cid, tr.track_id)
                        if skey in reid_targets:
                            x1, y1, x2, y2 = tr.tlbr
                            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                            ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                            if ix2 > ix1 and iy2 > iy1:
                                crop = img[iy1:iy2, ix1:ix2]
                                new_embs[skey] = reid_ext.extract(crop)
                                policy.mark_cluster_extracted(member_map.get(skey, [skey]), step_idx, num_extractions=1)
            else:
                for cid in cam_ids:
                    img = frames[cid]
                    h, w = img.shape[:2]
                    for tr in tracks_by_cam[cid]:
                        if policy.should_extract(cid, tr, step_idx):
                            x1, y1, x2, y2 = tr.tlbr
                            ix1, iy1 = max(0, int(x1)), max(0, int(y1))
                            ix2, iy2 = min(w, int(x2)), min(h, int(y2))
                            if ix2 > ix1 and iy2 > iy1:
                                crop = img[iy1:iy2, ix1:ix2]
                                new_embs[(cid, tr.track_id)] = reid_ext.extract(crop)
                                policy.mark_extracted(cid, tr.track_id, step_idx)
            t4 = time.perf_counter()

            gid_map, ground_map = manager.update_frame(ts, tracks_by_cam, new_embs)
            t5 = time.perf_counter()

            # Fuse multi-view floor coordinates per Global ID using median
            per_gid: Dict[int, List[Tuple[float, float]]] = defaultdict(list)
            for (cid, tid), gid in gid_map.items():
                cams_per_gid[gid].add(cid)
                gp = ground_map.get((cid, tid))
                if gp is not None:
                    per_gid[gid].append((float(gp[0]), float(gp[1])))
            pred_by_frame[step_idx] = {
                gid: (float(np.median([p[0] for p in pts])), float(np.median([p[1] for p in pts])))
                for gid, pts in per_gid.items()
            }

            # Skip warmup step 0 in timing averages
            if step_idx >= 2:
                t_decode.append((t1 - t0) * 1000.0)
                t_detect.append((t2 - t1) * 1000.0)
                t_track.append((t3 - t2) * 1000.0)
                t_reid.append((t4 - t3) * 1000.0)
                t_assoc.append((t5 - t4) * 1000.0)
    finally:
        detector.close()
        reid_ext.close()

    metrics_05 = evaluate_mtmct(gt_sub, pred_by_frame, cams_per_gid=cams_per_gid, max_dist=0.5)
    metrics_10 = evaluate_mtmct(gt_sub, pred_by_frame, cams_per_gid=cams_per_gid, max_dist=1.0)
    failures_10 = analyze_failure_modes(
        gt_sub,
        pred_by_frame,
        max_dist=1.0,
        crowd_dist=1.2,
        dup_dist=2.0,
        border_bounds=(-3.0, 9.0, -9.0, 27.0),
        border_margin=1.5,
    )

    dec_ms = float(np.mean(t_decode))
    det_ms = float(np.mean(t_detect))
    trk_ms = float(np.mean(t_track))
    reid_ms = float(np.mean(t_reid))
    asc_ms = float(np.mean(t_assoc))
    # Live video compute total excludes PNG disk read (also reported separately)
    npu_total_ms = det_ms + trk_ms + reid_ms + asc_ms
    sync_fps = 1000.0 / max(npu_total_ms, 1e-6)
    agg_fps = sync_fps * 7.0

    gt_counts = [len(v) for v in gt_sub.values()]
    unique_gt_ids = len({pid for v in gt_sub.values() for pid in v.keys()})

    print(
        f"            @0.5m: HOTA={metrics_05['HOTA']:.2f}% IDF1={metrics_05['IDF1']:.2f}% MOTA={metrics_05['MOTA']:.2f}% IDSW={metrics_05['IDSW']} | "
        f"@1.0m: HOTA={metrics_10['HOTA']:.2f}% IDF1={metrics_10['IDF1']:.2f}% MOTA={metrics_10['MOTA']:.2f}% IDSW={metrics_10['IDSW']}"
    )
    print(
        f"            1080p x 7 cams: det={det_ms:.1f}ms trk={trk_ms:.1f}ms reid={reid_ms:.1f}ms assoc={asc_ms:.1f}ms "
        f"total={npu_total_ms:.1f}ms (excl PNG={dec_ms:.1f}ms) -> {sync_fps:.1f} sync / {agg_fps:.1f} agg FPS | skip={policy.skip_ratio*100:.1f}%"
    )
    return {
        "label": label,
        "optimized": optimized,
        "det_model": det_bin.name,
        "reid_model": reid_bin.name,
        "dataset_stats": {
            "timesteps": num_frames,
            "cameras": 7,
            "resolution": "1920x1080",
            "avg_gt_people_per_frame": round(float(np.mean(gt_counts)), 2),
            "max_gt_people_per_frame": int(max(gt_counts)),
            "unique_gt_ids": unique_gt_ids,
            "avg_dets_per_cam": round(float(np.mean(det_counts_per_cam_step)), 2),
        },
        "timings_7cam_ms": {
            "png_disk_decode_ms": round(dec_ms, 2),
            "detect_7cam_ms": round(det_ms, 2),
            "track_7cam_ms": round(trk_ms, 2),
            "reid_adaptive_ms": round(reid_ms, 2),
            "assoc_ms": round(asc_ms, 2),
            "compute_total_ms": round(npu_total_ms, 2),
        },
        "throughput_compute_only": {
            "sync_fps": round(sync_fps, 2),
            "agg_fps_7cam": round(agg_fps, 2),
        },
        "reid_skip_ratio": round(policy.skip_ratio, 4),
        "reid_calls": policy.reid_extractions,
        "total_track_obs": policy.total_observations,
        "metrics_at_0_5m": metrics_05,
        "metrics_at_1_0m": metrics_10,
        "failure_analysis_1_0m": failures_10,
        "peak_rss_mb": get_rss_mb(),
    }


def run_gallery_stress_test(
    gallery_sizes: List[int],
    num_queries: int = 20,
    dim: int = 512,
    top_k: int = 10,
    max_cand_cap: int = 60,
    iters: int = 20,
) -> List[Dict[str, Any]]:
    print(f"\n[STRESS] Gallery scalability (M={num_queries} active tracks, D={dim}, sizes={gallery_sizes})...")
    rng = np.random.default_rng(42)
    q = rng.standard_normal((num_queries, dim), dtype=np.float32)
    q /= np.linalg.norm(q, axis=1, keepdims=True)

    rows = []
    for g_size in gallery_sizes:
        gal = rng.standard_normal((g_size, dim), dtype=np.float32)
        gal /= np.linalg.norm(gal, axis=1, keepdims=True)
        ram_mb = round((gal.nbytes) / (1024 * 1024), 2)

        # 1. Naive Exact Hungarian (guarded if single call > 3s)
        t_naive: List[float] = []
        naive_capped = False
        for it in range(iters):
            t0 = time.perf_counter()
            cost = 1.0 - np.clip(q @ gal.T, -1.0, 1.0)
            linear_sum_assignment(cost)
            elapsed = (time.perf_counter() - t0) * 1000.0
            t_naive.append(elapsed)
            if elapsed > 3000.0 and it >= 2:
                naive_capped = True
                break

        # 2. 2-Tier Top-K Gating + Topology Candidate Cap
        t_gated: List[float] = []
        for _ in range(iters):
            t0 = time.perf_counter()
            sims = q @ gal.T
            if g_size > top_k:
                # Top-K candidates per query -> union capped at max_cand_cap via best overall scores
                idx_part = np.argpartition(sims, -top_k, axis=1)[:, -top_k:]
                cand = np.unique(idx_part)
                if cand.size > max_cand_cap:
                    best_score = sims[:, cand].max(axis=0)
                    keep = np.argpartition(best_score, -max_cand_cap)[-max_cand_cap:]
                    cand = cand[keep]
                sub_cost = 1.0 - np.clip(sims[:, cand], -1.0, 1.0)
            else:
                sub_cost = 1.0 - np.clip(sims, -1.0, 1.0)
            linear_sum_assignment(sub_cost)
            t_gated.append((time.perf_counter() - t0) * 1000.0)

        naive_mean = float(np.mean(t_naive))
        naive_p95 = float(np.percentile(t_naive, 95))
        gated_mean = float(np.mean(t_gated))
        gated_p95 = float(np.percentile(t_gated, 95))
        speedup = naive_mean / max(gated_mean, 1e-6)
        rows.append({
            "gallery_size": g_size,
            "gallery_ram_mb": ram_mb,
            "naive_mean_ms": round(naive_mean, 3),
            "naive_p95_ms": round(naive_p95, 3),
            "naive_early_stopped": naive_capped,
            "gated_mean_ms": round(gated_mean, 3),
            "gated_p95_ms": round(gated_p95, 3),
            "speedup_x": round(speedup, 2),
        })
        print(
            f"         G={g_size:4d} ({ram_mb:4.2f} MB) | naive={naive_mean:7.2f} ms (p95={naive_p95:7.2f}) | "
            f"topK+cap={gated_mean:5.2f} ms (p95={gated_p95:5.2f}) | {speedup:5.2f}x"
        )
    return rows


def run_epfl_failure_analysis(
    cfg_path: Path, det_bin: str = "models/yolo11n_int8_w8a8.bin", reid_bin: str = "models/osnet_x1_0_int8.bin"
) -> Dict[str, Any]:
    print(f"\n[EPFL-FAIL] Running full 2,955-frame EPFL 6p with {det_bin} + {reid_bin}...")
    cfg = copy.deepcopy(yaml.safe_load(cfg_path.read_text(encoding="utf-8")))
    cfg["models"]["detector"]["qnn_int8_path"] = det_bin
    cfg["models"]["reid"]["qnn_int8_path"] = reid_bin

    gt_all, _ = load_epfl_gt(cfg["dataset"]["gt_file"])
    gt_sub = {f: v for f, v in gt_all.items() if 0 <= f <= 2954}

    engine = MultiCameraEngine(
        cfg=cfg, det_backend="qnn_htp_int8", reid_backend="qnn_htp_int8", stream_backend="gstreamer", use_homography=True
    )
    try:
        pipe_summary = engine.run(start_frame=0, max_frames=2955)
    finally:
        engine.close()

    payload = engine.timeline.finalize(cfg["dataset"]["name"], engine.cam_ids)
    fused_pred, cams_per_gid = fuse_multicam_predictions(payload)
    overall = evaluate_mtmct(gt_sub, fused_pred, cams_per_gid=cams_per_gid, max_dist=6.0)

    # Density split: 1-3 people vs 4-6 people
    gt_low = {f: v for f, v in gt_sub.items() if 1 <= len(v) <= 3}
    gt_high = {f: v for f, v in gt_sub.items() if len(v) >= 4}
    m_low = evaluate_mtmct(gt_low, fused_pred, cams_per_gid=cams_per_gid, max_dist=6.0)
    m_high = evaluate_mtmct(gt_high, fused_pred, cams_per_gid=cams_per_gid, max_dist=6.0)

    failures = analyze_failure_modes(
        gt_sub,
        fused_pred,
        max_dist=6.0,
        crowd_dist=4.0,
        dup_dist=10.0,
        border_bounds=(0.0, 56.0, 0.0, 56.0),
        border_margin=6.0,
    )
    print(
        f"            Overall: HOTA={overall['HOTA']:.2f}% IDF1={overall['IDF1']:.2f}% MOTA={overall['MOTA']:.2f}% IDSW={overall['IDSW']}\n"
        f"            Density 1-3 ({len(gt_low)} kf): HOTA={m_low['HOTA']:.2f}% IDF1={m_low['IDF1']:.2f}% MOTA={m_low['MOTA']:.2f}% IDSW={m_low['IDSW']}\n"
        f"            Density 4-6 ({len(gt_high)} kf): HOTA={m_high['HOTA']:.2f}% IDF1={m_high['IDF1']:.2f}% MOTA={m_high['MOTA']:.2f}% IDSW={m_high['IDSW']}\n"
        f"            IDSW breakdown={failures['idsw_breakdown']} | FN={failures['fn_breakdown']} | FP={failures['fp_breakdown']}"
    )
    return {
        "det_model": det_bin,
        "reid_model": reid_bin,
        "pipeline": pipe_summary,
        "overall_metrics": overall,
        "density_1_3": m_low,
        "density_4_6": m_high,
        "failure_analysis": failures,
    }


def compute_capacity_table(wt_result: Dict[str, Any], epfl_result: Dict[str, Any]) -> List[Dict[str, Any]]:
    # Per-camera measured compute costs (ms) from hardware runs
    wt_t = wt_result["timings_7cam_ms"]
    ep_t = epfl_result["pipeline"]["timings_per_sync_step_ms"]

    ep_per_cam = (ep_t["decode_ms"] + ep_t["detect_4cam_ms"] + ep_t["track_4cam_ms"] + ep_t["reid_adaptive_ms"] + ep_t["assoc_ms"]) / 4.0
    wt_per_cam = wt_t["compute_total_ms"] / 7.0  # excludes PNG disk read

    rows = []
    for label, per_cam_ms in [
        ("EPFL Indoor 360x288 (1-6 people, YOLO11n+OSNet-x1.0)", ep_per_cam),
        ("Wildtrack HD 1080p (15-35 people, YOLO11n+OSNet-x1.0)", wt_per_cam),
    ]:
        for n_cam in [4, 7, 8, 12]:
            step_ms = per_cam_ms * n_cam
            max_fps = 1000.0 / max(step_ms, 1e-6)
            rows.append({
                "workload": label,
                "cameras": n_cam,
                "est_step_ms": round(step_ms, 2),
                "max_fps_per_cam": round(max_fps, 1),
                "realtime_15fps": max_fps >= 15.0,
                "realtime_25fps": max_fps >= 25.0,
            })
    return rows


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Scalability, High-Density Wildtrack (7-Cam 1080p) & Failure Mode Analysis",
        "",
        f"- **Device:** `{report['device']['machine']}` / QCS8550 Hexagon NPU (HTP v73, QAIRT `2.48.0.260626`)",
        f"- **Timestamp (UTC):** `{report['generated_at']}`",
        "",
        "## 1. Wildtrack 7-Camera `1920×1080` High-Density Benchmark (`W8A8`, `0 MB` VTCM Spill)",
        "",
    ]
    ds = report["wildtrack_runs"][0]["dataset_stats"]
    lines.extend([
        f"- **Dataset:** `{ds['timesteps']}` synchronized timesteps (`2 FPS` cadence) × `{ds['cameras']}` HD cameras (`{ds['resolution']}` = `{ds['timesteps']*ds['cameras']}` frames)",
        f"- **Scene Density:** Avg **`{ds['avg_gt_people_per_frame']}`** / Max **`{ds['max_gt_people_per_frame']}`** people per frame (**`{ds['unique_gt_ids']}` unique GT IDs**, ~`{ds['avg_dets_per_cam']}` detections/cam)",
        "",
        "| Configuration | HOTA @0.5m | IDF1 @0.5m | MOTA @0.5m | HOTA @1.0m | IDF1 @1.0m | MOTA @1.0m | IDSW @1.0m | ReID Skip | Sync FPS | Agg FPS (7-cam) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["wildtrack_runs"]:
        m05, m10 = r["metrics_at_0_5m"], r["metrics_at_1_0m"]
        tp = r["throughput_compute_only"]
        lines.append(
            f"| **{r['label']}** | {m05['HOTA']:.2f}% | {m05['IDF1']:.2f}% | {m05['MOTA']:.2f}% | "
            f"**{m10['HOTA']:.2f}%** | **{m10['IDF1']:.2f}%** | **{m10['MOTA']:.2f}%** | {m10['IDSW']} | "
            f"{r['reid_skip_ratio']*100:.1f}% | {tp['sync_fps']:.1f} | **{tp['agg_fps_7cam']:.1f}** |"
        )

    lines.extend([
        "",
        "### Wildtrack 7-Cam `1080p` Compute Stage Breakdown (ms, excl. PNG disk read)",
        "",
        "| Configuration | Detect (7× 1080p) | Track (7× ByteTrack) | Adaptive ReID | Assoc (Cluster+Hung) | Compute Total | PNG Disk Read (ref) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["wildtrack_runs"]:
        t = r["timings_7cam_ms"]
        lines.append(
            f"| **{r['label']}** | {t['detect_7cam_ms']:.2f} | {t['track_7cam_ms']:.2f} | {t['reid_adaptive_ms']:.2f} | "
            f"{t['assoc_ms']:.2f} | **{t['compute_total_ms']:.2f}** | {t['png_disk_decode_ms']:.2f} |"
        )

    lines.extend([
        "",
        "## 2. Gallery Scalability Stress-Test (`M = 20` active tracks, `512-d` L2-norm embeddings)",
        "",
        "| Gallery Size `G` | Embedding RAM | Naive Hungarian Mean (ms) | Naive p95 (ms) | Top-K (`K=10`) + Cap (`60`) Mean (ms) | Gated p95 (ms) | Speedup |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for g in report["gallery_stress"]:
        flag = "*" if g["naive_early_stopped"] else ""
        lines.append(
            f"| {g['gallery_size']:,} | {g['gallery_ram_mb']:.2f} MB | {g['naive_mean_ms']:.2f}{flag} | {g['naive_p95_ms']:.2f} | "
            f"**{g['gated_mean_ms']:.2f}** | {g['gated_p95_ms']:.2f} | **{g['speedup_x']:.2f}×** |"
        )

    lines.extend([
        "",
        "## 3. Projected Multi-Camera Capacity on Single QCS8550 (Measured Compute Budget)",
        "",
        "| Workload | Cameras | Est. Step (ms) | Max FPS / Cam | ≥15 FPS CCTV | ≥25 FPS Live |",
        "| :--- | ---: | ---: | ---: | :---: | :---: |",
    ])
    for c in report["capacity_table"]:
        lines.append(
            f"| {c['workload']} | {c['cameras']} | {c['est_step_ms']:.1f} | **{c['max_fps_per_cam']:.1f}** | "
            f"{'YES' if c['realtime_15fps'] else 'NO'} | {'YES' if c['realtime_25fps'] else 'NO'} |"
        )

    ep = report["epfl_failure_analysis"]
    ef = ep["failure_analysis"]
    opt_wt = next((r for r in report["wildtrack_runs"] if r.get("optimized") and "YOLO11n" in r["label"]), report["wildtrack_runs"][0])
    wf = opt_wt["failure_analysis_1_0m"]
    lines.extend([
        "",
        "## 4. Quantitative Failure Mode Analysis (`YOLO11n W8A8 + OSNet-x1.0 W8A8`)",
        "",
        "### EPFL `6p` Density Split (`2,955` sync frames, `115` GT keyframes)",
        "",
        "| Subset | Keyframes | HOTA | IDF1 | MOTA | Precision | Recall | IDSW |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        f"| Low/Moderate Density (`1–3` GT) | {ep['density_1_3']['eval_frames']} | **{ep['density_1_3']['HOTA']:.2f}%** | **{ep['density_1_3']['IDF1']:.2f}%** | **{ep['density_1_3']['MOTA']:.2f}%** | {ep['density_1_3']['Precision']:.2f}% | {ep['density_1_3']['Recall']:.2f}% | {ep['density_1_3']['IDSW']} |",
        f"| High Density (`4–6` GT) | {ep['density_4_6']['eval_frames']} | {ep['density_4_6']['HOTA']:.2f}% | {ep['density_4_6']['IDF1']:.2f}% | {ep['density_4_6']['MOTA']:.2f}% | {ep['density_4_6']['Precision']:.2f}% | {ep['density_4_6']['Recall']:.2f}% | {ep['density_4_6']['IDSW']} |",
        f"| **Overall (`0..2954`)** | {ep['overall_metrics']['eval_frames']} | **{ep['overall_metrics']['HOTA']:.2f}%** | **{ep['overall_metrics']['IDF1']:.2f}%** | **{ep['overall_metrics']['MOTA']:.2f}%** | {ep['overall_metrics']['Precision']:.2f}% | {ep['overall_metrics']['Recall']:.2f}% | {ep['overall_metrics']['IDSW']} |",
        "",
        "### Root-Cause Breakdown (`IDSW`, `FN`, `FP`)",
        "",
        "| Dataset | Metric | Total | Breakdown |",
        "| :--- | :--- | ---: | :--- |",
        f"| **EPFL `6p`** (`max_dist=6.0` cells) | `IDSW` | {ef['total_idsw']} | `post_fn_reappear={ef['idsw_breakdown']['post_fn_reappear']}`, `crowd_crossing={ef['idsw_breakdown']['crowd_crossing']}`, `boundary_reentry={ef['idsw_breakdown']['boundary_reentry']}`, `other_drift={ef['idsw_breakdown']['other_drift']}` |",
        f"| **EPFL `6p`** (`max_dist=6.0` cells) | `FN` | {ef['total_fn']} | `occluded_crowded={ef['fn_breakdown']['occluded_crowded']}`, `isolated_miss={ef['fn_breakdown']['isolated_miss']}` |",
        f"| **EPFL `6p`** (`max_dist=6.0` cells) | `FP` | {ef['total_fp']} | `multiview_split_duplicate={ef['fp_breakdown']['multiview_split_duplicate']}`, `far_ghost={ef['fp_breakdown']['far_ghost']}` |",
        f"| **Wildtrack `1080p` (Optimized)** (`max_dist=1.0 m`) | `IDSW` | {wf['total_idsw']} | `post_fn_reappear={wf['idsw_breakdown']['post_fn_reappear']}`, `crowd_crossing={wf['idsw_breakdown']['crowd_crossing']}`, `boundary_reentry={wf['idsw_breakdown']['boundary_reentry']}`, `other_drift={wf['idsw_breakdown']['other_drift']}` |",
        f"| **Wildtrack `1080p` (Optimized)** (`max_dist=1.0 m`) | `FN` | {wf['total_fn']} | `occluded_crowded={wf['fn_breakdown']['occluded_crowded']}`, `isolated_miss={wf['fn_breakdown']['isolated_miss']}` |",
        f"| **Wildtrack `1080p` (Optimized)** (`max_dist=1.0 m`) | `FP` | {wf['total_fp']} | `multiview_split_duplicate={wf['fp_breakdown']['multiview_split_duplicate']}`, `far_ghost={wf['fp_breakdown']['far_ghost']}` |",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Wildtrack 7-cam 1080p, gallery stress-test, and failure analysis.")
    parser.add_argument("--wildtrack-dir", type=Path, default=Path("data/wildtrack"))
    parser.add_argument("--num-frames", type=int, default=50)
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--qnn-lib-dir", type=str, default="/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/aarch64-oe-linux-gcc11.2")
    parser.add_argument("--runner-lib", type=str, default="cpp/qnn_engine/build/libqnn_runner.so")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    gt_wt = load_wildtrack_gt(args.wildtrack_dir / "annotations_positions", args.num_frames)
    wt_runs = [
        run_wildtrack_eval(
            "YOLO11n + OSNet-x1.0 (Before: Unoptimized)",
            Path("models/yolo11n_int8_w8a8.bin"),
            Path("models/osnet_x1_0_int8.bin"),
            args.wildtrack_dir,
            gt_wt,
            args.num_frames,
            args.qnn_lib_dir,
            args.runner_lib,
            optimized=False,
        ),
        run_wildtrack_eval(
            "YOLO11n + OSNet-x1.0 (After: Best-View-1 + ROI + Gate)",
            Path("models/yolo11n_int8_w8a8.bin"),
            Path("models/osnet_x1_0_int8.bin"),
            args.wildtrack_dir,
            gt_wt,
            args.num_frames,
            args.qnn_lib_dir,
            args.runner_lib,
            optimized=True,
            max_views_per_cluster=1,
        ),
        run_wildtrack_eval(
            "YOLOv8n + OSNet-x0.25 (After: Best-View-1 + ROI + Gate)",
            Path("models/yolov8n_int8_w8a8.bin"),
            Path("models/osnet_x0_25_int8.bin"),
            args.wildtrack_dir,
            gt_wt,
            args.num_frames,
            args.qnn_lib_dir,
            args.runner_lib,
            optimized=True,
            max_views_per_cluster=1,
        ),
    ]

    gallery_stress = run_gallery_stress_test([10, 50, 100, 250, 500, 1000, 2000])
    epfl_fail = run_epfl_failure_analysis(args.config)
    capacity = compute_capacity_table(wt_runs[1], epfl_fail)

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": {
            "hostname": os.uname().nodename if hasattr(os, "uname") else platform.node(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "wildtrack_runs": wt_runs,
        "gallery_stress": gallery_stress,
        "capacity_table": capacity,
        "epfl_failure_analysis": epfl_fail,
    }

    args.results_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.results_dir / "scale_and_failure_analysis.json"
    md_path = args.results_dir / "scale_and_failure_analysis.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"\n[DONE] Saved {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
