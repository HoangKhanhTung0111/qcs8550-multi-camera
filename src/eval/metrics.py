"""Pure-NumPy Multi-Target Multi-Camera Tracking (MTMCT) evaluation metrics: HOTA, IDF1, MOTA, IDSW."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np

from src.tracking.matching import linear_sum_assignment


def load_epfl_gt(gt_path: str | Path) -> Tuple[Dict[int, Dict[int, Tuple[float, float]]], Dict[str, int]]:
    """Parse EPFL gt_lab_6p.txt into frame_idx -> {gt_person_id: (gx, gy)} on the 56x56 grid."""
    lines = Path(gt_path).read_text(encoding="utf-8", errors="ignore").splitlines()
    hdr = [int(x) for x in lines[1].split()]
    n_frames, n_people, gw, gh, step, f0, f1 = hdr

    gt_by_frame: Dict[int, Dict[int, Tuple[float, float]]] = {}
    for idx in range(2, len(lines)):
        frame_idx = idx - 2
        vals = [int(x) for x in lines[idx].split()]
        active: Dict[int, Tuple[float, float]] = {}
        for person_id, cell in enumerate(vals):
            if cell >= 0:
                gx = float(cell % gw)
                gy = float(cell // gw)
                active[person_id] = (gx, gy)
        if active:
            gt_by_frame[frame_idx] = active

    meta = {
        "n_frames": n_frames,
        "n_people": n_people,
        "grid_w": gw,
        "grid_h": gh,
        "step": step,
        "first_frame": f0,
        "last_frame": f1,
        "annotated_frames": len(gt_by_frame),
    }
    return gt_by_frame, meta


def fuse_multicam_predictions(
    timeline_payload: Dict[str, Any],
) -> Tuple[Dict[int, Dict[int, Tuple[float, float]]], Dict[int, Set[str]]]:
    """Fuse synchronized 4-camera detections into median floor-plane (gx, gy) per Global ID per frame."""
    per_frame_gid: Dict[int, Dict[int, List[Tuple[float, float]]]] = defaultdict(lambda: defaultdict(list))
    cams_per_gid: Dict[int, Set[str]] = defaultdict(set)

    for seg in timeline_payload["global_tracks"]:
        gid = int(seg["global_id"])
        cam = str(seg["camera_id"])
        cams_per_gid[gid].add(cam)
        for b in seg["bboxes"]:
            if "ground_xy" in b:
                per_frame_gid[int(b["frame"])][gid].append((float(b["ground_xy"][0]), float(b["ground_xy"][1])))

    fused: Dict[int, Dict[int, Tuple[float, float]]] = {}
    for frame_idx, gid_map in per_frame_gid.items():
        fused[frame_idx] = {}
        for gid, pts in gid_map.items():
            arr = np.array(pts, dtype=np.float64)
            fused[frame_idx][gid] = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
    return fused, cams_per_gid


def _dist_matrix(
    gt_pts: List[Tuple[float, float]], pr_pts: List[Tuple[float, float]]
) -> np.ndarray:
    if not gt_pts or not pr_pts:
        return np.zeros((len(gt_pts), len(pr_pts)), dtype=np.float64)
    g = np.array(gt_pts, dtype=np.float64)
    p = np.array(pr_pts, dtype=np.float64)
    diff = g[:, None, :] - p[None, :, :]
    return np.sqrt(np.sum(diff * diff, axis=-1))


def evaluate_mtmct(
    gt_by_frame: Dict[int, Dict[int, Tuple[float, float]]],
    pred_by_frame: Dict[int, Dict[int, Tuple[float, float]]],
    cams_per_gid: Dict[int, Set[str]] | None = None,
    max_dist: float = 6.0,
) -> Dict[str, Any]:
    """Compute CLEAR MOT (MOTA, IDSW), Identity (IDF1, IDP, IDR), and HOTA (DetA, AssA, LocA)."""
    eval_frames = sorted(gt_by_frame.keys())
    all_gt_ids = sorted({gid for f in eval_frames for gid in gt_by_frame[f].keys()})
    all_pr_ids = sorted({pid for f in eval_frames for pid in pred_by_frame.get(f, {}).keys()})
    gt_to_idx = {gid: i for i, gid in enumerate(all_gt_ids)}
    pr_to_idx = {pid: j for j, pid in enumerate(all_pr_ids)}

    # --- 1. CLEAR MOT & global match matrix (at max_dist) ---
    tp = 0
    fp = 0
    fn = 0
    idsw = 0
    frag = 0
    last_match: Dict[int, int] = {}
    was_tracked: Dict[int, bool] = {}
    id_cooccur = np.zeros((len(all_gt_ids), len(all_pr_ids)), dtype=np.int64)
    gt_totals = np.zeros(len(all_gt_ids), dtype=np.int64)
    pr_totals = np.zeros(len(all_pr_ids), dtype=np.int64)
    matched_dists: List[float] = []

    BIG = 1e6
    for f in eval_frames:
        g_map = gt_by_frame[f]
        p_map = pred_by_frame.get(f, {})
        g_ids = sorted(g_map.keys())
        p_ids = sorted(p_map.keys())

        for gid in g_ids:
            gt_totals[gt_to_idx[gid]] += 1
        for pid in p_ids:
            pr_totals[pr_to_idx[pid]] += 1

        dmat = _dist_matrix([g_map[g] for g in g_ids], [p_map[p] for p in p_ids])
        cost = np.where(dmat <= max_dist, dmat, BIG)
        rows, cols = linear_sum_assignment(cost)

        frame_matched_gt = set()
        frame_matched_pr = set()
        for r, c in zip(rows, cols):
            if cost[r, c] >= BIG * 0.5:
                continue
            gid = g_ids[r]
            pid = p_ids[c]
            frame_matched_gt.add(gid)
            frame_matched_pr.add(pid)
            tp += 1
            matched_dists.append(float(dmat[r, c]))
            id_cooccur[gt_to_idx[gid], pr_to_idx[pid]] += 1

            if gid in last_match and last_match[gid] != pid:
                idsw += 1
            if was_tracked.get(gid) is False:
                frag += 1
            last_match[gid] = pid
            was_tracked[gid] = True

        for gid in g_ids:
            if gid not in frame_matched_gt:
                fn += 1
                if gid in was_tracked:
                    was_tracked[gid] = False
        fp += len(p_ids) - len(frame_matched_pr)

    num_gt_total = max(tp + fn, 1)
    mota = 1.0 - (fp + fn + idsw) / num_gt_total
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    mean_err = float(np.mean(matched_dists)) if matched_dists else 0.0

    # --- 2. Identity Metrics (IDF1, IDP, IDR) via exact global Hungarian matching ---
    if id_cooccur.size > 0:
        r_id, c_id = linear_sum_assignment(-id_cooccur.astype(np.float64))
        idtp = int(sum(id_cooccur[r, c] for r, c in zip(r_id, c_id)))
    else:
        idtp = 0
    total_gt_sum = int(gt_totals.sum())
    total_pr_sum = int(pr_totals.sum())
    idfn = total_gt_sum - idtp
    idfp = total_pr_sum - idtp
    idf1 = (2.0 * idtp) / max(2 * idtp + idfp + idfn, 1)
    idp = idtp / max(idtp + idfp, 1)
    idr = idtp / max(idtp + idfn, 1)

    # --- 3. HOTA (Luiten et al., CVPR 2021) over 19 similarity thresholds alpha in [0.05..0.95] ---
    alphas = np.linspace(0.05, 0.95, 19)
    hota_a, deta_a, assa_a, loca_a = [], [], [], []

    for alpha in alphas:
        dist_thr = max_dist * (1.0 - alpha)
        tp_a = 0
        fp_a = 0
        fn_a = 0
        loc_sum = 0.0
        matches_co = np.zeros((len(all_gt_ids), len(all_pr_ids)), dtype=np.int64)
        frame_pairs: List[Tuple[int, int]] = []

        for f in eval_frames:
            g_map = gt_by_frame[f]
            p_map = pred_by_frame.get(f, {})
            g_ids = sorted(g_map.keys())
            p_ids = sorted(p_map.keys())
            if not g_ids or not p_ids:
                fn_a += len(g_ids)
                fp_a += len(p_ids)
                continue
            dmat = _dist_matrix([g_map[g] for g in g_ids], [p_map[p] for p in p_ids])
            sim = np.maximum(0.0, 1.0 - dmat / max_dist)
            cost = np.where(sim >= alpha, -sim, BIG)
            rows, cols = linear_sum_assignment(cost)

            m_gt = 0
            for r, c in zip(rows, cols):
                if cost[r, c] >= BIG * 0.5:
                    continue
                gi, pi = gt_to_idx[g_ids[r]], pr_to_idx[p_ids[c]]
                matches_co[gi, pi] += 1
                frame_pairs.append((gi, pi))
                loc_sum += float(sim[r, c])
                m_gt += 1
            tp_a += m_gt
            fn_a += len(g_ids) - m_gt
            fp_a += len(p_ids) - m_gt

        det = tp_a / max(tp_a + fp_a + fn_a, 1)
        loc = loc_sum / max(tp_a, 1)
        if tp_a > 0:
            ass_sum = 0.0
            for gi, pi in frame_pairs:
                tpa = matches_co[gi, pi]
                fpa = pr_totals[pi] - tpa
                fna = gt_totals[gi] - tpa
                ass_sum += tpa / max(tpa + fpa + fna, 1)
            ass = ass_sum / tp_a
        else:
            ass = 0.0

        deta_a.append(det)
        assa_a.append(ass)
        loca_a.append(loc)
        hota_a.append(float(np.sqrt(max(det * ass, 0.0))))

    cross_cam_ids = sum(1 for cset in (cams_per_gid or {}).values() if len(cset) >= 2)
    return {
        "eval_frames": len(eval_frames),
        "max_dist_cells": max_dist,
        "HOTA": round(float(np.mean(hota_a)) * 100.0, 2),
        "DetA": round(float(np.mean(deta_a)) * 100.0, 2),
        "AssA": round(float(np.mean(assa_a)) * 100.0, 2),
        "LocA": round(float(np.mean(loca_a)) * 100.0, 2),
        "IDF1": round(idf1 * 100.0, 2),
        "IDP": round(idp * 100.0, 2),
        "IDR": round(idr * 100.0, 2),
        "MOTA": round(mota * 100.0, 2),
        "Precision": round(precision * 100.0, 2),
        "Recall": round(recall * 100.0, 2),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "IDSW": idsw,
        "Frag": frag,
        "mean_loc_err_cells": round(mean_err, 2),
        "num_gt_ids": len(all_gt_ids),
        "num_pred_ids": len(all_pr_ids),
        "cross_cam_ids": cross_cam_ids,
    }
