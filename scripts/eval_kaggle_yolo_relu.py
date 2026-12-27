"""Compile, profile, and benchmark Kaggle-distilled YOLO11n-ReLU & W4A8-QAT on QCS8550 HTP v73.

Usage (on QCS8550):
  python3 scripts/eval_kaggle_yolo_relu.py
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_model_ablation import collect_detector_frames
from scripts.run_quantization_study import (
    benchmark_yolo_variant,
    build_nhwc_calib_list,
    compile_variant,
    eval_detector_vs_fp32,
    profile_htp_binary,
    qairt_env,
    run_cmd,
)
from src.eval.metrics import evaluate_mtmct, fuse_multicam_predictions, load_epfl_gt
from src.inference.base import preprocess_yolo
from src.inference.onnx_backend import ONNXDetector
from src.inference.qnn_backend import QNNDetector, QNNReIDExtractor
from src.pipeline.multi_cam_engine import MultiCameraEngine


def ensure_yolo_calib(calib_dir: Path, eval_frames: List[np.ndarray], n_samples: int = 32) -> Path:
    """Reuse existing NCHW YOLO calibration list or generate from EPFL frames."""
    for cand in (
        ROOT / "outputs" / "calib" / "yolo_list_images.txt",
        ROOT / "outputs" / "calib" / "yolo_list.txt",
        ROOT / "data" / "calib" / "yolo_list_images.txt",
        ROOT / "outputs" / "quant_study" / "calib_yolo" / "images_list.txt",
        calib_dir / "images_list.txt",
    ):
        if cand.exists() and cand.stat().st_size > 0:
            lines = [ln.strip() for ln in cand.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lines and Path(lines[0].split(":=", 1)[1].strip()).exists():
                print(f"[CALIB] Reusing {len(lines)} samples from {cand}")
                return cand

    calib_dir.mkdir(parents=True, exist_ok=True)
    lines = []
    step = max(1, len(eval_frames) // n_samples)
    chosen = eval_frames[::step][:n_samples]
    for idx, frame in enumerate(chosen):
        inp, _, _, _ = preprocess_yolo(frame, (640, 640))
        raw_path = (calib_dir / f"images_{idx:03d}.raw").resolve()
        np.ascontiguousarray(inp, dtype=np.float32).tofile(str(raw_path))
        lines.append(f"images:={raw_path}")
    list_path = (calib_dir / "images_list.txt").resolve()
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[CALIB] Generated {len(lines)} YOLO calibration samples -> {list_path}")
    return list_path


def build_dynamic_mpq_slim_overrides(
    fp32_dlc: Path, out_json: Path, sdk_root: Path, qairt_python: str, env: Dict[str, str]
) -> Path:
    """Discover Detect-head post-Softmax DFL box-decode tensors dynamically from DLC info."""
    arch = "aarch64-oe-linux-gcc11.2"
    rc, out = run_cmd([qairt_python, str(sdk_root / "bin" / arch / "qairt-dlc-info"), "-i", str(fp32_dlc)], env, "DLC-INFO:relu_mpq")
    if rc != 0:
        raise RuntimeError(f"qairt-dlc-info failed for {fp32_dlc}: {out[-300:]}")

    tensors: List[str] = []
    seen = set()
    exact_targets = (
        "/dfl/conv/Conv",
        "/dfl/Reshape_1",
        "/Slice",
        "/Slice_1",
        "/Sub",
        "/Sub_1",
        "/Add",
        "/Add_1",
        "/Add_2",
        "/Div",
        "/Div_1",
        "/Concat_2",
        "/Mul_2",
        "/model.23/dfl/conv/Conv",
        "/model.23/dfl/Reshape_1",
        "/model.23/Slice",
        "/model.23/Slice_1",
        "/model.23/Sub",
        "/model.23/Sub_1",
        "/model.23/Add_1",
        "/model.23/Add_2",
        "/model.23/Div_1",
        "/model.23/Concat_2",
        "/model.23/Mul_2",
    )
    for ln in out.splitlines():
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 5:
            continue
        op_name = parts[2]
        if op_name not in exact_targets:
            continue
        for cand in (op_name + "_output_0", op_name + "_output_0_0123"):
            if cand not in seen and cand in out:
                seen.add(cand)
                tensors.append(cand)
    if "boxes" not in seen and "boxes" in out:
        tensors.append("boxes")

    payload = {
        "activation_encodings": {t: [{"bitwidth": 16, "dtype": "int"}] for t in tensors},
        "param_encodings": {},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[MPQ-SLIM] Wrote {len(tensors)} INT16 post-Softmax overrides -> {out_json}: {tensors[:6]}...")
    return out_json


def build_head8_param_overrides(onnx_path: Path, out_json: Path) -> Path:
    """Create AIMET quantization_overrides JSON keeping the 6 final detection head conv weights at INT8."""
    import onnx

    m = onnx.load(str(onnx_path))
    suffixes = ("cv2.0.2", "cv2.1.2", "cv2.2.2", "cv3.0.2", "cv3.1.2", "cv3.2.2")
    weight_names = sorted(
        {
            n.input[1]
            for n in m.graph.node
            if n.op_type == "Conv" and len(n.input) >= 2 and any(s in n.input[1] for s in suffixes)
        }
    )
    if len(weight_names) != 6:
        raise RuntimeError(f"Expected 6 head conv weights in {onnx_path}, found {len(weight_names)}: {weight_names}")
    payload = {
        "activation_encodings": {},
        "param_encodings": {w: [{"bitwidth": 8, "dtype": "int"}] for w in weight_names},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[HEAD8] Wrote 6 INT8 head param overrides -> {out_json}: {weight_names}")
    return out_json


def run_mtmct_eval(
    label: str,
    det_bin: Path,
    reid_bin: Path,
    cfg: Dict[str, Any],
    gt_sub: Dict[int, Any],
) -> Dict[str, Any]:
    run_cfg = copy.deepcopy(cfg)
    run_cfg["models"]["detector"]["qnn_int8_path"] = str(det_bin)
    run_cfg["models"]["reid"]["qnn_int8_path"] = str(reid_bin)
    engine = MultiCameraEngine(
        cfg=run_cfg,
        det_backend="qnn_htp_int8",
        reid_backend="qnn_htp_int8",
        stream_backend="gstreamer",
        use_homography=True,
    )
    try:
        pipe_sum = engine.run(start_frame=0, max_frames=2955)
    finally:
        engine.close()

    payload = engine.timeline.finalize(run_cfg["dataset"]["name"], engine.cam_ids)
    fused, cams_gid = fuse_multicam_predictions(payload)
    metrics = evaluate_mtmct(gt_sub, fused, cams_per_gid=cams_gid, max_dist=6.0)
    tp = pipe_sum["throughput"]
    print(
        f"  [MTMCT] {label:44s} | HOTA={metrics['HOTA']:.2f}% IDF1={metrics['IDF1']:.2f}% "
        f"MOTA={metrics['MOTA']:.2f}% IDSW={metrics['IDSW']} | {tp['aggregate_stream_fps']:.1f} agg FPS ({tp['sync_fps']:.1f} sync)"
    )
    return {
        "label": label,
        "detector": det_bin.name,
        "reid": reid_bin.name,
        "metrics": metrics,
        "pipeline": pipe_sum,
    }


def summarize_profile(p: Dict[str, Any]) -> Dict[str, Any]:
    if p.get("status") != "ok":
        return p
    cats = p.get("by_category", [])
    act_pct = next((c["pct"] for c in cats if "Activation" in c["category"]), 0.0)
    conv_pct = next((c["pct"] for c in cats if "Conv" in c["category"]), 0.0)
    trans_pct = next((c["pct"] for c in cats if "Transpose" in c["category"]), 0.0)
    top1 = p["top_10_ops"][0] if p.get("top_10_ops") else {"name": "—", "pct": 0.0}
    return {
        "model": p.get("model"),
        "status": "ok",
        "accelerator_execute_us": p.get("accelerator_execute_us", 0.0),
        "accelerator_no_wait_us": p.get("accelerator_no_wait_us", 0.0),
        "total_cycles": p.get("total_cycles", 0),
        "sum_subevent_cycles": p.get("sum_subevent_cycles", 0),
        "hvx_threads": p.get("hvx_threads", 0),
        "activation_pct": act_pct,
        "conv_pct": conv_pct,
        "transpose_pct": trans_pct,
        "input_nchw_to_nhwc_pct": p.get("input_nchw_to_nhwc_pct", 0.0),
        "c2psa_model10_pct": p.get("c2psa_model10_pct", 0.0),
        "dfl_box_decode_pct": p.get("dfl_box_decode_pct", 0.0),
        "top_1_op": top1,
        "by_category": cats,
        "top_10_ops": p.get("top_10_ops", []),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--sdk-root", type=Path, default=Path("/opt/qcom/qairt-new/qairt/2.48.0.260626"))
    parser.add_argument("--qairt-python", type=str, default="/data/kit/qnnenv/bin/python")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--timed", type=int, default=200)
    parser.add_argument("--out-json", type=Path, default=ROOT / "results" / "yolo11n_relu_kaggle_study.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "results" / "yolo11n_relu_kaggle_study.md")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env = qairt_env(args.sdk_root)
    qnn_lib_dir = str(args.sdk_root / "lib" / "aarch64-oe-linux-gcc11.2")
    runner_lib = str(ROOT / "cpp" / "qnn_engine" / "build" / "libqnn_runner.so")
    work_dir = ROOT / "outputs" / "kaggle_yolo_relu"
    work_dir.mkdir(parents=True, exist_ok=True)

    models_dir = ROOT / "models"
    silu_onnx = models_dir / "yolo11n_640_split.onnx"
    relu_onnx = models_dir / "yolo11n_relu_640_split.onnx"
    relu_head8_onnx = models_dir / "yolo11n_relu_w4a8_head8_640_split.onnx"
    relu_qat_onnx = models_dir / "yolo11n_relu_w4a8_qat_640_split.onnx"
    for p in (silu_onnx, relu_onnx, relu_qat_onnx):
        if not p.exists():
            raise FileNotFoundError(f"Missing required ONNX: {p}")

    # Collect 48 real EPFL indoor frames
    eval_frames = collect_detector_frames(Path(cfg["dataset"]["root_dir"]), num_frames=48)
    print(f"[DATA] Loaded {len(eval_frames)} EPFL eval frames.")
    calib_nchw = ensure_yolo_calib(work_dir / "calib_yolo", eval_frames, n_samples=32)
    calib_nhwc = build_nhwc_calib_list(calib_nchw, (3, 640, 640), work_dir / "calib_yolo_nhwc", "images")

    # 1. Compile Kaggle YOLO11n-ReLU variants on QCS8550 (QAIRT 2.48)
    print("\n=== [1/4] Compiling YOLO11n-ReLU Context Binaries on QCS8550 (QAIRT 2.48) ===")
    m_relu_w8a8 = compile_variant(
        "y11_relu_w8a8", relu_onnx, "images", "1,3,640,640", calib_nchw,
        work_dir, args.sdk_root, args.qairt_python, env, precision="w8a8", per_channel=True,
    )
    m_relu_w8a8_nhwc = compile_variant(
        "y11_relu_w8a8_nhwc", relu_onnx, "images", "1,3,640,640", calib_nhwc,
        work_dir, args.sdk_root, args.qairt_python, env, precision="w8a8", per_channel=True,
        desired_input_layout="NHWC",
    )

    # Dynamic MPQ-Slim overrides on ReLU DLC
    mpq_meta = {"status": "skipped"}
    relu_fp32_dlc = work_dir / "y11_relu_w8a8_fp32.dlc"
    if relu_fp32_dlc.exists():
        ov_json = build_dynamic_mpq_slim_overrides(relu_fp32_dlc, work_dir / "y11_relu_mpq_slim_overrides.json", args.sdk_root, args.qairt_python, env)
        mpq_meta = compile_variant(
            "y11_relu_mpq_slim", relu_onnx, "images", "1,3,640,640", calib_nchw,
            work_dir, args.sdk_root, args.qairt_python, env, precision="mpq_dfl16", per_channel=True,
            overrides_json=ov_json,
        )

    m_relu_w4a8_ptq = compile_variant(
        "y11_relu_w4a8_ptq", relu_onnx, "images", "1,3,640,640", calib_nchw,
        work_dir, args.sdk_root, args.qairt_python, env, precision="w4a8", per_channel=True,
        cached_fp32_dlc=relu_fp32_dlc if relu_fp32_dlc.exists() else None,
    )
    m_relu_w4a8_head8 = {"status": "skipped"}
    if relu_head8_onnx.exists():
        head8_ov = build_head8_param_overrides(relu_head8_onnx, work_dir / "y11_relu_w4a8_head8_overrides.json")
        m_relu_w4a8_head8 = compile_variant(
            "y11_relu_w4a8_head8", relu_head8_onnx, "images", "1,3,640,640", calib_nchw,
            work_dir, args.sdk_root, args.qairt_python, env, precision="w4a8", per_channel=True,
            overrides_json=head8_ov,
        )
    m_relu_w4a8_qat = compile_variant(
        "y11_relu_w4a8_qat", relu_qat_onnx, "images", "1,3,640,640", calib_nchw,
        work_dir, args.sdk_root, args.qairt_python, env, precision="w4a8", per_channel=True,
    )
    compiled = [m_relu_w8a8, m_relu_w8a8_nhwc, mpq_meta, m_relu_w4a8_ptq, m_relu_w4a8_head8, m_relu_w4a8_qat]
    print("Compiled:", json.dumps(compiled, indent=2))

    # 2. Microbenchmark pinned to Prime core cpu5 (3.19 GHz) vs FP32 YOLO11n-SiLU reference
    print("\n=== [2/4] Benchmarking vs Stock YOLO11n-SiLU FP32 (pinned cpu5) ===")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {5})
    raw_inp, _, _, _ = preprocess_yolo(eval_frames[0], (640, 640))

    ref_det = ONNXDetector(str(silu_onnx), conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
    ref_raw = ref_det.predict_raw(raw_inp)
    if isinstance(ref_raw, list) and len(ref_raw) == 2:
        ra, rb = ref_raw[0], ref_raw[1]
        ref_raw_outs = [ra, rb] if ra.shape[1] == 4 else [rb, ra]
    else:
        ref_raw_outs = [ref_raw[:, :4, :], ref_raw[:, 4:, :]]
    ref_boxes = [ref_det.detect(f) for f in eval_frames]

    # Also check distilled FP32 ReLU ONNX fidelity directly against FP32 SiLU teacher
    relu_fp32_det = ONNXDetector(str(relu_onnx), conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
    relu_fp32_preds = [relu_fp32_det.detect(f) for f in eval_frames]
    relu_fp32_fid = eval_detector_vs_fp32(ref_boxes, relu_fp32_preds)
    print(f"  [ONNX FP32] YOLO11n-ReLU vs SiLU FP32 | P={relu_fp32_fid['precision']:.4f} R={relu_fp32_fid['recall']:.4f} IoU={relu_fp32_fid['mean_matched_iou']:.4f} MAE={relu_fp32_fid['box_mae_px']:.2f}px")

    # Stock references already compiled on QCS8550
    stock_w8a8 = {"status": "ok", "tag": "yolo11n_int8_w8a8", "bin_path": str(models_dir / "yolo11n_int8_w8a8.bin"),
                  "size_mb": round((models_dir / "yolo11n_int8_w8a8.bin").stat().st_size / (1024 * 1024), 2), "vtcm_spill_mb": 0.0}
    stock_mpq_path = ROOT / "outputs" / "quant_study" / "yolo11n_mpq_slim_nchw.bin"
    stock_w4a8_path = ROOT / "outputs" / "quant_study" / "y11_w4a8_pc.bin"
    stock_mpq = {"status": "ok" if stock_mpq_path.exists() else "missing", "tag": "yolo11n_mpq_slim_nchw",
                 "bin_path": str(stock_mpq_path), "size_mb": round(stock_mpq_path.stat().st_size / (1024 * 1024), 2) if stock_mpq_path.exists() else 0.0, "vtcm_spill_mb": 0.0}
    stock_w4a8 = {"status": "ok" if stock_w4a8_path.exists() else "missing", "tag": "y11_w4a8_pc",
                  "bin_path": str(stock_w4a8_path), "size_mb": round(stock_w4a8_path.stat().st_size / (1024 * 1024), 2) if stock_w4a8_path.exists() else 0.0, "vtcm_spill_mb": 0.0}

    bench_rows = [
        benchmark_yolo_variant(stock_w8a8, "SiLU W8A8 (Stock NCHW)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(stock_mpq, "SiLU MPQ-Slim (Stock NCHW)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(stock_w4a8, "SiLU W4A8 (Naive PTQ)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(m_relu_w8a8, "ReLU W8A8 (Kaggle NCHW)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(m_relu_w8a8_nhwc, "ReLU W8A8 (Kaggle NHWC)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(mpq_meta, "ReLU MPQ-Slim (Kaggle NCHW)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(m_relu_w4a8_ptq, "ReLU W4A8 (Naive PTQ)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(m_relu_w4a8_head8, "ReLU W4A8-Head8 (Kaggle v3 QAT)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(m_relu_w4a8_qat, "ReLU W4A8 (Kaggle v3 QAT)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
    ]

    # 3. Per-Op HTP v73 Cycle Profiling
    print("\n=== [3/4] Per-Op Hexagon HTP v73 Cycle Profiling ===")
    prof_targets = [
        ("SiLU W8A8 (Stock NCHW)", models_dir / "yolo11n_int8_w8a8.bin", calib_nchw),
        ("ReLU W8A8 (Kaggle NCHW)", Path(m_relu_w8a8["bin_path"]) if m_relu_w8a8["status"] == "ok" else None, calib_nchw),
        ("ReLU W8A8 (Kaggle NHWC)", Path(m_relu_w8a8_nhwc["bin_path"]) if m_relu_w8a8_nhwc["status"] == "ok" else None, calib_nhwc),
        ("ReLU W4A8-Head8 (Kaggle v3 QAT)", Path(m_relu_w4a8_head8["bin_path"]) if m_relu_w4a8_head8.get("status") == "ok" else None, calib_nchw),
        ("ReLU W4A8 (Kaggle v3 QAT)", Path(m_relu_w4a8_qat["bin_path"]) if m_relu_w4a8_qat["status"] == "ok" else None, calib_nchw),
    ]
    profiles = []
    for label, bp, clist in prof_targets:
        if bp is None or not bp.exists():
            continue
        p = profile_htp_binary(bp, clist, args.sdk_root, env, work_dir)
        sp = summarize_profile(p)
        sp["label"] = label
        profiles.append(sp)
        print(
            f"  [PROF] {label:28s} | accel={sp.get('accelerator_execute_us', 0):.1f} us | "
            f"act={sp.get('activation_pct', 0):.1f}% | conv={sp.get('conv_pct', 0):.1f}% | "
            f"trans={sp.get('transpose_pct', 0):.1f}% | dfl={sp.get('dfl_box_decode_pct', 0):.1f}% | "
            f"top1={sp.get('top_1_op', {}).get('name', '—')} ({sp.get('top_1_op', {}).get('pct', 0):.1f}%)"
        )

    # 4. End-to-End 4-Cam GStreamer MTMCT (EPFL 6p, unpinned multi-threaded)
    print("\n=== [4/4] End-to-End 4-Cam GStreamer MTMCT (EPFL 6p) ===")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(range(os.cpu_count() or 8)))
    gt_all, _ = load_epfl_gt(cfg["dataset"]["gt_file"])
    gt_sub = {f: v for f, v in gt_all.items() if 0 <= f <= 2954}
    osnet_w8a8 = models_dir / "osnet_x1_0_int8.bin"
    osnet_w4a8_qat = ROOT / "outputs" / "quant_study" / "os10_w4a8_qat.bin"

    mtmct_rows = []
    combos = [
        ("SiLU W8A8 + OSNet W8A8 (Baseline)", models_dir / "yolo11n_int8_w8a8.bin", osnet_w8a8),
        ("ReLU W8A8 + OSNet W8A8", Path(m_relu_w8a8.get("bin_path", "")), osnet_w8a8),
        ("ReLU MPQ-Slim + OSNet W8A8", Path(mpq_meta.get("bin_path", "")), osnet_w8a8),
        ("ReLU W4A8-PTQ + OSNet W4A8-QAT", Path(m_relu_w4a8_ptq.get("bin_path", "")), osnet_w4a8_qat),
        ("ReLU W4A8-Head8 + OSNet W4A8-QAT", Path(m_relu_w4a8_head8.get("bin_path", "")), osnet_w4a8_qat),
        ("ReLU W4A8-QAT + OSNet W4A8-QAT (FULL W4A8)", Path(m_relu_w4a8_qat.get("bin_path", "")), osnet_w4a8_qat),
    ]
    for label, d_bin, r_bin in combos:
        if not d_bin.exists() or not r_bin.exists():
            print(f"  [SKIP] {label}: missing {d_bin} or {r_bin}")
            continue
        mtmct_rows.append(run_mtmct_eval(label, d_bin, r_bin, cfg, gt_sub))

    result = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": platform.platform(),
        "sdk": "QAIRT 2.48.0.260626",
        "warmup": args.warmup,
        "timed": args.timed,
        "eval_frames": len(eval_frames),
        "fp32_relu_vs_silu_onnx": relu_fp32_fid,
        "compiled": compiled,
        "microbenchmarks": bench_rows,
        "htp_profiles": profiles,
        "mtmct_epfl_6p": mtmct_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    # Write Markdown report
    lines = [
        "# Kaggle GPU `YOLO11n` (`SiLU → ReLU`) & Full `W4A8` QAT Study — QCS8550 HTP v73",
        "",
        f"- **Device / SDK:** `{result['device']}` | `{result['sdk']}` (pinned `cpu5` Prime `3.19 GHz` for microbenchmarks)",
        f"- **Protocol:** `{args.warmup}` warmup / `{args.timed}` timed iterations, `{len(eval_frames)}` EPFL indoor frames vs `YOLO11n-SiLU FP32`",
        f"- **Distilled FP32 `YOLO11n-ReLU` vs `SiLU` (ONNX):** `P={relu_fp32_fid['precision']:.4f}` | `R={relu_fp32_fid['recall']:.4f}` | `IoU={relu_fp32_fid['mean_matched_iou']:.4f}` | `MAE={relu_fp32_fid['box_mae_px']:.2f} px`",
        "",
        "## 1. HTP v73 Context Binary Size, Latency & Fidelity vs `YOLO11n-SiLU FP32`",
        "",
        "| Variant | Size (MB) | Spill (MB) | Raw (ms) | E2E (ms) | P | R | Mean IoU | MAE (px) | Box SQNR (dB) | Score SQNR (dB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in bench_rows:
        if r.get("status") != "ok":
            lines.append(f"| {r['label']} | — | — | FAILED ({r.get('status')}) | — | — | — | — | — | — | — |")
            continue
        f = r["fidelity"]
        lines.append(
            f"| {r['label']} | {r['size_mb']:.2f} | {r['vtcm_spill_mb']:.2f} | "
            f"{r['latency']['raw_inference']['mean_ms']:.2f} | {r['latency']['end_to_end']['mean_ms']:.2f} | "
            f"{f['precision']:.4f} | {f['recall']:.4f} | {f['mean_matched_iou']:.4f} | {f['box_mae_px']:.2f} | "
            f"{r['sqnr_db']['boxes']:.1f} | {r['sqnr_db']['scores']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. Per-Op Hexagon HTP v73 Cycle Breakdown (`qnn-profile-viewer`)",
        "",
        "| Model | Accel (µs) | No-Wait (µs) | HVX | Activation % | Conv/DWConv % | Transpose % | DFL % | Top-1 Op |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for p in profiles:
        if p.get("status") != "ok":
            continue
        top1 = p.get("top_1_op", {"name": "—", "pct": 0.0})
        lines.append(
            f"| {p['label']} | {p['accelerator_execute_us']:.1f} | {p['accelerator_no_wait_us']:.1f} | {p['hvx_threads']} | "
            f"{p['activation_pct']:.1f}% | {p['conv_pct']:.1f}% | {p['transpose_pct']:.1f}% | {p['dfl_box_decode_pct']:.1f}% | "
            f"`{top1['name']}` ({top1['pct']:.1f}%) |"
        )

    lines.extend([
        "",
        "## 3. End-to-End 4-Cam GStreamer MTMCT (`EPFL 6p`, `2,955` frames)",
        "",
        "| Pipeline | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mrun in mtmct_rows:
        m = mrun["metrics"]
        tp = mrun["pipeline"]["throughput"]
        lines.append(
            f"| {mrun['label']} | {m['HOTA']:.2f} | {m['DetA']:.2f} | {m['AssA']:.2f} | {m['IDF1']:.2f} | {m['MOTA']:.2f} | "
            f"{m['IDSW']} | {tp['sync_fps']:.1f} | {tp['aggregate_stream_fps']:.1f} |"
        )

    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n[SAVED] {args.out_json} and {args.out_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
