"""Post-Training Quantization, Mixed-Precision & HTP v73 Op-Profiling Study on QCS8550 (QAIRT 2.48).

Experiments:
  1) PTQ Calibration & Granularity Ablation (Per-Tensor vs Per-Channel, min-max / sqnr / mse / percentile / entropy)
     on YOLO11n Split-Head (640x640) and OSNet-x1.0 (256x128).
  2) Precision Pareto Frontier: FP16 vs W8A16 vs Selective Mixed-Precision (W8A8 + A16 DFL box decode)
     vs W8A8 vs Extreme W4A8 — plus End-to-End 4-camera GStreamer MTMCT error propagation (EPFL 6p).
  3) Per-Op Hexagon HTP v73 Hardware Profiling via qnn-net-run --profiling_level detailed + qnn-profile-viewer.

Outputs:
  - results/quantization_study.json
  - results/quantization_study.md
"""

from __future__ import annotations

import argparse
import copy
import csv
import datetime as dt
import io
import json
import os
import platform
import re
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.run_model_ablation import (
    box_iou_tuple,
    collect_detector_frames,
    collect_reid_pairs,
    compute_roc_auc,
    latency_stats,
)
from src.eval.metrics import evaluate_mtmct, fuse_multicam_predictions, load_epfl_gt
from src.inference.base import preprocess_reid_crop, preprocess_yolo
from src.inference.onnx_backend import ONNXDetector, ONNXReIDExtractor
from src.inference.qnn_backend import QNNDetector, QNNReIDExtractor
from src.pipeline.multi_cam_engine import MultiCameraEngine


def qairt_env(sdk_root: Path) -> Dict[str, str]:
    arch = "aarch64-oe-linux-gcc11.2"
    env = os.environ.copy()
    env["QAIRT_SDK_ROOT"] = str(sdk_root)
    env["PATH"] = f"{sdk_root / 'bin' / arch}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{sdk_root / 'lib' / arch}:{env.get('LD_LIBRARY_PATH', '')}"
    env["ADSP_LIBRARY_PATH"] = f"{sdk_root / 'lib' / 'hexagon-v73' / 'unsigned'};/usr/lib/rfsa/adsp;/dsp"
    env["PYTHONPATH"] = f"{sdk_root / 'lib' / 'python'}"
    return env


def run_cmd(cmd: List[str], env: Dict[str, str], label: str) -> Tuple[int, str]:
    print(f"[{label}] $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return proc.returncode, proc.stdout or ""


def compute_sqnr_db(ref: np.ndarray, pred: np.ndarray) -> float:
    r = np.asarray(ref, dtype=np.float64).ravel()
    p = np.asarray(pred, dtype=np.float64).ravel()
    sig = float(np.sum(r * r))
    noise = float(np.sum((r - p) ** 2))
    if noise <= 1e-12:
        return 99.0
    if sig <= 1e-12:
        return 0.0
    return round(10.0 * float(np.log10(sig / noise)), 2)


def eval_detector_vs_fp32(
    ref_boxes: List[List[Any]], pred_boxes: List[List[Any]], iou_thresh: float = 0.50
) -> Dict[str, float]:
    tp = fp = fn = 0
    matched_ious: List[float] = []
    box_abs_errs: List[float] = []
    for refs, preds in zip(ref_boxes, pred_boxes):
        used = set()
        for r in refs:
            rb = (r.x1, r.y1, r.x2, r.y2)
            best_iou = 0.0
            best_j = -1
            for j, p in enumerate(preds):
                if j in used:
                    continue
                val = box_iou_tuple(rb, (p.x1, p.y1, p.x2, p.y2))
                if val > best_iou:
                    best_iou = val
                    best_j = j
            if best_j >= 0 and best_iou >= iou_thresh:
                used.add(best_j)
                p = preds[best_j]
                tp += 1
                matched_ious.append(best_iou)
                box_abs_errs.extend([abs(r.x1 - p.x1), abs(r.y1 - p.y1), abs(r.x2 - p.x2), abs(r.y2 - p.y2)])
            else:
                fn += 1
        fp += len(preds) - len(used)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "mean_matched_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "box_mae_px": round(float(np.mean(box_abs_errs)) if box_abs_errs else 0.0, 2),
    }


def build_yolo11n_dfl16_overrides(fp32_dlc: Path, out_json: Path, sdk_root: Path, qairt_python: str, env: Dict[str, str]) -> Path:
    """Create AIMET quantization_overrides JSON promoting YOLO11n DFL & box-decode tensors to INT16."""
    arch = "aarch64-oe-linux-gcc11.2"
    rc, out = run_cmd([qairt_python, str(sdk_root / "bin" / arch / "qairt-dlc-info"), "-i", str(fp32_dlc)], env, "DLC-INFO:dfl16")
    if rc != 0:
        raise RuntimeError(f"qairt-dlc-info failed for {fp32_dlc}: {out[-300:]}")

    target_ops = (
        "/model.23/dfl/",
        "/model.23/Slice",
        "/model.23/Sub",
        "/model.23/Add_",
        "/model.23/Div_",
        "/model.23/Concat_2",
        "/model.23/Mul_2",
    )
    tensors: List[str] = []
    seen = set()
    for ln in out.splitlines():
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 5:
            continue
        op_name = parts[2]
        if not any(op_name.startswith(pref) for pref in target_ops):
            continue
        out_tensor = op_name + "_output_0"
        if "Sigmoid" in op_name or "Constant" in op_name:
            continue
        if out_tensor not in seen and out_tensor in out:
            seen.add(out_tensor)
            tensors.append(out_tensor)

    # Always include exact final box output tensor verified in DLC
    if "/model.23/Mul_2_output_0" not in seen:
        tensors.append("/model.23/Mul_2_output_0")

    payload = {
        "activation_encodings": {t: [{"bitwidth": 16, "dtype": "int"}] for t in tensors},
        "param_encodings": {},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[MPQ] Wrote {len(tensors)} INT16 DFL/box-decode activation overrides -> {out_json}")
    return out_json


def build_yolo11n_mpq_slim_overrides(
    fp32_dlc: Path, out_json: Path, sdk_root: Path, qairt_python: str, env: Dict[str, str]
) -> Path:
    """Surgical MPQ-Slim: keep dfl/Softmax in INT8 and promote ONLY post-Softmax box decode to INT16."""
    arch = "aarch64-oe-linux-gcc11.2"
    rc, out = run_cmd([qairt_python, str(sdk_root / "bin" / arch / "qairt-dlc-info"), "-i", str(fp32_dlc)], env, "DLC-INFO:mpq_slim")
    if rc != 0:
        raise RuntimeError(f"qairt-dlc-info failed for {fp32_dlc}: {out[-300:]}")

    target_ops = (
        "/model.23/dfl/conv/",
        "/model.23/dfl/Reshape_1",
        "/model.23/Slice",
        "/model.23/Sub",
        "/model.23/Add_",
        "/model.23/Div_",
        "/model.23/Concat_2",
        "/model.23/Mul_2",
    )
    tensors: List[str] = []
    seen = set()
    for ln in out.splitlines():
        if not ln.startswith("|"):
            continue
        parts = [p.strip() for p in ln.split("|")]
        if len(parts) < 5:
            continue
        op_name = parts[2]
        if not any(op_name.startswith(pref) for pref in target_ops):
            continue
        if any(skip in op_name for skip in ("Softmax", "Sigmoid", "Constant", "dfl/Transpose")):
            continue
        cand_names = [op_name + "_output_0"]
        if op_name.endswith("Conv"):
            cand_names.append(op_name + "_output_0_0123")
        for out_tensor in cand_names:
            if out_tensor not in seen and out_tensor in out:
                seen.add(out_tensor)
                tensors.append(out_tensor)

    if "/model.23/Mul_2_output_0" not in seen:
        tensors.append("/model.23/Mul_2_output_0")

    payload = {
        "activation_encodings": {t: [{"bitwidth": 16, "dtype": "int"}] for t in tensors},
        "param_encodings": {},
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[MPQ-SLIM] Wrote {len(tensors)} INT16 post-Softmax box-decode overrides -> {out_json}")
    return out_json


def build_nhwc_calib_list(
    src_list: Path, shape_chw: Tuple[int, int, int], out_dir: Path, input_name: str
) -> Path:
    """Transpose existing NCHW float32 calibration .raw tensors into contiguous NHWC .raw tensors."""
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = [ln.strip() for ln in src_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    out_lines: List[str] = []
    for idx, ln in enumerate(lines):
        raw_path = Path(ln.split(":=", 1)[1].strip())
        arr = np.fromfile(str(raw_path), dtype=np.float32)
        expected = int(np.prod(shape_chw))
        if arr.size != expected:
            raise RuntimeError(f"Unexpected calib raw size in {raw_path}: {arr.size} != {expected}")
        nhwc = np.ascontiguousarray(np.transpose(arr.reshape(shape_chw), (1, 2, 0)), dtype=np.float32)
        dst = (out_dir / f"{input_name}_nhwc_{idx:03d}.raw").resolve()
        nhwc.tofile(str(dst))
        out_lines.append(f"{input_name}:={dst}")
    list_path = (out_dir / f"{input_name}_list_nhwc.txt").resolve()
    list_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    print(f"[CALIB-NHWC] Wrote {len(out_lines)} NHWC samples -> {list_path}")
    return list_path


def compile_variant(
    tag: str,
    onnx_path: Path,
    input_name: str,
    input_shape: str,
    calib_list: Path,
    work_dir: Path,
    sdk_root: Path,
    qairt_python: str,
    env: Dict[str, str],
    precision: str,  # fp16 | w8a8 | w8a16 | w4a8 | w4a16 | mpq_dfl16
    per_channel: bool = True,
    act_calib: str = "min-max",
    param_calib: str = "min-max",
    percentile: float = 99.9,
    overrides_json: Optional[Path] = None,
    cached_fp32_dlc: Optional[Path] = None,
    desired_input_layout: Optional[str] = None,
) -> Dict[str, Any]:
    arch = "aarch64-oe-linux-gcc11.2"
    bin_dir = sdk_root / "bin" / arch
    lib_dir = sdk_root / "lib" / arch
    work_dir.mkdir(parents=True, exist_ok=True)
    out_bin = work_dir / f"{tag}.bin"

    # 1. Convert ONNX -> FP32 DLC (never reuse NCHW DLC when changing input layout or adding overrides)
    if (
        cached_fp32_dlc is not None
        and cached_fp32_dlc.exists()
        and overrides_json is None
        and desired_input_layout is None
    ):
        fp32_dlc = cached_fp32_dlc
    else:
        fp32_dlc = work_dir / f"{tag}_fp32.dlc"
        cmd_c = [
            qairt_python,
            str(bin_dir / "qairt-converter"),
            "--input_network", str(onnx_path),
            "--source_model_input_shape", input_name, input_shape,
            "--output_path", str(fp32_dlc),
        ]
        if desired_input_layout is not None:
            cmd_c.extend([
                "--source_model_input_layout", input_name, "NCHW",
                "--desired_input_layout", input_name, desired_input_layout,
            ])
        if overrides_json is not None:
            cmd_c.extend(["--quantization_overrides", str(overrides_json)])
        rc, out = run_cmd(cmd_c, env, f"CONV:{tag}")
        if rc != 0:
            err = next((l for l in reversed(out.splitlines()) if "ERROR" in l or "Error" in l), out.splitlines()[-1] if out.splitlines() else f"exit {rc}")
            return {"tag": tag, "status": "failed_convert", "error": err[:300]}

    # 2. Quantize DLC (skip for FP16)
    if precision == "fp16":
        final_dlc = fp32_dlc
    else:
        final_dlc = work_dir / f"{tag}.dlc"
        w_bits, a_bits = (8, 8)
        if precision == "w8a16":
            w_bits, a_bits = (8, 16)
        elif precision == "w4a8":
            w_bits, a_bits = (4, 8)
        elif precision == "w4a16":
            w_bits, a_bits = (4, 16)
        elif precision == "mpq_dfl16":
            w_bits, a_bits = (8, 8)

        cmd_q = [
            qairt_python,
            str(bin_dir / "qairt-quantizer"),
            "--input_dlc", str(fp32_dlc),
            "--input_list", str(calib_list),
            "--output_dlc", str(final_dlc),
            "--weights_bitwidth", str(w_bits),
            "--act_bitwidth", str(a_bits),
            "--act_quantizer_calibration", act_calib,
            "--param_quantizer_calibration", param_calib,
        ]
        if per_channel:
            cmd_q.append("--use_per_channel_quantization")
        if act_calib == "percentile" or param_calib == "percentile":
            cmd_q.extend(["--percentile_calibration_value", str(percentile)])
        if w_bits == 4:
            cmd_q.append("--keep_weights_quantized")

        rc, out = run_cmd(cmd_q, env, f"QUANT:{tag}")
        if rc != 0:
            # Retry once without --keep_weights_quantized for W4 if unsupported
            if w_bits == 4 and "--keep_weights_quantized" in cmd_q:
                cmd_q.remove("--keep_weights_quantized")
                rc, out = run_cmd(cmd_q, env, f"QUANT-RETRY:{tag}")
            if rc != 0:
                err = next((l for l in reversed(out.splitlines()) if "ERROR" in l or "Error" in l), out.splitlines()[-1] if out.splitlines() else f"exit {rc}")
                return {"tag": tag, "status": "failed_quant", "error": err[:300]}

    # 3. Generate HTP v73 context binary (.bin)
    rc, out = run_cmd(
        [
            str(bin_dir / "qnn-context-binary-generator"),
            "--backend", str(lib_dir / "libQnnHtp.so"),
            "--dlc_path", str(final_dlc),
            "--output_dir", str(work_dir),
            "--binary_file", tag,
        ],
        env,
        f"CTX:{tag}",
    )
    if rc != 0 or not out_bin.exists():
        err = next((l for l in reversed(out.splitlines()) if "ERROR" in l or "Error" in l or "fail" in l.lower()), out.splitlines()[-1] if out.splitlines() else f"exit {rc}")
        return {"tag": tag, "status": "failed_ctx", "error": err[:300]}

    m_spill = re.search(r"spill_bytes=(\d+)", out)
    spill_b = int(m_spill.group(1)) if m_spill else 0
    return {
        "tag": tag,
        "status": "ok",
        "bin_path": str(out_bin),
        "size_mb": round(out_bin.stat().st_size / (1024 * 1024), 2),
        "vtcm_spill_bytes": spill_b,
        "vtcm_spill_mb": round(spill_b / (1024 * 1024), 2),
    }


def benchmark_yolo_variant(
    meta: Dict[str, Any],
    label: str,
    eval_frames: List[np.ndarray],
    raw_inp: np.ndarray,
    ref_boxes: List[List[Any]],
    ref_raw_outs: List[np.ndarray],
    qnn_lib_dir: str,
    runner_lib: str,
    warmup: int,
    timed: int,
) -> Dict[str, Any]:
    if meta["status"] != "ok":
        return {"label": label, **meta}
    det = QNNDetector(meta["bin_path"], qnn_lib_dir=qnn_lib_dir, runner_lib_path=runner_lib)
    try:
        for _ in range(warmup):
            det.predict_raw(raw_inp)
        rt = []
        for _ in range(timed):
            t0 = time.perf_counter()
            det.predict_raw(raw_inp)
            rt.append((time.perf_counter() - t0) * 1000.0)
        for _ in range(min(warmup, 15)):
            det.detect(eval_frames[0])
        et = []
        for _ in range(min(timed, 120)):
            t0 = time.perf_counter()
            det.detect(eval_frames[0])
            et.append((time.perf_counter() - t0) * 1000.0)

        q_outs = det.predict_raw(raw_inp)
        if isinstance(q_outs, list) and len(q_outs) == 2:
            # Order match by channel dim (4 vs 80)
            a, b = q_outs[0], q_outs[1]
            q_boxes, q_scores = (a, b) if a.shape[1] == 4 else (b, a)
        else:
            q_boxes = q_outs[:, :4, :]
            q_scores = q_outs[:, 4:, :]
        sqnr_boxes = compute_sqnr_db(ref_raw_outs[0], q_boxes)
        sqnr_scores = compute_sqnr_db(ref_raw_outs[1], q_scores)
        preds = [det.detect(f) for f in eval_frames]
        in_info = det.runner.input_infos[0]
        u8_fast = bool(det._use_u8_fastpath)
        is_nhwc = bool(det._is_nhwc)
        in_dims = list(in_info.dims)
    finally:
        det.close()

    fid = eval_detector_vs_fp32(ref_boxes, preds)
    raw_st = latency_stats(rt)
    e2e_st = latency_stats(et)
    print(
        f"  [YOLO] {label:32s} | sz={meta['size_mb']:5.2f}MB spill={meta['vtcm_spill_mb']:4.2f}MB | "
        f"raw={raw_st['mean_ms']:5.2f}ms e2e={e2e_st['mean_ms']:5.2f}ms u8={u8_fast} nhwc={is_nhwc} | "
        f"P={fid['precision']:.4f} R={fid['recall']:.4f} IoU={fid['mean_matched_iou']:.4f} MAE={fid['box_mae_px']:.2f}px | "
        f"SQNR box={sqnr_boxes:5.1f}dB scr={sqnr_scores:5.1f}dB"
    )
    return {
        "label": label,
        "status": "ok",
        "tag": meta["tag"],
        "bin_path": meta["bin_path"],
        "size_mb": meta["size_mb"],
        "vtcm_spill_mb": meta["vtcm_spill_mb"],
        "input_dims": in_dims,
        "is_nhwc": is_nhwc,
        "input_dtype_hex": f"0x{in_info.data_type:04x}",
        "u8_fastpath": u8_fast,
        "latency": {"raw_inference": raw_st, "end_to_end": e2e_st},
        "fidelity": fid,
        "sqnr_db": {"boxes": sqnr_boxes, "scores": sqnr_scores},
    }


def benchmark_reid_variant(
    meta: Dict[str, Any],
    label: str,
    crops: List[np.ndarray],
    raw_inp: np.ndarray,
    ref_embs: List[np.ndarray],
    same_pairs: List[Tuple[np.ndarray, np.ndarray]],
    diff_pairs: List[Tuple[np.ndarray, np.ndarray]],
    qnn_lib_dir: str,
    runner_lib: str,
    warmup: int,
    timed: int,
) -> Dict[str, Any]:
    if meta["status"] != "ok":
        return {"label": label, **meta}
    ext = QNNReIDExtractor(meta["bin_path"], qnn_lib_dir=qnn_lib_dir, runner_lib_path=runner_lib)
    try:
        for _ in range(warmup):
            ext.predict_raw(raw_inp)
        rt = []
        for _ in range(timed):
            t0 = time.perf_counter()
            ext.predict_raw(raw_inp)
            rt.append((time.perf_counter() - t0) * 1000.0)
        q_embs = [ext.extract(c) for c in crops]
        same_sims = [float(np.dot(ext.extract(a), ext.extract(b))) for a, b in same_pairs]
        diff_sims = [float(np.dot(ext.extract(a), ext.extract(b))) for a, b in diff_pairs]
    finally:
        ext.close()

    cos_list = [float(np.dot(r, q)) for r, q in zip(ref_embs, q_embs)]
    sqnr = compute_sqnr_db(np.stack(ref_embs), np.stack(q_embs))
    margin = float(np.mean(same_sims) - np.mean(diff_sims))
    auc = compute_roc_auc(same_sims, diff_sims)
    raw_st = latency_stats(rt)
    print(
        f"  [REID] {label:32s} | sz={meta['size_mb']:5.2f}MB spill={meta['vtcm_spill_mb']:4.2f}MB | "
        f"raw={raw_st['mean_ms']:4.2f}ms | cos={np.mean(cos_list):.4f} (min={np.min(cos_list):.4f}) SQNR={sqnr:5.1f}dB | "
        f"margin={margin:+.4f} AUC={auc:.4f}"
    )
    return {
        "label": label,
        "status": "ok",
        "tag": meta["tag"],
        "bin_path": meta["bin_path"],
        "size_mb": meta["size_mb"],
        "vtcm_spill_mb": meta["vtcm_spill_mb"],
        "latency": {"raw_inference": raw_st},
        "fidelity": {
            "mean_cos_vs_fp32": round(float(np.mean(cos_list)), 4),
            "min_cos_vs_fp32": round(float(np.min(cos_list)), 4),
            "embedding_sqnr_db": sqnr,
            "mean_same_cos": round(float(np.mean(same_sims)), 4),
            "mean_diff_cos": round(float(np.mean(diff_sims)), 4),
            "margin": round(margin, 4),
            "roc_auc": auc,
        },
    }


def profile_htp_binary(
    bin_path: Path,
    input_list: Path,
    sdk_root: Path,
    env: Dict[str, str],
    out_dir: Path,
) -> Dict[str, Any]:
    """Run qnn-net-run --profiling_level detailed and parse per-op-type HTP execution breakdown."""
    arch = "aarch64-oe-linux-gcc11.2"
    bin_dir = sdk_root / "bin" / arch
    lib_dir = sdk_root / "lib" / arch
    run_dir = out_dir / f"prof_{bin_path.stem}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Single-sample input list
    first_line = next((ln.strip() for ln in input_list.read_text(encoding="utf-8").splitlines() if ln.strip()), "")
    one_list = run_dir / "one_input.txt"
    one_list.write_text(first_line + "\n", encoding="utf-8")

    rc, out = run_cmd(
        [
            str(bin_dir / "qnn-net-run"),
            "--backend", str(lib_dir / "libQnnHtp.so"),
            "--retrieve_context", str(bin_path),
            "--input_list", str(one_list),
            "--profiling_level", "detailed",
            "--output_dir", str(run_dir),
            "--num_inferences", "5",
        ],
        env,
        f"PROF:{bin_path.stem}",
    )
    prof_log = run_dir / "qnn-profiling-data_0.log"
    if rc != 0 or not prof_log.exists():
        # Try finding any .log produced
        logs = sorted(run_dir.glob("qnn-profiling-data*.log"))
        if logs:
            prof_log = logs[0]
        else:
            return {"model": bin_path.name, "status": "failed", "error": out[-300:]}

    csv_path = run_dir / "profile.csv"
    reader_so = lib_dir / "libQnnHtpProfilingReader.so"
    pv_cmd = [str(bin_dir / "qnn-profile-viewer"), "--input_log", str(prof_log), "--output", str(csv_path)]
    if reader_so.exists():
        pv_cmd.extend(["--reader", str(reader_so)])
    rc_pv, pv_out = run_cmd(pv_cmd, env, f"PV:{bin_path.stem}")
    if rc_pv != 0 or not csv_path.exists():
        # Fallback to default CSV reader
        pv_cmd = [str(bin_dir / "qnn-profile-viewer"), "--input_log", str(prof_log), "--output", str(csv_path)]
        rc_pv, pv_out = run_cmd(pv_cmd, env, f"PV-DEF:{bin_path.stem}")

    if not csv_path.exists():
        return {"model": bin_path.name, "status": "failed_viewer", "error": pv_out[-300:]}

    raw_csv = csv_path.read_text(encoding="utf-8", errors="ignore")
    # Group EXECUTE rows by Msg Timestamp and parse the last (warmed-up) inference
    by_ts: Dict[str, List[List[str]]] = defaultdict(list)
    for row in csv.reader(io.StringIO(raw_csv)):
        if len(row) < 7 or row[1].strip() != "EXECUTE":
            continue
        by_ts[row[0].strip()].append([c.strip() for c in row])
    if not by_ts:
        return {"model": bin_path.stem, "status": "empty", "csv_path": str(csv_path)}

    last_ts = sorted(by_ts.keys(), key=lambda x: int(x) if x.isdigit() else 0)[-1]
    accel_us = accel_no_wait_us = 0.0
    hvx_threads = total_cycles = 0
    op_cycles: Dict[str, int] = defaultdict(int)
    op_counts: Dict[str, int] = defaultdict(int)
    op_list: List[Tuple[int, str, str]] = []

    for r in by_ts[last_ts]:
        _, _, val_s, unit, _, lvl, ident = r[:7]
        try:
            val = float(val_s)
        except Exception:
            continue
        if lvl == "ROOT":
            if ident == "Accelerator (execute) time":
                accel_us = val
            elif ident == "Accelerator (execute excluding wait) time":
                accel_no_wait_us = val
            elif ident == "Number of HVX threads used":
                hvx_threads = int(val)
            elif ident == "Accelerator (execute) time (cycles)":
                total_cycles = int(val)
        elif lvl == "SUB-EVENT" and unit == "CYCLES":
            cyc = int(val)
            clean_name = ident.split(":")[0].replace(" (cycles)", "").strip()
            if "_0231" in clean_name or "_0123" in clean_name or "_021" in clean_name or "Transpose" in clean_name:
                cat = "Transpose / Layout"
            elif "model.10/m/m.0/attn" in clean_name or "MatMul" in clean_name or "Softmax" in clean_name:
                cat = "Attention / Softmax / MatMul"
            elif clean_name.endswith("/Conv") or "/conv" in clean_name.lower() or "conv2d" in clean_name.lower():
                cat = "Conv / DWConv"
            elif "act/Mul" in clean_name or "act/Sigmoid" in clean_name or "Sigmoid" in clean_name or "Relu" in clean_name:
                cat = "Activation (SiLU/ReLU/Sigmoid)"
            elif any(k in clean_name for k in ("Mul", "Add", "Sub", "Div")):
                cat = "ElementWise (Add/Mul/Sub/Div)"
            elif "Pool" in clean_name or "avgpool" in clean_name.lower():
                cat = "Pooling"
            elif "Resize" in clean_name:
                cat = "Resize (Upsample)"
            elif any(k in clean_name for k in ("Split", "Slice", "Concat", "Reshape")):
                cat = "DataMove (Split/Slice/Concat/Reshape)"
            elif "Input OpId" in clean_name or "Output OpId" in clean_name:
                cat = "Graph I/O"
            else:
                cat = "Other"
            op_cycles[cat] += cyc
            op_counts[cat] += 1
            op_list.append((cyc, cat, clean_name))

    sum_cyc = sum(op_cycles.values()) or 1
    op_list.sort(key=lambda x: x[0], reverse=True)
    attn_cyc = sum(c for c, _, n in op_list if "/model.10/" in n)
    dfl_cyc = sum(
        c for c, _, n in op_list
        if "/dfl/" in n or any(n.startswith(p) for p in ("/model.23/Slice", "/model.23/Sub", "/model.23/Add", "/model.23/Div", "/model.23/Concat_2", "/model.23/Mul_2"))
    )
    layout_in_cyc = sum(c for c, _, n in op_list if "images_0231" in n or "image_0231" in n)
    return {
        "model": bin_path.stem,
        "status": "ok",
        "hvx_threads": hvx_threads,
        "accelerator_execute_us": round(accel_us, 1),
        "accelerator_no_wait_us": round(accel_no_wait_us, 1),
        "total_cycles": total_cycles or sum_cyc,
        "sum_subevent_cycles": sum_cyc,
        "input_nchw_to_nhwc_pct": round(layout_in_cyc * 100.0 / sum_cyc, 2),
        "c2psa_model10_pct": round(attn_cyc * 100.0 / sum_cyc, 2),
        "dfl_box_decode_pct": round(dfl_cyc * 100.0 / sum_cyc, 2),
        "by_category": [
            {"category": k, "cycles": v, "count": op_counts[k], "pct": round(v * 100.0 / sum_cyc, 2)}
            for k, v in sorted(op_cycles.items(), key=lambda x: x[1], reverse=True)
        ],
        "top_10_ops": [{"cycles": c, "pct": round(c * 100.0 / sum_cyc, 2), "category": cat, "name": n} for c, cat, n in op_list[:10]],
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Qualcomm QCS8550 (HTP v73) Quantization Research Study",
        "",
        f"- **Device:** `{report['device']['machine']}` / QCS8550 Hexagon NPU (HTP `v73`)",
        f"- **SDK:** QAIRT `{report['sdk']['qairt_version']}` (`qairt-converter` + `qairt-quantizer` + `qnn-context-binary-generator` + `qnn-profile-viewer`)",
        f"- **Protocol:** Single-model latencies pinned to `cpu5` (Prime `3.19 GHz`, `{report['protocol']['warmup']}` warmup + `{report['protocol']['timed']}` timed); `48` indoor EPFL frames (`YOLO11n`) & `100` crops + `15/30` isolated ByteTrack pairs (`OSNet-x1.0`).",
        f"- **Timestamp (UTC):** `{report['generated_at']}`",
        "",
        "## 1. YOLO11n Split-Head (`640×640`) — PTQ Calibration & Granularity Ablation (`W8A8`)",
        "",
        "| Variant | Status | Size | Spill | Raw (ms) | E2E (ms) | P / R / IoU vs FP32 | Box MAE (px) | Box SQNR (dB) | Score SQNR (dB) |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | ---: | ---: | ---: |",
    ]
    for r in report["yolo_ptq_ablation"]:
        if r["status"] != "ok":
            lines.append(f"| `{r['label']}` | `{r['status']}` | — | — | — | — | Error: `{r.get('error','')[:70]}` | — | — | — |")
            continue
        f = r["fidelity"]
        lines.append(
            f"| **{r['label']}** | `ok` | {r['size_mb']:.2f} MB | {r['vtcm_spill_mb']:.2f} MB | "
            f"{r['latency']['raw_inference']['mean_ms']:.2f} | {r['latency']['end_to_end']['mean_ms']:.2f} | "
            f"{f['precision']:.4f} / {f['recall']:.4f} / **{f['mean_matched_iou']:.4f}** | "
            f"**{f['box_mae_px']:.2f}** | {r['sqnr_db']['boxes']:.1f} | {r['sqnr_db']['scores']:.1f} |"
        )

    lines.extend([
        "",
        "## 2. OSNet-x1.0 (`256×128`) — PTQ Calibration & Granularity Ablation (`W8A8`)",
        "",
        "| Variant | Status | Size | Spill | Raw (ms) | Mean Cos vs FP32 | Min Cos | Emb SQNR (dB) | Margin | ROC-AUC |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["reid_ptq_ablation"]:
        if r["status"] != "ok":
            lines.append(f"| `{r['label']}` | `{r['status']}` | — | — | — | — | — | — | — | Error: `{r.get('error','')[:60]}` |")
            continue
        f = r["fidelity"]
        lines.append(
            f"| **{r['label']}** | `ok` | {r['size_mb']:.2f} MB | {r['vtcm_spill_mb']:.2f} MB | "
            f"{r['latency']['raw_inference']['mean_ms']:.2f} | **{f['mean_cos_vs_fp32']:.4f}** | {f['min_cos_vs_fp32']:.4f} | "
            f"**{f['embedding_sqnr_db']:.1f}** | {f['margin']:+.4f} | **{f['roc_auc']:.4f}** |"
        )

    lines.extend([
        "",
        "## 3. Precision Pareto Frontier (`FP16` vs `W8A16` vs Selective `MPQ W8A8+A16` vs `W8A8` vs `W4A8`)",
        "",
        "| Model & Precision | Status | Size | Spill | Raw (ms) | E2E (ms) | P / R / IoU (or Cos / AUC) | MAE / SQNR |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- | :--- |",
    ])
    for r in report["yolo_pareto"]:
        if r["status"] != "ok":
            lines.append(f"| `{r['label']}` | `{r['status']}` | — | — | — | — | Error: `{r.get('error','')[:70]}` | — |")
            continue
        f = r["fidelity"]
        lines.append(
            f"| **{r['label']}** | `ok` | {r['size_mb']:.2f} MB | {r['vtcm_spill_mb']:.2f} MB | "
            f"**{r['latency']['raw_inference']['mean_ms']:.2f}** | **{r['latency']['end_to_end']['mean_ms']:.2f}** | "
            f"{f['precision']:.4f} / {f['recall']:.4f} / **{f['mean_matched_iou']:.4f}** | "
            f"{f['box_mae_px']:.2f} px / {r['sqnr_db']['boxes']:.1f} dB |"
        )
    for r in report["reid_pareto"]:
        if r["status"] != "ok":
            lines.append(f"| `{r['label']}` | `{r['status']}` | — | — | — | — | Error: `{r.get('error','')[:70]}` | — |")
            continue
        f = r["fidelity"]
        lines.append(
            f"| **{r['label']}** | `ok` | {r['size_mb']:.2f} MB | {r['vtcm_spill_mb']:.2f} MB | "
            f"**{r['latency']['raw_inference']['mean_ms']:.2f}** | — | "
            f"Cos {f['mean_cos_vs_fp32']:.4f} / AUC {f['roc_auc']:.4f} | "
            f"Margin {f['margin']:+.4f} / {f['embedding_sqnr_db']:.1f} dB |"
        )

    if report.get("mtmct_error_prop"):
        lines.extend([
            "",
            "## 4. End-to-End 4-Cam MTMCT Error Propagation (`EPFL 6p`, `2,955` sync frames, GStreamer)",
            "",
            "| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for mrun in report["mtmct_error_prop"]:
            m = mrun["metrics"]
            tp = mrun["pipeline"]["throughput"]
            lines.append(
                f"| **{mrun['label']}** | **{m['HOTA']:.2f}** | {m['DetA']:.2f} | {m['AssA']:.2f} | "
                f"**{m['IDF1']:.2f}** | {m['MOTA']:.2f} | {m['IDSW']} | {tp['sync_fps']:.1f} | **{tp['aggregate_stream_fps']:.1f}** |"
            )

    lines.extend([
        "",
        "## 5. Per-Op Hexagon HTP v73 Hardware Profiling (`qnn-net-run --profiling_level detailed`)",
        "",
        "| Model | Accel Time (`µs`) | No-Wait (`µs`) | Total Sub-Event Cycles | HVX Threads | `NCHW→NHWC` Input | `C2PSA` (`model.10`) | `DFL` Box Decode |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for p in report.get("htp_profiles", []):
        if p["status"] != "ok":
            lines.append(f"| `{p['model']}` | `{p['status']}` | — | — | — | — | — | — |")
            continue
        lines.append(
            f"| **`{p['model']}`** | **{p['accelerator_execute_us']:.0f}** | {p['accelerator_no_wait_us']:.0f} | "
            f"{p['sum_subevent_cycles']:,} | {p['hvx_threads']} | **{p['input_nchw_to_nhwc_pct']:.1f}%** | "
            f"{p['c2psa_model10_pct']:.1f}% | {p['dfl_box_decode_pct']:.1f}% |"
        )
    for p in report.get("htp_profiles", []):
        if p["status"] != "ok":
            continue
        lines.extend([
            "",
            f"### `{p['model']}` Breakdown by Op Category",
            "",
            "| Category | Op Count | HTP Cycles | Share (%) |",
            "| :--- | ---: | ---: | ---: |",
        ])
        for cat in p["by_category"]:
            lines.append(f"| `{cat['category']}` | {cat['count']} | {cat['cycles']:,} | **{cat['pct']:.1f}%** |")
        lines.extend(["", "*Top 3 slowest ops:* " + ", ".join(f"`{o['name']}` ({o['pct']:.1f}%)" for o in p["top_10_ops"][:3])])
    lines.append("")
    return "\n".join(lines)


def run_silicon_optimizations(args: argparse.Namespace) -> int:
    """Fix #1 (Native NHWC input) + Fix #2 (Surgical MPQ-Slim: INT8 dfl/Softmax, INT16 post-DFL box decode)."""
    sdk = args.sdk_root.resolve()
    env = qairt_env(sdk)
    lib_dir = str(sdk / "lib" / "aarch64-oe-linux-gcc11.2")
    runner_lib = "cpp/qnn_engine/build/libqnn_runner.so"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    y8_onnx = args.models_dir / "yolov8n_640_split.onnx"
    y11_onnx = args.models_dir / "yolo11n_640_split.onnx"
    os10_onnx = args.models_dir / "osnet_x1_0_256x128.onnx"
    y11_fp32_dlc = args.models_dir / "yolo11n_int8_w8a8_fp32.dlc"

    yolo_nchw_list = (args.calib_dir / "yolo_list_images.txt").resolve()
    if not yolo_nchw_list.exists():
        yolo_nchw_list = (args.calib_dir / "yolo_list.txt").resolve()
    reid_nchw_list = (args.calib_dir / "reid_list_image.txt").resolve()
    if not reid_nchw_list.exists():
        reid_nchw_list = (args.calib_dir / "reid_list.txt").resolve()

    nhwc_dir = args.work_dir / "calib_nhwc"
    yolo_nhwc_list = build_nhwc_calib_list(yolo_nchw_list, (3, 640, 640), nhwc_dir, "images")
    reid_nhwc_list = build_nhwc_calib_list(reid_nchw_list, (3, 256, 128), nhwc_dir, "image")

    mpq_slim_ov = build_yolo11n_mpq_slim_overrides(
        y11_fp32_dlc, args.work_dir / "yolo11n_mpq_slim_overrides.json", sdk, args.qairt_python, env
    )

    print("\n=== COMPILING SILICON-OPTIMIZED BINARIES (NHWC + MPQ-SLIM) ===")
    compiled = {
        "yolov8n_w8a8_nhwc": compile_variant(
            "yolov8n_w8a8_nhwc", y8_onnx, "images", "1,3,640,640", yolo_nhwc_list, args.work_dir, sdk, args.qairt_python, env,
            precision="w8a8", per_channel=True, act_calib="min-max", param_calib="min-max", desired_input_layout="NHWC",
        ),
        "yolo11n_w8a8_nhwc": compile_variant(
            "yolo11n_w8a8_nhwc", y11_onnx, "images", "1,3,640,640", yolo_nhwc_list, args.work_dir, sdk, args.qairt_python, env,
            precision="w8a8", per_channel=True, act_calib="min-max", param_calib="min-max", desired_input_layout="NHWC",
        ),
        "yolo11n_mpq_slim_nchw": compile_variant(
            "yolo11n_mpq_slim_nchw", y11_onnx, "images", "1,3,640,640", yolo_nchw_list, args.work_dir, sdk, args.qairt_python, env,
            precision="mpq_dfl16", per_channel=True, act_calib="min-max", param_calib="min-max", overrides_json=mpq_slim_ov,
        ),
        "yolo11n_mpq_slim_nhwc": compile_variant(
            "yolo11n_mpq_slim_nhwc", y11_onnx, "images", "1,3,640,640", yolo_nhwc_list, args.work_dir, sdk, args.qairt_python, env,
            precision="mpq_dfl16", per_channel=True, act_calib="min-max", param_calib="min-max", overrides_json=mpq_slim_ov, desired_input_layout="NHWC",
        ),
        "osnet_x1_0_w8a8_nhwc": compile_variant(
            "osnet_x1_0_w8a8_nhwc", os10_onnx, "image", "1,3,256,128", reid_nhwc_list, args.work_dir, sdk, args.qairt_python, env,
            precision="w8a8", per_channel=True, act_calib="min-max", param_calib="min-max", desired_input_layout="NHWC",
        ),
    }

    # Build FP32 references for fidelity comparison
    eval_frames = collect_detector_frames(args.data_dir, num_frames=args.eval_frames)
    yolo_raw_inp, _, _, _ = preprocess_yolo(eval_frames[0], (640, 640))

    y8_fp32 = ONNXDetector(y8_onnx, conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
    y8_ref_boxes = [y8_fp32.detect(f) for f in eval_frames]
    y8_raw = y8_fp32.predict_raw(yolo_raw_inp)
    y8_pair = [y8_raw[0], y8_raw[1]] if y8_raw[0].shape[1] == 4 else [y8_raw[1], y8_raw[0]]

    y11_fp32 = ONNXDetector(y11_onnx, conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
    y11_ref_boxes = [y11_fp32.detect(f) for f in eval_frames]
    y11_raw = y11_fp32.predict_raw(yolo_raw_inp)
    y11_pair = [y11_raw[0], y11_raw[1]] if y11_raw[0].shape[1] == 4 else [y11_raw[1], y11_raw[0]]

    os10_fp32 = ONNXReIDExtractor(os10_onnx, num_threads=4)
    same_pairs, diff_pairs = collect_reid_pairs(args.data_dir, y11_fp32, num_same_pairs=15, num_diff_pairs=30)
    reid_crops = ([p[0] for p in same_pairs] + [p[1] for p in same_pairs] + [p[0] for p in diff_pairs] + [p[1] for p in diff_pairs])[:90]
    ref_reid_embs = [os10_fp32.extract(c) for c in reid_crops]
    reid_raw_inp = preprocess_reid_crop(reid_crops[0], (256, 128))

    # Pinned cpu5 microbenchmarks (30 warmup + 200 timed)
    orig_aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    if orig_aff is not None and 5 in orig_aff:
        os.sched_setaffinity(0, {5})
    det_results = []
    reid_results = []
    try:
        print("\n=== BENCHMARKING SILICON-OPTIMIZED MODELS (cpu5 Prime 3.19 GHz) ===")
        y8_nchw_meta = {"tag": "yolov8n_int8_w8a8", "status": "ok", "bin_path": str(args.models_dir / "yolov8n_int8_w8a8.bin"), "size_mb": round((args.models_dir / "yolov8n_int8_w8a8.bin").stat().st_size / (1024 * 1024), 2), "vtcm_spill_mb": 0.0}
        y11_nchw_meta = {"tag": "yolo11n_int8_w8a8", "status": "ok", "bin_path": str(args.models_dir / "yolo11n_int8_w8a8.bin"), "size_mb": round((args.models_dir / "yolo11n_int8_w8a8.bin").stat().st_size / (1024 * 1024), 2), "vtcm_spill_mb": 0.0}
        y11_mpq_full_bin = args.work_dir / "y11_mpq_dfl16.bin"
        y11_mpq_full_meta = {"tag": "y11_mpq_dfl16", "status": "ok" if y11_mpq_full_bin.exists() else "missing", "bin_path": str(y11_mpq_full_bin), "size_mb": round(y11_mpq_full_bin.stat().st_size / (1024 * 1024), 2) if y11_mpq_full_bin.exists() else 0.0, "vtcm_spill_mb": 0.0}

        det_results.append(benchmark_yolo_variant(y8_nchw_meta, "YOLOv8n W8A8 (NCHW, before)", eval_frames, yolo_raw_inp, y8_ref_boxes, y8_pair, lib_dir, runner_lib, 30, 200))
        det_results.append(benchmark_yolo_variant(compiled["yolov8n_w8a8_nhwc"], "YOLOv8n W8A8 (NHWC, after)", eval_frames, yolo_raw_inp, y8_ref_boxes, y8_pair, lib_dir, runner_lib, 30, 200))
        det_results.append(benchmark_yolo_variant(y11_nchw_meta, "YOLO11n W8A8 (NCHW, before)", eval_frames, yolo_raw_inp, y11_ref_boxes, y11_pair, lib_dir, runner_lib, 30, 200))
        det_results.append(benchmark_yolo_variant(compiled["yolo11n_w8a8_nhwc"], "YOLO11n W8A8 (NHWC, after)", eval_frames, yolo_raw_inp, y11_ref_boxes, y11_pair, lib_dir, runner_lib, 30, 200))
        if y11_mpq_full_meta["status"] == "ok":
            det_results.append(benchmark_yolo_variant(y11_mpq_full_meta, "YOLO11n MPQ-Full (NCHW, before)", eval_frames, yolo_raw_inp, y11_ref_boxes, y11_pair, lib_dir, runner_lib, 30, 200))
        det_results.append(benchmark_yolo_variant(compiled["yolo11n_mpq_slim_nchw"], "YOLO11n MPQ-Slim (NCHW)", eval_frames, yolo_raw_inp, y11_ref_boxes, y11_pair, lib_dir, runner_lib, 30, 200))
        det_results.append(benchmark_yolo_variant(compiled["yolo11n_mpq_slim_nhwc"], "YOLO11n MPQ-Slim (NHWC, after)", eval_frames, yolo_raw_inp, y11_ref_boxes, y11_pair, lib_dir, runner_lib, 30, 200))

        os10_nchw_meta = {"tag": "osnet_x1_0_int8", "status": "ok", "bin_path": str(args.models_dir / "osnet_x1_0_int8.bin"), "size_mb": round((args.models_dir / "osnet_x1_0_int8.bin").stat().st_size / (1024 * 1024), 2), "vtcm_spill_mb": 0.0}
        reid_results.append(benchmark_reid_variant(os10_nchw_meta, "OSNet-x1.0 W8A8 (NCHW, before)", reid_crops, reid_raw_inp, ref_reid_embs, same_pairs, diff_pairs, lib_dir, runner_lib, 30, 200))
        reid_results.append(benchmark_reid_variant(compiled["osnet_x1_0_w8a8_nhwc"], "OSNet-x1.0 W8A8 (NHWC, after)", reid_crops, reid_raw_inp, ref_reid_embs, same_pairs, diff_pairs, lib_dir, runner_lib, 30, 200))
    finally:
        if orig_aff is not None:
            os.sched_setaffinity(0, orig_aff)

    # Per-Op HTP v73 Profiling
    print("\n=== PER-OP HTP v73 PROFILING (SILICON OPTIMIZATIONS) ===")
    prof_res = []
    for key, ilist in [
        ("yolov8n_w8a8_nhwc", yolo_nhwc_list),
        ("yolo11n_w8a8_nhwc", yolo_nhwc_list),
        ("yolo11n_mpq_slim_nchw", yolo_nchw_list),
        ("yolo11n_mpq_slim_nhwc", yolo_nhwc_list),
        ("osnet_x1_0_w8a8_nhwc", reid_nhwc_list),
    ]:
        meta = compiled[key]
        if meta["status"] == "ok":
            p = profile_htp_binary(Path(meta["bin_path"]), ilist, sdk, env, args.work_dir)
            prof_res.append(p)
            if p["status"] == "ok":
                print(
                    f"  [PROF] {p['model']:26s} | accel={p['accelerator_execute_us']:6.0f} us ({p['accelerator_no_wait_us']:6.0f} no-wait) | "
                    f"cyc={p['sum_subevent_cycles']:,} | NCHW->NHWC={p['input_nchw_to_nhwc_pct']:4.1f}% | DFL={p['dfl_box_decode_pct']:4.1f}% | "
                    f"top1={p['top_10_ops'][0]['name']} ({p['top_10_ops'][0]['pct']:.1f}%)"
                )

    # End-to-End 4-Cam GStreamer MTMCT (EPFL 6p, 2955 frames)
    print("\n=== END-TO-END 4-CAM GSTREAMER MTMCT (NHWC + MPQ-SLIM) ===")
    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gt_all, _ = load_epfl_gt(base_cfg["dataset"]["gt_file"])
    gt_sub = {f: v for f, v in gt_all.items() if 0 <= f <= 2954}
    mtmct_res = []
    for label, d_meta, r_meta in [
        ("YOLOv8n W8A8 NHWC + OSNet-x1.0 W8A8 NHWC", compiled["yolov8n_w8a8_nhwc"], compiled["osnet_x1_0_w8a8_nhwc"]),
        ("YOLO11n W8A8 NHWC + OSNet-x1.0 W8A8 NHWC", compiled["yolo11n_w8a8_nhwc"], compiled["osnet_x1_0_w8a8_nhwc"]),
        ("YOLO11n MPQ-Slim NHWC + OSNet-x1.0 W8A8 NHWC", compiled["yolo11n_mpq_slim_nhwc"], compiled["osnet_x1_0_w8a8_nhwc"]),
    ]:
        if d_meta["status"] != "ok" or r_meta["status"] != "ok":
            continue
        run_cfg = copy.deepcopy(base_cfg)
        run_cfg["models"]["detector"]["qnn_int8_path"] = d_meta["bin_path"]
        run_cfg["models"]["reid"]["qnn_int8_path"] = r_meta["bin_path"]
        engine = MultiCameraEngine(
            cfg=run_cfg, det_backend="qnn_htp_int8", reid_backend="qnn_htp_int8",
            stream_backend="gstreamer", use_homography=True,
        )
        try:
            pipe_sum = engine.run(start_frame=0, max_frames=2955)
        finally:
            engine.close()
        payload = engine.timeline.finalize(run_cfg["dataset"]["name"], engine.cam_ids)
        fused, cams_gid = fuse_multicam_predictions(payload)
        metrics = evaluate_mtmct(gt_sub, fused, cams_per_gid=cams_gid, max_dist=6.0)
        mtmct_res.append({"label": label, "metrics": metrics, "pipeline": pipe_sum})
        print(
            f"  [MTMCT] {label:46s} | HOTA={metrics['HOTA']:.2f}% IDF1={metrics['IDF1']:.2f}% "
            f"MOTA={metrics['MOTA']:.2f}% IDSW={metrics['IDSW']} | {pipe_sum['throughput']['sync_fps']:.1f} sync / "
            f"{pipe_sum['throughput']['aggregate_stream_fps']:.1f} agg FPS"
        )

    # Merge cleanly into existing results/quantization_study.json & append Section 6 in MD
    json_path = args.results_dir / "quantization_study.json"
    md_path = args.results_dir / "quantization_study.md"
    report = json.loads(json_path.read_text(encoding="utf-8")) if json_path.exists() else {}
    report["silicon_optimizations"] = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "detectors": det_results,
        "reid": reid_results,
        "htp_profiles": prof_res,
        "mtmct_e2e": mtmct_res,
    }
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # Build clean Section 6 Markdown
    sec6 = [
        "## 6. Silicon-Level Optimizations: Native `NHWC` Input & Surgical `MPQ-Slim`",
        "",
        "### 6.1 Single-Model Before → After (Pinned `cpu5` Prime `3.19 GHz`, `30` warmup + `200` timed)",
        "",
        "| Model Variant | Size | Spill | `NHWC` | Raw (ms) | E2E (ms) | P / R / IoU vs FP32 | Box MAE | Box SQNR |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | :--- | ---: | ---: |",
    ]
    for d in det_results:
        if d["status"] != "ok":
            sec6.append(f"| `{d['label']}` | — | — | — | — | — | `{d['status']}`: {d.get('error','')[:50]} | — | — |")
            continue
        f = d["fidelity"]
        sec6.append(
            f"| **{d['label']}** | {d['size_mb']:.2f} MB | {d['vtcm_spill_mb']:.2f} MB | "
            f"{'YES' if d.get('is_nhwc') else 'NO'} | **{d['latency']['raw_inference']['mean_ms']:.2f}** | "
            f"**{d['latency']['end_to_end']['mean_ms']:.2f}** | {f['precision']:.4f} / {f['recall']:.4f} / **{f['mean_matched_iou']:.4f}** | "
            f"**{f['box_mae_px']:.2f} px** | {d['sqnr_db']['boxes']:.1f} dB |"
        )
    sec6.extend([
        "",
        "| ReID Variant | Size | Spill | Raw (ms) | Mean Cos | Emb SQNR | Margin | AUC |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in reid_results:
        if r["status"] != "ok":
            sec6.append(f"| `{r['label']}` | — | — | — | — | — | — | `{r['status']}` |")
            continue
        f = r["fidelity"]
        sec6.append(
            f"| **{r['label']}** | {r['size_mb']:.2f} MB | {r['vtcm_spill_mb']:.2f} MB | "
            f"**{r['latency']['raw_inference']['mean_ms']:.2f}** | {f['mean_cos_vs_fp32']:.4f} | "
            f"{f['embedding_sqnr_db']:.1f} dB | {f['margin']:+.4f} | {f['roc_auc']:.4f} |"
        )
    sec6.extend([
        "",
        "### 6.2 Per-Op HTP v73 Cycle Verification (Confirming `images_0231` & `dfl/Softmax` Elimination)",
        "",
        "| Model | Accel Time (`µs`) | No-Wait (`µs`) | Total Cycles | `NCHW→NHWC` Input | `DFL` Box Decode | Top-1 Slowest Op |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for p in prof_res:
        if p["status"] != "ok":
            sec6.append(f"| `{p['model']}` | `{p['status']}` | — | — | — | — | — |")
            continue
        top1 = p["top_10_ops"][0]
        sec6.append(
            f"| **`{p['model']}`** | **{p['accelerator_execute_us']:.0f}** | {p['accelerator_no_wait_us']:.0f} | "
            f"{p['sum_subevent_cycles']:,} | **{p['input_nchw_to_nhwc_pct']:.1f}%** | **{p['dfl_box_decode_pct']:.1f}%** | "
            f"`{top1['name']}` ({top1['pct']:.1f}%) |"
        )
    if mtmct_res:
        sec6.extend([
            "",
            "### 6.3 End-to-End 4-Camera GStreamer MTMCT (`EPFL 6p`, `2,955` frames)",
            "",
            "| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Sync FPS | Agg FPS |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for mrun in mtmct_res:
            m = mrun["metrics"]
            tp = mrun["pipeline"]["throughput"]
            sec6.append(
                f"| **{mrun['label']}** | **{m['HOTA']:.2f}** | {m['DetA']:.2f} | {m['AssA']:.2f} | "
                f"**{m['IDF1']:.2f}** | {m['MOTA']:.2f} | {m['IDSW']} | {tp['sync_fps']:.1f} | **{tp['aggregate_stream_fps']:.1f}** |"
            )
    sec6.append("")

    if md_path.exists():
        base_md = md_path.read_text(encoding="utf-8").split("## 6. Silicon-Level Optimizations")[0].rstrip()
        md_path.write_text(base_md + "\n\n" + "\n".join(sec6), encoding="utf-8")
    else:
        md_path.write_text("\n".join(sec6), encoding="utf-8")
    print(f"\n[DONE] Updated Section 6 of {json_path} and {md_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="QCS8550 HTP v73 Quantization Research Study.")
    parser.add_argument("--sdk-root", type=Path, default=Path("/opt/qcom/qairt-new/qairt/2.48.0.260626"))
    parser.add_argument("--qairt-python", type=str, default="/data/kit/qnnenv/bin/python")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--work-dir", type=Path, default=Path("outputs/quant_study"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/epfl_lab_6p"))
    parser.add_argument("--calib-dir", type=Path, default=Path("data/calibration"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--timed", type=int, default=150)
    parser.add_argument("--eval-frames", type=int, default=48)
    parser.add_argument("--only-silicon-opt", action="store_true", help="Run only NHWC + MPQ-Slim before/after optimizations.")
    args = parser.parse_args()

    if args.only_silicon_opt:
        return run_silicon_optimizations(args)

    sdk = args.sdk_root.resolve()
    env = qairt_env(sdk)
    lib_dir = str(sdk / "lib" / "aarch64-oe-linux-gcc11.2")
    runner_lib = "cpp/qnn_engine/build/libqnn_runner.so"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    yolo_onnx = args.models_dir / "yolo11n_640_split.onnx"
    reid_onnx = args.models_dir / "osnet_x1_0_256x128.onnx"
    yolo_calib = (args.calib_dir / "yolo_list_images.txt").resolve()
    if not yolo_calib.exists():
        yolo_calib = (args.calib_dir / "yolo_list.txt").resolve()
    reid_calib = (args.calib_dir / "reid_list_image.txt").resolve()
    if not reid_calib.exists():
        reid_calib = (args.calib_dir / "reid_list.txt").resolve()

    # Reuse existing FP32 DLCs when available
    yolo_fp32_dlc = args.models_dir / "yolo11n_int8_w8a8_fp32.dlc"
    reid_fp32_dlc = args.models_dir / "osnet_x1_0_int8_fp32.dlc"

    # Build real indoor evaluation data + FP32 references
    print("[DATA] Loading FP32 references & collecting real indoor EPFL frames/crops...")
    yolo_fp32 = ONNXDetector(yolo_onnx, conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
    reid_fp32 = ONNXReIDExtractor(reid_onnx, num_threads=4)
    eval_frames = collect_detector_frames(args.data_dir, num_frames=args.eval_frames)
    ref_yolo_boxes = [yolo_fp32.detect(f) for f in eval_frames]
    yolo_raw_inp, _, _, _ = preprocess_yolo(eval_frames[0], (640, 640))
    ref_raw_outs = yolo_fp32.predict_raw(yolo_raw_inp)
    a, b = ref_raw_outs[0], ref_raw_outs[1]
    ref_raw_pair = [a, b] if a.shape[1] == 4 else [b, a]

    same_pairs, diff_pairs = collect_reid_pairs(args.data_dir, yolo_fp32, num_same_pairs=15, num_diff_pairs=30)
    reid_crops = [p[0] for p in same_pairs] + [p[1] for p in same_pairs] + [p[0] for p in diff_pairs] + [p[1] for p in diff_pairs]
    reid_crops = reid_crops[:90]
    ref_reid_embs = [reid_fp32.extract(c) for c in reid_crops]
    reid_raw_inp = preprocess_reid_crop(reid_crops[0], (256, 128))

    # Build AIMET quantization overrides for Selective Mixed-Precision (W8A8 + A16 DFL box decode)
    mpq_overrides = build_yolo11n_dfl16_overrides(
        yolo_fp32_dlc, args.work_dir / "yolo11n_dfl16_overrides.json", sdk, args.qairt_python, env
    )

    # Compile YOLO11n variants
    print("\n=== COMPILING YOLO11n QUANTIZATION VARIANTS ===")
    yolo_ptq_specs = [
        ("y11_w8a8_pt_minmax", "W8A8 Per-Tensor (min-max)", "w8a8", False, "min-max", "min-max", None),
        ("y11_w8a8_pc_minmax", "W8A8 Per-Channel (min-max)", "w8a8", True, "min-max", "min-max", None),
        ("y11_w8a8_pc_sqnr", "W8A8 Per-Channel (sqnr)", "w8a8", True, "sqnr", "sqnr", None),
        ("y11_w8a8_pc_mse", "W8A8 Per-Channel (mse)", "w8a8", True, "mse", "mse", None),
        ("y11_w8a8_pc_p999", "W8A8 Per-Channel (pct 99.9%)", "w8a8", True, "percentile", "min-max", None),
        ("y11_w8a8_pc_ent", "W8A8 Per-Channel (entropy)", "w8a8", True, "entropy", "min-max", None),
    ]
    yolo_pareto_specs = [
        ("y11_fp16", "YOLO11n FP16", "fp16", True, "min-max", "min-max", None),
        ("y11_w8a16_pc", "YOLO11n W8A16 (per-ch)", "w8a16", True, "min-max", "min-max", None),
        ("y11_mpq_dfl16", "YOLO11n MPQ (W8A8+A16 DFL)", "mpq_dfl16", True, "min-max", "min-max", mpq_overrides),
        ("y11_w4a8_pc", "YOLO11n W4A8 (per-ch)", "w4a8", True, "min-max", "sqnr", None),
    ]
    yolo_compiled = {}
    for tag, label, prec, pc, ac, pc_cal, ov in yolo_ptq_specs + yolo_pareto_specs:
        yolo_compiled[tag] = compile_variant(
            tag, yolo_onnx, "images", "1,3,640,640", yolo_calib, args.work_dir, sdk, args.qairt_python, env,
            precision=prec, per_channel=pc, act_calib=ac, param_calib=pc_cal, overrides_json=ov,
            cached_fp32_dlc=yolo_fp32_dlc if ov is None else None,
        )

    # Compile OSNet-x1.0 variants
    print("\n=== COMPILING OSNet-x1.0 QUANTIZATION VARIANTS ===")
    reid_ptq_specs = [
        ("os10_w8a8_pt_minmax", "W8A8 Per-Tensor (min-max)", "w8a8", False, "min-max", "min-max"),
        ("os10_w8a8_pc_minmax", "W8A8 Per-Channel (min-max)", "w8a8", True, "min-max", "min-max"),
        ("os10_w8a8_pc_sqnr", "W8A8 Per-Channel (sqnr)", "w8a8", True, "sqnr", "sqnr"),
        ("os10_w8a8_pc_mse", "W8A8 Per-Channel (mse)", "w8a8", True, "mse", "mse"),
        ("os10_w8a8_pc_p999", "W8A8 Per-Channel (pct 99.9%)", "w8a8", True, "percentile", "min-max"),
    ]
    reid_pareto_specs = [
        ("os10_fp16", "OSNet-x1.0 FP16", "fp16", True, "min-max", "min-max"),
        ("os10_w4a8_pc", "OSNet-x1.0 W4A8 (per-ch)", "w4a8", True, "min-max", "sqnr"),
    ]
    reid_compiled = {}
    for tag, label, prec, pc, ac, pc_cal in reid_ptq_specs + reid_pareto_specs:
        reid_compiled[tag] = compile_variant(
            tag, reid_onnx, "image", "1,3,256,128", reid_calib, args.work_dir, sdk, args.qairt_python, env,
            precision=prec, per_channel=pc, act_calib=ac, param_calib=pc_cal,
            cached_fp32_dlc=reid_fp32_dlc,
        )

    # Pin single-model microbenchmarks to Prime core cpu5
    orig_aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    if orig_aff is not None and 5 in orig_aff:
        os.sched_setaffinity(0, {5})
    yolo_ptq_res, yolo_pareto_res = [], []
    reid_ptq_res, reid_pareto_res = [], []
    try:
        print("\n=== BENCHMARKING YOLO11n PTQ ABLATION (cpu5 Prime 3.19 GHz) ===")
        for tag, label, *_ in yolo_ptq_specs:
            yolo_ptq_res.append(benchmark_yolo_variant(
                yolo_compiled[tag], label, eval_frames, yolo_raw_inp, ref_yolo_boxes, ref_raw_pair,
                lib_dir, runner_lib, args.warmup, args.timed
            ))
        print("\n=== BENCHMARKING YOLO11n PARETO FRONTIER (cpu5 Prime 3.19 GHz) ===")
        for tag, label, *_ in yolo_pareto_specs:
            yolo_pareto_res.append(benchmark_yolo_variant(
                yolo_compiled[tag], label, eval_frames, yolo_raw_inp, ref_yolo_boxes, ref_raw_pair,
                lib_dir, runner_lib, args.warmup, args.timed
            ))
        # Append standard W8A8 Per-Channel min-max row to Pareto for side-by-side comparison
        w8a8_ref = next((x for x in yolo_ptq_res if x.get("tag") == "y11_w8a8_pc_minmax" and x["status"] == "ok"), None)
        if w8a8_ref:
            yolo_pareto_res.insert(3, {**w8a8_ref, "label": "YOLO11n W8A8 (per-ch min-max)"})

        print("\n=== BENCHMARKING OSNet-x1.0 PTQ ABLATION (cpu5 Prime 3.19 GHz) ===")
        for tag, label, *_ in reid_ptq_specs:
            reid_ptq_res.append(benchmark_reid_variant(
                reid_compiled[tag], label, reid_crops, reid_raw_inp, ref_reid_embs, same_pairs, diff_pairs,
                lib_dir, runner_lib, args.warmup, args.timed
            ))
        print("\n=== BENCHMARKING OSNet-x1.0 PARETO FRONTIER (cpu5 Prime 3.19 GHz) ===")
        for tag, label, *_ in reid_pareto_specs:
            reid_pareto_res.append(benchmark_reid_variant(
                reid_compiled[tag], label, reid_crops, reid_raw_inp, ref_reid_embs, same_pairs, diff_pairs,
                lib_dir, runner_lib, args.warmup, args.timed
            ))
        os_w8a8_ref = next((x for x in reid_ptq_res if x.get("tag") == "os10_w8a8_pc_minmax" and x["status"] == "ok"), None)
        if os_w8a8_ref:
            reid_pareto_res.insert(1, {**os_w8a8_ref, "label": "OSNet-x1.0 W8A8 (per-ch min-max)"})
    finally:
        if orig_aff is not None:
            os.sched_setaffinity(0, orig_aff)

    # Experiment 2b: End-to-End 4-Cam GStreamer MTMCT Error Propagation
    print("\n=== END-TO-END 4-CAM MTMCT ERROR PROPAGATION (EPFL 6p, 2955 frames) ===")
    base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    gt_all, _ = load_epfl_gt(base_cfg["dataset"]["gt_file"])
    gt_sub = {f: v for f, v in gt_all.items() if 0 <= f <= 2954}
    mtmct_specs = [
        ("YOLO11n FP16 + OSNet-x1.0 W8A8", yolo_compiled["y11_fp16"], reid_compiled["os10_w8a8_pc_minmax"]),
        ("YOLO11n MPQ (W8A8+A16 DFL) + OSNet-x1.0 W8A8", yolo_compiled["y11_mpq_dfl16"], reid_compiled["os10_w8a8_pc_minmax"]),
        ("YOLO11n W8A8 (per-ch min-max) + OSNet-x1.0 W8A8", yolo_compiled["y11_w8a8_pc_minmax"], reid_compiled["os10_w8a8_pc_minmax"]),
    ]
    # Add best calibrated W8A8 if sqnr compiled cleanly
    if yolo_compiled["y11_w8a8_pc_sqnr"]["status"] == "ok":
        mtmct_specs.append(("YOLO11n W8A8 (per-ch sqnr) + OSNet-x1.0 W8A8", yolo_compiled["y11_w8a8_pc_sqnr"], reid_compiled["os10_w8a8_pc_minmax"]))

    mtmct_res = []
    for label, d_meta, r_meta in mtmct_specs:
        if d_meta["status"] != "ok" or r_meta["status"] != "ok":
            continue
        run_cfg = copy.deepcopy(base_cfg)
        run_cfg["models"]["detector"]["qnn_int8_path"] = d_meta["bin_path"]
        run_cfg["models"]["reid"]["qnn_int8_path"] = r_meta["bin_path"]
        engine = MultiCameraEngine(
            cfg=run_cfg, det_backend="qnn_htp_int8", reid_backend="qnn_htp_int8",
            stream_backend="gstreamer", use_homography=True,
        )
        try:
            pipe_sum = engine.run(start_frame=0, max_frames=2955)
        finally:
            engine.close()
        payload = engine.timeline.finalize(run_cfg["dataset"]["name"], engine.cam_ids)
        fused, cams_gid = fuse_multicam_predictions(payload)
        metrics = evaluate_mtmct(gt_sub, fused, cams_per_gid=cams_gid, max_dist=6.0)
        mtmct_res.append({"label": label, "metrics": metrics, "pipeline": pipe_sum})
        print(
            f"  [MTMCT] {label:48s} | HOTA={metrics['HOTA']:.2f}% IDF1={metrics['IDF1']:.2f}% "
            f"MOTA={metrics['MOTA']:.2f}% IDSW={metrics['IDSW']} | {pipe_sum['throughput']['aggregate_stream_fps']:.1f} agg FPS"
        )

    # Experiment 3: Per-Op Hexagon HTP v73 Hardware Profiling
    print("\n=== PER-OP HTP v73 HARDWARE PROFILING ===")
    prof_targets = [
        (args.models_dir / "yolov8n_int8_w8a8.bin", yolo_calib),
        (args.models_dir / "yolo11n_int8_w8a8.bin", yolo_calib),
        (args.models_dir / "osnet_x1_0_int8.bin", reid_calib),
    ]
    if yolo_compiled["y11_mpq_dfl16"]["status"] == "ok":
        prof_targets.append((Path(yolo_compiled["y11_mpq_dfl16"]["bin_path"]), yolo_calib))
    htp_profiles = []
    for bp, il in prof_targets:
        if bp.exists():
            htp_profiles.append(profile_htp_binary(bp, il, sdk, env, args.work_dir))

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": {"machine": platform.machine(), "platform": platform.platform()},
        "sdk": {"qairt_version": sdk.name, "dsp_arch": "v73"},
        "protocol": {"warmup": args.warmup, "timed": args.timed, "eval_frames": len(eval_frames), "eval_crops": len(reid_crops)},
        "yolo_ptq_ablation": yolo_ptq_res,
        "reid_ptq_ablation": reid_ptq_res,
        "yolo_pareto": yolo_pareto_res,
        "reid_pareto": reid_pareto_res,
        "mtmct_error_prop": mtmct_res,
        "htp_profiles": htp_profiles,
    }
    json_path = args.results_dir / "quantization_study.json"
    md_path = args.results_dir / "quantization_study.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(report), encoding="utf-8")
    print(f"\n[DONE] Saved {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
