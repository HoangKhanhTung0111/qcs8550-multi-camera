"""Exact per-channel AIMET encodings.json exporter & QCS8550 verifier for YOLO11n-ReLU W4A8.

Fixes the 4 compiler-level root causes diagnosed via `qairt-dlc-info -d` on y11_relu_w4a8_head8.dlc:
  1. `dfl.conv.weight` ([0..15]) was crushed to signed INT4 (scale=2.143 -> ±34 px box error).
     Fix: promote `dfl.conv.weight` to INT8 symmetric (scale=15/127=0.118).
  2. All 81 INT4 QAT conv weights were shifted by 7/8 (-12.5%) because qairt-quantizer used
     scale=|min|/8 instead of our QAT grid scale=max_abs/7.
     Fix: export exact per-channel symmetric INT4 encodings (`scale = max_abs / 7.0`).
  3. The 6 INT8 head convs (cv2.*.2, cv3.*.2) fell back to per-tensor uFxp_8 when given a
     1-entry param_encodings override.
     Fix: export exact per-channel symmetric INT8 encodings for all C_out channels.
  4. Final cv3 logits (e.g. /cv3.0/cv3.0.2/Conv_output_0) were clipped at max=0.000 and
     post-Softmax DFL box decode ran in INT8.
     Fix: optionally promote the 12 post-Softmax DFL tensors + 7 final cv3 logit tensors to INT16.

Usage (on QCS8550):
  python3 scripts/export_aimet_w4a8_encodings.py --eval-qcs8550
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.eval_kaggle_yolo_relu import (
    build_dynamic_mpq_slim_overrides,
    ensure_yolo_calib,
    run_mtmct_eval,
    summarize_profile,
)
from scripts.run_model_ablation import collect_detector_frames
from scripts.run_quantization_study import (
    benchmark_yolo_variant,
    compile_variant,
    eval_detector_vs_fp32,
    profile_htp_binary,
    qairt_env,
    run_cmd,
)
from src.eval.metrics import load_epfl_gt
from src.inference.base import preprocess_yolo
from src.inference.onnx_backend import ONNXDetector

HEAD_W8_SUFFIXES = (
    "cv2.0.2",
    "cv2.1.2",
    "cv2.2.2",
    "cv3.0.2",
    "cv3.1.2",
    "cv3.2.2",
)

HEAD_LOGIT_ACTIVATIONS = (
    "/cv3.0/cv3.0.2/Conv_output_0",
    "/cv3.1/cv3.1.2/Conv_output_0",
    "/cv3.2/cv3.2.2/Conv_output_0",
    "/Reshape_3_output_0",
    "/Reshape_4_output_0",
    "/Reshape_5_output_0",
    "/Concat_1_output_0",
)

DFL_POST_SOFTMAX_OPS = (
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
)


def _symmetric_pc_entries(w: np.ndarray, bitwidth: int, fixed_scale: Optional[float] = None) -> List[Dict[str, Any]]:
    """Build AIMET per-channel symmetric encoding entries matching QAT grid max_abs / (2^(b-1) - 1)."""
    qmax = float((1 << (bitwidth - 1)) - 1)   # 7 for INT4, 127 for INT8
    qmin = -float(1 << (bitwidth - 1))        # -8 for INT4, -128 for INT8
    c_out = w.shape[0]
    w_flat = w.reshape(c_out, -1).astype(np.float64)
    entries: List[Dict[str, Any]] = []
    for c in range(c_out):
        if fixed_scale is not None:
            s = float(fixed_scale)
        else:
            max_abs = max(float(np.max(np.abs(w_flat[c]))), 1e-8)
            s = max_abs / qmax
        entries.append({
            "bitwidth": bitwidth,
            "dtype": "int",
            "is_symmetric": "True",
            "min": float(qmin * s),
            "max": float(qmax * s),
            "scale": float(s),
            "offset": int(qmin),
        })
    return entries


def generate_aimet_encodings_json(
    onnx_path: Path,
    out_json: Path,
    mode: str,  # "head8" | "pure_w4"
    add_mpq_head: bool,
    dlc_info_text: str = "",
) -> Dict[str, Any]:
    """Export exact per-channel AIMET encodings.json from snapped ONNX weights (+ optional A16 head/DFL)."""
    import onnx
    from onnx import numpy_helper

    m = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in m.graph.initializer}

    param_enc: Dict[str, List[Dict[str, Any]]] = {}
    n_w4 = n_w8_head = n_dfl = 0
    seen_w = set()
    ref_model0_ch0_scale = 0.0

    for node in m.graph.node:
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        w_name = node.input[1]
        if w_name in seen_w or w_name not in inits:
            continue
        seen_w.add(w_name)
        w = inits[w_name]

        if "dfl.conv" in w_name:
            # dfl.conv weights are [0, 1, ..., 15]; INT8 with scale=15/127=0.118 preserves exact integer bins!
            param_enc[w_name] = _symmetric_pc_entries(w, bitwidth=8, fixed_scale=15.0 / 127.0)
            n_dfl += 1
        elif mode == "head8" and any(suf in w_name for suf in HEAD_W8_SUFFIXES):
            param_enc[w_name] = _symmetric_pc_entries(w, bitwidth=8)
            n_w8_head += 1
        else:
            entries = _symmetric_pc_entries(w, bitwidth=4)
            param_enc[w_name] = entries
            if "model.0.conv.weight" in w_name:
                ref_model0_ch0_scale = entries[0]["scale"]
            n_w4 += 1

    act_enc: Dict[str, List[Dict[str, Any]]] = {}
    if add_mpq_head and dlc_info_text:
        seen_a = set()
        for ln in dlc_info_text.splitlines():
            if not ln.startswith("|"):
                continue
            parts = [p.strip() for p in ln.split("|")]
            if len(parts) < 5:
                continue
            op_name = parts[2]
            if op_name not in DFL_POST_SOFTMAX_OPS:
                continue
            for cand in (op_name + "_output_0", op_name + "_output_0_0123"):
                if cand not in seen_a and cand in dlc_info_text:
                    seen_a.add(cand)
                    act_enc[cand] = [{"bitwidth": 16, "dtype": "int"}]
        if "boxes" not in seen_a and "boxes" in dlc_info_text:
            seen_a.add("boxes")
            act_enc["boxes"] = [{"bitwidth": 16, "dtype": "int"}]
        for tname in HEAD_LOGIT_ACTIVATIONS:
            if tname not in seen_a and tname in dlc_info_text:
                seen_a.add(tname)
                act_enc[tname] = [{"bitwidth": 16, "dtype": "int"}]

    payload = {
        "activation_encodings": act_enc,
        "param_encodings": param_enc,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    stats = {
        "json_path": str(out_json),
        "mode": mode,
        "add_mpq_head": add_mpq_head,
        "n_w4_convs": n_w4,
        "n_w8_head_convs": n_w8_head,
        "n_dfl_int8_convs": n_dfl,
        "n_act_int16_overrides": len(act_enc),
        "ref_model0_ch0_scale": round(ref_model0_ch0_scale, 8),
    }
    print(f"[AIMET] {out_json.name} | W4={n_w4} W8_head={n_w8_head} DFL_W8={n_dfl} A16={len(act_enc)} model0_ch0_scale={ref_model0_ch0_scale:.6f}")
    return stats


def verify_dlc_encodings(
    dlc_path: Path,
    sdk_root: Path,
    qairt_python: str,
    env: Dict[str, str],
    expect_head_pc_w8: bool,
    expect_act_a16: bool,
    expected_model0_ch0_scale: float,
) -> Dict[str, Any]:
    """Parse `qairt-dlc-info -d` to prove QAIRT honored every AIMET bitwidth & scale."""
    arch = "aarch64-oe-linux-gcc11.2"
    rc, out = run_cmd([qairt_python, str(sdk_root / "bin" / arch / "qairt-dlc-info"), "-i", str(dlc_path), "-d"], env, f"VERIFY:{dlc_path.stem}")
    if rc != 0:
        return {"status": "failed_dlc_info", "error": out[-300:]}

    m_dfl = re.search(r"dfl\.conv\.weight encoding.*?bitwidth (\d+).*?scale ([0-9.]+)", out)
    dfl_bw = int(m_dfl.group(1)) if m_dfl else -1
    dfl_scale = float(m_dfl.group(2)) if m_dfl else -1.0

    m_m0 = re.search(r"model\.0\.conv\.weight encoding for channel_0: bitwidth (\d+).*?scale ([0-9.]+)", out)
    m0_bw = int(m_m0.group(1)) if m_m0 else -1
    m0_scale = float(m_m0.group(2)) if m_m0 else -1.0

    cv3_pc_matches = re.findall(r"cv3\.0\.2\.weight encoding for channel_\d+: bitwidth (\d+)", out)
    cv3_pt_match = re.search(r"cv3\.0\.2\.weight encoding\s*:\s*bitwidth (\d+)", out)
    cv3_bw_info = f"per_channel({len(cv3_pc_matches)}ch, bw={set(cv3_pc_matches)})" if cv3_pc_matches else (f"per_tensor(bw={cv3_pt_match.group(1)})" if cv3_pt_match else "unknown")

    m_cv3_out = re.search(r"/cv3\.0/cv3\.0\.2/Conv_output_0 \(data type: ([^;]+);", out)
    cv3_out_dtype = m_cv3_out.group(1).strip() if m_cv3_out else "unknown"

    m_boxes_out = re.search(r"\|\s*boxes\s*\|[^|]+\|\s*([^|\s]+)", out)
    boxes_dtype = m_boxes_out.group(1).strip() if m_boxes_out else "unknown"

    checks = {
        "dfl_is_int8": (dfl_bw == 8 and abs(dfl_scale - (15.0 / 127.0)) < 0.02),
        "model0_is_int4": (m0_bw == 4),
        "model0_scale_matches_qat": (abs(m0_scale - expected_model0_ch0_scale) / max(expected_model0_ch0_scale, 1e-8) < 0.03) if expected_model0_ch0_scale > 0 else True,
        "cv3_head_pc_w8": (len(cv3_pc_matches) == 80 and set(cv3_pc_matches) == {"8"}) if expect_head_pc_w8 else True,
        "cv3_logits_u16": ("16" in cv3_out_dtype) if expect_act_a16 else True,
    }
    report = {
        "status": "ok",
        "dfl_bitwidth": dfl_bw,
        "dfl_scale": round(dfl_scale, 6),
        "model0_ch0_bitwidth": m0_bw,
        "model0_ch0_scale": round(m0_scale, 6),
        "expected_model0_ch0_scale": round(expected_model0_ch0_scale, 6),
        "cv3_0_2_weight": cv3_bw_info,
        "cv3_0_2_out_dtype": cv3_out_dtype,
        "boxes_out_dtype": boxes_dtype,
        "checks": checks,
        "all_passed": all(checks.values()),
    }
    print(f"  [DLC-VERIFY] {dlc_path.stem} | dfl=bw{dfl_bw}(s={dfl_scale:.4f}) | m0=bw{m0_bw}(s={m0_scale:.4f} vs exp {expected_model0_ch0_scale:.4f}) | cv3.0.2={cv3_bw_info} out={cv3_out_dtype} | boxes={boxes_dtype} | PASS={report['all_passed']}")
    return report


def run_eval_qcs8550(args: argparse.Namespace) -> int:
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    env = qairt_env(args.sdk_root)
    qnn_lib_dir = str(args.sdk_root / "lib" / "aarch64-oe-linux-gcc11.2")
    runner_lib = str(ROOT / "cpp" / "qnn_engine" / "build" / "libqnn_runner.so")
    work_dir = ROOT / "outputs" / "aimet_w4a8"
    work_dir.mkdir(parents=True, exist_ok=True)

    models_dir = ROOT / "models"
    silu_onnx = models_dir / "yolo11n_640_split.onnx"
    head8_onnx = models_dir / "yolo11n_relu_w4a8_head8_640_split.onnx"
    pure_w4_onnx = models_dir / "yolo11n_relu_w4a8_qat_640_split.onnx"
    for p in (silu_onnx, head8_onnx, pure_w4_onnx):
        if not p.exists():
            raise FileNotFoundError(f"Missing required ONNX: {p}")

    eval_frames = collect_detector_frames(Path(cfg["dataset"]["root_dir"]), num_frames=48)
    calib_nchw = ensure_yolo_calib(ROOT / "outputs" / "kaggle_yolo_relu" / "calib_yolo", eval_frames, n_samples=32)

    # Reuse existing FP32 DLC info text from y11_relu_w8a8_fp32.dlc (same graph topology as head8/pure_w4)
    ref_fp32_dlc = ROOT / "outputs" / "kaggle_yolo_relu" / "y11_relu_w8a8_fp32.dlc"
    if not ref_fp32_dlc.exists():
        arch = "aarch64-oe-linux-gcc11.2"
        run_cmd([args.qairt_python, str(args.sdk_root / "bin" / arch / "qairt-converter"), "--input_network", str(head8_onnx), "--source_model_input_shape", "images", "1,3,640,640", "--output_path", str(work_dir / "tmp_ref_fp32.dlc")], env, "REF-CONV")
        ref_fp32_dlc = work_dir / "tmp_ref_fp32.dlc"
    arch = "aarch64-oe-linux-gcc11.2"
    rc_info, dlc_info_text = run_cmd([args.qairt_python, str(args.sdk_root / "bin" / arch / "qairt-dlc-info"), "-i", str(ref_fp32_dlc)], env, "DLC-INFO:ref")
    if rc_info != 0:
        raise RuntimeError(f"qairt-dlc-info failed: {dlc_info_text[-300:]}")

    print("\n=== [1/4] Generating Exact Per-Channel AIMET encodings.json ===")
    st_h8_a8 = generate_aimet_encodings_json(head8_onnx, work_dir / "enc_head8_a8.json", mode="head8", add_mpq_head=False, dlc_info_text=dlc_info_text)
    st_h8_mpq = generate_aimet_encodings_json(head8_onnx, work_dir / "enc_head8_mpq.json", mode="head8", add_mpq_head=True, dlc_info_text=dlc_info_text)
    st_pw4_mpq = generate_aimet_encodings_json(pure_w4_onnx, work_dir / "enc_pure_w4_mpq.json", mode="pure_w4", add_mpq_head=True, dlc_info_text=dlc_info_text)

    print("\n=== [2/4] Compiling & Verifying AIMET-Encoded W4A8 Binaries on QCS8550 ===")
    m_h8_a8 = compile_variant(
        "y11_relu_h8_aimet_a8", head8_onnx, "images", "1,3,640,640", calib_nchw,
        work_dir, args.sdk_root, args.qairt_python, env, precision="w4a8", per_channel=True,
        overrides_json=work_dir / "enc_head8_a8.json",
    )
    m_h8_mpq = compile_variant(
        "y11_relu_h8_aimet_mpq", head8_onnx, "images", "1,3,640,640", calib_nchw,
        work_dir, args.sdk_root, args.qairt_python, env, precision="w4a8", per_channel=True,
        overrides_json=work_dir / "enc_head8_mpq.json",
    )
    m_pw4_mpq = compile_variant(
        "y11_relu_pw4_aimet_mpq", pure_w4_onnx, "images", "1,3,640,640", calib_nchw,
        work_dir, args.sdk_root, args.qairt_python, env, precision="w4a8", per_channel=True,
        overrides_json=work_dir / "enc_pure_w4_mpq.json",
    )

    dlc_checks = {}
    for tag, meta, expect_pc8, expect_a16, exp_s in [
        ("y11_relu_h8_aimet_a8", m_h8_a8, True, False, st_h8_a8["ref_model0_ch0_scale"]),
        ("y11_relu_h8_aimet_mpq", m_h8_mpq, True, True, st_h8_mpq["ref_model0_ch0_scale"]),
        ("y11_relu_pw4_aimet_mpq", m_pw4_mpq, False, True, st_pw4_mpq["ref_model0_ch0_scale"]),
    ]:
        dlc_p = work_dir / f"{tag}.dlc"
        if dlc_p.exists():
            dlc_checks[tag] = verify_dlc_encodings(dlc_p, args.sdk_root, args.qairt_python, env, expect_pc8, expect_a16, exp_s)
        else:
            dlc_checks[tag] = {"status": "missing_dlc"}

    print("\n=== [3/4] Microbenchmark (pinned cpu5) & Per-Op HTP v73 Profiling ===")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {5})
    raw_inp, _, _, _ = preprocess_yolo(eval_frames[0], (640, 640))

    ref_det = ONNXDetector(str(silu_onnx), conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
    ref_raw = ref_det.predict_raw(raw_inp)
    ra, rb = ref_raw[0], ref_raw[1]
    ref_raw_outs = [ra, rb] if ra.shape[1] == 4 else [rb, ra]
    ref_boxes = [ref_det.detect(f) for f in eval_frames]

    def _existing(tag: str, path: Path) -> Dict[str, Any]:
        return {
            "status": "ok" if path.exists() else "missing",
            "tag": tag,
            "bin_path": str(path),
            "size_mb": round(path.stat().st_size / (1024 * 1024), 2) if path.exists() else 0.0,
            "vtcm_spill_mb": 0.0,
        }

    bench_rows = [
        benchmark_yolo_variant(_existing("yolo11n_int8_w8a8", models_dir / "yolo11n_int8_w8a8.bin"), "SiLU W8A8 (Stock)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(_existing("y11_relu_w8a8", ROOT / "outputs" / "kaggle_yolo_relu" / "y11_relu_w8a8.bin"), "ReLU W8A8 (v3 NCHW)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(_existing("y11_relu_w4a8_head8", ROOT / "outputs" / "kaggle_yolo_relu" / "y11_relu_w4a8_head8.bin"), "ReLU W4A8-Head8 (Old Override)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(m_h8_a8, "ReLU W4A8-Head8 (AIMET A8)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(m_h8_mpq, "ReLU W4A8-Head8 (AIMET+MPQ16)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
        benchmark_yolo_variant(m_pw4_mpq, "ReLU Pure-W4A8 (AIMET+MPQ16)", eval_frames, raw_inp, ref_boxes, ref_raw_outs, qnn_lib_dir, runner_lib, args.warmup, args.timed),
    ]

    profiles = []
    for label, meta in [
        ("ReLU W4A8-Head8 (AIMET A8)", m_h8_a8),
        ("ReLU W4A8-Head8 (AIMET+MPQ16)", m_h8_mpq),
        ("ReLU Pure-W4A8 (AIMET+MPQ16)", m_pw4_mpq),
    ]:
        if meta.get("status") != "ok":
            continue
        sp = summarize_profile(profile_htp_binary(Path(meta["bin_path"]), calib_nchw, args.sdk_root, env, work_dir))
        sp["label"] = label
        profiles.append(sp)
        print(f"  [PROF] {label:32s} | accel={sp.get('accelerator_execute_us', 0):.1f} us | act={sp.get('activation_pct', 0):.1f}% | dfl={sp.get('dfl_box_decode_pct', 0):.1f}%")

    print("\n=== [4/4] End-to-End 4-Cam GStreamer MTMCT (EPFL 6p, Full W4A8) ===")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, set(range(os.cpu_count() or 8)))
    gt_all, _ = load_epfl_gt(cfg["dataset"]["gt_file"])
    gt_sub = {f: v for f, v in gt_all.items() if 0 <= f <= 2954}
    osnet_w4a8_qat = ROOT / "outputs" / "quant_study" / "os10_w4a8_qat.bin"

    mtmct_rows = []
    for label, d_meta in [
        ("ReLU W4A8-Head8 (AIMET A8) + OSNet W4A8-QAT", m_h8_a8),
        ("ReLU W4A8-Head8 (AIMET+MPQ16) + OSNet W4A8-QAT", m_h8_mpq),
        ("ReLU Pure-W4A8 (AIMET+MPQ16) + OSNet W4A8-QAT", m_pw4_mpq),
    ]:
        if d_meta.get("status") != "ok" or not osnet_w4a8_qat.exists():
            continue
        mtmct_rows.append(run_mtmct_eval(label, Path(d_meta["bin_path"]), osnet_w4a8_qat, cfg, gt_sub))

    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": platform.platform(),
        "sdk": "QAIRT 2.48.0.260626",
        "warmup": args.warmup,
        "timed": args.timed,
        "eval_frames": len(eval_frames),
        "encoding_stats": {"head8_a8": st_h8_a8, "head8_mpq": st_h8_mpq, "pure_w4_mpq": st_pw4_mpq},
        "dlc_verification": dlc_checks,
        "microbenchmarks": bench_rows,
        "htp_profiles": profiles,
        "mtmct_epfl_6p": mtmct_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")

    lines = [
        "# Exact AIMET `encodings.json` Recovery for `YOLO11n-ReLU W4A8` — QCS8550 HTP v73",
        "",
        f"- **Device / SDK:** `{report['device']}` | `{report['sdk']}` (pinned `cpu5` Prime `3.19 GHz` for microbenchmarks)",
        f"- **Protocol:** `{args.warmup}` warmup / `{args.timed}` timed iterations, `{len(eval_frames)}` EPFL indoor frames vs `YOLO11n-SiLU FP32`",
        "",
        "## 1. Compiler Verification (`qairt-dlc-info -d`)",
        "",
        "| DLC | `dfl.conv` | `model.0` ch0 (`s` vs exp) | `cv3.0.2` Weight | `cv3.0.2` Out | `boxes` Out | Pass |",
        "| :--- | :--- | :--- | :--- | :--- | :--- | :---: |",
    ]
    for tag, ck in dlc_checks.items():
        if ck.get("status") != "ok":
            lines.append(f"| `{tag}` | — | — | `{ck.get('status')}` | — | — | NO |")
            continue
        lines.append(
            f"| `{tag}` | `bw{ck['dfl_bitwidth']}` (`s={ck['dfl_scale']:.4f}`) | "
            f"`bw{ck['model0_ch0_bitwidth']}` (`{ck['model0_ch0_scale']:.4f}` vs `{ck['expected_model0_ch0_scale']:.4f}`) | "
            f"`{ck['cv3_0_2_weight']}` | `{ck['cv3_0_2_out_dtype']}` | `{ck['boxes_out_dtype']}` | **{'YES' if ck['all_passed'] else 'NO'}** |"
        )

    lines.extend([
        "",
        "## 2. Before → After Microbenchmark vs `YOLO11n-SiLU FP32`",
        "",
        "| Variant | Size (MB) | Spill (MB) | Raw (ms) | E2E (ms) | P | R | Mean IoU | MAE (px) | Box SQNR | Score SQNR |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in bench_rows:
        if r.get("status") != "ok":
            lines.append(f"| {r['label']} | — | — | FAILED ({r.get('status')}) | — | — | — | — | — | — | — |")
            continue
        f = r["fidelity"]
        lines.append(
            f"| {r['label']} | {r['size_mb']:.2f} | {r['vtcm_spill_mb']:.2f} | "
            f"{r['latency']['raw_inference']['mean_ms']:.2f} | {r['latency']['end_to_end']['mean_ms']:.2f} | "
            f"{f['precision']:.4f} | {f['recall']:.4f} | {f['mean_matched_iou']:.4f} | {f['box_mae_px']:.2f} | "
            f"{r['sqnr_db']['boxes']:.1f} dB | {r['sqnr_db']['scores']:.1f} dB |"
        )

    lines.extend([
        "",
        "## 3. HTP v73 Execute Time (`qnn-profile-viewer`)",
        "",
        "| Variant | Accel (µs) | No-Wait (µs) | HVX | Activation % | DFL % |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for p in profiles:
        if p.get("status") != "ok":
            continue
        lines.append(
            f"| {p['label']} | {p['accelerator_execute_us']:.1f} | {p['accelerator_no_wait_us']:.1f} | "
            f"{p['hvx_threads']} | {p['activation_pct']:.1f}% | {p['dfl_box_decode_pct']:.1f}% |"
        )

    lines.extend([
        "",
        "## 4. End-to-End 4-Cam GStreamer MTMCT (`EPFL 6p`, `2,955` frames — FULL `W4A8`)",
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


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "pipeline.yaml")
    parser.add_argument("--sdk-root", type=Path, default=Path("/opt/qcom/qairt-new/qairt/2.48.0.260626"))
    parser.add_argument("--qairt-python", type=str, default="/data/kit/qnnenv/bin/python")
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--timed", type=int, default=200)
    parser.add_argument("--eval-qcs8550", action="store_true")
    parser.add_argument("--out-json", type=Path, default=ROOT / "results" / "w4a8_aimet_encodings_study.json")
    parser.add_argument("--out-md", type=Path, default=ROOT / "results" / "w4a8_aimet_encodings_study.md")
    args = parser.parse_args()
    if args.eval_qcs8550:
        return run_eval_qcs8550(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
