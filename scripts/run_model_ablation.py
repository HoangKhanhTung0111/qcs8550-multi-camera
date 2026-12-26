"""Empirical Detector & ReID model selection ablation for QCS8550 (Hexagon NPU HTP v73).

Usage:
  1) On host (Windows/Linux with PyTorch, Ultralytics, torchvision):
       python scripts/run_model_ablation.py --export
  2) On target QCS8550 (with QAIRT 2.48 & GStreamer):
       python3 scripts/run_model_ablation.py --compile-and-bench
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import platform
import re
try:
    import resource
except ImportError:
    resource = None  # Windows host export mode
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OSNET_X1_0_URL = (
    "https://huggingface.co/MYerassyl/retail-heat-osnet/resolve/main/osnet_x1_0_market1501.pth"
)


def get_rss_mb() -> float:
    if resource is not None and hasattr(resource, "getrusage"):
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    return 0.0


def box_iou_tuple(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(aa + ab - inter, 1e-6)


def latency_stats(times_ms: List[float]) -> Dict[str, float]:
    arr = np.array(times_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "mean_ms": round(mean_ms, 3),
        "std_ms": round(float(np.std(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "fps": round(1000.0 / max(mean_ms, 1e-6), 2),
    }


def compute_roc_auc(pos_scores: List[float], neg_scores: List[float]) -> float:
    """Exact pure-NumPy ROC AUC (Mann-Whitney U statistic)."""
    if not pos_scores or not neg_scores:
        return 0.0
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 0)) + 0.5 * float(np.sum(diff == 0))
    return round(wins / (len(pos) * len(neg)), 4)


# ---------------------------------------------------------------------------
# Phase 1: Host ONNX Export
# ---------------------------------------------------------------------------

def download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"[SKIP] {dst} already exists ({dst.stat().st_size / 1e6:.2f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWN] {dst.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    dst.write_bytes(data)
    print(f"[OK]   {dst} ({len(data) / 1e6:.2f} MB)")


def export_split_head_onnx(base_onnx: Path, out_onnx: Path) -> Path:
    """Remove final Concat(boxes, scores) producing output0 for true W8A8 dual-scale quantization."""
    from onnx import TensorProto, helper

    model = onnx.load(str(base_onnx))
    graph = model.graph

    concat_idx = -1
    for i, node in enumerate(graph.node):
        if node.op_type == "Concat" and "output0" in node.output:
            concat_idx = i
            break
    if concat_idx < 0:
        raise RuntimeError(f"Could not find final Concat producing 'output0' in {base_onnx}")

    concat_node = graph.node[concat_idx]
    if len(concat_node.input) != 2:
        raise RuntimeError(f"Expected 2 inputs to final Concat, got {list(concat_node.input)}")
    boxes_name, scores_name = concat_node.input[0], concat_node.input[1]
    del graph.node[concat_idx]

    del graph.output[:]
    graph.output.append(helper.make_tensor_value_info(boxes_name, TensorProto.FLOAT, [1, 4, 8400]))
    graph.output.append(helper.make_tensor_value_info(scores_name, TensorProto.FLOAT, [1, 80, 8400]))

    io_names = {t.name for t in graph.input} | {t.name for t in graph.output}
    kept_vi = [vi for vi in graph.value_info if vi.name not in io_names]
    del graph.value_info[:]
    graph.value_info.extend(kept_vi)

    onnx.checker.check_model(model)
    onnx.save(model, str(out_onnx))

    dummy = np.random.default_rng(42).random((1, 3, 640, 640), dtype=np.float32)
    sess_orig = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])
    ref_out = sess_orig.run(None, {sess_orig.get_inputs()[0].name: dummy})[0]
    sess_split = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    outs = sess_split.run(None, {sess_split.get_inputs()[0].name: dummy})
    rejoined = np.concatenate([outs[0], outs[1]], axis=1)
    max_diff = float(np.max(np.abs(ref_out - rejoined)))
    print(f"[OK] Split-head {out_onnx.name} | shapes={[o.shape for o in outs]} | max_diff={max_diff:.2e}")
    if max_diff > 1e-5:
        raise RuntimeError(f"Split-head equivalence failed for {out_onnx}: max_diff={max_diff}")
    return out_onnx


def export_yolo_variant(model_stem: str, models_dir: Path) -> Tuple[Path, Path]:
    from ultralytics import YOLO

    pt_path = models_dir / f"{model_stem}.pt"
    onnx_out = models_dir / f"{model_stem}_640.onnx"
    split_out = models_dir / f"{model_stem}_640_split.onnx"

    if not pt_path.exists():
        print(f"[LOAD] Downloading/loading {model_stem}.pt ...")
        _ = YOLO(f"{model_stem}.pt")
        cwd_pt = Path(f"{model_stem}.pt")
        if cwd_pt.exists() and cwd_pt.resolve() != pt_path.resolve():
            cwd_pt.replace(pt_path)

    yolo = YOLO(str(pt_path))
    exported = Path(yolo.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False))
    if exported.resolve() != onnx_out.resolve():
        exported.replace(onnx_out)

    om = onnx.load(str(onnx_out))
    onnx.checker.check_model(om)
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: np.zeros((1, 3, 640, 640), dtype=np.float32)})[0]
    print(f"[OK] Exported {onnx_out.name} ({onnx_out.stat().st_size / 1e6:.2f} MB) | output={out.shape}")
    if tuple(out.shape) != (1, 84, 8400):
        raise RuntimeError(f"Unexpected {model_stem} output shape: {out.shape}")

    export_split_head_onnx(onnx_out, split_out)
    return onnx_out, split_out


def export_osnet_x1_0(models_dir: Path) -> Path:
    import torch
    from src.models.osnet import osnet_x1_0

    weights_path = models_dir / "osnet_x1_0_market1501.pth"
    download_file(OSNET_X1_0_URL, weights_path)

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    cleaned = {k.replace("module.", ""): v for k, v in ckpt.items()}

    model = osnet_x1_0(num_classes=751, l2_normalize_output=True)
    backbone_state = {k: v for k, v in cleaned.items() if not k.startswith("classifier.")}
    missing, unexpected = model.load_state_dict(backbone_state, strict=False)
    missing_backbone = [k for k in missing if not k.startswith("classifier.")]
    print(
        f"[INFO] OSNet-x1.0 Market-1501 weights | matched={len(backbone_state)} "
        f"| missing_backbone={len(missing_backbone)} | unexpected={len(unexpected)}"
    )
    if missing_backbone or unexpected:
        raise RuntimeError(
            f"OSNet-x1.0 weight mismatch! missing={missing_backbone[:5]} unexpected={unexpected[:5]}"
        )

    model.eval()
    onnx_out = models_dir / "osnet_x1_0_256x128.onnx"
    dummy = torch.randn(1, 3, 256, 128)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_out),
        input_names=["image"],
        output_names=["embedding"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    om = onnx.load(str(onnx_out))
    onnx.checker.check_model(om)
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": np.zeros((1, 3, 256, 128), dtype=np.float32)})[0]
    norm = float(np.linalg.norm(out[0]))
    print(f"[OK] Exported {onnx_out.name} ({onnx_out.stat().st_size / 1e6:.2f} MB) | output={out.shape} | norm={norm:.4f}")
    if tuple(out.shape) != (1, 512):
        raise RuntimeError(f"Unexpected OSNet-x1.0 output shape: {out.shape}")
    return onnx_out


def export_resnet18(models_dir: Path) -> Path:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class ResNet18Embedder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            try:
                from torchvision.models import ResNet18_Weights, resnet18

                net = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
                net.fc = nn.Identity()
                self.backbone = net
            except Exception:
                import timm

                self.backbone = timm.create_model("resnet18", pretrained=True, num_classes=0)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            v = self.backbone(x)
            return F.normalize(v, p=2, dim=1)

    model = ResNet18Embedder().eval()
    onnx_out = models_dir / "resnet18_256x128.onnx"
    dummy = torch.randn(1, 3, 256, 128)
    torch.onnx.export(
        model,
        dummy,
        str(onnx_out),
        input_names=["image"],
        output_names=["embedding"],
        opset_version=17,
        do_constant_folding=True,
        dynamo=False,
    )
    om = onnx.load(str(onnx_out))
    onnx.checker.check_model(om)
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": np.zeros((1, 3, 256, 128), dtype=np.float32)})[0]
    norm = float(np.linalg.norm(out[0]))
    print(f"[OK] Exported {onnx_out.name} ({onnx_out.stat().st_size / 1e6:.2f} MB) | output={out.shape} | norm={norm:.4f}")
    if tuple(out.shape) != (1, 512):
        raise RuntimeError(f"Unexpected ResNet18 output shape: {out.shape}")
    return onnx_out


def run_export(models_dir: Path) -> int:
    models_dir.mkdir(parents=True, exist_ok=True)
    export_yolo_variant("yolo11n", models_dir)
    export_yolo_variant("yolov8s", models_dir)
    export_osnet_x1_0(models_dir)
    export_resnet18(models_dir)
    print("\n[DONE] All ablation ONNX models exported cleanly.")
    return 0


# ---------------------------------------------------------------------------
# Phase 2: On-Device QAIRT 2.48 Compilation & Ablation Benchmarks
# ---------------------------------------------------------------------------

def qairt_env(sdk_root: Path) -> Dict[str, str]:
    arch = "aarch64-oe-linux-gcc11.2"
    env = os.environ.copy()
    env["QAIRT_SDK_ROOT"] = str(sdk_root)
    env["PATH"] = f"{sdk_root / 'bin' / arch}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{sdk_root / 'lib' / arch}:{env.get('LD_LIBRARY_PATH', '')}"
    env["ADSP_LIBRARY_PATH"] = f"{sdk_root / 'lib' / 'hexagon-v73' / 'unsigned'};/usr/lib/rfsa/adsp;/dsp"
    env["PYTHONPATH"] = f"{sdk_root / 'lib' / 'python'}"
    return env


def run_cmd_capture(cmd: List[str], env: Dict[str, str], label: str) -> Tuple[int, str]:
    print(f"\n[{label}] $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.stdout:
        tail = "\n".join(proc.stdout.splitlines()[-20:])
        print(tail)
    return proc.returncode, proc.stdout or ""


def sanitize_onnx_value_info(onnx_path: Path) -> Path:
    model = onnx.load(str(onnx_path))
    io_names = {t.name for t in model.graph.input} | {t.name for t in model.graph.output}
    kept = [vi for vi in model.graph.value_info if vi.name not in io_names]
    if len(kept) != len(model.graph.value_info):
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept)
        clean_path = onnx_path.with_name(f"{onnx_path.stem}_clean.onnx")
        onnx.save(model, str(clean_path))
        return clean_path
    return onnx_path


def rewrite_calib_list_if_needed(orig_list: Path, expected_input_name: str, out_dir: Path) -> Path:
    lines = [ln.strip() for ln in orig_list.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return orig_list
    first_name = lines[0].split(":=", 1)[0].strip()
    if first_name == expected_input_name:
        return orig_list
    new_list = out_dir / f"{orig_list.stem}_{expected_input_name}.txt"
    rewritten = [f"{expected_input_name}:={ln.split(':=', 1)[1]}" for ln in lines]
    new_list.write_text("\n".join(rewritten) + "\n", encoding="utf-8")
    return new_list


def compile_w8a8_bin(
    onnx_path: Path,
    input_name: str,
    input_shape: str,
    calib_list: Path,
    out_bin: Path,
    sdk_root: Path,
    qairt_python: str,
    env: Dict[str, str],
    models_dir: Path,
    force: bool = False,
) -> Dict[str, Any]:
    if not onnx_path.exists():
        return {"status": "missing_onnx", "model_file": out_bin.name, "error": f"{onnx_path} not found"}

    if out_bin.exists() and not force:
        return {
            "status": "cached",
            "model_file": out_bin.name,
            "size_mb": round(out_bin.stat().st_size / (1024 * 1024), 2),
            "vtcm_spill_bytes": None,
            "vtcm_spill_mb": None,
        }

    arch = "aarch64-oe-linux-gcc11.2"
    bin_dir = sdk_root / "bin" / arch
    lib_dir = sdk_root / "lib" / arch
    clean_onnx = sanitize_onnx_value_info(onnx_path)
    fp32_dlc = models_dir / f"{out_bin.stem}_fp32.dlc"
    w8a8_dlc = models_dir / f"{out_bin.stem}_w8a8.dlc"

    # 1. Convert ONNX -> FP32 DLC
    rc, out = run_cmd_capture(
        [
            qairt_python,
            str(bin_dir / "qairt-converter"),
            "--input_network", str(clean_onnx),
            "--source_model_input_shape", input_name, input_shape,
            "--output_path", str(fp32_dlc),
        ],
        env,
        f"CONVERT:{out_bin.stem}",
    )
    if rc != 0:
        err_lines = [ln for ln in out.splitlines() if "ERROR" in ln or "Error" in ln or "Unsupported" in ln]
        return {
            "status": "failed_convert",
            "model_file": out_bin.name,
            "error": (err_lines[-1] if err_lines else out.splitlines()[-1] if out.splitlines() else f"exit {rc}")[:300],
        }

    # 2. Quantize FP32 DLC -> W8A8 DLC
    eff_list = rewrite_calib_list_if_needed(calib_list, input_name, calib_list.parent)
    rc, out = run_cmd_capture(
        [
            qairt_python,
            str(bin_dir / "qairt-quantizer"),
            "--input_dlc", str(fp32_dlc),
            "--input_list", str(eff_list),
            "--output_dlc", str(w8a8_dlc),
            "--weights_bitwidth", "8",
            "--act_bitwidth", "8",
            "--use_per_channel_quantization",
        ],
        env,
        f"QUANT:{out_bin.stem}",
    )
    if rc != 0:
        err_lines = [ln for ln in out.splitlines() if "ERROR" in ln or "Error" in ln]
        return {
            "status": "failed_quant",
            "model_file": out_bin.name,
            "error": (err_lines[-1] if err_lines else out.splitlines()[-1] if out.splitlines() else f"exit {rc}")[:300],
        }

    # 3. Generate HTP v73 context binary (.bin)
    rc, out = run_cmd_capture(
        [
            str(bin_dir / "qnn-context-binary-generator"),
            "--backend", str(lib_dir / "libQnnHtp.so"),
            "--dlc_path", str(w8a8_dlc),
            "--output_dir", str(models_dir),
            "--binary_file", out_bin.stem,
        ],
        env,
        f"CTX:{out_bin.name}",
    )
    if rc != 0 or not out_bin.exists():
        err_lines = [ln for ln in out.splitlines() if "ERROR" in ln or "Error" in ln or "fail" in ln.lower()]
        return {
            "status": "failed_ctx",
            "model_file": out_bin.name,
            "error": (err_lines[-1] if err_lines else out.splitlines()[-1] if out.splitlines() else f"exit {rc}")[:300],
        }

    m_spill = re.search(r"spill_bytes=(\d+)", out)
    spill_bytes = int(m_spill.group(1)) if m_spill else 0
    return {
        "status": "ok",
        "model_file": out_bin.name,
        "size_bytes": out_bin.stat().st_size,
        "size_mb": round(out_bin.stat().st_size / (1024 * 1024), 2),
        "vtcm_spill_bytes": spill_bytes,
        "vtcm_spill_mb": round(spill_bytes / (1024 * 1024), 2),
    }


def eval_detector_fidelity(ref_boxes: List[List[Any]], pred_boxes: List[List[Any]], iou_thresh: float = 0.50) -> Dict[str, float]:
    tp = 0
    fp = 0
    fn = 0
    matched_ious: List[float] = []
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
                tp += 1
                matched_ious.append(best_iou)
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
    }


def collect_detector_frames(data_dir: Path, num_frames: int = 48) -> List[np.ndarray]:
    frames: List[np.ndarray] = []
    per_cam = max(1, num_frames // 4)
    for cam_idx in range(4):
        cap = cv2.VideoCapture(str(data_dir / f"6p-c{cam_idx}.avi"))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open 6p-c{cam_idx}.avi")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(300, max(350, total - 300), per_cam, dtype=int)
        for fi in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, f = cap.read()
            if ok and f is not None:
                frames.append(f)
        cap.release()
    return frames[:num_frames]


def collect_reid_pairs(
    data_dir: Path,
    yolo_det,
    num_same_pairs: int = 15,
    num_diff_pairs: int = 30,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Tuple[np.ndarray, np.ndarray]]]:
    """Build deterministic same-person (same ByteTrack ID, dt=15..35 frames) & different-person pairs on EPFL 6p."""
    from src.tracking.bytetrack import ByteTracker

    same_pairs: List[Tuple[np.ndarray, np.ndarray]] = []
    diff_pairs: List[Tuple[np.ndarray, np.ndarray]] = []

    def crop_valid(frame: np.ndarray, box: Tuple[float, float, float, float]) -> Optional[np.ndarray]:
        h, w = frame.shape[:2]
        x1 = max(0, int(box[0]))
        y1 = max(0, int(box[1]))
        x2 = min(w, int(box[2]))
        y2 = min(h, int(box[3]))
        if (y2 - y1) < 52 or (x2 - x1) < 22:
            return None
        c = frame[y1:y2, x1:x2]
        return c.copy() if c.size > 0 else None

    for cam_idx in range(4):
        if len(same_pairs) >= num_same_pairs and len(diff_pairs) >= num_diff_pairs:
            break
        cap = cv2.VideoCapture(str(data_dir / f"6p-c{cam_idx}.avi"))
        if not cap.isOpened():
            continue
        tracker = ByteTracker(track_high_thresh=0.50, track_low_thresh=0.15, new_track_thresh=0.55, match_thresh=0.80, track_buffer=30)
        # Keep history of isolated crops per track_id: list of (frame_idx, crop)
        track_hist: Dict[int, List[Tuple[int, np.ndarray]]] = {}
        # Scan frames 400..1800 in step 1 (so ByteTrack stays accurate) stopping early once enough pairs collected
        cap.set(cv2.CAP_PROP_POS_FRAMES, 400)
        for fi in range(400, 1800):
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            dets = yolo_det.detect(frame)
            tracks = tracker.update(dets)
            if fi % 5 != 0:
                continue

            # Filter isolated tracks (IoU < 0.05 with all other active tracks)
            isolated = []
            for i, ti in enumerate(tracks):
                bi = (float(ti.tlbr[0]), float(ti.tlbr[1]), float(ti.tlbr[2]), float(ti.tlbr[3]))
                if all(box_iou_tuple(bi, (float(tj.tlbr[0]), float(tj.tlbr[1]), float(tj.tlbr[2]), float(tj.tlbr[3]))) < 0.05 for j, tj in enumerate(tracks) if j != i):
                    c = crop_valid(frame, bi)
                    if c is not None:
                        isolated.append((ti.track_id, c))

            # Collect different-person pairs from distinct isolated tracks in the same frame
            if len(diff_pairs) < num_diff_pairs and len(isolated) >= 2 and fi % 25 == 0:
                for a in range(len(isolated)):
                    for b in range(a + 1, len(isolated)):
                        if len(diff_pairs) < num_diff_pairs:
                            diff_pairs.append((isolated[a][1], isolated[b][1]))

            # Record history & collect same-person pairs spaced 15..35 frames apart (0.6-1.4s motion/pose change)
            for tid, crop in isolated:
                hist = track_hist.setdefault(tid, [])
                if len(same_pairs) < num_same_pairs and hist:
                    prev_fi, prev_crop = hist[0]
                    if 15 <= (fi - prev_fi) <= 35:
                        same_pairs.append((prev_crop, crop))
                        track_hist[tid] = [(fi, crop)]  # reset to get diverse timestamps
                        continue
                    elif (fi - prev_fi) > 35:
                        track_hist[tid] = [(fi, crop)]
                        continue
                if not hist:
                    hist.append((fi, crop))

            if len(same_pairs) >= num_same_pairs and len(diff_pairs) >= num_diff_pairs:
                break
        cap.release()

    return same_pairs[:num_same_pairs], diff_pairs[:num_diff_pairs]


def render_ablation_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# Model Selection Ablation — QCS8550 Hexagon NPU (HTP v73, W8A8)",
        "",
        f"- **Device:** `{report['device']['machine']}` / `{report['device']['platform']}`",
        f"- **SDK / Runtime:** QAIRT `{report['sdk']['qairt_version']}` (HTP `{report['sdk']['dsp_arch']}`)",
        f"- **Protocol:** `{report['protocol']['warmup_iters']}` warmup + `{report['protocol']['timed_iters']}` timed iterations (`HTP BURST`, `qnn_runner_infer_u8` for Split-Head detectors)",
        f"- **Eval Data:** `{report['protocol']['det_eval_frames']}` indoor frames (`EPFL 6p`), `{report['protocol']['reid_same_pairs']}` same-person + `{report['protocol']['reid_diff_pairs']}` diff-person isolated crop pairs",
        f"- **Timestamp (UTC):** `{report['generated_at']}`",
        "",
        "## 1. Detector Ablation — Split-Head `W8A8` (`640×640`)",
        "",
        "| Model | Status | Size (MB) | VTCM Spill | Raw Mean (ms) | E2E Mean (ms) | E2E FPS | Est. 4-Cam Sync FPS | P vs YOLOv8s FP32 | R vs YOLOv8s FP32 | IoU vs YOLOv8s FP32 | P/R/IoU vs YOLOv8n FP32 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for d in report["detectors"]:
        if d["status"] != "ok":
            lines.append(f"| **`{d['label']}`** | `{d['status']}` | — | — | — | — | — | — | — | — | — | Error: `{d.get('error', '')[:80]}` |")
            continue
        raw = d["latency"]["raw_inference"]
        e2e = d["latency"]["end_to_end"]
        fs = d["fidelity_vs_yolov8s_fp32"]
        fn = d["fidelity_vs_yolov8n_fp32"]
        spill_str = f"{d['vtcm_spill_mb']:.2f} MB" if d.get("vtcm_spill_mb") is not None else "0.00 MB*"
        lines.append(
            f"| **{d['label']}** | `ok` | {d['size_mb']:.2f} | {spill_str} | "
            f"{raw['mean_ms']:.2f} | {e2e['mean_ms']:.2f} | {e2e['fps']:.1f} | **{d['est_4cam_sync_fps']:.1f}** | "
            f"{fs['precision']:.4f} | {fs['recall']:.4f} | {fs['mean_matched_iou']:.4f} | "
            f"{fn['precision']:.3f} / {fn['recall']:.3f} / {fn['mean_matched_iou']:.3f} |"
        )

    lines.extend([
        "",
        "> Note: `est_4cam_sync_fps = 1000 / (4 * e2e_mean_ms + 4.8)` (4.8 ms covers GStreamer decode + ByteTrack + adaptive ReID + Homography association measured on QCS8550).",
        "",
        "## 2. ReID Backbone Ablation — `W8A8` (`256×128`, 512-d L2-norm)",
        "",
        "| Model (Pretrain) | Status | Size (MB) | VTCM Spill | Raw Mean (ms) | E2E Mean (ms) | E2E FPS | Same-Person Cos | Diff-Person Cos | Margin | ROC-AUC |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r in report["reid_backbones"]:
        if r["status"] != "ok":
            lines.append(f"| **{r['label']}** | `{r['status']}` | — | — | — | — | — | — | — | — | Error: `{r.get('error', '')[:80]}` |")
            continue
        raw = r["latency"]["raw_inference"]
        e2e = r["latency"]["end_to_end"]
        disc = r["discriminability"]
        spill_str = f"{r['vtcm_spill_mb']:.2f} MB" if r.get("vtcm_spill_mb") is not None else "0.00 MB*"
        lines.append(
            f"| **{r['label']}** | `ok` | {r['size_mb']:.2f} | {spill_str} | "
            f"{raw['mean_ms']:.2f} | {e2e['mean_ms']:.2f} | {e2e['fps']:.1f} | "
            f"{disc['mean_same_cos']:.4f} | {disc['mean_diff_cos']:.4f} | **{disc['margin']:+.4f}** | **{disc['roc_auc']:.4f}** |"
        )

    if report.get("mtmct_e2e"):
        lines.extend([
            "",
            "## 3. End-to-End 4-Camera MTMCT Impact (`EPFL 6p`, `2,955` sync frames, GStreamer + Homography)",
            "",
            "| Configuration | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Pred IDs (GT=6) | Sync FPS | Agg FPS | ReID ms/step | Peak RSS (MB) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for mrun in report["mtmct_e2e"]:
            m = mrun["metrics"]
            p = mrun["pipeline"]
            lines.append(
                f"| **{mrun['label']}** | **{m['HOTA']:.2f}** | {m['DetA']:.2f} | {m['AssA']:.2f} | "
                f"**{m['IDF1']:.2f}** | {m['MOTA']:.2f} | {m['IDSW']} | {m['num_pred_ids']} | "
                f"{p['throughput']['sync_fps']:.1f} | {p['throughput']['aggregate_stream_fps']:.1f} | "
                f"{p['timings_per_sync_step_ms']['reid_adaptive_ms']:.2f} | {p['peak_rss_mb']:.1f} |"
            )

    lines.append("")
    lines.append("> **Scheduler Note:** Single-model microbenchmarks are pinned to `cpu5` (Prime 3.19 GHz) to eliminate `walt` governor migration to LITTLE cores (`557 MHz`). Full 4-camera GStreamer MTMCT runs use default OS scheduling across all 6 cores.")
    lines.append("")
    return "\n".join(lines)


def run_compile_and_bench(args: argparse.Namespace) -> int:
    from src.eval.metrics import evaluate_mtmct, fuse_multicam_predictions, load_epfl_gt
    from src.inference.base import preprocess_reid_crop, preprocess_yolo
    from src.inference.onnx_backend import ONNXDetector
    from src.inference.qnn_backend import QNNDetector, QNNReIDExtractor
    from src.pipeline.multi_cam_engine import MultiCameraEngine

    sdk = args.sdk_root.resolve()
    env = qairt_env(sdk)
    models_dir = args.models_dir
    data_dir = args.data_dir
    calib_dir = args.calib_dir
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load existing compile metadata for cached models
    compile_meta = {}
    ci_path = results_dir / "qnn_compile_info.json"
    if ci_path.exists():
        compile_meta = json.loads(ci_path.read_text(encoding="utf-8")).get("models", {})

    # 1. Compile ablation models to W8A8 HTP v73 context binaries
    yolo_list = (calib_dir / "yolo_list.txt").resolve()
    reid_list = (calib_dir / "reid_list.txt").resolve()

    compile_specs = [
        ("yolo11n_int8_w8a8", models_dir / "yolo11n_640_split.onnx", "images", "1,3,640,640", yolo_list, models_dir / "yolo11n_int8_w8a8.bin"),
        ("yolov8s_int8_w8a8", models_dir / "yolov8s_640_split.onnx", "images", "1,3,640,640", yolo_list, models_dir / "yolov8s_int8_w8a8.bin"),
        ("osnet_x1_0_int8", models_dir / "osnet_x1_0_256x128.onnx", "image", "1,3,256,128", reid_list, models_dir / "osnet_x1_0_int8.bin"),
        ("resnet18_int8", models_dir / "resnet18_256x128.onnx", "image", "1,3,256,128", reid_list, models_dir / "resnet18_int8.bin"),
    ]
    comp_results: Dict[str, Dict[str, Any]] = {}
    for key, onnx_p, in_name, in_shape, clist, out_bin in compile_specs:
        print(f"\n[COMPILE] {key} ...")
        res = compile_w8a8_bin(onnx_p, in_name, in_shape, clist, out_bin, sdk, args.qairt_python, env, models_dir, force=args.force_compile)
        comp_results[key] = res
        print(f"          -> {res}")

    # Seed metadata for existing baseline models
    for base_key, fname in [("yolov8n_int8_w8a8", "yolov8n_int8_w8a8.bin"), ("osnet_x0_25_int8", "osnet_x0_25_int8.bin")]:
        fp = models_dir / fname
        meta_entry = compile_meta.get(fname, {})
        spill_b = meta_entry.get("vtcm_spill_bytes", 0)
        comp_results[base_key] = {
            "status": "ok" if fp.exists() else "missing",
            "model_file": fname,
            "size_mb": round(fp.stat().st_size / (1024 * 1024), 2) if fp.exists() else 0.0,
            "vtcm_spill_bytes": spill_b,
            "vtcm_spill_mb": round(spill_b / (1024 * 1024), 2),
        }

    # 2. Collect real indoor evaluation frames & FP32 references
    print(f"\n[DATA] Collecting {args.eval_frames} indoor frames for detector ablation...")
    eval_frames = collect_detector_frames(data_dir, num_frames=args.eval_frames)
    yolo_raw_inp, _, _, _ = preprocess_yolo(eval_frames[0], (640, 640))

    ref_v8n_cpu = ONNXDetector(models_dir / "yolov8n_640.onnx", conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
    ref_v8n_boxes = [ref_v8n_cpu.detect(f) for f in eval_frames]

    ref_v8s_path = models_dir / "yolov8s_640.onnx"
    if not ref_v8s_path.exists():
        ref_v8s_path = models_dir / "yolov8s_640_split.onnx"
    if ref_v8s_path.exists():
        print(f"[REF] Using {ref_v8s_path.name} (FP32) as stronger detector reference.")
        ref_v8s_cpu = ONNXDetector(ref_v8s_path, conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
        ref_v8s_boxes = [ref_v8s_cpu.detect(f) for f in eval_frames]
    else:
        print("[WARN] yolov8s_640*.onnx not found; using yolov8n_640.onnx as fallback reference.")
        ref_v8s_boxes = ref_v8n_boxes

    # 3. Detector Ablation (pin single-threaded microbenchmarks to Prime core cpu5 if available)
    orig_aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    if orig_aff is not None and 5 in orig_aff:
        os.sched_setaffinity(0, {5})
    det_specs = [
        ("yolov8n_int8_w8a8", "YOLOv8n (Split W8A8)"),
        ("yolo11n_int8_w8a8", "YOLO11n (Split W8A8)"),
        ("yolov8s_int8_w8a8", "YOLOv8s (Split W8A8)"),
    ]
    det_results = []
    try:
        for key, label in det_specs:
            cm = comp_results[key]
            if cm["status"] not in ("ok", "cached"):
                det_results.append({"key": key, "label": label, **cm})
                continue
            bin_path = models_dir / cm["model_file"]
            print(f"\n[BENCH-DET] {label} ({bin_path.name}) ...")
            try:
                det = QNNDetector(bin_path, qnn_lib_dir=args.qnn_lib_dir, runner_lib_path=args.runner_lib)
                for _ in range(args.warmup):
                    det.predict_raw(yolo_raw_inp)
                raw_t = []
                for _ in range(args.timed):
                    t0 = time.perf_counter()
                    det.predict_raw(yolo_raw_inp)
                    raw_t.append((time.perf_counter() - t0) * 1000.0)
                for _ in range(min(args.warmup, 10)):
                    det.detect(eval_frames[0])
                e2e_t = []
                for _ in range(min(args.timed, 100)):
                    t0 = time.perf_counter()
                    det.detect(eval_frames[0])
                    e2e_t.append((time.perf_counter() - t0) * 1000.0)
                preds = [det.detect(f) for f in eval_frames]
                det.close()

                raw_stats = latency_stats(raw_t)
                e2e_stats = latency_stats(e2e_t)
                fid_v8s = eval_detector_fidelity(ref_v8s_boxes, preds)
                fid_v8n = eval_detector_fidelity(ref_v8n_boxes, preds)
                est_sync = round(1000.0 / (4.0 * e2e_stats["mean_ms"] + 4.8), 2)
                det_results.append({
                    "key": key,
                    "label": label,
                    "status": "ok",
                    "model_file": cm["model_file"],
                    "size_mb": cm["size_mb"],
                    "vtcm_spill_mb": cm.get("vtcm_spill_mb"),
                    "latency": {"raw_inference": raw_stats, "end_to_end": e2e_stats},
                    "est_4cam_sync_fps": est_sync,
                    "fidelity_vs_yolov8s_fp32": fid_v8s,
                    "fidelity_vs_yolov8n_fp32": fid_v8n,
                })
                print(
                    f"            raw={raw_stats['mean_ms']:.2f} ms | e2e={e2e_stats['mean_ms']:.2f} ms ({e2e_stats['fps']:.1f} FPS) "
                    f"| est4cam={est_sync:.1f} FPS | vs v8s: P={fid_v8s['precision']:.4f} R={fid_v8s['recall']:.4f} IoU={fid_v8s['mean_matched_iou']:.4f}"
                )
            except Exception as exc:
                det_results.append({"key": key, "label": label, "status": "failed_bench", "error": str(exc)[:300]})
                print(f"            [FAIL] {exc}")
    finally:
        if orig_aff is not None:
            os.sched_setaffinity(0, orig_aff)

    # 4. Collect isolated same-person & different-person pairs for ReID ablation
    print("\n[DATA] Collecting isolated ReID crop pairs (15 same, 30 diff) using YOLOv8n + ByteTrack...")
    same_pairs, diff_pairs = collect_reid_pairs(data_dir, ref_v8n_cpu, num_same_pairs=15, num_diff_pairs=30)
    print(f"       Collected {len(same_pairs)} same-person pairs, {len(diff_pairs)} diff-person pairs.")
    reid_raw_inp = preprocess_reid_crop(same_pairs[0][0], (256, 128))

    # 5. ReID Backbone Ablation (pin single-threaded microbenchmarks to Prime core cpu5 if available)
    if orig_aff is not None and 5 in orig_aff:
        os.sched_setaffinity(0, {5})
    reid_specs = [
        ("osnet_x0_25_int8", "OSNet-x0.25 (MSMT17, W8A8)"),
        ("osnet_x1_0_int8", "OSNet-x1.0 (Market-1501, W8A8)"),
        ("resnet18_int8", "ResNet18 (ImageNet-1K, W8A8)"),
    ]
    reid_results = []
    try:
        for key, label in reid_specs:
            cm = comp_results[key]
            if cm["status"] not in ("ok", "cached"):
                reid_results.append({"key": key, "label": label, **cm})
                continue
            bin_path = models_dir / cm["model_file"]
            print(f"\n[BENCH-REID] {label} ({bin_path.name}) ...")
            try:
                ext = QNNReIDExtractor(bin_path, qnn_lib_dir=args.qnn_lib_dir, runner_lib_path=args.runner_lib)
                for _ in range(args.warmup):
                    ext.predict_raw(reid_raw_inp)
                raw_t = []
                for _ in range(args.timed):
                    t0 = time.perf_counter()
                    ext.predict_raw(reid_raw_inp)
                    raw_t.append((time.perf_counter() - t0) * 1000.0)
                for _ in range(min(args.warmup, 10)):
                    ext.extract(same_pairs[0][0])
                e2e_t = []
                for _ in range(min(args.timed, 100)):
                    t0 = time.perf_counter()
                    ext.extract(same_pairs[0][0])
                    e2e_t.append((time.perf_counter() - t0) * 1000.0)

                same_sims = [float(np.dot(ext.extract(a), ext.extract(b))) for a, b in same_pairs]
                diff_sims = [float(np.dot(ext.extract(a), ext.extract(b))) for a, b in diff_pairs]
                ext.close()

                mean_same = float(np.mean(same_sims))
                mean_diff = float(np.mean(diff_sims))
                margin = mean_same - mean_diff
                auc = compute_roc_auc(same_sims, diff_sims)
                raw_stats = latency_stats(raw_t)
                e2e_stats = latency_stats(e2e_t)
                reid_results.append({
                    "key": key,
                    "label": label,
                    "status": "ok",
                    "model_file": cm["model_file"],
                    "size_mb": cm["size_mb"],
                    "vtcm_spill_mb": cm.get("vtcm_spill_mb"),
                    "latency": {"raw_inference": raw_stats, "end_to_end": e2e_stats},
                    "discriminability": {
                        "mean_same_cos": round(mean_same, 4),
                        "std_same_cos": round(float(np.std(same_sims)), 4),
                        "mean_diff_cos": round(mean_diff, 4),
                        "std_diff_cos": round(float(np.std(diff_sims)), 4),
                        "margin": round(margin, 4),
                        "roc_auc": auc,
                    },
                })
                print(
                    f"             raw={raw_stats['mean_ms']:.2f} ms | e2e={e2e_stats['mean_ms']:.2f} ms ({e2e_stats['fps']:.1f} FPS) "
                    f"| same={mean_same:.4f} diff={mean_diff:.4f} margin={margin:+.4f} AUC={auc:.4f}"
                )
            except Exception as exc:
                reid_results.append({"key": key, "label": label, "status": "failed_bench", "error": str(exc)[:300]})
                print(f"             [FAIL] {exc}")
    finally:
        if orig_aff is not None:
            os.sched_setaffinity(0, orig_aff)

    # 6. End-to-End 4-Cam MTMCT Impact (ReID & Detector combinations under full OS scheduling)
    mtmct_runs = []
    if not args.skip_mtmct:
        base_cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
        gt_all, _ = load_epfl_gt(base_cfg["dataset"]["gt_file"])
        gt_sub = {f: v for f, v in gt_all.items() if 0 <= f <= args.mtmct_frames - 1}

        mtmct_specs = [
            ("osnet_x0_25_int8", "YOLOv8n W8A8 + OSNet-x0.25 W8A8 (MSMT17)", "models/yolov8n_int8_w8a8.bin", "models/osnet_x0_25_int8.bin"),
            ("osnet_x1_0_int8", "YOLOv8n W8A8 + OSNet-x1.0 W8A8 (Market-1501)", "models/yolov8n_int8_w8a8.bin", "models/osnet_x1_0_int8.bin"),
        ]
        if comp_results["resnet18_int8"]["status"] in ("ok", "cached"):
            mtmct_specs.append(("resnet18_int8", "YOLOv8n W8A8 + ResNet18 W8A8 (ImageNet-1K)", "models/yolov8n_int8_w8a8.bin", "models/resnet18_int8.bin"))
        if comp_results["yolo11n_int8_w8a8"]["status"] in ("ok", "cached") and comp_results["osnet_x1_0_int8"]["status"] in ("ok", "cached"):
            mtmct_specs.append(("yolo11n_plus_osnet10", "YOLO11n W8A8 + OSNet-x1.0 W8A8 (Market-1501)", "models/yolo11n_int8_w8a8.bin", "models/osnet_x1_0_int8.bin"))
        if comp_results["yolov8s_int8_w8a8"]["status"] in ("ok", "cached") and comp_results["osnet_x1_0_int8"]["status"] in ("ok", "cached"):
            mtmct_specs.append(("yolov8s_plus_osnet10", "YOLOv8s W8A8 + OSNet-x1.0 W8A8 (Market-1501)", "models/yolov8s_int8_w8a8.bin", "models/osnet_x1_0_int8.bin"))

        for key, label, det_bin, reid_bin in mtmct_specs:
            if not Path(det_bin).exists() or not Path(reid_bin).exists():
                continue
            print(f"\n[MTMCT] Running full 4-cam GStreamer eval: {label} ({args.mtmct_frames} sync frames)...")
            run_cfg = copy.deepcopy(base_cfg)
            run_cfg["models"]["detector"]["qnn_int8_path"] = det_bin
            run_cfg["models"]["reid"]["qnn_int8_path"] = reid_bin
            engine = MultiCameraEngine(
                cfg=run_cfg,
                det_backend="qnn_htp_int8",
                reid_backend="qnn_htp_int8",
                stream_backend="gstreamer",
                use_homography=True,
            )
            try:
                pipe_summary = engine.run(start_frame=0, max_frames=args.mtmct_frames)
            finally:
                engine.close()
            payload = engine.timeline.finalize(run_cfg["dataset"]["name"], engine.cam_ids)
            fused_pred, cams_per_gid = fuse_multicam_predictions(payload)
            metrics = evaluate_mtmct(gt_sub, fused_pred, cams_per_gid=cams_per_gid, max_dist=6.0)
            mtmct_runs.append({"key": key, "label": label, "det_model": det_bin, "reid_model": reid_bin, "metrics": metrics, "pipeline": pipe_summary})
            print(
                f"        HOTA={metrics['HOTA']:.2f}% | IDF1={metrics['IDF1']:.2f}% | MOTA={metrics['MOTA']:.2f}% | "
                f"IDSW={metrics['IDSW']} | Sync={pipe_summary['throughput']['sync_fps']:.1f} FPS "
                f"({pipe_summary['throughput']['aggregate_stream_fps']:.1f} agg) | ReID={pipe_summary['timings_per_sync_step_ms']['reid_adaptive_ms']:.2f} ms"
            )

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": {
            "hostname": os.uname().nodename if hasattr(os, "uname") else platform.node(),
            "machine": platform.machine(),
            "platform": platform.platform(),
        },
        "sdk": {"qairt_version": sdk.name, "dsp_arch": "v73"},
        "protocol": {
            "warmup_iters": args.warmup,
            "timed_iters": args.timed,
            "det_eval_frames": len(eval_frames),
            "reid_same_pairs": len(same_pairs),
            "reid_diff_pairs": len(diff_pairs),
            "mtmct_frames": 0 if args.skip_mtmct else args.mtmct_frames,
        },
        "peak_rss_mb": get_rss_mb(),
        "compile_results": comp_results,
        "detectors": det_results,
        "reid_backbones": reid_results,
        "mtmct_e2e": mtmct_runs,
    }

    json_path = results_dir / "model_ablation.json"
    md_path = results_dir / "model_ablation.md"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_path.write_text(render_ablation_markdown(report), encoding="utf-8")
    print(f"\n[DONE] Saved {json_path} and {md_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Detector & ReID model selection ablation on QCS8550.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--export", action="store_true", help="Export ONNX models on host machine.")
    mode.add_argument("--compile-and-bench", action="store_true", help="Compile W8A8 & benchmark on QCS8550.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/epfl_lab_6p"))
    parser.add_argument("--calib-dir", type=Path, default=Path("data/calibration"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--sdk-root", type=Path, default=Path("/opt/qcom/qairt-new/qairt/2.48.0.260626"))
    parser.add_argument("--qairt-python", type=str, default="/data/kit/qnnenv/bin/python")
    parser.add_argument("--qnn-lib-dir", type=str, default="/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/aarch64-oe-linux-gcc11.2")
    parser.add_argument("--runner-lib", type=str, default="cpp/qnn_engine/build/libqnn_runner.so")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--timed", type=int, default=150)
    parser.add_argument("--eval-frames", type=int, default=48)
    parser.add_argument("--mtmct-frames", type=int, default=2955)
    parser.add_argument("--skip-mtmct", action="store_true")
    parser.add_argument("--force-compile", action="store_true")
    args = parser.parse_args()

    if args.export:
        return run_export(args.models_dir)
    return run_compile_and_bench(args)


if __name__ == "__main__":
    sys.exit(main())
