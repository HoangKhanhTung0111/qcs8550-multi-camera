"""Export YOLOv8n and pretrained OSNet-x0.25 to static ONNX, build indoor calibration data, and sanity check."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.osnet import osnet_x0_25

OSNET_WEIGHTS_URL = (
    "https://huggingface.co/paulosantiago/osnet_x0_25_msmt17/resolve/main/osnet_x0_25_msmt17.pt"
)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


def letterbox(img: np.ndarray, new_shape: Tuple[int, int] = (640, 640)) -> Tuple[np.ndarray, float, float, float]:
    h, w = img.shape[:2]
    new_h, new_w = new_shape
    scale = min(new_w / w, new_h / h)
    resized_w = int(round(w * scale))
    resized_h = int(round(h * scale))
    resized = cv2.resize(img, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    pad_w = new_w - resized_w
    pad_h = new_h - resized_h
    left = pad_w // 2
    top = pad_h // 2
    padded = cv2.copyMakeBorder(
        resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(114, 114, 114)
    )
    return padded, scale, float(left), float(top)


def preprocess_yolo(bgr: np.ndarray, size: Tuple[int, int] = (640, 640)) -> Tuple[np.ndarray, float, float, float]:
    lb, scale, pad_x, pad_y = letterbox(bgr, size)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return chw[None, ...], scale, pad_x, pad_y


def postprocess_yolo_persons(
    output: np.ndarray,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_hw: Tuple[int, int],
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
) -> List[Tuple[float, float, float, float, float]]:
    preds = np.squeeze(output, axis=0)
    if preds.shape[0] == 84:
        preds = preds.T  # (8400, 84)
    person_scores = preds[:, 4]  # COCO class 0 = person
    mask = person_scores >= conf_thresh
    if not np.any(mask):
        return []
    boxes_cxcywh = preds[mask, :4]
    scores = person_scores[mask]

    orig_h, orig_w = orig_hw
    xywh_list = []
    score_list = []
    for (cx, cy, bw, bh), sc in zip(boxes_cxcywh, scores):
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale
        x1 = max(0.0, min(float(orig_w - 1), float(x1)))
        y1 = max(0.0, min(float(orig_h - 1), float(y1)))
        x2 = max(0.0, min(float(orig_w - 1), float(x2)))
        y2 = max(0.0, min(float(orig_h - 1), float(y2)))
        if x2 - x1 > 1.0 and y2 - y1 > 1.0:
            xywh_list.append([x1, y1, x2 - x1, y2 - y1])
            score_list.append(float(sc))

    if not xywh_list:
        return []
    indices = cv2.dnn.NMSBoxes(xywh_list, score_list, conf_thresh, iou_thresh)
    results = []
    if len(indices) > 0:
        for idx in np.array(indices).flatten():
            x, y, w, h = xywh_list[int(idx)]
            results.append((x, y, x + w, y + h, score_list[int(idx)]))
    results.sort(key=lambda b: b[4], reverse=True)
    return results


def preprocess_reid_crop(bgr_crop: np.ndarray, size: Tuple[int, int] = (256, 128)) -> np.ndarray:
    h, w = size
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    chw = np.transpose(resized, (2, 0, 1)).astype(np.float32) / 255.0
    norm = (chw[None, ...] - IMAGENET_MEAN) / IMAGENET_STD
    return norm.astype(np.float32)


def download_weights(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 100_000:
        print(f"[SKIP] {dst} already exists ({dst.stat().st_size / 1e6:.2f} MB)")
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    print(f"[DOWN] {dst.name} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = resp.read()
    dst.write_bytes(data)
    print(f"[OK]   {dst} ({len(data) / 1e6:.2f} MB)")


def export_yolov8n(models_dir: Path) -> Path:
    from ultralytics import YOLO

    pt_path = models_dir / "yolov8n.pt"
    onnx_out = models_dir / "yolov8n_640.onnx"
    if not pt_path.exists():
        yolo = YOLO("yolov8n.pt")
        src_pt = Path("yolov8n.pt")
        if src_pt.exists() and src_pt.resolve() != pt_path.resolve():
            src_pt.replace(pt_path)
    yolo = YOLO(str(pt_path))
    exported = Path(
        yolo.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False)
    )
    if exported.resolve() != onnx_out.resolve():
        exported.replace(onnx_out)

    model = onnx.load(str(onnx_out))
    onnx.checker.check_model(model)
    sess = ort.InferenceSession(str(onnx_out), providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
    out = sess.run(None, {sess.get_inputs()[0].name: dummy})[0]
    print(f"[OK] Exported {onnx_out} | output shape={out.shape}")
    if tuple(out.shape) != (1, 84, 8400):
        raise RuntimeError(f"Unexpected YOLOv8n output shape: {out.shape}")
    export_yolov8n_split_head(onnx_out, models_dir / "yolov8n_640_split.onnx")
    return onnx_out


def export_yolov8n_split_head(base_onnx: Path, out_onnx: Path) -> Path:
    """Remove final Concat(boxes, scores) so W8A8 quantization gets independent scales for [0..640] boxes and [0..1] scores."""
    from onnx import TensorProto, helper

    model = onnx.load(str(base_onnx))
    graph = model.graph

    # Find final Concat node producing 'output0'
    concat_idx = -1
    for i, node in enumerate(graph.node):
        if node.op_type == "Concat" and "output0" in node.output:
            concat_idx = i
            break
    if concat_idx < 0:
        raise RuntimeError("Could not find final Concat node producing 'output0'.")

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

    # Numerical equivalence check vs original single-output ONNX
    dummy = np.random.default_rng(42).random((1, 3, 640, 640), dtype=np.float32)
    sess_orig = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"])
    ref_out = sess_orig.run(None, {sess_orig.get_inputs()[0].name: dummy})[0]
    sess_split = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    outs = sess_split.run(None, {sess_split.get_inputs()[0].name: dummy})
    rejoined = np.concatenate([outs[0], outs[1]], axis=1)
    max_diff = float(np.max(np.abs(ref_out - rejoined)))
    print(f"[OK] Exported split-head {out_onnx} | shapes={[o.shape for o in outs]} | max_diff={max_diff:.2e}")
    if max_diff > 1e-5:
        raise RuntimeError(f"Split-head equivalence check failed: max_diff={max_diff}")
    return out_onnx


def export_osnet(models_dir: Path) -> Path:
    weights_path = models_dir / "osnet_x0_25_msmt17.pt"
    download_weights(OSNET_WEIGHTS_URL, weights_path)

    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    cleaned = {k.replace("module.", ""): v for k, v in ckpt.items()}

    model = osnet_x0_25(num_classes=1041, l2_normalize_output=True)
    backbone_state = {k: v for k, v in cleaned.items() if not k.startswith("classifier.")}
    missing, unexpected = model.load_state_dict(backbone_state, strict=False)
    missing_backbone = [k for k in missing if not k.startswith("classifier.")]
    print(
        f"[INFO] Loaded OSNet-x0.25 MSMT17 weights | matched={len(backbone_state)} "
        f"| missing_backbone={len(missing_backbone)} | unexpected={len(unexpected)}"
    )
    if missing_backbone or unexpected:
        raise RuntimeError(
            f"OSNet weight mismatch! missing={missing_backbone[:5]} unexpected={unexpected[:5]}"
        )

    model.eval()
    onnx_out = models_dir / "osnet_x0_25_256x128.onnx"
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
    print(f"[OK] Exported {onnx_out} | output shape={out.shape}")
    if tuple(out.shape) != (1, 512):
        raise RuntimeError(f"Unexpected OSNet output shape: {out.shape}")
    return onnx_out


def build_calibration_and_verify(
    data_dir: Path, calib_dir: Path, yolo_onnx: Path, reid_onnx: Path, num_yolo_samples: int = 80, max_reid_samples: int = 128
) -> None:
    calib_dir.mkdir(parents=True, exist_ok=True)
    yolo_sess = ort.InferenceSession(str(yolo_onnx), providers=["CPUExecutionProvider"])
    yolo_in = yolo_sess.get_inputs()[0].name
    reid_sess = ort.InferenceSession(str(reid_onnx), providers=["CPUExecutionProvider"])
    reid_in = reid_sess.get_inputs()[0].name

    yolo_samples: List[np.ndarray] = []
    reid_samples: List[np.ndarray] = []

    per_cam = max(1, num_yolo_samples // 4)
    for cam_idx in range(4):
        video_path = data_dir / f"6p-c{cam_idx}.avi"
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open {video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.linspace(150, max(200, total - 150), per_cam, dtype=int)
        for fi in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            inp, scale, pad_x, pad_y = preprocess_yolo(frame)
            yolo_samples.append(inp[0])

            if len(reid_samples) < max_reid_samples:
                out = yolo_sess.run(None, {yolo_in: inp})[0]
                boxes = postprocess_yolo_persons(out, scale, pad_x, pad_y, frame.shape[:2], conf_thresh=0.35)
                for x1, y1, x2, y2, _ in boxes:
                    if len(reid_samples) >= max_reid_samples:
                        break
                    if (y2 - y1) >= 48 and (x2 - x1) >= 20:
                        crop = frame[int(y1) : int(y2), int(x1) : int(x2)]
                        if crop.size > 0:
                            reid_samples.append(preprocess_reid_crop(crop)[0])
        cap.release()

    yolo_arr = np.stack(yolo_samples, axis=0).astype(np.float32)
    reid_arr = np.stack(reid_samples, axis=0).astype(np.float32)
    np.save(calib_dir / "yolo_calib.npy", yolo_arr)
    np.save(calib_dir / "reid_calib.npy", reid_arr)
    print(f"[OK] Saved calibration arrays: yolo={yolo_arr.shape}, reid={reid_arr.shape}")

    # Sanity verification on real indoor sequence frames (mid-sequence where multiple people appear)
    cap = cv2.VideoCapture(str(data_dir / "6p-c0.avi"))
    best_frame_a = None
    best_boxes_a = []
    best_idx = 0
    for fi in range(600, 2200, 50):
        cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
        ok, f = cap.read()
        if not ok:
            continue
        inp, sc, px, py = preprocess_yolo(f)
        out = yolo_sess.run(None, {yolo_in: inp})[0]
        boxes = postprocess_yolo_persons(out, sc, px, py, f.shape[:2], conf_thresh=0.35)
        if len(boxes) >= 2:
            best_frame_a = f
            best_boxes_a = boxes
            best_idx = fi
            break

    if best_frame_a is None or len(best_boxes_a) < 2:
        cap.release()
        raise RuntimeError("YOLOv8n sanity check failed: could not find frame with >= 2 detected persons.")

    # Next frame (+2 frames later) for same-person matching check
    cap.set(cv2.CAP_PROP_POS_FRAMES, best_idx + 2)
    ok, frame_b = cap.read()
    cap.release()
    inp_b, sc_b, px_b, py_b = preprocess_yolo(frame_b)
    out_b = yolo_sess.run(None, {yolo_in: inp_b})[0]
    boxes_b = postprocess_yolo_persons(out_b, sc_b, px_b, py_b, frame_b.shape[:2], conf_thresh=0.35)

    def iou(a, b) -> float:
        x1 = max(a[0], b[0])
        y1 = max(a[1], b[1])
        x2 = min(a[2], b[2])
        y2 = min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        aa = (a[2] - a[0]) * (a[3] - a[1])
        ab = (b[2] - b[0]) * (b[3] - b[1])
        return inter / max(aa + ab - inter, 1e-6)

    def embed(frame, box) -> np.ndarray:
        x1, y1, x2, y2, _ = box
        crop = frame[int(y1) : int(y2), int(x1) : int(x2)]
        emb = reid_sess.run(None, {reid_in: preprocess_reid_crop(crop)})[0][0]
        return emb / max(float(np.linalg.norm(emb)), 1e-8)

    # Pick two well-separated people in frame_a
    box_p1 = best_boxes_a[0]
    box_p2 = max(best_boxes_a[1:], key=lambda b: 1.0 - iou(box_p1, b))
    best_match_p1 = max(boxes_b, key=lambda b: iou(box_p1, b))
    match_iou = iou(box_p1, best_match_p1)

    e_p1_a = embed(best_frame_a, box_p1)
    e_p1_b = embed(frame_b, best_match_p1)
    e_p2_a = embed(best_frame_a, box_p2)

    same_sim = float(np.dot(e_p1_a, e_p1_b))
    diff_sim = float(np.dot(e_p1_a, e_p2_a))
    margin = same_sim - diff_sim

    print(
        f"[SANITY] Frame {best_idx} on 6p-c0.avi: YOLOv8n detected {len(best_boxes_a)} persons "
        f"(top conf={box_p1[4]:.3f}, second conf={box_p2[4]:.3f})"
    )
    print(
        f"[SANITY] OSNet-x0.25 cosine sim | SAME person (t vs t+2, IoU={match_iou:.2f}): {same_sim:.4f} "
        f"| DIFF person: {diff_sim:.4f} | margin: {margin:+.4f}"
    )
    if margin <= 0.05:
        raise RuntimeError(
            f"OSNet sanity check failed: same-person ({same_sim:.4f}) not clearly above diff-person ({diff_sim:.4f})."
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="Export YOLOv8n and OSNet-x0.25 to ONNX and prepare calibration.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/epfl_lab_6p"))
    parser.add_argument("--calib-dir", type=Path, default=Path("data/calibration"))
    args = parser.parse_args()

    args.models_dir.mkdir(parents=True, exist_ok=True)
    yolo_onnx = export_yolov8n(args.models_dir)
    reid_onnx = export_osnet(args.models_dir)
    build_calibration_and_verify(args.data_dir, args.calib_dir, yolo_onnx, reid_onnx)
    return 0


if __name__ == "__main__":
    sys.exit(main())
