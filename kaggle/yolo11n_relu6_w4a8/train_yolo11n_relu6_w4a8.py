"""Kaggle GPU distillation & W4A8 QAT pipeline: YOLO11n (SiLU -> HTP-fusable ReLU).

Motivation (measured on Qualcomm QCS8550 HTP v73 via qnn-profile-viewer):
  - In stock YOLO11n W8A8, Conv/DWConv uses only 19.4% of HTP cycles while unfused
    SiLU (Sigmoid + Mul) activations consume 37.5% on HVX.
  - In OSNet-x1.0 W8A8, fused ReLU costs only 0.3% of HTP cycles.
  - QAIRT 2.48 emits WARNING_OP_VERSION_NOT_SUPPORTED for ReLU6 (Clip v13), whereas
    plain nn.ReLU fuses cleanly into HTP Conv2d.

Pipeline (runs self-contained on Kaggle T4/P100 GPU):
  1. Download COCO val2017 (5,000 real images, disjoint from EPFL & Wildtrack);
     4,800 train / 200 val split (fallback to coco128 if download fails).
  2. Stage 1 — Multi-Scale SiLU -> ReLU Distillation (15 epochs, AMP fp16):
     frozen FP32 YOLO11n (SiLU) teacher -> YOLO11n (ReLU) student.
     Exports static FP32 ONNX + Split-Head ONNX [boxes(1,4,8400), scores(1,80,8400)].
  3. Stage 2 — Fused Conv+BN W4A8 STE QAT (5 epochs):
     per-channel symmetric INT4 weights [-7..+7] + per-tensor asymmetric INT8
     activations on all trainable Conv2d (leaving frozen dfl.conv untouched).
     Snaps weights onto the exact INT4 grid and exports
     yolo11n_relu_w4a8_qat_640_split.onnx.
  4. Saves /kaggle/working/kaggle_train_summary.json.
"""

from __future__ import annotations

import copy
import json
import os
import random
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple


def ensure_deps() -> None:
    for pkg, spec in (("ultralytics", "ultralytics>=8.4.0"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime"), ("onnxscript", "onnxscript")):
        need = False
        try:
            mod = __import__(pkg)
            if pkg == "ultralytics":
                ver = tuple(int(x) for x in mod.__version__.split(".")[:2])
                if ver < (8, 4):
                    need = True
        except Exception:
            need = True
        if need:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", spec])


def seed_everything(seed: int = 42) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def replace_silu_with_relu(module) -> int:
    """Recursively replace every nn.SiLU attribute with a fresh nn.ReLU(inplace=True)."""
    import torch.nn as nn

    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SiLU):
            setattr(module, name, nn.ReLU(inplace=True))
            replaced += 1
        else:
            replaced += replace_silu_with_relu(child)
    return replaced


def count_silu_attrs(module) -> int:
    import torch.nn as nn

    total = 0
    for _, child in module.named_children():
        if isinstance(child, nn.SiLU):
            total += 1
        else:
            total += count_silu_attrs(child)
    return total


def download_coco_val2017(data_root: Path) -> List[Path]:
    """Download & extract COCO val2017 (5,000 images, ~800 MB). Fallback to coco128 if unavailable."""
    img_dir = data_root / "val2017"
    if img_dir.is_dir():
        imgs = sorted(img_dir.glob("*.jpg"))
        if len(imgs) >= 4000:
            print(f"[DATA] Reusing existing {len(imgs)} COCO val2017 images in {img_dir}")
            return imgs

    data_root.mkdir(parents=True, exist_ok=True)
    zip_path = data_root / "val2017.zip"
    url = "http://images.cocodataset.org/zips/val2017.zip"
    try:
        print(f"[DATA] Downloading {url} ...")
        t0 = time.time()
        urllib.request.urlretrieve(url, str(zip_path))
        print(f"[DATA] Downloaded {zip_path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s. Extracting...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_root)
        zip_path.unlink(missing_ok=True)
        imgs = sorted(img_dir.glob("*.jpg"))
        if len(imgs) >= 4000:
            print(f"[DATA] Ready: {len(imgs)} COCO val2017 images.")
            return imgs
    except Exception as exc:
        print(f"[DATA][WARN] COCO val2017 download failed ({exc}); falling back to coco128.")

    # Fallback: Ultralytics coco128
    from ultralytics.utils.downloads import download

    download("https://ultralytics.com/assets/coco128.zip", dir=data_root)
    imgs = sorted((data_root / "coco128" / "images" / "train2017").glob("*.jpg"))
    if not imgs:
        raise RuntimeError("No training images found in either val2017 or coco128.")
    print(f"[DATA] Fallback ready: {len(imgs)} coco128 images.")
    return imgs


def letterbox_rgb(img_bgr, imgsz: int = 640):
    import cv2
    import numpy as np

    h, w = img_bgr.shape[:2]
    scale = min(imgsz / h, imgsz / w)
    nh, nw = int(round(h * scale)), int(round(w * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), 114, dtype=np.uint8)
    top = (imgsz - nh) // 2
    left = (imgsz - nw) // 2
    canvas[top : top + nh, left : left + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return rgb


def make_dataset(img_paths: List[Path], imgsz: int = 640, augment: bool = False):
    import cv2
    import numpy as np
    import torch
    from torch.utils.data import Dataset

    class ImageOnlyDataset(Dataset):
        def __init__(self, paths: List[Path], size: int, aug: bool):
            self.paths = paths
            self.size = size
            self.aug = aug

        def __len__(self) -> int:
            return len(self.paths)

        def __getitem__(self, idx: int):
            img = cv2.imread(str(self.paths[idx]))
            if img is None:
                img = np.full((self.size, self.size, 3), 114, dtype=np.uint8)
            rgb = letterbox_rgb(img, self.size)
            if self.aug and random.random() < 0.5:
                rgb = np.ascontiguousarray(rgb[:, ::-1, :])
            arr = rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0)
            return torch.from_numpy(arr)

    return ImageOnlyDataset(img_paths, imgsz, augment)


def extract_raw_outputs(out):
    """Handle Ultralytics 8.4 dict outputs, eval tuple(decoded, dict), and legacy list[Tensor]."""
    import torch

    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], dict):
        d = out[1]
        return d["boxes"], d["scores"], d["feats"]
    if isinstance(out, dict) and "boxes" in out and "scores" in out:
        return out["boxes"], out["scores"], out.get("feats", [])
    if isinstance(out, tuple) and len(out) == 2 and isinstance(out[1], list):
        feats = out[1]
    elif isinstance(out, list):
        feats = out
    else:
        raise RuntimeError(f"Unsupported YOLO output structure: {type(out)}")

    # Legacy Ultralytics list of 3 feature maps: [B, reg_max*4 + nc, H, W]
    boxes_list, scores_list = [], []
    for f in feats:
        b, c, h, w = f.shape
        flat = f.view(b, c, h * w)
        boxes_list.append(flat[:, :64, :])
        scores_list.append(flat[:, 64:, :])
    return torch.cat(boxes_list, dim=2), torch.cat(scores_list, dim=2), feats


def decode_person_nms(boxes_xywh, scores_all, conf_thr: float = 0.25, iou_thr: float = 0.45):
    """Single-image person-class (cls=0) NMS from decoded [4, 8400] (cx,cy,w,h) and [80, 8400] probs."""
    import numpy as np
    import torch
    import torchvision

    p_scores = scores_all[0]
    mask = p_scores >= conf_thr
    if not bool(mask.any()):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    b = boxes_xywh[:, mask].T  # (N, 4) cx, cy, w, h
    s = p_scores[mask]
    x1 = b[:, 0] - b[:, 2] * 0.5
    y1 = b[:, 1] - b[:, 3] * 0.5
    x2 = b[:, 0] + b[:, 2] * 0.5
    y2 = b[:, 1] + b[:, 3] * 0.5
    xyxy = torch.stack([x1, y1, x2, y2], dim=1)
    keep = torchvision.ops.nms(xyxy, s, iou_thr)[:100]
    return xyxy[keep].detach().cpu().numpy().astype(np.float32), s[keep].detach().cpu().numpy().astype(np.float32)


def box_iou_matrix(a, b):
    import numpy as np

    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0:1].T, b[:, 1:2].T, b[:, 2:3].T, b[:, 3:4].T
    ix1, iy1 = np.maximum(ax1, bx1), np.maximum(ay1, by1)
    ix2, iy2 = np.minimum(ax2, bx2), np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return inter / np.maximum(area_a + area_b - inter, 1e-6)


def eval_against_teacher(teacher, student, val_loader, device) -> Dict[str, float]:
    """Compare Student person detections (class 0) and logits against frozen FP32 Teacher."""
    import numpy as np
    import torch
    import torch.nn.functional as F

    teacher.eval()
    student.eval()

    tp = fp = fn = 0
    matched_ious: List[float] = []
    matched_maes: List[float] = []
    cos_vals: List[float] = []
    person_logit_maes: List[float] = []

    with torch.no_grad():
        for imgs in val_loader:
            imgs = imgs.to(device, non_blocking=True)
            t_out = teacher(imgs)
            s_out = student(imgs)
            t_raw_boxes, t_raw_scores, _ = extract_raw_outputs(t_out)
            s_raw_boxes, s_raw_scores, _ = extract_raw_outputs(s_out)

            # Person-class logit cosine similarity (per image across all 8400 anchors)
            tp_log = t_raw_scores[:, 0, :].float()
            sp_log = s_raw_scores[:, 0, :].float()
            cos = F.cosine_similarity(tp_log, sp_log, dim=1)
            cos_vals.extend(cos.cpu().tolist())
            person_logit_maes.append(float(torch.mean(torch.abs(tp_log - sp_log)).item()))

            # Decode via teacher/student eval tuple first element when available
            t_dec = t_out[0] if isinstance(t_out, tuple) else None
            s_dec = s_out[0] if isinstance(s_out, tuple) else None
            if t_dec is None or s_dec is None:
                continue

            for i in range(imgs.shape[0]):
                tb, _ = decode_person_nms(t_dec[i, :4], t_dec[i, 4:])
                sb, _ = decode_person_nms(s_dec[i, :4], s_dec[i, 4:])
                if len(tb) == 0 and len(sb) == 0:
                    continue
                if len(tb) == 0:
                    fp += len(sb)
                    continue
                if len(sb) == 0:
                    fn += len(tb)
                    continue
                ious = box_iou_matrix(tb, sb)
                used_s = set()
                for ti in range(len(tb)):
                    order = np.argsort(-ious[ti])
                    matched = False
                    for si in order:
                        if int(si) in used_s:
                            continue
                        if ious[ti, si] >= 0.50:
                            used_s.add(int(si))
                            matched = True
                            tp += 1
                            matched_ious.append(float(ious[ti, si]))
                            matched_maes.append(float(np.mean(np.abs(tb[ti] - sb[si]))))
                            break
                    if not matched:
                        fn += 1
                fp += len(sb) - len(used_s)

    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2.0 * prec * rec / max(prec + rec, 1e-9)
    return {
        "person_precision": round(prec, 4),
        "person_recall": round(rec, 4),
        "person_f1": round(f1, 4),
        "mean_iou": round(float(np.mean(matched_ious)) if matched_ious else 0.0, 4),
        "box_mae_px": round(float(np.mean(matched_maes)) if matched_maes else 999.0, 3),
        "person_logit_cos": round(float(np.mean(cos_vals)) if cos_vals else 0.0, 4),
        "person_logit_mae": round(float(np.mean(person_logit_maes)) if person_logit_maes else 999.0, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def distillation_loss(s_out, t_out):
    """Foreground-weighted DFL box SmoothL1 + dark-knowledge BCE + multi-scale feature MSE."""
    import torch
    import torch.nn.functional as F

    s_boxes, s_scores, s_feats = extract_raw_outputs(s_out)
    t_boxes, t_scores, t_feats = extract_raw_outputs(t_out)

    s_boxes = s_boxes.float()
    s_scores = s_scores.float()
    t_boxes = t_boxes.float()
    t_scores = t_scores.float()

    t_prob = torch.sigmoid(t_scores)
    fg_w = 1.0 + 15.0 * t_prob.amax(dim=1, keepdim=True)  # (B, 1, 8400)

    l_box = (F.smooth_l1_loss(s_boxes, t_boxes, beta=0.5, reduction="none") * fg_w).mean()
    l_cls = 25.0 * (F.binary_cross_entropy_with_logits(s_scores, t_prob, reduction="none") * fg_w).mean()

    l_feat = s_boxes.new_tensor(0.0)
    if s_feats and t_feats and len(s_feats) == len(t_feats):
        l_feat = 0.1 * sum(
            F.mse_loss(sf.float(), tf.float()) for sf, tf in zip(s_feats, t_feats)
        ) / len(s_feats)

    total = l_box + l_cls + l_feat
    return total, l_box.detach(), l_cls.detach(), l_feat.detach()


def make_split_head_export_wrapper(fused_model):
    """Wrap fused YOLO11n DetectionModel to output split (boxes[1,4,8400], scores[1,80,8400])."""
    import torch
    import torch.nn as nn

    class SplitHeadYOLO11(nn.Module):
        def __init__(self, det_model):
            super().__init__()
            self.det_model = det_model
            self.head = det_model.model[-1]
            self.head.export = True

        def forward(self, x):
            y = []
            for m in self.det_model.model[:-1]:
                if m.f != -1:
                    x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
                x = m(x)
                y.append(x if m.i in self.det_model.save else None)
            inputs = [y[j] for j in self.head.f]
            preds = self.head.forward_head(inputs, **self.head.one2many) if hasattr(self.head, "one2many") else self.head.forward_head(inputs)
            if isinstance(preds, dict):
                dbox = self.head._get_decode_boxes(preds)
                scores = preds["scores"].sigmoid()
                return dbox, scores
            raise RuntimeError(f"Unexpected forward_head output: {type(preds)}")

    return SplitHeadYOLO11(fused_model)


def export_split_onnx_direct(fused_model, out_onnx: Path, imgsz: int = 640) -> None:
    """Export fused DetectionModel directly to static split-head ONNX and verify shapes + equivalence."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    m = copy.deepcopy(fused_model).eval().cpu()
    # Unwrap any QAT Conv2d back to plain Conv2d if present
    unwrap_qat_convs(m)

    wrapper = make_split_head_export_wrapper(m).eval()
    dummy = torch.rand(1, 3, imgsz, imgsz, dtype=torch.float32)

    with torch.no_grad():
        ref_b, ref_s = wrapper(dummy)

    torch.onnx.export(
        wrapper,
        dummy,
        str(out_onnx),
        opset_version=17,
        input_names=["images"],
        output_names=["boxes", "scores"],
        do_constant_folding=True,
        dynamic_axes=None,
    )
    onnx_model = onnx.load(str(out_onnx))
    onnx.checker.check_model(onnx_model)
    n_sigmoid = sum(1 for n in onnx_model.graph.node if n.op_type == "Sigmoid")
    n_relu = sum(1 for n in onnx_model.graph.node if n.op_type == "Relu")
    n_clip = sum(1 for n in onnx_model.graph.node if n.op_type == "Clip")

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"images": dummy.numpy()})
    max_diff_b = float(np.max(np.abs(ref_b.numpy() - outs[0])))
    max_diff_s = float(np.max(np.abs(ref_s.numpy() - outs[1])))
    print(
        f"[ONNX] {out_onnx.name} ({out_onnx.stat().st_size / 1e6:.2f} MB) | "
        f"shapes={[o.shape for o in outs]} | diff=({max_diff_b:.2e}, {max_diff_s:.2e}) | "
        f"Relu={n_relu} Sigmoid={n_sigmoid} Clip={n_clip}"
    )
    if outs[0].shape != (1, 4, 8400) or outs[1].shape != (1, 80, 8400):
        raise RuntimeError(f"Unexpected split-head shapes: {[o.shape for o in outs]}")
    if max_diff_b > 1e-3 or max_diff_s > 1e-4:
        raise RuntimeError(f"ONNX numerical mismatch: boxes={max_diff_b}, scores={max_diff_s}")


# ---------------------------------------------------------------------------
# Stage 2: W4A8 STE QAT (per-channel symmetric INT4 weights, INT8 acts)
# ---------------------------------------------------------------------------

def _make_fake_quant_conv_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FakeQuantConv2dW4A8(nn.Module):
        """STE fake-quantized Conv2d matching QNN HTP W4A8 (symmetric per-channel INT4 [-7..+7], asymmetric INT8 act)."""

        def __init__(self, conv: nn.Conv2d, quant_act: bool = True):
            super().__init__()
            self.conv = conv
            self.quant_act = quant_act
            self.register_buffer("act_min", torch.tensor(0.0))
            self.register_buffer("act_max", torch.tensor(1.0))
            self.register_buffer("initialized", torch.tensor(False))

        def _fake_quant_w4_pc(self, w: torch.Tensor) -> torch.Tensor:
            w_flat = w.detach().reshape(w.shape[0], -1)
            max_abs = w_flat.abs().amax(dim=1).clamp(min=1e-8)
            scale = (max_abs / 7.0).view(-1, 1, 1, 1)
            q = torch.clamp(torch.round(w / scale), -7.0, 7.0)
            wq = q * scale
            return w + (wq - w).detach()

        def _fake_quant_a8(self, x: torch.Tensor) -> torch.Tensor:
            if not self.quant_act:
                return x
            if self.training:
                xmin = x.detach().amin()
                xmax = x.detach().amax()
                if not bool(self.initialized.item()):
                    self.act_min.copy_(xmin)
                    self.act_max.copy_(xmax)
                    self.initialized.fill_(True)
                else:
                    self.act_min.mul_(0.95).add_(xmin * 0.05)
                    self.act_max.mul_(0.95).add_(xmax * 0.05)
            lo = self.act_min
            hi = torch.maximum(self.act_max, lo + 1e-6)
            scale = (hi - lo) / 255.0
            zp = torch.round(-lo / scale).clamp(0.0, 255.0)
            q = torch.clamp(torch.round(x / scale + zp), 0.0, 255.0)
            xq = (q - zp) * scale
            return x + (xq - x).detach()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            xq = self._fake_quant_a8(x)
            wq = self._fake_quant_w4_pc(self.conv.weight)
            return F.conv2d(
                xq, wq, self.conv.bias,
                stride=self.conv.stride, padding=self.conv.padding,
                dilation=self.conv.dilation, groups=self.conv.groups,
            )

        def snap_to_int4_conv(self) -> nn.Conv2d:
            """Return plain nn.Conv2d with weights snapped exactly onto the symmetric INT4 [-7..+7] grid."""
            with torch.no_grad():
                w = self.conv.weight.data
                w_flat = w.reshape(w.shape[0], -1)
                max_abs = w_flat.abs().amax(dim=1).clamp(min=1e-8)
                scale = (max_abs / 7.0).view(-1, 1, 1, 1)
                wq = torch.clamp(torch.round(w / scale), -7.0, 7.0) * scale
                self.conv.weight.data.copy_(wq)
            return self.conv

    return FakeQuantConv2dW4A8


def wrap_convs_for_w4a8_qat(module, prefix: str = "") -> int:
    """Wrap every trainable nn.Conv2d (excluding frozen dfl.conv) with FakeQuantConv2dW4A8."""
    import torch.nn as nn

    FakeQuantConv2dW4A8 = _make_fake_quant_conv_class()
    count = 0
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Conv2d):
            if "dfl.conv" in full:
                continue
            setattr(module, name, FakeQuantConv2dW4A8(child, quant_act=True))
            count += 1
        else:
            count += wrap_convs_for_w4a8_qat(child, full)
    return count


def unwrap_qat_convs(module) -> int:
    """Replace FakeQuantConv2dW4A8 wrappers with their INT4-snapped plain nn.Conv2d."""
    count = 0
    for name, child in list(module.named_children()):
        if hasattr(child, "snap_to_int4_conv"):
            setattr(module, name, child.snap_to_int4_conv())
            count += 1
        else:
            count += unwrap_qat_convs(child)
    return count


def fuse_yolo_check(model, device) -> float:
    """Fuse Conv+BN in-place on CPU FP32 and return mean abs diff against pre-fused model."""
    import torch

    orig_dev = next(model.parameters()).device
    model.cpu().eval()
    dummy = torch.rand(1, 3, 640, 640, dtype=torch.float32)
    with torch.no_grad():
        ref = model(dummy)
        ref_dec = ref[0] if isinstance(ref, tuple) else ref["boxes"]
    model.fuse()
    model.eval()
    with torch.no_grad():
        out = model(dummy)
        out_dec = out[0] if isinstance(out, tuple) else out["boxes"]
    model.to(orig_dev)
    return float((ref_dec - out_dec).abs().mean().item())


def main() -> int:
    ensure_deps()
    import torch
    from torch.utils.data import DataLoader
    from ultralytics import YOLO

    seed_everything(42)
    t_start = time.time()

    out_dir = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    data_root = Path(os.environ.get("DATA_ROOT", "/kaggle/working/coco_data"))

    stage1_epochs = int(os.environ.get("STAGE1_EPOCHS", "15"))
    stage2_epochs = int(os.environ.get("STAGE2_EPOCHS", "5"))
    batch_size = int(os.environ.get("YOLO_BATCH", "32"))
    imgsz = 640

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[ENV] device={device} ({gpu_name}) | stage1_epochs={stage1_epochs} | stage2_epochs={stage2_epochs} | batch={batch_size}")

    # 1. Dataset (5,000 real COCO val2017 images -> 4,800 train / 200 val)
    all_imgs = download_coco_val2017(data_root)
    rng = random.Random(42)
    rng.shuffle(all_imgs)
    n_val = min(200, max(16, len(all_imgs) // 10))
    val_imgs = all_imgs[:n_val]
    train_imgs = all_imgs[n_val:]
    print(f"[DATA] Split: {len(train_imgs)} train / {len(val_imgs)} val (disjoint from EPFL & Wildtrack)")

    train_ds = make_dataset(train_imgs, imgsz=imgsz, augment=True)
    val_ds = make_dataset(val_imgs, imgsz=imgsz, augment=False)
    default_nw = "0" if os.name == "nt" else ("4" if os.cpu_count() and os.cpu_count() >= 4 else "2")
    num_workers = int(os.environ.get("NUM_WORKERS", default_nw))
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=min(num_workers, 2), pin_memory=True)

    # 2. Load frozen Teacher (FP32 YOLO11n SiLU) and build Student (ReLU)
    teacher = YOLO("yolo11n.pt").model.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = copy.deepcopy(YOLO("yolo11n.pt").model).to(device)
    for pname, p in student.named_parameters():
        p.requires_grad_("dfl.conv" not in pname)
    n_train_s1 = sum(p.numel() for p in student.parameters() if p.requires_grad)
    n_replaced = replace_silu_with_relu(student)
    n_rem = count_silu_attrs(student)
    print(f"[ARCH] Replaced {n_replaced} nn.SiLU attrs -> nn.ReLU(inplace=True) | remaining SiLU={n_rem} | trainable={n_train_s1:,}")
    if n_rem != 0:
        raise RuntimeError(f"Expected 0 remaining nn.SiLU, found {n_rem}")

    # Baseline zero-shot or resumed checkpoint metrics before Stage 1
    resume_sd = os.environ.get("RESUME_STAGE1_SD", "").strip()
    if resume_sd and Path(resume_sd).exists():
        student.load_state_dict(torch.load(resume_sd, map_location=device))
        pre_distill = eval_against_teacher(teacher, student, val_loader, device)
        print(f"[STAGE 0] Resumed {resume_sd}: {pre_distill}", flush=True)
        best_score = pre_distill["person_f1"] * 0.7 + pre_distill["mean_iou"] * 0.3
        best_state = copy.deepcopy(student.state_dict())
        best_metrics = pre_distill
    else:
        pre_distill = eval_against_teacher(teacher, student, val_loader, device)
        print(f"[STAGE 0] Zero-shot SiLU->ReLU (before distill): {pre_distill}", flush=True)
        best_score = -1.0
        best_state = None
        best_metrics = None

    # ------------------------------------------------------------------
    # Stage 1: Multi-Scale SiLU -> ReLU Distillation
    # ------------------------------------------------------------------
    s1_lr = float(os.environ.get("STAGE1_LR", "1e-3"))
    opt1 = torch.optim.AdamW(student.parameters(), lr=s1_lr, weight_decay=1e-4)
    sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=stage1_epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    stage1_history: List[Dict] = []

    for ep in range(1, stage1_epochs + 1):
        t_ep = time.time()
        student.train()
        loss_sum = box_sum = cls_sum = feat_sum = 0.0
        steps = 0
        for imgs in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            opt1.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_out = teacher(imgs)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                s_out = student(imgs)
            loss, lb, lc, lf = distillation_loss(s_out, t_out)
            scaler.scale(loss).backward()
            scaler.unscale_(opt1)
            torch.nn.utils.clip_grad_norm_(student.parameters(), 10.0)
            scaler.step(opt1)
            scaler.update()

            loss_sum += float(loss.item())
            box_sum += float(lb.item())
            cls_sum += float(lc.item())
            feat_sum += float(lf.item())
            steps += 1
        sched1.step()

        row = {
            "epoch": ep,
            "lr": round(float(opt1.param_groups[0]["lr"]), 6),
            "loss": round(loss_sum / max(steps, 1), 4),
            "box": round(box_sum / max(steps, 1), 4),
            "cls": round(cls_sum / max(steps, 1), 4),
            "feat": round(feat_sum / max(steps, 1), 4),
            "sec": round(time.time() - t_ep, 1),
        }
        if ep in (1, 5, 10, stage1_epochs) or ep == stage1_epochs:
            m = eval_against_teacher(teacher, student, val_loader, device)
            row.update(m)
            score = m["person_f1"] * 0.7 + m["mean_iou"] * 0.3
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(student.state_dict())
                best_metrics = m
            print(f"[S1 ep {ep:02d}/{stage1_epochs}] loss={row['loss']:.4f} (box={row['box']:.3f} cls={row['cls']:.3f} feat={row['feat']:.3f}) | "
                  f"P={m['person_precision']:.3f} R={m['person_recall']:.3f} F1={m['person_f1']:.3f} "
                  f"IoU={m['mean_iou']:.3f} MAE={m['box_mae_px']:.2f}px cos={m['person_logit_cos']:.4f} ({row['sec']}s)", flush=True)
        else:
            print(f"[S1 ep {ep:02d}/{stage1_epochs}] loss={row['loss']:.4f} (box={row['box']:.3f} cls={row['cls']:.3f} feat={row['feat']:.3f}) ({row['sec']}s)", flush=True)
        stage1_history.append(row)

    student.load_state_dict(best_state)
    torch.save(student.state_dict(), str(out_dir / "yolo11n_relu_stage1_sd.pt"))

    # Fuse Conv+BN and verify equivalence
    fused_relu = copy.deepcopy(student).to(device)
    fuse_diff = fuse_yolo_check(fused_relu, device)
    print(f"[FUSE] YOLO11n-ReLU Conv+BN fused | max_diff={fuse_diff:.2e}")

    relu_split_onnx = out_dir / "yolo11n_relu_640_split.onnx"
    export_split_onnx_direct(fused_relu, relu_split_onnx, imgsz=imgsz)

    # Also export standard concatenated ONNX (sanity copy)
    base_onnx = out_dir / "yolo11n_relu_640.onnx"
    try:
        import torch as _t
        dummy_cpu = _t.rand(1, 3, imgsz, imgsz, dtype=_t.float32)
        m_full = copy.deepcopy(fused_relu).eval().cpu()
        m_full.model[-1].export = True
        _t.onnx.export(m_full, dummy_cpu, str(base_onnx), opset_version=17, input_names=["images"], output_names=["output0"], do_constant_folding=True)
        print(f"[ONNX] Saved full reference ONNX: {base_onnx.name} ({base_onnx.stat().st_size / 1e6:.2f} MB)")
    except Exception as exc:
        print(f"[ONNX][WARN] Full ONNX export skipped: {exc}")

    # ------------------------------------------------------------------
    # Stage 2: W4A8 STE QAT on Fused YOLO11n-ReLU
    # ------------------------------------------------------------------
    qat_model = copy.deepcopy(fused_relu).to(device)
    n_wrapped = wrap_convs_for_w4a8_qat(qat_model)
    qat_model.to(device)  # Move newly registered FakeQuantConv2dW4A8 buffers onto CUDA
    for pname, p in qat_model.named_parameters():
        p.requires_grad_("dfl.conv" not in pname)
    n_train_s2 = sum(p.numel() for p in qat_model.parameters() if p.requires_grad)
    print(f"[QAT] Wrapped {n_wrapped} trainable Conv2d layers with FakeQuantConv2dW4A8 (dfl.conv excluded) | trainable={n_train_s2:,}", flush=True)

    # Use smaller batch if needed for FP32 QAT VRAM comfort (override with QAT_BATCH env var)
    qat_bs = int(os.environ.get("QAT_BATCH", str(min(batch_size, 16))))
    qat_loader = DataLoader(train_ds, batch_size=qat_bs, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)

    # 4-batch activation calibration pass before [QAT ep 00] so act_min/act_max reflect real feature ranges
    qat_model.train()
    with torch.no_grad():
        for c_idx, c_imgs in enumerate(qat_loader):
            if c_idx >= 4:
                break
            _ = qat_model(c_imgs.to(device, non_blocking=True))
    print("[QAT] Calibrated initial activation ranges on 4 training batches.", flush=True)

    # Disable torch.amp for clean STE fake-quant arithmetic in FP32
    pre_qat = eval_against_teacher(teacher, qat_model, val_loader, device)
    print(f"[QAT ep 00] Calibrated W4A8 (before QAT): {pre_qat}", flush=True)

    opt2 = torch.optim.AdamW(qat_model.parameters(), lr=2e-4, weight_decay=1e-5)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_epochs, eta_min=1e-5)

    best_qat_score = -1.0
    best_qat_state = None
    best_qat_metrics = None
    stage2_history: List[Dict] = []

    for ep in range(1, stage2_epochs + 1):
        t_ep = time.time()
        qat_model.train()
        loss_sum = 0.0
        steps = 0
        for imgs in qat_loader:
            imgs = imgs.to(device, non_blocking=True)
            opt2.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_out = teacher(imgs)
            s_out = qat_model(imgs)
            loss, lb, lc, lf = distillation_loss(s_out, t_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 5.0)
            opt2.step()
            loss_sum += float(loss.item())
            steps += 1
        sched2.step()

        m = eval_against_teacher(teacher, qat_model, val_loader, device)
        score = m["person_f1"] * 0.7 + m["mean_iou"] * 0.3
        if score > best_qat_score:
            best_qat_score = score
            best_qat_state = copy.deepcopy(qat_model.state_dict())
            best_qat_metrics = m
        row = {
            "epoch": ep,
            "lr": round(float(opt2.param_groups[0]["lr"]), 6),
            "loss": round(loss_sum / max(steps, 1), 4),
            "sec": round(time.time() - t_ep, 1),
            **m,
        }
        stage2_history.append(row)
        print(f"[S2 ep {ep:02d}/{stage2_epochs}] loss={row['loss']:.4f} | "
              f"P={m['person_precision']:.3f} R={m['person_recall']:.3f} F1={m['person_f1']:.3f} "
              f"IoU={m['mean_iou']:.3f} MAE={m['box_mae_px']:.2f}px cos={m['person_logit_cos']:.4f} ({row['sec']}s)", flush=True)

    qat_model.load_state_dict(best_qat_state)
    qat_split_onnx = out_dir / "yolo11n_relu_w4a8_qat_640_split.onnx"
    export_split_onnx_direct(qat_model, qat_split_onnx, imgsz=imgsz)

    # Save JSON summary
    summary = {
        "gpu_name": gpu_name,
        "dataset": f"COCO val2017 ({len(train_imgs)} train / {len(val_imgs)} val)" if len(all_imgs) >= 4000 else f"coco128 ({len(train_imgs)} train / {len(val_imgs)} val)",
        "stage1_epochs": stage1_epochs,
        "stage2_epochs": stage2_epochs,
        "silu_replaced": n_replaced,
        "fuse_mean_diff": fuse_diff,
        "total_sec": round(time.time() - t_start, 1),
        "stage0_zero_shot_relu": pre_distill,
        "stage1_best_relu": best_metrics,
        "stage1_history": stage1_history,
        "stage2_zero_shot_w4a8": pre_qat,
        "stage2_best_w4a8_qat": best_qat_metrics,
        "stage2_history": stage2_history,
        "artifacts": {
            "relu_split_onnx": str(relu_split_onnx.name),
            "relu_w4a8_qat_split_onnx": str(qat_split_onnx.name),
        },
    }
    summary_path = out_dir / "kaggle_train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Total time: {summary['total_sec']}s | Summary saved: {summary_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
