"""Unattended Kaggle GPU distillation & W4A8 QAT pipeline: YOLO11n (SiLU -> HTP-fusable ReLU).

Designed so you can push once and shut down your laptop while Kaggle T4/P100 trains (~2.5 h,
well inside Kaggle's 12 h limit). Zero images or checkpoints are dumped into /kaggle/working/
so `kernels_output` downloads ONLY 5 tiny files (~32 MB total):
  1. yolo11n_relu_640_split.onnx             (Stage 1 FP32 ReLU, Relu=77 Sigmoid=1 Clip=0)
  2. yolo11n_relu_w4a8_head8_640_split.onnx  (Stage 2A: 81 INT4 convs + 6 INT8 final head convs)
  3. yolo11n_relu_w4a8_head8_names.json      (exact 6 head conv names for QNN param override)
  4. yolo11n_relu_w4a8_qat_640_split.onnx    (Stage 2B: pure W4A8, all 87 convs snapped INT4)
  5. kaggle_train_summary.json               (full curves & validation metrics vs SiLU FP32)

Data source:
  - Auto-mounts read-only Kaggle dataset `awsaf49/coco-2017-dataset`
    (/kaggle/input/coco-2017-dataset/coco2017/{train2017,val2017}: 118,287 train / 5,000 val).
  - Local fallback downloads COCO val2017 into /tmp/coco_data (never /kaggle/working/).
"""

from __future__ import annotations

import copy
import inspect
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

HEAD_W8_SUFFIXES = (
    "cv2.0.2",
    "cv2.1.2",
    "cv2.2.2",
    "cv3.0.2",
    "cv3.1.2",
    "cv3.2.2",
)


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


def resolve_coco_images(fallback_root: Path) -> Tuple[List[Path], List[Path], str]:
    """Find mounted COCO 2017 train2017+val2017 under /kaggle/input (read-only), or fallback to /tmp."""
    candidates = [
        (Path("/kaggle/input/coco-2017-dataset/coco2017/train2017"), Path("/kaggle/input/coco-2017-dataset/coco2017/val2017")),
        (Path("/kaggle/input/coco-2017-dataset/train2017"), Path("/kaggle/input/coco-2017-dataset/val2017")),
    ]
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        for td in sorted(kaggle_in.glob("**/train2017")):
            vd = td.parent / "val2017"
            if td.is_dir() and vd.is_dir():
                candidates.append((td, vd))

    for td, vd in candidates:
        if td.is_dir() and vd.is_dir():
            train_imgs = sorted(td.glob("*.jpg"))
            val_imgs = sorted(vd.glob("*.jpg"))
            if len(train_imgs) >= 10000 and len(val_imgs) >= 500:
                print(f"[DATA] Mounted COCO 2017 read-only: {len(train_imgs)} train / {len(val_imgs)} val from {td.parent}", flush=True)
                return train_imgs, val_imgs, f"COCO 2017 mounted ({len(train_imgs)} train / {len(val_imgs)} val)"

    # Fallback: download val2017 into /tmp (never /kaggle/working/)
    img_dir = fallback_root / "val2017"
    if not img_dir.is_dir() or len(list(img_dir.glob("*.jpg"))) < 4000:
        fallback_root.mkdir(parents=True, exist_ok=True)
        zip_path = fallback_root / "val2017.zip"
        url = "http://images.cocodataset.org/zips/val2017.zip"
        try:
            print(f"[DATA] Downloading fallback {url} -> {zip_path} ...", flush=True)
            t0 = time.time()
            urllib.request.urlretrieve(url, str(zip_path))
            print(f"[DATA] Downloaded {zip_path.stat().st_size / 1e6:.1f} MB in {time.time() - t0:.1f}s. Extracting...", flush=True)
            with zipfile.ZipFile(zip_path, "r") as zf:
                zf.extractall(fallback_root)
            zip_path.unlink(missing_ok=True)
        except Exception as exc:
            print(f"[DATA][WARN] COCO val2017 download failed ({exc}); falling back to coco128.", flush=True)
            from ultralytics.utils.downloads import download

            download("https://ultralytics.com/assets/coco128.zip", dir=fallback_root)
            imgs = sorted((fallback_root / "coco128" / "images" / "train2017").glob("*.jpg"))
            rng = random.Random(42)
            rng.shuffle(imgs)
            n_val = max(16, len(imgs) // 10)
            return imgs[n_val:], imgs[:n_val], f"coco128 fallback ({len(imgs) - n_val} train / {n_val} val)"

    all_imgs = sorted(img_dir.glob("*.jpg"))
    rng = random.Random(42)
    rng.shuffle(all_imgs)
    n_val = min(500, max(16, len(all_imgs) // 10))
    return all_imgs[n_val:], all_imgs[:n_val], f"COCO val2017 fallback ({len(all_imgs) - n_val} train / {n_val} val)"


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
    return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)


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


def rotating_shard(all_paths: List[Path], epoch_idx: int, subset_size: int) -> List[Path]:
    """Deterministically rotate through all 118k train2017 images across epochs."""
    n = len(all_paths)
    if subset_size <= 0 or subset_size >= n:
        return all_paths
    start = ((epoch_idx - 1) * subset_size) % n
    end = start + subset_size
    if end <= n:
        return all_paths[start:end]
    return all_paths[start:] + all_paths[: end - n]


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

    boxes_list, scores_list = [], []
    for f in feats:
        b, c, h, w = f.shape
        flat = f.view(b, c, h * w)
        boxes_list.append(flat[:, :64, :])
        scores_list.append(flat[:, 64:, :])
    return torch.cat(boxes_list, dim=2), torch.cat(scores_list, dim=2), feats


def decode_person_nms(boxes_xywh, scores_all, conf_thr: float = 0.25, iou_thr: float = 0.45):
    import numpy as np
    import torch
    import torchvision

    p_scores = scores_all[0]
    mask = p_scores >= conf_thr
    if not bool(mask.any()):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    b = boxes_xywh[:, mask].T
    s = p_scores[mask]
    xyxy = torch.stack([b[:, 0] - b[:, 2] * 0.5, b[:, 1] - b[:, 3] * 0.5, b[:, 0] + b[:, 2] * 0.5, b[:, 1] + b[:, 3] * 0.5], dim=1)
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
            _, t_raw_scores, _ = extract_raw_outputs(t_out)
            _, s_raw_scores, _ = extract_raw_outputs(s_out)

            tp_log = t_raw_scores[:, 0, :].float()
            sp_log = s_raw_scores[:, 0, :].float()
            cos = F.cosine_similarity(tp_log, sp_log, dim=1)
            cos_vals.extend(cos.cpu().tolist())
            person_logit_maes.append(float(torch.mean(torch.abs(tp_log - sp_log)).item()))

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
                    matched = False
                    for si in np.argsort(-ious[ti]):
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
    """FG-weighted DFL box SmoothL1 + dark-knowledge BCE + P3/P4/P5 MSE + person-logit alignment."""
    import torch
    import torch.nn.functional as F

    s_boxes, s_scores, s_feats = extract_raw_outputs(s_out)
    t_boxes, t_scores, t_feats = extract_raw_outputs(t_out)

    s_boxes = s_boxes.float()
    s_scores = s_scores.float()
    t_boxes = t_boxes.float()
    t_scores = t_scores.float()

    t_prob = torch.sigmoid(t_scores)
    fg_w = 1.0 + 15.0 * t_prob.amax(dim=1, keepdim=True)

    l_box = (F.smooth_l1_loss(s_boxes, t_boxes, beta=0.5, reduction="none") * fg_w).mean()
    l_cls = 25.0 * (F.binary_cross_entropy_with_logits(s_scores, t_prob, reduction="none") * fg_w).mean()

    # Direct person-class (cls 0) logit alignment to tighten ByteTrack confidence calibration
    p_w = 0.2 + 5.0 * t_prob[:, 0:1]
    l_person_logit = 2.0 * ((s_scores[:, 0:1] - t_scores[:, 0:1]).pow(2) * p_w).mean()

    l_feat = s_boxes.new_tensor(0.0)
    if s_feats and t_feats and len(s_feats) == len(t_feats):
        l_feat = 0.1 * sum(F.mse_loss(sf.float(), tf.float()) for sf, tf in zip(s_feats, t_feats)) / len(s_feats)

    total = l_box + l_cls + l_person_logit + l_feat
    return total, l_box.detach(), l_cls.detach(), l_person_logit.detach(), l_feat.detach()


def make_split_head_export_wrapper(fused_model):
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
                return self.head._get_decode_boxes(preds), preds["scores"].sigmoid()
            raise RuntimeError(f"Unexpected forward_head output: {type(preds)}")

    return SplitHeadYOLO11(fused_model)


def _make_fake_quant_conv_class():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class FakeQuantConv2d(nn.Module):
        """STE fake-quantized Conv2d: per-channel symmetric INT{w_bits} weights + asymmetric INT8 activations."""

        def __init__(self, conv: nn.Conv2d, w_bits: int = 4, quant_act: bool = True):
            super().__init__()
            self.conv = conv
            self.w_bits = w_bits
            self.qmax = float((1 << (w_bits - 1)) - 1)  # 7 for INT4, 127 for INT8
            self.quant_act = quant_act
            self.register_buffer("act_min", torch.tensor(0.0))
            self.register_buffer("act_max", torch.tensor(1.0))
            self.register_buffer("initialized", torch.tensor(False))

        def _fake_quant_w_pc(self, w: torch.Tensor) -> torch.Tensor:
            w_flat = w.detach().reshape(w.shape[0], -1)
            max_abs = w_flat.abs().amax(dim=1).clamp(min=1e-8)
            scale = (max_abs / self.qmax).view(-1, 1, 1, 1)
            q = torch.clamp(torch.round(w / scale), -self.qmax, self.qmax)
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
            wq = self._fake_quant_w_pc(self.conv.weight)
            return F.conv2d(
                xq, wq, self.conv.bias,
                stride=self.conv.stride, padding=self.conv.padding,
                dilation=self.conv.dilation, groups=self.conv.groups,
            )

        def snap_to_grid_conv(self) -> nn.Conv2d:
            with torch.no_grad():
                w = self.conv.weight.data
                w_flat = w.reshape(w.shape[0], -1)
                max_abs = w_flat.abs().amax(dim=1).clamp(min=1e-8)
                scale = (max_abs / self.qmax).view(-1, 1, 1, 1)
                wq = torch.clamp(torch.round(w / scale), -self.qmax, self.qmax) * scale
                self.conv.weight.data.copy_(wq)
            return self.conv

    return FakeQuantConv2d


def wrap_convs_for_w4a8_qat(module, prefix: str = "", head_w8: bool = False) -> Tuple[int, int, List[str]]:
    """Wrap trainable Conv2d layers with FakeQuantConv2d (exclude dfl.conv). Optionally keep 6 head convs at W8."""
    import torch.nn as nn

    FakeQuantConv2d = _make_fake_quant_conv_class()
    n_w4 = 0
    n_w8 = 0
    head_w8_names: List[str] = []
    for name, child in list(module.named_children()):
        full = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Conv2d):
            if "dfl.conv" in full:
                continue
            if head_w8 and any(full.endswith(suf) for suf in HEAD_W8_SUFFIXES):
                setattr(module, name, FakeQuantConv2d(child, w_bits=8, quant_act=True))
                n_w8 += 1
                head_w8_names.append(full)
            else:
                setattr(module, name, FakeQuantConv2d(child, w_bits=4, quant_act=True))
                n_w4 += 1
        else:
            c4, c8, hn = wrap_convs_for_w4a8_qat(child, full, head_w8=head_w8)
            n_w4 += c4
            n_w8 += c8
            head_w8_names.extend(hn)
    return n_w4, n_w8, head_w8_names


def unwrap_qat_convs(module) -> int:
    count = 0
    for name, child in list(module.named_children()):
        if hasattr(child, "snap_to_grid_conv"):
            setattr(module, name, child.snap_to_grid_conv())
            count += 1
        else:
            count += unwrap_qat_convs(child)
    return count


def export_split_onnx_direct(fused_model, out_onnx: Path, imgsz: int = 640) -> Dict[str, object]:
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch

    m = copy.deepcopy(fused_model).eval().cpu()
    unwrap_qat_convs(m)
    wrapper = make_split_head_export_wrapper(m).eval()
    dummy = torch.rand(1, 3, imgsz, imgsz, dtype=torch.float32)

    with torch.no_grad():
        ref_b, ref_s = wrapper(dummy)

    export_kw = dict(
        opset_version=17,
        input_names=["images"],
        output_names=["boxes", "scores"],
        do_constant_folding=True,
        dynamic_axes=None,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kw["dynamo"] = False
    torch.onnx.export(wrapper, dummy, str(out_onnx), **export_kw)
    onnx_model = onnx.load(str(out_onnx))
    onnx.checker.check_model(onnx_model)
    n_sigmoid = sum(1 for n in onnx_model.graph.node if n.op_type == "Sigmoid")
    n_relu = sum(1 for n in onnx_model.graph.node if n.op_type == "Relu")
    n_clip = sum(1 for n in onnx_model.graph.node if n.op_type == "Clip")

    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    outs = sess.run(None, {"images": dummy.numpy()})
    max_diff_b = float(np.max(np.abs(ref_b.numpy() - outs[0])))
    max_diff_s = float(np.max(np.abs(ref_s.numpy() - outs[1])))
    size_mb = round(out_onnx.stat().st_size / 1e6, 2)
    print(
        f"[ONNX] {out_onnx.name} ({size_mb:.2f} MB) | shapes={[o.shape for o in outs]} | "
        f"diff=({max_diff_b:.2e}, {max_diff_s:.2e}) | Relu={n_relu} Sigmoid={n_sigmoid} Clip={n_clip}",
        flush=True,
    )
    if outs[0].shape != (1, 4, 8400) or outs[1].shape != (1, 80, 8400):
        raise RuntimeError(f"Unexpected split-head shapes: {[o.shape for o in outs]}")
    if max_diff_b > 1e-3 or max_diff_s > 1e-4:
        raise RuntimeError(f"ONNX numerical mismatch: boxes={max_diff_b}, scores={max_diff_s}")
    return {"file": out_onnx.name, "size_mb": size_mb, "relu": n_relu, "sigmoid": n_sigmoid, "clip": n_clip}


def fuse_yolo_check(model) -> float:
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


def run_qat_stage(
    stage_name: str,
    base_fused_model,
    teacher,
    train_imgs: List[Path],
    val_loader,
    device,
    epochs: int,
    batch_size: int,
    subset_size: int,
    num_workers: int,
    lr0: float,
    head_w8: bool,
    out_onnx: Path,
    imgsz: int = 640,
) -> Dict[str, object]:
    import torch
    from torch.utils.data import DataLoader

    qat_model = copy.deepcopy(base_fused_model).to(device)
    n_w4, n_w8, head_names = wrap_convs_for_w4a8_qat(qat_model, head_w8=head_w8)
    qat_model.to(device)
    for pname, p in qat_model.named_parameters():
        p.requires_grad_("dfl.conv" not in pname)
    n_train = sum(p.numel() for p in qat_model.parameters() if p.requires_grad)
    print(f"[{stage_name}] Wrapped INT4={n_w4} | INT8_head={n_w8} | trainable={n_train:,} | lr0={lr0}", flush=True)

    # 4-batch activation calibration before [ep 00]
    cal_ds = make_dataset(rotating_shard(train_imgs, 1, min(subset_size, 256)), imgsz=imgsz, augment=False)
    cal_loader = DataLoader(cal_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    qat_model.train()
    with torch.no_grad():
        for ci, c_imgs in enumerate(cal_loader):
            if ci >= 4:
                break
            _ = qat_model(c_imgs.to(device, non_blocking=True))
    pre = eval_against_teacher(teacher, qat_model, val_loader, device)
    print(f"[{stage_name} ep 00] Calibrated pre-QAT: {pre}", flush=True)

    opt = torch.optim.AdamW(qat_model.parameters(), lr=lr0, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1), eta_min=1e-5)

    best_score = -1.0
    best_state = None
    best_metrics = pre
    history = []

    for ep in range(1, epochs + 1):
        t_ep = time.time()
        shard = rotating_shard(train_imgs, ep, subset_size)
        ds = make_dataset(shard, imgsz=imgsz, augment=True)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)

        qat_model.train()
        loss_sum = 0.0
        steps = 0
        for imgs in loader:
            imgs = imgs.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                t_out = teacher(imgs)
            s_out = qat_model(imgs)
            loss, _, _, _, _ = distillation_loss(s_out, t_out)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(qat_model.parameters(), 5.0)
            opt.step()
            loss_sum += float(loss.item())
            steps += 1
        sched.step()

        row = {
            "epoch": ep,
            "imgs": len(shard),
            "lr": round(float(opt.param_groups[0]["lr"]), 6),
            "loss": round(loss_sum / max(steps, 1), 4),
            "sec": round(time.time() - t_ep, 1),
        }
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            m = eval_against_teacher(teacher, qat_model, val_loader, device)
            row.update(m)
            score = m["person_f1"] * 0.7 + m["mean_iou"] * 0.3
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(qat_model.state_dict())
                best_metrics = m
            print(
                f"[{stage_name} ep {ep:02d}/{epochs}] loss={row['loss']:.4f} | "
                f"P={m['person_precision']:.3f} R={m['person_recall']:.3f} F1={m['person_f1']:.3f} "
                f"IoU={m['mean_iou']:.3f} MAE={m['box_mae_px']:.2f}px cos={m['person_logit_cos']:.4f} ({row['sec']}s)",
                flush=True,
            )
        else:
            print(f"[{stage_name} ep {ep:02d}/{epochs}] loss={row['loss']:.4f} ({row['sec']}s)", flush=True)
        history.append(row)

    if best_state is not None:
        qat_model.load_state_dict(best_state)
    onnx_meta = export_split_onnx_direct(qat_model, out_onnx, imgsz=imgsz)
    return {
        "n_w4_layers": n_w4,
        "n_w8_head_layers": n_w8,
        "head_w8_names": head_names,
        "pre_qat": pre,
        "best_metrics": best_metrics,
        "history": history,
        "onnx": onnx_meta,
    }


def main() -> int:
    ensure_deps()
    import torch
    from torch.utils.data import DataLoader
    from ultralytics import YOLO

    seed_everything(42)
    t_start = time.time()

    out_dir = Path(os.environ.get("OUT_DIR", "/kaggle/working"))
    out_dir.mkdir(parents=True, exist_ok=True)
    fallback_root = Path(os.environ.get("DATA_ROOT", "/tmp/coco_data"))

    stage1_epochs = int(os.environ.get("STAGE1_EPOCHS", "25"))
    stage2a_epochs = int(os.environ.get("STAGE2A_EPOCHS", "10"))
    stage2b_epochs = int(os.environ.get("STAGE2B_EPOCHS", "6"))
    train_subset = int(os.environ.get("TRAIN_SUBSET", "30000"))
    qat_subset = int(os.environ.get("QAT_SUBSET", "20000"))
    val_subset = int(os.environ.get("VAL_SUBSET", "500"))
    batch_size = int(os.environ.get("YOLO_BATCH", "32"))
    qat_bs = int(os.environ.get("QAT_BATCH", str(min(batch_size, 16))))
    default_nw = "0" if os.name == "nt" else ("4" if os.cpu_count() and os.cpu_count() >= 4 else "2")
    num_workers = int(os.environ.get("NUM_WORKERS", default_nw))
    imgsz = 640

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(
        f"[ENV] device={device} ({gpu_name}) | S1={stage1_epochs}ep ({train_subset}/ep) | "
        f"S2A_Head8={stage2a_epochs}ep ({qat_subset}/ep) | S2B_PureW4={stage2b_epochs}ep ({qat_subset}/ep) | "
        f"bs={batch_size}/{qat_bs} nw={num_workers}",
        flush=True,
    )

    # 1. Mounted read-only COCO 2017 (zero files written to /kaggle/working)
    all_train_imgs, all_val_imgs, data_desc = resolve_coco_images(fallback_root)
    rng = random.Random(42)
    rng.shuffle(all_train_imgs)
    val_imgs = all_val_imgs[:val_subset]
    print(f"[DATA] Using {len(all_train_imgs)} train pool / {len(val_imgs)} fixed val ({data_desc})", flush=True)

    val_ds = make_dataset(val_imgs, imgsz=imgsz, augment=False)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=min(num_workers, 2), pin_memory=True)

    # 2. Load frozen Teacher (FP32 YOLO11n SiLU) — cache base weights under /tmp to keep /kaggle/working clean
    base_pt = str(fallback_root / "yolo11n.pt") if fallback_root.exists() or str(fallback_root).startswith("/tmp") else "yolo11n.pt"
    Path(base_pt).parent.mkdir(parents=True, exist_ok=True)
    teacher = YOLO(base_pt).model.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # Auto-detect pre-trained Stage 1 fused checkpoint (skips 2.9h Stage 1 when mounted!)
    s1_candidates = []
    if os.environ.get("PRETRAINED_FUSED_S1", "").strip():
        s1_candidates.append(Path(os.environ["PRETRAINED_FUSED_S1"].strip()))
    s1_candidates.append(Path("/kaggle/input/yolo11n-relu-s1-fused-qcs8550/yolo11n_relu_s1_fused.pt"))
    if Path("/kaggle/input").is_dir():
        s1_candidates.extend(sorted(Path("/kaggle/input").glob("**/yolo11n_relu_s1_fused.pt")))
    pretrained_s1_path = next((p for p in s1_candidates if p.exists()), None)

    stage1_history: List[Dict] = []
    if pretrained_s1_path is not None:
        print(f"[STAGE 1] Loading pre-trained fused Stage 1 checkpoint: {pretrained_s1_path}", flush=True)
        fused_relu = copy.deepcopy(YOLO(base_pt).model).cpu().eval()
        n_replaced = replace_silu_with_relu(fused_relu)
        n_rem = count_silu_attrs(fused_relu)
        if n_rem != 0:
            raise RuntimeError(f"Expected 0 remaining nn.SiLU, found {n_rem}")
        fused_relu.fuse()
        fused_relu.eval()
        sd = torch.load(str(pretrained_s1_path), map_location="cpu")
        fused_relu.load_state_dict(sd, strict=True)
        fused_relu.to(device)
        fuse_diff = 0.0
        pre_distill = eval_against_teacher(teacher, fused_relu, val_loader, device)
        best_metrics = pre_distill
        print(f"[STAGE 1] Skipped training — verified loaded checkpoint on {len(val_imgs)} val images: {best_metrics}", flush=True)
        s1_onnx_meta = export_split_onnx_direct(fused_relu, out_dir / "yolo11n_relu_640_split.onnx", imgsz=imgsz)
    else:
        student = copy.deepcopy(YOLO(base_pt).model).to(device)
        for pname, p in student.named_parameters():
            p.requires_grad_("dfl.conv" not in pname)
        n_replaced = replace_silu_with_relu(student)
        n_rem = count_silu_attrs(student)
        if n_rem != 0:
            raise RuntimeError(f"Expected 0 remaining nn.SiLU, found {n_rem}")
        print(f"[ARCH] Replaced {n_replaced} nn.SiLU attrs -> nn.ReLU(inplace=True) | remaining={n_rem}", flush=True)

        pre_distill = eval_against_teacher(teacher, student, val_loader, device)
        print(f"[STAGE 0] Zero-shot SiLU->ReLU: {pre_distill}", flush=True)

        # ------------------------------------------------------------------
        # Stage 1: Multi-Scale SiLU -> ReLU Distillation (+ person-logit align)
        # ------------------------------------------------------------------
        opt1 = torch.optim.AdamW(student.parameters(), lr=float(os.environ.get("STAGE1_LR", "1e-3")), weight_decay=1e-4)
        sched1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt1, T_max=max(stage1_epochs, 1), eta_min=1e-5)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

        best_score = -1.0
        best_state = None
        best_metrics = pre_distill

        for ep in range(1, stage1_epochs + 1):
            t_ep = time.time()
            shard = rotating_shard(all_train_imgs, ep, train_subset)
            train_ds = make_dataset(shard, imgsz=imgsz, augment=True)
            train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True, drop_last=True)

            student.train()
            loss_sum = box_sum = cls_sum = plog_sum = feat_sum = 0.0
            steps = 0
            for imgs in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                opt1.zero_grad(set_to_none=True)
                with torch.no_grad():
                    t_out = teacher(imgs)
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    s_out = student(imgs)
                loss, lb, lc, lp, lf = distillation_loss(s_out, t_out)
                scaler.scale(loss).backward()
                scaler.unscale_(opt1)
                torch.nn.utils.clip_grad_norm_(student.parameters(), 10.0)
                scaler.step(opt1)
                scaler.update()

                loss_sum += float(loss.item())
                box_sum += float(lb.item())
                cls_sum += float(lc.item())
                plog_sum += float(lp.item())
                feat_sum += float(lf.item())
                steps += 1
            sched1.step()

            row = {
                "epoch": ep,
                "imgs": len(shard),
                "lr": round(float(opt1.param_groups[0]["lr"]), 6),
                "loss": round(loss_sum / max(steps, 1), 4),
                "box": round(box_sum / max(steps, 1), 4),
                "cls": round(cls_sum / max(steps, 1), 4),
                "plog": round(plog_sum / max(steps, 1), 4),
                "feat": round(feat_sum / max(steps, 1), 4),
                "sec": round(time.time() - t_ep, 1),
            }
            if ep in (1, 5, 10, 15, 20, stage1_epochs) or ep == stage1_epochs:
                m = eval_against_teacher(teacher, student, val_loader, device)
                row.update(m)
                score = m["person_f1"] * 0.7 + m["mean_iou"] * 0.3
                if score > best_score:
                    best_score = score
                    best_state = copy.deepcopy(student.state_dict())
                    best_metrics = m
                print(
                    f"[S1 ep {ep:02d}/{stage1_epochs}] loss={row['loss']:.4f} (box={row['box']:.3f} cls={row['cls']:.3f} plog={row['plog']:.3f} feat={row['feat']:.3f}) | "
                    f"P={m['person_precision']:.3f} R={m['person_recall']:.3f} F1={m['person_f1']:.3f} "
                    f"IoU={m['mean_iou']:.3f} MAE={m['box_mae_px']:.2f}px cos={m['person_logit_cos']:.4f} ({row['sec']}s)",
                    flush=True,
                )
            else:
                print(
                    f"[S1 ep {ep:02d}/{stage1_epochs}] loss={row['loss']:.4f} (box={row['box']:.3f} cls={row['cls']:.3f} plog={row['plog']:.3f} feat={row['feat']:.3f}) ({row['sec']}s)",
                    flush=True,
                )
            stage1_history.append(row)

        if best_state is not None:
            student.load_state_dict(best_state)
        fused_relu = copy.deepcopy(student).to(device)
        fuse_diff = fuse_yolo_check(fused_relu)
        print(f"[FUSE] YOLO11n-ReLU Conv+BN fused | mean_diff={fuse_diff:.2e}", flush=True)

        s1_onnx_meta = export_split_onnx_direct(fused_relu, out_dir / "yolo11n_relu_640_split.onnx", imgsz=imgsz)

    # ------------------------------------------------------------------
    # Stage 2A: W4A8-Head8 QAT (81 INT4 convs + 6 tiny INT8 final head convs)
    # ------------------------------------------------------------------
    s2a_res = run_qat_stage(
        "S2A_HEAD8", fused_relu, teacher, all_train_imgs, val_loader, device,
        epochs=stage2a_epochs, batch_size=qat_bs, subset_size=qat_subset, num_workers=num_workers,
        lr0=2e-4, head_w8=True, out_onnx=out_dir / "yolo11n_relu_w4a8_head8_640_split.onnx", imgsz=imgsz,
    )
    (out_dir / "yolo11n_relu_w4a8_head8_names.json").write_text(
        json.dumps({"head_w8_layers": s2a_res["head_w8_names"]}, indent=2), encoding="utf-8"
    )

    # ------------------------------------------------------------------
    # Stage 2B: Pure W4A8 QAT (all 87 trainable convs snapped to INT4)
    # ------------------------------------------------------------------
    s2b_res = run_qat_stage(
        "S2B_PUREW4", fused_relu, teacher, all_train_imgs, val_loader, device,
        epochs=stage2b_epochs, batch_size=qat_bs, subset_size=qat_subset, num_workers=num_workers,
        lr0=1.5e-4, head_w8=False, out_onnx=out_dir / "yolo11n_relu_w4a8_qat_640_split.onnx", imgsz=imgsz,
    )

    summary = {
        "gpu_name": gpu_name,
        "dataset": data_desc,
        "train_subset_per_epoch": train_subset,
        "qat_subset_per_epoch": qat_subset,
        "val_subset": len(val_imgs),
        "silu_replaced": n_replaced,
        "fuse_mean_diff": fuse_diff,
        "total_sec": round(time.time() - t_start, 1),
        "stage0_zero_shot_relu": pre_distill,
        "stage1_best_relu": best_metrics,
        "stage1_onnx": s1_onnx_meta,
        "stage1_history": stage1_history,
        "stage2a_w4a8_head8": s2a_res,
        "stage2b_pure_w4a8": s2b_res,
    }
    summary_path = out_dir / "kaggle_train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Total time: {summary['total_sec']}s | Summary: {summary_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
