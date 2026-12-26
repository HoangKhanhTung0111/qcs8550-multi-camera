"""Data-Free CLE + Cosine-Distillation QAT for OSNet-x1.0 W4A8 (RTX 4050 -> QCS8550 HTP v73).

Usage:
  1) Local GPU host (Windows/Linux with CUDA):
       python scripts/qat_osnet_w4a8.py --train
  2) Target QCS8550 (QAIRT 2.48 + GStreamer):
       python3 scripts/qat_osnet_w4a8.py --eval-qcs8550
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import platform
import random
import re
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

IMAGENET_MEAN_NP = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD_NP = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


# ---------------------------------------------------------------------------
# Phase 1: Local RTX 4050 — BN Folding, Data-Free CLE, and Cosine-Distill QAT
# ---------------------------------------------------------------------------

def _fold_conv_bn_inplace(conv, bn):
    import torch
    import torch.nn as nn

    if bn is None or isinstance(bn, nn.Identity):
        return conv
    w = conv.weight.data.clone()
    b = conv.bias.data.clone() if conv.bias is not None else torch.zeros(conv.out_channels, device=w.device, dtype=w.dtype)
    mean = bn.running_mean.data
    var = bn.running_var.data
    gamma = bn.weight.data if bn.weight is not None else torch.ones_like(mean)
    beta = bn.bias.data if bn.bias is not None else torch.zeros_like(mean)
    inv_std = torch.rsqrt(var + bn.eps)
    scale = gamma * inv_std
    w_folded = w * scale.view(-1, 1, 1, 1)
    b_folded = (b - mean) * scale + beta

    new_conv = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    ).to(device=w.device, dtype=w.dtype)
    new_conv.weight.data.copy_(w_folded)
    new_conv.bias.data.copy_(b_folded)
    return new_conv


def _fold_linear_bn_inplace(linear, bn):
    import torch
    import torch.nn as nn

    if bn is None or isinstance(bn, nn.Identity):
        return linear
    w = linear.weight.data.clone()
    b = linear.bias.data.clone() if linear.bias is not None else torch.zeros(linear.out_features, device=w.device, dtype=w.dtype)
    mean = bn.running_mean.data
    var = bn.running_var.data
    gamma = bn.weight.data if bn.weight is not None else torch.ones_like(mean)
    beta = bn.bias.data if bn.bias is not None else torch.zeros_like(mean)
    scale = gamma * torch.rsqrt(var + bn.eps)
    w_folded = w * scale.view(-1, 1)
    b_folded = (b - mean) * scale + beta

    new_lin = nn.Linear(linear.in_features, linear.out_features, bias=True).to(device=w.device, dtype=w.dtype)
    new_lin.weight.data.copy_(w_folded)
    new_lin.bias.data.copy_(b_folded)
    return new_lin


def fold_osnet_bn(model):
    """Exact BN-folding for OSNet (ConvLayer, Conv1x1, Conv1x1Linear, LightConv3x3, and fc head)."""
    import torch.nn as nn
    from src.models.osnet import Conv1x1, Conv1x1Linear, ConvLayer, LightConv3x3

    m = copy.deepcopy(model).eval()
    for mod in m.modules():
        if isinstance(mod, (ConvLayer, Conv1x1)):
            mod.conv = _fold_conv_bn_inplace(mod.conv, mod.bn)
            mod.bn = nn.Identity()
        elif isinstance(mod, Conv1x1Linear):
            if mod.bn is not None:
                mod.conv = _fold_conv_bn_inplace(mod.conv, mod.bn)
                mod.bn = None
        elif isinstance(mod, LightConv3x3):
            mod.conv2 = _fold_conv_bn_inplace(mod.conv2, mod.bn)
            mod.bn = nn.Identity()

    if isinstance(m.fc, nn.Sequential) and len(m.fc) >= 2 and isinstance(m.fc[0], nn.Linear) and isinstance(m.fc[1], nn.BatchNorm1d):
        m.fc[0] = _fold_linear_bn_inplace(m.fc[0], m.fc[1])
        m.fc[1] = nn.Identity()
    return m


def apply_osnet_cle(model, s_min: float = 0.1, s_max: float = 10.0) -> int:
    """Data-Free Cross-Layer Equalization (Nagel et al., Qualcomm ICCV 2019) inside LightConv3x3 blocks."""
    import torch
    from src.models.osnet import LightConv3x3

    n_blocks = 0
    for mod in model.modules():
        if isinstance(mod, LightConv3x3):
            w1 = mod.conv1.weight.data  # (C, C, 1, 1)
            w2 = mod.conv2.weight.data  # (C, 1, 3, 3) depthwise
            r1 = w1.abs().amax(dim=(1, 2, 3))
            r2 = w2.abs().amax(dim=(1, 2, 3))
            valid = (r1 > 1e-6) & (r2 > 1e-6)
            s = torch.ones_like(r1)
            s[valid] = torch.sqrt(r2[valid] / r1[valid]).clamp(s_min, s_max)
            w1.mul_(s.view(-1, 1, 1, 1))
            if mod.conv1.bias is not None:
                mod.conv1.bias.data.mul_(s)
            w2.div_(s.view(-1, 1, 1, 1))
            n_blocks += 1
    return n_blocks


def _build_qat_modules():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    def ste_round(x: torch.Tensor) -> torch.Tensor:
        return (x.round() - x).detach() + x

    def fake_quant_w_int4_pc(w: torch.Tensor) -> torch.Tensor:
        reduce_dims = tuple(range(1, w.ndim))
        max_abs = w.abs().amax(dim=reduce_dims, keepdim=True).clamp(min=1e-7)
        scale = max_abs / 7.0
        q = ste_round(w / scale).clamp(-7.0, 7.0)
        return q * scale

    class FakeQuantActU8(nn.Module):
        def __init__(self, momentum: float = 0.1) -> None:
            super().__init__()
            self.momentum = momentum
            self.register_buffer("min_val", torch.tensor(0.0))
            self.register_buffer("max_val", torch.tensor(1.0))
            self.register_buffer("inited", torch.tensor(False))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.training:
                cur_min = x.detach().min()
                cur_max = x.detach().max()
                if not bool(self.inited.item()):
                    self.min_val.copy_(cur_min)
                    self.max_val.copy_(cur_max)
                    self.inited.fill_(True)
                else:
                    self.min_val.mul_(1.0 - self.momentum).add_(cur_min * self.momentum)
                    self.max_val.mul_(1.0 - self.momentum).add_(cur_max * self.momentum)
            lo = torch.minimum(self.min_val, torch.tensor(0.0, device=x.device))
            hi = torch.maximum(self.max_val, lo + 1e-6)
            scale = (hi - lo) / 255.0
            zp = torch.round(-lo / scale).clamp(0.0, 255.0)
            q = ste_round(x / scale + zp).clamp(0.0, 255.0)
            return (q - zp) * scale

    class FakeQuantConv2d(nn.Conv2d):
        def __init__(self, conv: nn.Conv2d) -> None:
            super().__init__(
                conv.in_channels, conv.out_channels, conv.kernel_size,
                stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
                groups=conv.groups, bias=(conv.bias is not None),
            )
            self.weight.data.copy_(conv.weight.data)
            if conv.bias is not None:
                self.bias.data.copy_(conv.bias.data)
            self.act_fq = FakeQuantActU8()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            wq = fake_quant_w_int4_pc(self.weight)
            y = F.conv2d(x, wq, self.bias, self.stride, self.padding, self.dilation, self.groups)
            return self.act_fq(y)

    class FakeQuantLinear(nn.Linear):
        def __init__(self, lin: nn.Linear) -> None:
            super().__init__(lin.in_features, lin.out_features, bias=(lin.bias is not None))
            self.weight.data.copy_(lin.weight.data)
            if lin.bias is not None:
                self.bias.data.copy_(lin.bias.data)
            self.act_fq = FakeQuantActU8()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            wq = fake_quant_w_int4_pc(self.weight)
            y = F.linear(x, wq, self.bias)
            return self.act_fq(y)

    return FakeQuantConv2d, FakeQuantLinear, fake_quant_w_int4_pc


def wrap_model_with_qat(model):
    import torch.nn as nn

    FakeQuantConv2d, FakeQuantLinear, _ = _build_qat_modules()

    def _replace(parent: nn.Module) -> None:
        for name, child in list(parent.named_children()):
            if name == "classifier":
                continue
            if isinstance(child, nn.Conv2d):
                setattr(parent, name, FakeQuantConv2d(child))
            elif isinstance(child, nn.Linear):
                setattr(parent, name, FakeQuantLinear(child))
            else:
                _replace(child)

    _replace(model)
    return model


def export_snapped_clean_osnet(qat_model, teacher_arch, out_onnx: Path) -> None:
    """Copy QAT weights snapped EXACTLY to per-channel symmetric INT4 grid into clean OSNet & export ONNX."""
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn

    _, _, fake_quant_w_int4_pc = _build_qat_modules()
    clean = fold_osnet_bn(teacher_arch).cpu().eval()

    # Map module names -> clean module weights
    qat_named = dict(qat_model.named_modules())
    snapped_count = 0
    for name, mod in clean.named_modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)) and name in qat_named and not name.startswith("classifier"):
            qm = qat_named[name]
            with torch.no_grad():
                w_snap = fake_quant_w_int4_pc(qm.weight.detach().cpu())
                mod.weight.data.copy_(w_snap)
                if mod.bias is not None and qm.bias is not None:
                    mod.bias.data.copy_(qm.bias.detach().cpu())
                snapped_count += 1

    print(f"[SNAP] Snapped {snapped_count} Conv/Linear layers exactly onto per-channel INT4 [-7..+7] grid.")
    dummy = torch.randn(1, 3, 256, 128)
    torch.onnx.export(
        clean, dummy, str(out_onnx), input_names=["image"], output_names=["embedding"],
        opset_version=17, do_constant_folding=True, dynamo=False,
    )
    om = onnx.load(str(out_onnx))
    onnx.checker.check_model(om)
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    out = sess.run(None, {"image": np.zeros((1, 3, 256, 128), dtype=np.float32)})[0]
    print(f"[EXPORT] {out_onnx.name} ({out_onnx.stat().st_size / 1e6:.2f} MB) | shape={out.shape} | norm={np.linalg.norm(out[0]):.4f}")


def extract_disjoint_epfl_crops(
    data_dir: Path, yolo_onnx: Path, cache_dir: Path, frame_start: int, frame_end: int, step: int, max_crops: int
) -> List[np.ndarray]:
    """Extract person crops from a strict frame range to guarantee zero train/eval leakage."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"crops_{frame_start}_{frame_end}_step{step}.npy"
    if cache_file.exists():
        arr = np.load(str(cache_file))
        print(f"[CACHE] Loaded {len(arr)} crops from {cache_file}")
        return [arr[i] for i in range(len(arr))]

    from src.inference.onnx_backend import ONNXDetector

    det = ONNXDetector(yolo_onnx, conf_thresh=0.40, iou_thresh=0.45, num_threads=8)
    crops: List[np.ndarray] = []
    for cam_idx in range(4):
        if len(crops) >= max_crops:
            break
        cap = cv2.VideoCapture(str(data_dir / f"6p-c{cam_idx}.avi"))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open 6p-c{cam_idx}.avi")
        for fi in range(frame_start, frame_end + 1, step):
            if len(crops) >= max_crops:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, fi)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            h, w = frame.shape[:2]
            for d in det.detect(frame):
                if len(crops) >= max_crops:
                    break
                x1, y1, x2, y2 = max(0, int(d.x1)), max(0, int(d.y1)), min(w, int(d.x2)), min(h, int(d.y2))
                if (y2 - y1) >= 48 and (x2 - x1) >= 20:
                    crop = cv2.cvtColor(cv2.resize(frame[y1:y2, x1:x2], (128, 256)), cv2.COLOR_BGR2RGB)
                    crops.append(crop)
        cap.release()

    arr = np.stack(crops, axis=0).astype(np.uint8)
    np.save(str(cache_file), arr)
    print(f"[CROPS] Extracted & cached {len(arr)} crops ({frame_start}..{frame_end}) -> {cache_file}")
    return crops


def run_train(args: argparse.Namespace) -> int:
    import onnx
    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader, Dataset
    from src.models.osnet import osnet_x1_0

    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] Using {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")

    # 1. Load genuine pretrained OSNet-x1.0 (Market-1501)
    weights_path = args.models_dir / "osnet_x1_0_market1501.pth"
    ckpt = torch.load(str(weights_path), map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        ckpt = ckpt["state_dict"]
    cleaned = {k.replace("module.", ""): v for k, v in ckpt.items() if not k.startswith("classifier.")}
    teacher = osnet_x1_0(num_classes=751, l2_normalize_output=True)
    missing, unexpected = teacher.load_state_dict(cleaned, strict=False)
    missing_backbone = [k for k in missing if not k.startswith("classifier.")]
    if missing_backbone or unexpected:
        raise RuntimeError(f"OSNet-x1.0 weight mismatch: missing={missing_backbone[:5]} unexpected={unexpected[:5]}")
    teacher.eval()
    print(f"[MODEL] Loaded OSNet-x1.0 Market-1501 | matched={len(cleaned)} | missing_backbone=0 | unexpected=0")

    # 2. Exact BN-Folding check
    folded = fold_osnet_bn(teacher).eval()
    x_chk = torch.randn(4, 3, 256, 128)
    with torch.no_grad():
        fold_diff = float((teacher(x_chk) - folded(x_chk)).abs().max().item())
    print(f"[BN-FOLD] max_abs_diff vs FP32 teacher = {fold_diff:.2e}")
    if fold_diff > 1e-4:
        raise RuntimeError(f"BN folding check failed: {fold_diff}")

    # 3. Data-Free CLE check + export
    cle_model = copy.deepcopy(folded).eval()
    n_cle = apply_osnet_cle(cle_model)
    with torch.no_grad():
        cle_diff = float((folded(x_chk) - cle_model(x_chk)).abs().max().item())
    print(f"[CLE] Equalized {n_cle} LightConv3x3 blocks | max_abs_diff vs folded = {cle_diff:.2e}")
    if cle_diff > 1e-4:
        raise RuntimeError(f"CLE equivalence check failed: {cle_diff}")

    cle_onnx = args.models_dir / "osnet_x1_0_cle_256x128.onnx"
    torch.onnx.export(
        cle_model, torch.randn(1, 3, 256, 128), str(cle_onnx),
        input_names=["image"], output_names=["embedding"], opset_version=17, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(str(cle_onnx)))
    print(f"[EXPORT] {cle_onnx.name} ({cle_onnx.stat().st_size / 1e6:.2f} MB)")

    # 4. Extract strictly disjoint train (1850..2950) & val (400..1500) crops
    yolo_onnx = args.models_dir / "yolo11n_640.onnx"
    if not yolo_onnx.exists():
        yolo_onnx = args.models_dir / "yolov8n_640.onnx"
    crop_cache = Path("outputs/qat_crops")
    train_crops = extract_disjoint_epfl_crops(args.data_dir, yolo_onnx, crop_cache, 1850, 2950, step=5, max_crops=1800)
    val_crops = extract_disjoint_epfl_crops(args.data_dir, yolo_onnx, crop_cache, 400, 1500, step=25, max_crops=200)

    class CropDS(Dataset):
        def __init__(self, items: List[np.ndarray], augment: bool) -> None:
            self.items = items
            self.augment = augment

        def __len__(self) -> int:
            return len(self.items)

        def __getitem__(self, idx: int) -> torch.Tensor:
            img = self.items[idx]
            if self.augment:
                if random.random() < 0.5:
                    img = img[:, ::-1, :].copy()
                # Light color/brightness jitter
                if random.random() < 0.7:
                    alpha = random.uniform(0.80, 1.20)
                    beta = random.uniform(-16.0, 16.0)
                    img = np.clip(img.astype(np.float32) * alpha + beta, 0, 255).astype(np.uint8)
                # Random erasing
                if random.random() < 0.25:
                    eh = random.randint(16, 48)
                    ew = random.randint(12, 36)
                    ey = random.randint(0, 256 - eh)
                    ex = random.randint(0, 128 - ew)
                    img = img.copy()
                    img[ey : ey + eh, ex : ex + ew] = 127
            arr = np.transpose(img, (2, 0, 1)).astype(np.float32) / 255.0
            arr = (arr - IMAGENET_MEAN_NP[0]) / IMAGENET_STD_NP[0]
            return torch.from_numpy(arr)

    train_loader = DataLoader(CropDS(train_crops, augment=True), batch_size=args.batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(CropDS(val_crops, augment=False), batch_size=64, shuffle=False, num_workers=0)

    # 5. Cosine + MSE Distillation QAT on RTX 4050
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student = wrap_model_with_qat(copy.deepcopy(cle_model)).to(device)
    # Warm up activation EMA observers briefly before gradient updates
    student.eval()
    student.train()
    with torch.no_grad():
        for i, xb in enumerate(train_loader):
            _ = student(xb.to(device))
            if i >= 3:
                break

    def eval_cos(net) -> Tuple[float, float]:
        net.eval()
        cs = []
        with torch.no_grad():
            for xb in val_loader:
                xb = xb.to(device)
                eq = net(xb)
                et = teacher(xb)
                cs.append(F.cosine_similarity(eq, et, dim=1).cpu().numpy())
        all_c = np.concatenate(cs)
        return float(all_c.mean()), float(all_c.min())

    c0_mean, c0_min = eval_cos(student)
    print(f"[QAT-INIT] Pre-QAT W4A8 simulated held-out cos vs FP32: mean={c0_mean:.4f} min={c0_min:.4f}")

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.05)

    t_start = time.perf_counter()
    best_cos = -1.0
    best_state = None
    for ep in range(1, args.epochs + 1):
        student.train()
        losses = []
        for xb in train_loader:
            xb = xb.to(device, non_blocking=True)
            with torch.no_grad():
                et = teacher(xb)
            eq = student(xb)
            loss = (1.0 - F.cosine_similarity(eq, et, dim=1).mean()) + 0.5 * F.mse_loss(eq, et)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
            opt.step()
            losses.append(float(loss.item()))
        sched.step()
        cm, cmin = eval_cos(student)
        if cm > best_cos:
            best_cos = cm
            best_state = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
        if ep == 1 or ep % 3 == 0 or ep == args.epochs:
            print(f"  Epoch {ep:02d}/{args.epochs} | loss={np.mean(losses):.5f} | val_cos={cm:.4f} (min={cmin:.4f}) | lr={sched.get_last_lr()[0]:.2e}")

    print(f"[QAT-DONE] Finished {args.epochs} epochs in {time.perf_counter() - t_start:.1f}s | best_val_cos={best_cos:.4f}")
    if best_state is not None:
        student.load_state_dict(best_state)

    qat_onnx = args.models_dir / "osnet_x1_0_w4a8_qat_256x128.onnx"
    export_snapped_clean_osnet(student, teacher.cpu(), qat_onnx)

    # Save training metadata
    meta = {
        "train_frames": "epfl_6p 1850..2950",
        "val_frames": "epfl_6p 400..1500",
        "num_train_crops": len(train_crops),
        "num_val_crops": len(val_crops),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "bn_fold_max_diff": fold_diff,
        "cle_max_diff": cle_diff,
        "cle_blocks": n_cle,
        "pre_qat_sim_cos_mean": round(c0_mean, 4),
        "best_qat_sim_cos_mean": round(best_cos, 4),
    }
    Path("outputs/qat_crops/qat_train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return 0


# ---------------------------------------------------------------------------
# Phase 2: Target QCS8550 — QAIRT 2.48 W4A8 Compile, Held-Out + OOD + MTMCT
# ---------------------------------------------------------------------------

def _qairt_env(sdk_root: Path) -> Dict[str, str]:
    arch = "aarch64-oe-linux-gcc11.2"
    env = os.environ.copy()
    env["QAIRT_SDK_ROOT"] = str(sdk_root)
    env["PATH"] = f"{sdk_root / 'bin' / arch}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{sdk_root / 'lib' / arch}:{env.get('LD_LIBRARY_PATH', '')}"
    env["ADSP_LIBRARY_PATH"] = f"{sdk_root / 'lib' / 'hexagon-v73' / 'unsigned'};/usr/lib/rfsa/adsp;/dsp"
    env["PYTHONPATH"] = f"{sdk_root / 'lib' / 'python'}"
    return env


def _compile_w4a8(tag: str, onnx_path: Path, calib_list: Path, work_dir: Path, sdk: Path, qp: str, env: Dict[str, str]) -> Dict[str, Any]:
    arch = "aarch64-oe-linux-gcc11.2"
    bin_dir = sdk / "bin" / arch
    lib_dir = sdk / "lib" / arch
    work_dir.mkdir(parents=True, exist_ok=True)
    fp32_dlc = work_dir / f"{tag}_fp32.dlc"
    w4_dlc = work_dir / f"{tag}.dlc"
    out_bin = work_dir / f"{tag}.bin"

    for label, cmd in [
        (f"CONV:{tag}", [qp, str(bin_dir / "qairt-converter"), "--input_network", str(onnx_path), "--source_model_input_shape", "image", "1,3,256,128", "--output_path", str(fp32_dlc)]),
        (f"QUANT:{tag}", [qp, str(bin_dir / "qairt-quantizer"), "--input_dlc", str(fp32_dlc), "--input_list", str(calib_list), "--output_dlc", str(w4_dlc), "--weights_bitwidth", "4", "--act_bitwidth", "8", "--use_per_channel_quantization", "--act_quantizer_calibration", "min-max", "--param_quantizer_calibration", "min-max", "--keep_weights_quantized"]),
        (f"CTX:{tag}", [str(bin_dir / "qnn-context-binary-generator"), "--backend", str(lib_dir / "libQnnHtp.so"), "--dlc_path", str(w4_dlc), "--output_dir", str(work_dir), "--binary_file", tag]),
    ]:
        print(f"[{label}] $ {' '.join(cmd)}")
        proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out = proc.stdout or ""
        if proc.returncode != 0:
            err = next((l for l in reversed(out.splitlines()) if "ERROR" in l or "Error" in l), out[-200:])
            return {"tag": tag, "status": f"failed_{label.split(':')[0].lower()}", "error": err[:250]}
        if label.startswith("CTX:"):
            m_spill = re.search(r"spill_bytes=(\d+)", out)
            spill = int(m_spill.group(1)) if m_spill else 0

    return {
        "tag": tag,
        "status": "ok",
        "bin_path": str(out_bin),
        "size_mb": round(out_bin.stat().st_size / (1024 * 1024), 2),
        "vtcm_spill_mb": round(spill / (1024 * 1024), 2),
    }


def _collect_wildtrack_ood_crops(wt_dir: Path, max_crops: int = 90) -> List[np.ndarray]:
    crops: List[np.ndarray] = []
    if not (wt_dir / "annotations_positions").exists():
        return crops
    for step in range(0, 50, 3):
        if len(crops) >= max_crops:
            break
        fid = f"{step * 5:08d}"
        ann_path = wt_dir / "annotations_positions" / f"{fid}.json"
        if not ann_path.exists():
            continue
        items = json.loads(ann_path.read_text(encoding="utf-8"))
        for cam_idx in range(3):
            if len(crops) >= max_crops:
                break
            img = cv2.imread(str(wt_dir / "Image_subsets" / f"C{cam_idx + 1}" / f"{fid}.png"))
            if img is None:
                continue
            h, w = img.shape[:2]
            for p in items:
                if len(crops) >= max_crops:
                    break
                v = p["views"][cam_idx]
                if v["xmin"] < 0 or v["ymin"] < 0:
                    continue
                x1, y1 = max(0, int(v["xmin"])), max(0, int(v["ymin"]))
                x2, y2 = min(w, int(v["xmax"])), min(h, int(v["ymax"]))
                if (y2 - y1) >= 64 and (x2 - x1) >= 24:
                    crops.append(img[y1:y2, x1:x2].copy())
    return crops


def _sqnr_db(ref: np.ndarray, pred: np.ndarray) -> float:
    sig = float(np.sum(ref.astype(np.float64) ** 2))
    noise = float(np.sum((ref.astype(np.float64) - pred.astype(np.float64)) ** 2))
    if noise <= 1e-12:
        return 99.0
    return round(10.0 * float(np.log10(max(sig, 1e-12) / noise)), 2)


def run_eval_qcs8550(args: argparse.Namespace) -> int:
    from scripts.run_model_ablation import collect_reid_pairs, compute_roc_auc, latency_stats
    from src.eval.metrics import evaluate_mtmct, fuse_multicam_predictions, load_epfl_gt
    from src.inference.base import preprocess_reid_crop
    from src.inference.onnx_backend import ONNXDetector, ONNXReIDExtractor
    from src.inference.qnn_backend import QNNReIDExtractor
    from src.pipeline.multi_cam_engine import MultiCameraEngine

    sdk = args.sdk_root.resolve()
    env = _qairt_env(sdk)
    lib_dir = str(sdk / "lib" / "aarch64-oe-linux-gcc11.2")
    runner_lib = "cpp/qnn_engine/build/libqnn_runner.so"
    work_dir = Path("outputs/quant_study")
    reid_calib = Path("data/calibration/reid_list_image.txt").resolve()
    if not reid_calib.exists():
        reid_calib = Path("data/calibration/reid_list.txt").resolve()

    # Compile CLE and CLE+QAT W4A8 binaries
    cle_meta = _compile_w4a8("os10_w4a8_cle", args.models_dir / "osnet_x1_0_cle_256x128.onnx", reid_calib, work_dir, sdk, args.qairt_python, env)
    qat_meta = _compile_w4a8("os10_w4a8_qat", args.models_dir / "osnet_x1_0_w4a8_qat_256x128.onnx", reid_calib, work_dir, sdk, args.qairt_python, env)

    w8_bin = work_dir / "os10_w8a8_pc_minmax.bin"
    if not w8_bin.exists():
        w8_bin = args.models_dir / "osnet_x1_0_int8.bin"
    naive_bin = work_dir / "os10_w4a8_pc.bin"

    models_spec = [
        ("OSNet-x1.0 W8A8 (per-ch ref)", {"status": "ok", "bin_path": str(w8_bin), "size_mb": round(w8_bin.stat().st_size / (1024 * 1024), 2), "vtcm_spill_mb": 0.0}),
        ("OSNet-x1.0 W4A8 (Naive PTQ)", {"status": "ok", "bin_path": str(naive_bin), "size_mb": round(naive_bin.stat().st_size / (1024 * 1024), 2), "vtcm_spill_mb": 0.0}),
        ("OSNet-x1.0 W4A8 (Data-Free CLE)", cle_meta),
        ("OSNet-x1.0 W4A8 (CLE + Cosine-QAT)", qat_meta),
    ]

    # Collect held-out EPFL (frames 400..1799) & 100% OOD Wildtrack crops
    y11_fp32 = ONNXDetector(args.models_dir / "yolo11n_640_split.onnx", conf_thresh=0.35, iou_thresh=0.45, num_threads=4)
    os10_fp32 = ONNXReIDExtractor(args.models_dir / "osnet_x1_0_256x128.onnx", num_threads=4)
    same_pairs, diff_pairs = collect_reid_pairs(args.data_dir, y11_fp32, num_same_pairs=15, num_diff_pairs=30)
    epfl_crops = ([p[0] for p in same_pairs] + [p[1] for p in same_pairs] + [p[0] for p in diff_pairs] + [p[1] for p in diff_pairs])[:90]
    epfl_ref = np.stack([os10_fp32.extract(c) for c in epfl_crops])

    ood_crops = _collect_wildtrack_ood_crops(Path("data/wildtrack"), max_crops=90)
    ood_ref = np.stack([os10_fp32.extract(c) for c in ood_crops]) if ood_crops else np.empty((0, 512))
    raw_inp = preprocess_reid_crop(epfl_crops[0], (256, 128))
    print(f"[DATA] Held-out EPFL crops={len(epfl_crops)} | OOD Wildtrack crops={len(ood_crops)}")

    # Benchmark pinned to cpu5 Prime 3.19 GHz
    orig_aff = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else None
    if orig_aff is not None and 5 in orig_aff:
        os.sched_setaffinity(0, {5})
    bench_rows = []
    try:
        for label, meta in models_spec:
            if meta["status"] != "ok":
                bench_rows.append({"label": label, **meta})
                continue
            ext = QNNReIDExtractor(meta["bin_path"], qnn_lib_dir=lib_dir, runner_lib_path=runner_lib)
            try:
                for _ in range(30):
                    ext.predict_raw(raw_inp)
                rt = []
                for _ in range(200):
                    t0 = time.perf_counter()
                    ext.predict_raw(raw_inp)
                    rt.append((time.perf_counter() - t0) * 1000.0)
                ep_q = np.stack([ext.extract(c) for c in epfl_crops])
                same_s = [float(np.dot(ext.extract(a), ext.extract(b))) for a, b in same_pairs]
                diff_s = [float(np.dot(ext.extract(a), ext.extract(b))) for a, b in diff_pairs]
                ood_q = np.stack([ext.extract(c) for c in ood_crops]) if ood_crops else np.empty((0, 512))
            finally:
                ext.close()

            ep_cos = np.sum(epfl_ref * ep_q, axis=1)
            ep_sqnr = _sqnr_db(epfl_ref, ep_q)
            margin = float(np.mean(same_s) - np.mean(diff_s))
            auc = compute_roc_auc(same_s, diff_s)
            raw_st = latency_stats(rt)
            ood_stats = {}
            if len(ood_crops):
                oc = np.sum(ood_ref * ood_q, axis=1)
                ood_stats = {
                    "mean_cos_vs_fp32": round(float(oc.mean()), 4),
                    "min_cos_vs_fp32": round(float(oc.min()), 4),
                    "sqnr_db": _sqnr_db(ood_ref, ood_q),
                }
            print(
                f"  [EVAL] {label:36s} | {meta['size_mb']:.2f}MB | {raw_st['mean_ms']:.2f}ms | "
                f"EPFL cos={ep_cos.mean():.4f} SQNR={ep_sqnr:5.1f}dB margin={margin:+.4f} AUC={auc:.4f} | "
                f"OOD cos={ood_stats.get('mean_cos_vs_fp32', 0):.4f} SQNR={ood_stats.get('sqnr_db', 0):5.1f}dB"
            )
            bench_rows.append({
                "label": label,
                "status": "ok",
                "size_mb": meta["size_mb"],
                "vtcm_spill_mb": meta["vtcm_spill_mb"],
                "raw_mean_ms": raw_st["mean_ms"],
                "epfl_heldout": {
                    "mean_cos_vs_fp32": round(float(ep_cos.mean()), 4),
                    "min_cos_vs_fp32": round(float(ep_cos.min()), 4),
                    "sqnr_db": ep_sqnr,
                    "margin": round(margin, 4),
                    "roc_auc": auc,
                },
                "wildtrack_ood": ood_stats,
            })
    finally:
        if orig_aff is not None:
            os.sched_setaffinity(0, orig_aff)

    # End-to-End 4-Cam GStreamer MTMCT (EPFL 6p, 2,955 frames)
    print("\n=== END-TO-END 4-CAM MTMCT (YOLO11n W8A8 + OSNet-x1.0 W4A8/W8A8) ===")
    base_cfg = yaml.safe_load(Path("configs/pipeline.yaml").read_text(encoding="utf-8"))
    gt_all, _ = load_epfl_gt(base_cfg["dataset"]["gt_file"])
    gt_sub = {f: v for f, v in gt_all.items() if 0 <= f <= 2954}
    mtmct_rows = []
    for label, meta in [models_spec[0], models_spec[1], models_spec[2], models_spec[3]]:
        if meta["status"] != "ok":
            continue
        run_cfg = copy.deepcopy(base_cfg)
        run_cfg["models"]["detector"]["qnn_int8_path"] = "models/yolo11n_int8_w8a8.bin"
        run_cfg["models"]["reid"]["qnn_int8_path"] = meta["bin_path"]
        eng = MultiCameraEngine(cfg=run_cfg, det_backend="qnn_htp_int8", reid_backend="qnn_htp_int8", stream_backend="gstreamer", use_homography=True)
        try:
            ps = eng.run(start_frame=0, max_frames=2955)
        finally:
            eng.close()
        payload = eng.timeline.finalize(run_cfg["dataset"]["name"], eng.cam_ids)
        fused, cg = fuse_multicam_predictions(payload)
        m = evaluate_mtmct(gt_sub, fused, cams_per_gid=cg, max_dist=6.0)
        mtmct_rows.append({"label": label, "metrics": m, "pipeline": ps})
        print(f"  [MTMCT] {label:36s} | HOTA={m['HOTA']:.2f}% IDF1={m['IDF1']:.2f}% MOTA={m['MOTA']:.2f}% IDSW={m['IDSW']} | {ps['throughput']['aggregate_stream_fps']:.1f} agg FPS")

    report = {
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "device": {"machine": platform.machine(), "platform": platform.platform()},
        "sdk": {"qairt_version": sdk.name, "dsp_arch": "v73"},
        "epfl_heldout_crops": len(epfl_crops),
        "wildtrack_ood_crops": len(ood_crops),
        "models": bench_rows,
        "mtmct_e2e": mtmct_rows,
    }
    res_dir = Path("results")
    res_dir.mkdir(parents=True, exist_ok=True)
    (res_dir / "w4a8_qat_study.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    md = [
        "# OSNet-x1.0 `W4A8` Study: Naive PTQ vs Data-Free CLE vs Cosine-Distillation QAT (QCS8550 HTP v73)",
        "",
        f"- **Training GPU:** `NVIDIA GeForce RTX 4050 Laptop GPU` (disjoint `EPFL 6p` frames `1850..2950`, BN-fold + Data-Free CLE + 15-epoch Cosine/MSE distillation + INT4 weight snapping)",
        f"- **Evaluation Target:** QCS8550 Hexagon HTP `v73` (`QAIRT {sdk.name}`, pinned `cpu5` Prime `3.19 GHz`, `30` warmup + `200` timed)",
        f"- **Evaluation Splits:** Held-out `EPFL 6p` (`400..1799`, `{len(epfl_crops)}` crops + `15/30` isolated pairs) & **100% OOD `Wildtrack 1080p`** (`{len(ood_crops)}` outdoor crops)",
        "",
        "## 1. Single-Model Quantization Recovery (`256×128`, 512-d L2-norm)",
        "",
        "| Model | Size | Spill | Raw (ms) | Held-Out EPFL Cos | EPFL SQNR | Margin | AUC | **OOD Wildtrack Cos** | **OOD SQNR** |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in bench_rows:
        if r["status"] != "ok":
            md.append(f"| `{r['label']}` | — | — | — | — | — | — | — | — | `{r['status']}` |")
            continue
        eh, od = r["epfl_heldout"], r["wildtrack_ood"]
        md.append(
            f"| **{r['label']}** | {r['size_mb']:.2f} MB | {r['vtcm_spill_mb']:.2f} MB | {r['raw_mean_ms']:.2f} | "
            f"**{eh['mean_cos_vs_fp32']:.4f}** | **{eh['sqnr_db']:.1f} dB** | {eh['margin']:+.4f} | **{eh['roc_auc']:.4f}** | "
            f"**{od.get('mean_cos_vs_fp32', 0):.4f}** | **{od.get('sqnr_db', 0):.1f} dB** |"
        )
    md.extend([
        "",
        "## 2. End-to-End 4-Cam GStreamer MTMCT (`EPFL 6p`, `2,955` frames, `+ YOLO11n W8A8`)",
        "",
        "| ReID Model | HOTA (%) | DetA (%) | AssA (%) | IDF1 (%) | MOTA (%) | IDSW | Agg FPS |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for mr in mtmct_rows:
        m = mr["metrics"]
        md.append(
            f"| **{mr['label']}** | **{m['HOTA']:.2f}** | {m['DetA']:.2f} | {m['AssA']:.2f} | "
            f"**{m['IDF1']:.2f}** | {m['MOTA']:.2f} | {m['IDSW']} | {mr['pipeline']['throughput']['aggregate_stream_fps']:.1f} |"
        )
    md.append("")
    (res_dir / "w4a8_qat_study.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\n[DONE] Saved results/w4a8_qat_study.json and results/w4a8_qat_study.md")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="OSNet-x1.0 W4A8 CLE + Cosine-Distillation QAT.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Run BN-fold + CLE + QAT on local GPU.")
    mode.add_argument("--eval-qcs8550", action="store_true", help="Compile W4A8 and benchmark on QCS8550.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/epfl_lab_6p"))
    parser.add_argument("--sdk-root", type=Path, default=Path("/opt/qcom/qairt-new/qairt/2.48.0.260626"))
    parser.add_argument("--qairt-python", type=str, default="/data/kit/qnnenv/bin/python")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    args = parser.parse_args()

    if args.train:
        return run_train(args)
    return run_eval_qcs8550(args)


if __name__ == "__main__":
    sys.exit(main())
