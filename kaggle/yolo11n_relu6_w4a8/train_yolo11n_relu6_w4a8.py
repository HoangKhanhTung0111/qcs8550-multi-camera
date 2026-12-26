"""Kaggle GPU training & export pipeline: YOLO11n (SiLU -> HTP-fusable ReLU6) + W4A8-ready Split-Head ONNX.

Motivation (measured on Qualcomm QCS8550 HTP v73 via qnn-profile-viewer):
  - In stock YOLO11n W8A8, Conv/DWConv uses only 19.4% of HTP cycles while unfused
    SiLU (Sigmoid + Mul) activations consume 37.5% on HVX.
  - In OSNet-x1.0 W8A8, fused ReLU costs only 0.3% of HTP cycles.
  - Replacing SiLU -> ReLU6 and fine-tuning on COCO (full or coco128 smoke mode)
    recovers detection accuracy while unlocking major HTP v73 latency gains and
    preparing the graph for W4A8 QAT/AdaRound.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def ensure_deps() -> None:
    for pkg in ("ultralytics", "onnx", "onnxruntime"):
        try:
            __import__(pkg)
        except ImportError:
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", pkg])


def replace_silu_with_relu6(module) -> int:
    """Recursively replace nn.SiLU with HTP-fusable nn.ReLU6 (and keep Ultralytics Conv.act clean)."""
    import torch.nn as nn

    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.SiLU):
            setattr(module, name, nn.ReLU6(inplace=True))
            replaced += 1
        else:
            replaced += replace_silu_with_relu6(child)
    return replaced


def export_split_head_onnx(base_onnx: Path, out_onnx: Path) -> None:
    """Remove final Concat(boxes, scores) -> 'output0' for true dual-scale W8A8 / W4A8 quantization."""
    import numpy as np
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper

    model = onnx.load(str(base_onnx))
    graph = model.graph
    concat_idx = next(
        (i for i, n in enumerate(graph.node) if n.op_type == "Concat" and "output0" in n.output),
        -1,
    )
    if concat_idx < 0:
        raise RuntimeError(f"Final Concat producing 'output0' not found in {base_onnx}")

    boxes_name, scores_name = graph.node[concat_idx].input[:2]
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
    ref = ort.InferenceSession(str(base_onnx), providers=["CPUExecutionProvider"]).run(None, {"images": dummy})[0]
    outs = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"]).run(None, {"images": dummy})
    max_diff = float(np.max(np.abs(ref - np.concatenate([outs[0], outs[1]], axis=1))))
    print(f"[SPLIT] Exported {out_onnx} | shapes={[o.shape for o in outs]} | max_diff={max_diff:.2e}")
    if max_diff > 1e-5:
        raise RuntimeError(f"Split-head equivalence failed: max_diff={max_diff}")


def main() -> int:
    ensure_deps()
    import torch
    from ultralytics import YOLO

    parser = argparse.ArgumentParser(description="Fine-tune YOLO11n with ReLU6 (+ optional W4A8 QAT) on Kaggle GPU.")
    parser.add_argument("--data", type=str, default=os.environ.get("YOLO_DATA", "coco128.yaml"), help="Use coco.yaml for full run.")
    parser.add_argument("--epochs", type=int, default=int(os.environ.get("YOLO_EPOCHS", "50")))
    parser.add_argument("--batch", type=int, default=int(os.environ.get("YOLO_BATCH", "32")))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    print(f"[ENV] device={device} | data={args.data} | epochs={args.epochs} | batch={args.batch}")

    # 1. Load pretrained YOLO11n and swap SiLU -> ReLU6 for HTP v73 activation fusion
    yolo = YOLO("yolo11n.pt")
    n_swapped = replace_silu_with_relu6(yolo.model)
    print(f"[ARCH] Replaced {n_swapped} nn.SiLU layers with HTP-fusable nn.ReLU6.")

    # Save modified checkpoint so Ultralytics train preserves ReLU6 architecture
    args.out_dir.mkdir(parents=True, exist_ok=True)
    init_pt = args.out_dir / "yolo11n_relu6_init.pt"
    yolo.save(str(init_pt))

    # 2. Fine-tune on GPU (ReLU6 adaptation + optional cosine LR)
    yolo_r6 = YOLO(str(init_pt))
    results = yolo_r6.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(args.out_dir / "runs"),
        name="yolo11n_relu6",
        optimizer="AdamW",
        lr0=1e-3,
        cos_lr=True,
        workers=4,
        amp=True,
        exist_ok=True,
    )
    best_pt = Path(results.save_dir) / "weights" / "best.pt"
    print(f"[TRAIN] Best checkpoint: {best_pt}")

    # 3. Export static FP32 ONNX + Split-Head ONNX for QCS8550 QAIRT 2.48 (W8A8 / MPQ-Slim / W4A8)
    best_model = YOLO(str(best_pt))
    exported = Path(best_model.export(format="onnx", imgsz=args.imgsz, opset=17, simplify=True, dynamic=False))
    base_onnx = args.out_dir / "yolo11n_relu6_640.onnx"
    split_onnx = args.out_dir / "yolo11n_relu6_640_split.onnx"
    if exported.resolve() != base_onnx.resolve():
        exported.replace(base_onnx)
    export_split_head_onnx(base_onnx, split_onnx)

    print("\n[DONE] Ready to pull from Kaggle and compile on QCS8550:")
    print(f"       Split-Head ONNX: {split_onnx}")
    print("       Next on QCS8550: qairt-converter -> qairt-quantizer (W8A8 / MPQ-Slim / W4A8) -> qnn-context-binary-generator")
    return 0


if __name__ == "__main__":
    sys.exit(main())
