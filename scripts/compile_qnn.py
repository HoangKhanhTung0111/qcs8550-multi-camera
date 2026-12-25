"""Compile YOLOv8n and OSNet-x0.25 ONNX models to QNN HTP v73 context binaries (.bin) on QCS8550 (QAIRT 2.48)."""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import onnx

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.base import preprocess_reid_crop, preprocess_yolo
from src.inference.onnx_backend import ONNXDetector


def qairt_env(sdk_root: Path) -> Dict[str, str]:
    arch = "aarch64-oe-linux-gcc11.2"
    env = os.environ.copy()
    env["QAIRT_SDK_ROOT"] = str(sdk_root)
    env["PATH"] = f"{sdk_root / 'bin' / arch}:{env.get('PATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{sdk_root / 'lib' / arch}:{env.get('LD_LIBRARY_PATH', '')}"
    env["ADSP_LIBRARY_PATH"] = f"{sdk_root / 'lib' / 'hexagon-v73' / 'unsigned'};/usr/lib/rfsa/adsp;/dsp"
    env["PYTHONPATH"] = f"{sdk_root / 'lib' / 'python'}"
    return env


def run_cmd(cmd: List[str], env: Dict[str, str], label: str) -> str:
    print(f"\n[{label}] $ {' '.join(cmd)}")
    proc = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.stdout:
        tail = "\n".join(proc.stdout.splitlines()[-25:])
        print(tail)
    if proc.returncode != 0:
        raise RuntimeError(f"[{label}] failed with exit code {proc.returncode}")
    return proc.stdout


def sanitize_onnx_value_info(onnx_path: Path) -> Path:
    """Strip duplicate IO tensor entries from graph.value_info for strict ONNX IR compliance."""
    model = onnx.load(str(onnx_path))
    io_names = {t.name for t in model.graph.input} | {t.name for t in model.graph.output}
    kept = [vi for vi in model.graph.value_info if vi.name not in io_names]
    if len(kept) != len(model.graph.value_info):
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept)
        clean_path = onnx_path.with_name(f"{onnx_path.stem}_clean.onnx")
        onnx.save(model, str(clean_path))
        print(f"[CLEAN] Stripped duplicate value_info IO entries -> {clean_path.name}")
        return clean_path
    return onnx_path


def parse_dlc_input_info(dlc_path: Path, sdk_root: Path, qairt_python: str, env: Dict[str, str]) -> Tuple[str, Tuple[int, ...]]:
    arch = "aarch64-oe-linux-gcc11.2"
    out = run_cmd([qairt_python, str(sdk_root / "bin" / arch / "qairt-dlc-info"), "-i", str(dlc_path)], env, f"DLC-INFO:{dlc_path.name}")
    # Parse input table line such as: | images | 0 | 1,640,640,3 | input | ...
    for line in out.splitlines():
        if "|" in line and "input" in line.lower() and "dims" not in line.lower():
            parts = [p.strip() for p in line.split("|") if p.strip()]
            if len(parts) >= 3 and re.fullmatch(r"\d+(?:,\d+)+", parts[2]):
                dims = tuple(int(x) for x in parts[2].split(","))
                return parts[0], dims
    # Fallback regex across lines
    m = re.search(r"Input\s+Name[:\s]+(\S+).*?Dimensions[:\s]+([\d,x\s]+)", out, re.S | re.I)
    if m:
        name = m.group(1).strip()
        dims = tuple(int(x) for x in re.findall(r"\d+", m.group(2)))
        return name, dims
    raise RuntimeError(f"Could not parse DLC input info from {dlc_path}:\n{out}")


def generate_calib_raws(
    data_dir: Path,
    calib_dir: Path,
    yolo_onnx: Path,
    yolo_in_name: str,
    yolo_in_dims: Tuple[int, ...],
    reid_in_name: str,
    reid_in_dims: Tuple[int, ...],
    num_yolo: int = 60,
    max_reid: int = 100,
) -> Tuple[Path, Path, int, int]:
    yolo_raw_dir = calib_dir / "yolo_raw"
    reid_raw_dir = calib_dir / "reid_raw"
    yolo_raw_dir.mkdir(parents=True, exist_ok=True)
    reid_raw_dir.mkdir(parents=True, exist_ok=True)

    detector = ONNXDetector(yolo_onnx, conf_thresh=0.35, num_threads=4)
    yolo_nhwc = len(yolo_in_dims) == 4 and yolo_in_dims[-1] == 3 and yolo_in_dims[1] != 3
    reid_nhwc = len(reid_in_dims) == 4 and reid_in_dims[-1] == 3 and reid_in_dims[1] != 3
    print(f"[CALIB] Layout | yolo_nhwc={yolo_nhwc} ({yolo_in_dims}) | reid_nhwc={reid_nhwc} ({reid_in_dims})")

    yolo_lines: List[str] = []
    reid_lines: List[str] = []
    per_cam = max(1, num_yolo // 4)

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
            y_nchw, _, _, _ = preprocess_yolo(frame, (640, 640))
            y_arr = np.transpose(y_nchw, (0, 2, 3, 1)) if yolo_nhwc else y_nchw
            y_path = (yolo_raw_dir / f"y_{len(yolo_lines):03d}.raw").resolve()
            np.ascontiguousarray(y_arr, dtype=np.float32).tofile(y_path)
            yolo_lines.append(f"{yolo_in_name}:={y_path}")

            if len(reid_lines) < max_reid:
                dets = detector.detect(frame)
                for d in dets:
                    if len(reid_lines) >= max_reid:
                        break
                    if (d.y2 - d.y1) >= 48 and (d.x2 - d.x1) >= 20:
                        crop = frame[int(d.y1) : int(d.y2), int(d.x1) : int(d.x2)]
                        if crop.size == 0:
                            continue
                        r_nchw = preprocess_reid_crop(crop, (256, 128))
                        r_arr = np.transpose(r_nchw, (0, 2, 3, 1)) if reid_nhwc else r_nchw
                        r_path = (reid_raw_dir / f"r_{len(reid_lines):03d}.raw").resolve()
                        np.ascontiguousarray(r_arr, dtype=np.float32).tofile(r_path)
                        reid_lines.append(f"{reid_in_name}:={r_path}")
        cap.release()

    yolo_list = (calib_dir / "yolo_list.txt").resolve()
    reid_list = (calib_dir / "reid_list.txt").resolve()
    yolo_list.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
    reid_list.write_text("\n".join(reid_lines) + "\n", encoding="utf-8")
    print(f"[OK] Calibration lists written: yolo={len(yolo_lines)} samples, reid={len(reid_lines)} samples")
    return yolo_list, reid_list, len(yolo_lines), len(reid_lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compile ONNX models to QNN HTP v73 context binaries on QCS8550.")
    parser.add_argument("--sdk-root", type=Path, default=Path("/opt/qcom/qairt-new/qairt/2.48.0.260626"))
    parser.add_argument("--qairt-python", type=str, default="/data/kit/qnnenv/bin/python")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/epfl_lab_6p"))
    parser.add_argument("--calib-dir", type=Path, default=Path("data/calibration"))
    parser.add_argument("--configs-dir", type=Path, default=Path("configs"))
    parser.add_argument("--results-json", type=Path, default=Path("results/qnn_compile_info.json"))
    parser.add_argument("--yolo-act-bitwidth", type=int, default=8, choices=[8, 16])
    parser.add_argument("--skip-convert", action="store_true")
    parser.add_argument("--only-yolo-int8", action="store_true")
    parser.add_argument("--only-yolo-split-w8a8", action="store_true")
    args = parser.parse_args()

    arch = "aarch64-oe-linux-gcc11.2"
    sdk = args.sdk_root.resolve()
    env = qairt_env(sdk)
    bin_dir = sdk / "bin" / arch
    lib_dir = sdk / "lib" / arch

    yolo_onnx = sanitize_onnx_value_info(args.models_dir / "yolov8n_640.onnx")
    yolo_split_onnx = args.models_dir / "yolov8n_640_split.onnx"
    reid_onnx = sanitize_onnx_value_info(args.models_dir / "osnet_x0_25_256x128.onnx")

    if args.only_yolo_split_w8a8:
        split_fp32_dlc = args.models_dir / "yolov8n_split_fp32.dlc"
        split_w8a8_dlc = args.models_dir / "yolov8n_split_w8a8.dlc"
        run_cmd(
            [
                args.qairt_python,
                str(bin_dir / "qairt-converter"),
                "--input_network", str(yolo_split_onnx),
                "--source_model_input_shape", "images", "1,3,640,640",
                "--output_path", str(split_fp32_dlc),
            ],
            env,
            "CONVERT:yolov8n_split",
        )
        yolo_list = (args.calib_dir / "yolo_list.txt").resolve()
        if not yolo_list.exists():
            raise RuntimeError(f"Missing calibration list: {yolo_list}")
        run_cmd(
            [
                args.qairt_python,
                str(bin_dir / "qairt-quantizer"),
                "--input_dlc", str(split_fp32_dlc),
                "--input_list", str(yolo_list),
                "--output_dlc", str(split_w8a8_dlc),
                "--weights_bitwidth", "8",
                "--act_bitwidth", "8",
                "--use_per_channel_quantization",
            ],
            env,
            "QUANT:yolov8n_split_w8a8",
        )
        out_bin = args.models_dir / "yolov8n_int8_w8a8.bin"
        ctx_out = run_cmd(
            [
                str(bin_dir / "qnn-context-binary-generator"),
                "--backend", str(lib_dir / "libQnnHtp.so"),
                "--dlc_path", str(split_w8a8_dlc),
                "--output_dir", str(args.models_dir),
                "--binary_file", out_bin.stem,
            ],
            env,
            "CTX:yolov8n_int8_w8a8.bin",
        )
        m_spill = re.search(r"spill_bytes=(\d+)", ctx_out)
        spill = int(m_spill.group(1)) if m_spill else 0
        meta = json.loads(args.results_json.read_text(encoding="utf-8")) if args.results_json.exists() else {}
        models_meta = meta.setdefault("models", {})
        models_meta["yolov8n_int8_w8a8.bin"] = {
            "precision": "w8a8_split_head",
            "source_dlc": str(split_w8a8_dlc),
            "size_bytes": out_bin.stat().st_size,
            "size_mb": round(out_bin.stat().st_size / (1024 * 1024), 2),
            "vtcm_spill_bytes": spill,
        }
        args.results_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"[OK] Built {out_bin} ({models_meta['yolov8n_int8_w8a8.bin']['size_mb']:.2f} MB, spill_bytes={spill})")
        return 0

    yolo_fp32_dlc = args.models_dir / "yolov8n_fp32.dlc"
    reid_fp32_dlc = args.models_dir / "osnet_x0_25_fp32.dlc"
    yolo_int8_dlc = args.models_dir / "yolov8n_int8.dlc"
    reid_int8_dlc = args.models_dir / "osnet_x0_25_int8.dlc"

    # Step 1: ONNX -> FP32 DLC
    if not args.skip_convert and not args.only_yolo_int8:
        run_cmd(
            [
                args.qairt_python,
                str(bin_dir / "qairt-converter"),
                "--input_network", str(yolo_onnx),
                "--source_model_input_shape", "images", "1,3,640,640",
                "--output_path", str(yolo_fp32_dlc),
            ],
            env,
            "CONVERT:yolov8n",
        )
        run_cmd(
            [
                args.qairt_python,
                str(bin_dir / "qairt-converter"),
                "--input_network", str(reid_onnx),
                "--source_model_input_shape", "image", "1,3,256,128",
                "--output_path", str(reid_fp32_dlc),
            ],
            env,
            "CONVERT:osnet_x0_25",
        )

    # Inspect actual DLC input names/layouts so calibration matches exactly
    yolo_in_name, yolo_in_dims = parse_dlc_input_info(yolo_fp32_dlc, sdk, args.qairt_python, env)
    reid_in_name, reid_in_dims = parse_dlc_input_info(reid_fp32_dlc, sdk, args.qairt_python, env)

    # Step 2: Generate calibration .raw files matching DLC input layout
    if args.only_yolo_int8 and (args.calib_dir / "yolo_list.txt").exists():
        yolo_list = (args.calib_dir / "yolo_list.txt").resolve()
        reid_list = (args.calib_dir / "reid_list.txt").resolve()
        n_yolo = sum(1 for ln in yolo_list.read_text().splitlines() if ln.strip())
        n_reid = sum(1 for ln in reid_list.read_text().splitlines() if ln.strip())
    else:
        yolo_list, reid_list, n_yolo, n_reid = generate_calib_raws(
            args.data_dir,
            args.calib_dir,
            args.models_dir / "yolov8n_640.onnx",
            yolo_in_name,
            yolo_in_dims,
            reid_in_name,
            reid_in_dims,
        )

    # Step 3: Quantize DLCs
    run_cmd(
        [
            args.qairt_python,
            str(bin_dir / "qairt-quantizer"),
            "--input_dlc", str(yolo_fp32_dlc),
            "--input_list", str(yolo_list),
            "--output_dlc", str(yolo_int8_dlc),
            "--weights_bitwidth", "8",
            "--act_bitwidth", str(args.yolo_act_bitwidth),
            "--use_per_channel_quantization",
        ],
        env,
        f"QUANT:yolov8n_w8a{args.yolo_act_bitwidth}",
    )
    if not args.only_yolo_int8:
        run_cmd(
            [
                args.qairt_python,
                str(bin_dir / "qairt-quantizer"),
                "--input_dlc", str(reid_fp32_dlc),
                "--input_list", str(reid_list),
                "--output_dlc", str(reid_int8_dlc),
                "--weights_bitwidth", "8",
                "--act_bitwidth", "8",
                "--use_per_channel_quantization",
            ],
            env,
            "QUANT:osnet_x0_25_w8a8",
        )

    # Step 4: Generate HTP v73 context binaries (.bin)
    cfg_fp16 = args.configs_dir / "htp_backend_fp16.json"
    cfg_int8 = args.configs_dir / "htp_backend_int8.json"
    ctx_gen = str(bin_dir / "qnn-context-binary-generator")
    htp_so = str(lib_dir / "libQnnHtp.so")
    model_dlc_so = str(lib_dir / "libQnnModelDlc.so")

    builds = [
        ("yolov8n_fp16.bin", yolo_fp32_dlc, cfg_fp16, "fp16"),
        ("yolov8n_int8.bin", yolo_int8_dlc, cfg_int8, f"w8a{args.yolo_act_bitwidth}"),
    ]
    if not args.only_yolo_int8:
        builds.extend([
            ("osnet_x0_25_fp16.bin", reid_fp32_dlc, cfg_fp16, "fp16"),
            ("osnet_x0_25_int8.bin", reid_int8_dlc, cfg_int8, "w8a8"),
        ])
    else:
        builds = [b for b in builds if b[0] == "yolov8n_int8.bin"]

    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    meta = {}
    if args.results_json.exists():
        try:
            meta = json.loads(args.results_json.read_text(encoding="utf-8"))
        except Exception:
            meta = {}
    meta["qairt_sdk_version"] = sdk.name
    meta["dsp_arch"] = "v73"
    meta["soc"] = "QCS8550"
    meta["calibration_samples"] = {"yolov8n": n_yolo, "osnet_x0_25": n_reid}
    models_meta = meta.setdefault("models", {})

    for bin_name, dlc_path, cfg_path, precision in builds:
        out_bin = args.models_dir / bin_name
        cmd = [
            ctx_gen,
            "--backend", htp_so,
            "--dlc_path", str(dlc_path),
            "--output_dir", str(args.models_dir),
            "--binary_file", out_bin.stem,
        ]
        # Note: QAIRT 2.48 qnn-context-binary-generator with --dlc_path selects HTP v73 defaults cleanly without ext config.
        run_cmd(cmd, env, f"CTX:{bin_name}")
        if not out_bin.exists():
            raise RuntimeError(f"Expected context binary not created: {out_bin}")
        models_meta[bin_name] = {
            "precision": precision,
            "source_dlc": str(dlc_path),
            "config_file": str(cfg_path),
            "size_bytes": out_bin.stat().st_size,
            "size_mb": round(out_bin.stat().st_size / (1024 * 1024), 2),
        }
        print(f"[OK] Built {out_bin} ({models_meta[bin_name]['size_mb']:.2f} MB)")

    args.results_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved compile metadata to {args.results_json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
