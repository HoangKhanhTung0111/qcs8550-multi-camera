"""Download and inspect the EPFL indoor multi-camera pedestrian dataset (Laboratory 6p)."""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

import cv2

DATASET_FILES = {
    "6p-c0.avi": "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c0.avi",
    "6p-c1.avi": "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c1.avi",
    "6p-c2.avi": "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c2.avi",
    "6p-c3.avi": "https://documents.epfl.ch/groups/c/cv/cvlab-pom-video1/www/6p-c3.avi",
    "calibration-6p.txt": "https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/calibration-6p.txt",
    "gt_lab_6p.txt": "https://www.epfl.ch/labs/cvlab/wp-content/uploads/2018/08/gt_lab_6p.txt",
}

USER_AGENT = "Mozilla/5.0 (compatible; qcs8550-multi-camera/1.0)"


def download_file(url: str, dst: Path) -> None:
    if dst.exists() and dst.stat().st_size > 0:
        size_mb = dst.stat().st_size / (1024 * 1024)
        print(f"[SKIP] {dst.name} already exists ({size_mb:.2f} MB)")
        return

    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    print(f"[DOWN] {dst.name} <- {url}")

    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp_path, "wb") as fh:
        total = int(resp.headers.get("Content-Length", "0") or "0")
        downloaded = 0
        chunk_size = 1024 * 256
        last_pct = -1
        while True:
            chunk = resp.read(chunk_size)
            if not chunk:
                break
            fh.write(chunk)
            downloaded += len(chunk)
            if total > 0:
                pct = int(downloaded * 100 / total)
                if pct >= last_pct + 20 or pct == 100:
                    print(f"       {pct:3d}% ({downloaded / (1024 * 1024):.1f}/{total / (1024 * 1024):.1f} MB)")
                    last_pct = pct

    if total > 0 and downloaded != total:
        tmp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Incomplete download for {dst.name}: got {downloaded} bytes, expected {total} bytes")

    tmp_path.replace(dst)
    print(f"[OK]   {dst.name} ({dst.stat().st_size / (1024 * 1024):.2f} MB)")


def inspect_video(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {path}")
    info = {
        "file": path.name,
        "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        "fps": round(float(cap.get(cv2.CAP_PROP_FPS)), 3),
        "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        "size_bytes": path.stat().st_size,
    }
    cap.release()
    return info


def parse_gt_summary(gt_path: Path) -> dict:
    lines = [ln.strip() for ln in gt_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]
    numeric_rows = []
    for ln in lines:
        parts = ln.split()
        try:
            numeric_rows.append([float(x) for x in parts])
        except ValueError:
            continue

    summary = {
        "file": gt_path.name,
        "total_lines": len(lines),
        "numeric_rows": len(numeric_rows),
        "sample_lines": lines[:5],
    }
    if numeric_rows:
        col_counts = sorted({len(r) for r in numeric_rows})
        summary["column_counts"] = col_counts
        if len(numeric_rows[0]) >= 2:
            summary["col0_range"] = [min(r[0] for r in numeric_rows), max(r[0] for r in numeric_rows)]
            summary["col1_unique_count"] = len({int(r[1]) for r in numeric_rows})
    return summary


def parse_calibration_summary(calib_path: Path) -> dict:
    text = calib_path.read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    return {
        "file": calib_path.name,
        "total_lines": len(lines),
        "preview": lines[:10],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Download and inspect EPFL Laboratory (6p) dataset.")
    parser.add_argument("--output-dir", type=Path, default=Path("data/epfl_lab_6p"))
    parser.add_argument("--skip-download", action="store_true")
    args = parser.parse_args()

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_download:
        for fname, url in DATASET_FILES.items():
            download_file(url, out_dir / fname)

    videos = {}
    for cam_idx in range(4):
        fname = f"6p-c{cam_idx}.avi"
        videos[f"c{cam_idx}"] = inspect_video(out_dir / fname)

    dataset_info = {
        "dataset": "epfl_lab_6p",
        "description": "EPFL CVLab Indoor Laboratory Multi-Camera Pedestrian dataset (4 synchronized cameras, up to 6 people)",
        "cameras": videos,
        "ground_truth": parse_gt_summary(out_dir / "gt_lab_6p.txt"),
        "calibration": parse_calibration_summary(out_dir / "calibration-6p.txt"),
    }

    info_path = out_dir / "dataset_info.json"
    info_path.write_text(json.dumps(dataset_info, indent=2), encoding="utf-8")
    print(f"\n[INFO] Wrote {info_path}")
    for cam_id, v in videos.items():
        print(f"       {cam_id}: {v['width']}x{v['height']} @ {v['fps']} fps, {v['frame_count']} frames")
    print(f"       GT lines: {dataset_info['ground_truth']['total_lines']} (numeric: {dataset_info['ground_truth']['numeric_rows']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
