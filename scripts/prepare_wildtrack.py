"""Stream a calibrated 7-camera 1080p Wildtrack subset directly via HTTP Range (no 6.34 GB full download).

Handles macOS ZIP64 header_offset quirk in EPFL's Wildtrack_dataset_full.zip where entries stored
in the first 4 GB have 2**32 added to their central-directory header_offset and streaming local
headers store compress_size=0.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import io
import json
import struct
import sys
import urllib.request
import zipfile
import zlib
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.reid.geometry import HomographyProjector

WILDTRACK_URL = (
    "https://documents.epfl.ch/groups/c/cv/cvlab-unit/www/data/Wildtrack/Wildtrack_dataset_full.zip"
)
ZIP64_SHIFT = 1 << 32
USER_AGENT = "Mozilla/5.0 (compatible; qcs8550-multi-camera/1.0)"
GRID_W = 480


class HTTPRangeFile(io.IOBase):
    """Minimal seekable HTTP Range file reader compatible with zipfile.ZipFile (including ZIP64)."""

    def __init__(self, url: str) -> None:
        super().__init__()
        self.url = url
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req, timeout=20) as resp:
            self.size = int(resp.headers["Content-Length"])
        self.pos = 0

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence: {whence}")
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        req = urllib.request.Request(
            self.url, headers={"Range": f"bytes={self.pos}-{end}", "User-Agent": USER_AGENT}
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            data = resp.read()
        self.pos += len(data)
        return data


def _http_range_get(url: str, start: int, length: int, retries: int = 3) -> bytes:
    end = start + length - 1
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"Range": f"bytes={start}-{end}", "User-Agent": USER_AGENT}
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if len(data) != length:
                raise RuntimeError(f"Short read: got {len(data)}, expected {length}")
            return data
        except Exception as exc:
            last_err = exc
            if attempt + 1 == retries:
                raise
    raise RuntimeError(f"HTTP range request failed: {last_err}")


def extract_zip_entry(url: str, info: zipfile.ZipInfo, dst: Path) -> int:
    if dst.exists() and dst.stat().st_size == info.file_size and info.file_size > 0:
        return 0
    dst.parent.mkdir(parents=True, exist_ok=True)

    candidates = []
    if info.header_offset >= ZIP64_SHIFT:
        candidates.append(info.header_offset - ZIP64_SHIFT)
    candidates.append(info.header_offset)

    chosen_off = -1
    hdr = b""
    for off in candidates:
        probe = _http_range_get(url, off, 30)
        if probe[:4] != b"PK\x03\x04":
            continue
        _, _, _, method, _, _, _, _, _, fnlen, exlen = struct.unpack("<4sHHHHHIIIHH", probe)
        meta = _http_range_get(url, off, 30 + fnlen + exlen)
        fname = meta[30 : 30 + fnlen].decode("utf-8", errors="ignore")
        if fname == info.filename:
            chosen_off = off
            hdr = meta
            break

    if chosen_off < 0:
        raise RuntimeError(f"Could not locate valid PK header for {info.filename} (offset={info.header_offset})")

    _, _, _, method, _, _, _, _, _, fnlen, exlen = struct.unpack("<4sHHHHHIIIHH", hdr[:30])
    body_start = chosen_off + 30 + fnlen + exlen
    comp_bytes = _http_range_get(url, body_start, info.compress_size)
    raw = zlib.decompress(comp_bytes, -15) if method == 8 else comp_bytes
    if len(raw) != info.file_size:
        raise RuntimeError(f"Size mismatch for {info.filename}: got {len(raw)}, expected {info.file_size}")

    tmp = dst.with_suffix(dst.suffix + ".part")
    tmp.write_bytes(raw)
    tmp.replace(dst)
    return info.compress_size


def verify_calibration(out_dir: Path) -> Dict[str, float]:
    projector = HomographyProjector.from_wildtrack(out_dir / "calibrations")
    ann_path = out_dir / "annotations_positions" / "00000000.json"
    ann = json.loads(ann_path.read_text(encoding="utf-8"))

    errs_by_cam: Dict[str, List[float]] = {f"c{i}": [] for i in range(7)}
    for person in ann:
        pos_id = int(person["positionID"])
        gt_x = -3.0 + 0.025 * (pos_id % GRID_W)
        gt_y = -9.0 + 0.025 * (pos_id // GRID_W)
        for v in person["views"]:
            if v["xmin"] < 0 or v["ymin"] < 0:
                continue
            cam_id = f"c{int(v['viewNum'])}"
            box = np.array([v["xmin"], v["ymin"], v["xmax"], v["ymax"]], dtype=np.float32)
            gp = projector.project_footpoint(cam_id, box)
            if gp is not None:
                errs_by_cam[cam_id].append(float(np.hypot(gp[0] - gt_x, gp[1] - gt_y)))

    summary: Dict[str, float] = {}
    all_errs: List[float] = []
    print("\n[SANITY] Wildtrack calibration footpoint error on frame 00000000.json:")
    for cam_id in sorted(errs_by_cam.keys()):
        arr = errs_by_cam[cam_id]
        mean_err = float(np.mean(arr)) if arr else -1.0
        summary[cam_id] = round(mean_err, 3)
        all_errs.extend(arr)
        print(f"         {cam_id}: n={len(arr):2d} | mean_err={mean_err:.3f} m")
    overall = float(np.mean(all_errs)) if all_errs else 99.0
    print(f"         OVERALL: n={len(all_errs)} | mean_err={overall:.3f} m")
    if overall > 0.50:
        raise RuntimeError(f"Wildtrack calibration sanity check failed: overall mean_err={overall:.3f} m (> 0.50 m)")
    summary["overall_mean_err_m"] = round(overall, 3)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Download a Wildtrack 7-camera 1080p subset via HTTP Range.")
    parser.add_argument("--url", type=str, default=WILDTRACK_URL)
    parser.add_argument("--out-dir", type=Path, default=Path("data/wildtrack"))
    parser.add_argument("--num-frames", type=int, default=50, help="Number of synchronized 2-FPS timesteps (max 400).")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print(f"[INDEX] Reading central directory from {args.url} ...")
    rf = HTTPRangeFile(args.url)
    with zipfile.ZipFile(rf) as zf:
        infos = {
            info.filename: info
            for info in zf.infolist()
            if not info.filename.startswith("__MACOSX") and not info.is_dir()
        }
    print(f"[INDEX] Found {len(infos)} valid entries (archive size={rf.size / (1024**3):.2f} GB).")

    targets: List[Tuple[zipfile.ZipInfo, Path]] = []
    # Calibrations (extrinsic + intrinsic_zero)
    for fname, info in sorted(infos.items()):
        if fname.startswith("Wildtrack_dataset/calibrations/extrinsic/") and fname.endswith(".xml"):
            rel = fname.removeprefix("Wildtrack_dataset/")
            targets.append((info, args.out_dir / rel))
        elif fname.startswith("Wildtrack_dataset/calibrations/intrinsic_zero/") and fname.endswith(".xml"):
            rel = fname.removeprefix("Wildtrack_dataset/")
            targets.append((info, args.out_dir / rel))

    # Timesteps (0, 5, 10, ...)
    frame_ids = [f"{i * 5:08d}" for i in range(args.num_frames)]
    for fid in frame_ids:
        ann_key = f"Wildtrack_dataset/annotations_positions/{fid}.json"
        if ann_key in infos:
            targets.append((infos[ann_key], args.out_dir / "annotations_positions" / f"{fid}.json"))
        for cam_num in range(1, 8):
            img_key = f"Wildtrack_dataset/Image_subsets/C{cam_num}/{fid}.png"
            if img_key in infos:
                targets.append((infos[img_key], args.out_dir / "Image_subsets" / f"C{cam_num}" / f"{fid}.png"))

    total_comp_mb = sum(info.compress_size for info, dst in targets if not (dst.exists() and dst.stat().st_size == info.file_size)) / (1024 * 1024)
    print(f"[DOWN] Extracting {len(targets)} files ({args.num_frames} timesteps x 7 cams, ~{total_comp_mb:.1f} MB remaining) with {args.workers} workers...")

    downloaded_bytes = 0
    done = 0
    with cf.ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(extract_zip_entry, args.url, info, dst) for info, dst in targets]
        for fut in cf.as_completed(futs):
            downloaded_bytes += fut.result()
            done += 1
            if done % 50 == 0 or done == len(targets):
                print(f"       {done}/{len(targets)} files ({downloaded_bytes / (1024 * 1024):.1f} MB downloaded)")

    verify_calibration(args.out_dir)
    print(f"\n[DONE] Wildtrack subset ready at {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
