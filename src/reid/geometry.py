"""Camera ground/head-plane homography parser and footpoint projection for EPFL multi-camera calibration."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


@dataclass
class CameraCalibration:
    cam_id: str
    h_ground: np.ndarray  # (3, 3) image -> ground grid
    h_ground_inv: np.ndarray  # (3, 3) ground grid -> image
    h_head: Optional[np.ndarray] = None  # (3, 3) image -> head grid (if provided)
    h_head_inv: Optional[np.ndarray] = None  # (3, 3) head grid -> image


def parse_epfl_calibration(calib_path: str | Path) -> Dict[str, CameraCalibration]:
    """Parse EPFL calibration-6p.txt into per-camera ground (and optional head) homographies."""
    text = Path(calib_path).read_text(encoding="utf-8", errors="ignore")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    calibs: Dict[str, CameraCalibration] = {}
    cur_cam: Optional[str] = None
    cur_section: Optional[str] = None
    rows: list[list[float]] = []
    temp: Dict[str, np.ndarray] = {}

    def flush_matrix() -> None:
        nonlocal rows, cur_section
        if cur_section and len(rows) == 3:
            temp[cur_section] = np.array(rows, dtype=np.float64)
        rows = []

    def flush_cam() -> None:
        nonlocal temp, cur_cam
        flush_matrix()
        if cur_cam is not None and "ground" in temp:
            hg = temp["ground"]
            hh = temp.get("head")
            calibs[cur_cam] = CameraCalibration(
                cam_id=cur_cam,
                h_ground=hg,
                h_ground_inv=np.linalg.inv(hg),
                h_head=hh,
                h_head_inv=np.linalg.inv(hh) if hh is not None else None,
            )
        temp = {}

    for ln in lines:
        m_cam = re.match(r"^#\s*Camera\s+(\d+)", ln, re.I)
        if m_cam:
            flush_cam()
            cur_cam = f"c{m_cam.group(1)}"
            cur_section = None
            continue
        if "ground plane homography" in ln.lower():
            flush_matrix()
            cur_section = "ground"
            continue
        if "head plane homography" in ln.lower():
            flush_matrix()
            cur_section = "head"
            continue
        if ln.startswith("#"):
            flush_matrix()
            cur_section = None
            continue
        if cur_section is not None and len(rows) < 3:
            vals = [float(x) for x in ln.split()]
            if len(vals) == 3:
                rows.append(vals)

    flush_cam()
    return calibs


class HomographyProjector:
    """Projects 2D bounding-box footpoints onto the calibrated indoor floor grid.

    EPFL calibration-6p.txt homographies map image pixels onto a 360x360 ground canvas;
    gt_lab_6p.txt discretizes that canvas into a 56x56 grid, so outputs are scaled by
    (grid_w / plane_w, grid_h / plane_h).
    """

    def __init__(
        self,
        calibrations: Dict[str, CameraCalibration],
        grid_size: Tuple[int, int] = (56, 56),
        plane_size: Tuple[float, float] = (360.0, 360.0),
        margin: float = 2.5,
    ):
        self.calibrations = calibrations
        self.grid_w, self.grid_h = float(grid_size[0]), float(grid_size[1])
        self.plane_w, self.plane_h = float(plane_size[0]), float(plane_size[1])
        self.scale_x = self.grid_w / self.plane_w
        self.scale_y = self.grid_h / self.plane_h
        self.margin = float(margin)

    @classmethod
    def from_file(
        cls,
        calib_path: str | Path,
        grid_size: Tuple[int, int] = (56, 56),
        plane_size: Tuple[float, float] = (360.0, 360.0),
    ) -> "HomographyProjector":
        return cls(parse_epfl_calibration(calib_path), grid_size=grid_size, plane_size=plane_size)

    def project_footpoint(self, cam_id: str, xyxy: np.ndarray) -> Optional[np.ndarray]:
        calib = self.calibrations.get(cam_id)
        if calib is None:
            return None
        cx = 0.5 * (float(xyxy[0]) + float(xyxy[2]))
        by = float(xyxy[3])
        vec = calib.h_ground @ np.array([cx, by, 1.0], dtype=np.float64)
        if abs(vec[2]) < 1e-6:
            return None
        gx = (vec[0] / vec[2]) * self.scale_x
        gy = (vec[1] / vec[2]) * self.scale_y
        if (
            not np.isfinite(gx)
            or not np.isfinite(gy)
            or gx < -self.margin
            or gx > self.grid_w + self.margin
            or gy < -self.margin
            or gy > self.grid_h + self.margin
        ):
            return None
        return np.array([gx, gy], dtype=np.float32)

    def project_ground_to_bbox(
        self,
        cam_id: str,
        gx: float,
        gy: float,
        img_hw: Tuple[int, int] = (288, 360),
        aspect_ratio: float = 0.38,
    ) -> Optional[np.ndarray]:
        calib = self.calibrations.get(cam_id)
        if calib is None or calib.h_head_inv is None:
            return None
        px = gx / self.scale_x
        py = gy / self.scale_y
        p_foot = calib.h_ground_inv @ np.array([px, py, 1.0], dtype=np.float64)
        p_head = calib.h_head_inv @ np.array([px, py, 1.0], dtype=np.float64)
        if abs(p_foot[2]) < 1e-6 or abs(p_head[2]) < 1e-6:
            return None
        fx, fy = p_foot[0] / p_foot[2], p_foot[1] / p_foot[2]
        hx, hy = p_head[0] / p_head[2], p_head[1] / p_head[2]
        height = fy - hy
        if height < 10.0:
            return None
        width = height * aspect_ratio
        cx = 0.5 * (fx + hx)
        h_img, w_img = img_hw
        x1 = max(0.0, min(float(w_img - 1), cx - 0.5 * width))
        y1 = max(0.0, min(float(h_img - 1), hy))
        x2 = max(0.0, min(float(w_img - 1), cx + 0.5 * width))
        y2 = max(0.0, min(float(h_img - 1), fy))
        if x2 - x1 < 4.0 or y2 - y1 < 8.0:
            return None
        return np.array([x1, y1, x2, y2], dtype=np.float32)
