"""Camera ground/head-plane homography parsers and footpoint projection for EPFL & Wildtrack calibrations."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

WILDTRACK_CAMERAS: Tuple[Tuple[str, str], ...] = (
    ("c0", "CVLab1"),
    ("c1", "CVLab2"),
    ("c2", "CVLab3"),
    ("c3", "CVLab4"),
    ("c4", "IDIAP1"),
    ("c5", "IDIAP2"),
    ("c6", "IDIAP3"),
)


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


def _parse_opencv_xml_floats(xml_path: Path, tag: str) -> np.ndarray:
    root = ET.parse(str(xml_path)).getroot()
    elem = root.find(tag)
    if elem is None:
        raise ValueError(f"Missing <{tag}> in {xml_path}")
    data_elem = elem.find("data")
    text = data_elem.text if data_elem is not None else elem.text
    if not text:
        raise ValueError(f"Empty <{tag}> values in {xml_path}")
    return np.array([float(x) for x in text.split()], dtype=np.float64)


def parse_wildtrack_calibration(calib_dir: str | Path) -> Dict[str, CameraCalibration]:
    """Parse Wildtrack OpenCV XML extrinsic/intrinsic_zero calibrations into ground homographies (cm)."""
    import cv2

    base = Path(calib_dir)
    calibs: Dict[str, CameraCalibration] = {}
    for cam_id, name in WILDTRACK_CAMERAS:
        extr_path = base / "extrinsic" / f"extr_{name}.xml"
        intr_path = base / "intrinsic_zero" / f"intr_{name}.xml"
        rvec = _parse_opencv_xml_floats(extr_path, "rvec").reshape(3, 1)
        tvec = _parse_opencv_xml_floats(extr_path, "tvec").reshape(3, 1)
        k_mat = _parse_opencv_xml_floats(intr_path, "camera_matrix").reshape(3, 3)
        rot_mat, _ = cv2.Rodrigues(rvec)
        # World ground plane Z=0 (in cm) -> undistorted image pixels
        h_world_to_img = k_mat @ np.column_stack([rot_mat[:, 0], rot_mat[:, 1], tvec.reshape(3)])
        h_img_to_world = np.linalg.inv(h_world_to_img)
        calibs[cam_id] = CameraCalibration(
            cam_id=cam_id,
            h_ground=h_img_to_world,
            h_ground_inv=h_world_to_img,
        )
    return calibs


class HomographyProjector:
    """Projects 2D bounding-box footpoints onto a calibrated ground plane.

    EPFL calibration-6p.txt homographies map image pixels onto a 360x360 ground canvas;
    gt_lab_6p.txt discretizes that canvas into a 56x56 grid, so outputs are scaled by
    (grid_w / plane_w, grid_h / plane_h). Wildtrack calibrations map pixels to world cm,
    scaled by 0.01 to meters with explicit metric bounds.
    """

    def __init__(
        self,
        calibrations: Dict[str, CameraCalibration],
        grid_size: Tuple[int, int] = (56, 56),
        plane_size: Tuple[float, float] = (360.0, 360.0),
        margin: float = 2.5,
        bounds: Optional[Tuple[float, float, float, float]] = None,
    ):
        self.calibrations = calibrations
        self.grid_w, self.grid_h = float(grid_size[0]), float(grid_size[1])
        self.plane_w, self.plane_h = float(plane_size[0]), float(plane_size[1])
        self.scale_x = self.grid_w / self.plane_w
        self.scale_y = self.grid_h / self.plane_h
        self.margin = float(margin)
        self.bounds = bounds

    @classmethod
    def from_file(
        cls,
        calib_path: str | Path,
        grid_size: Tuple[int, int] = (56, 56),
        plane_size: Tuple[float, float] = (360.0, 360.0),
    ) -> "HomographyProjector":
        return cls(parse_epfl_calibration(calib_path), grid_size=grid_size, plane_size=plane_size)

    @classmethod
    def from_wildtrack(
        cls,
        calib_dir: str | Path,
        margin_m: float = 1.0,
    ) -> "HomographyProjector":
        bounds = (-3.0 - margin_m, 9.0 + margin_m, -9.0 - margin_m, 27.0 + margin_m)
        return cls(
            parse_wildtrack_calibration(calib_dir),
            grid_size=(1, 1),
            plane_size=(100.0, 100.0),  # cm -> meters
            margin=margin_m,
            bounds=bounds,
        )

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
        if not np.isfinite(gx) or not np.isfinite(gy):
            return None
        if self.bounds is not None:
            x_min, x_max, y_min, y_max = self.bounds
            if gx < x_min or gx > x_max or gy < y_min or gy > y_max:
                return None
        elif (
            gx < -self.margin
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
