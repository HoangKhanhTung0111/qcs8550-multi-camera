"""Abstract inference interfaces and shared pre/post-processing utilities."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Tuple

import cv2
import numpy as np

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)


@dataclass
class Detection:
    """Person bounding box in original image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float
    class_id: int = 0

    def as_xyxy(self) -> np.ndarray:
        return np.array([self.x1, self.y1, self.x2, self.y2], dtype=np.float32)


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


def preprocess_yolo(bgr: np.ndarray, input_size: Tuple[int, int] = (640, 640)) -> Tuple[np.ndarray, float, float, float]:
    lb, scale, pad_x, pad_y = letterbox(bgr, input_size)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    chw = np.transpose(rgb, (2, 0, 1)).astype(np.float32) / 255.0
    return np.ascontiguousarray(chw[None, ...]), scale, pad_x, pad_y


def _extract_boxes_and_scores(output, person_class_id: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Accept either fused (1, 84, 8400) or split-head [(1, 4, 8400), (1, 80, 8400)] YOLOv8 outputs."""
    if isinstance(output, (list, tuple)) and len(output) == 2:
        boxes_t = None
        scores_t = None
        for item in output:
            arr = np.asarray(item, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.shape[0] == 4:
                boxes_t = arr.T  # (8400, 4)
            elif arr.shape[1] == 4:
                boxes_t = arr
            elif arr.shape[0] == 80:
                scores_t = arr.T  # (8400, 80)
            elif arr.shape[1] == 80:
                scores_t = arr
            else:
                raise ValueError(f"Unexpected split-head YOLOv8 tensor shape: {arr.shape}")
        if boxes_t is None or scores_t is None:
            raise ValueError(f"Could not identify boxes/scores tensors from shapes: {[np.asarray(x).shape for x in output]}")
        return boxes_t, scores_t[:, person_class_id]

    preds = np.asarray(output, dtype=np.float32)
    if preds.ndim == 3:
        preds = preds[0]
    if preds.shape[0] == 84 and preds.shape[1] != 84:
        preds = preds.T  # (8400, 84)
    elif preds.shape[1] != 84:
        raise ValueError(f"Unexpected YOLOv8 output shape: {preds.shape}")
    return preds[:, :4], preds[:, 4 + person_class_id]


def postprocess_yolov8_persons(
    output,
    scale: float,
    pad_x: float,
    pad_y: float,
    orig_hw: Tuple[int, int],
    person_class_id: int = 0,
    conf_thresh: float = 0.35,
    iou_thresh: float = 0.45,
) -> List[Detection]:
    boxes_all, scores = _extract_boxes_and_scores(output, person_class_id=person_class_id)
    mask = scores >= conf_thresh
    if not np.any(mask):
        return []

    boxes_cxcywh = boxes_all[mask]
    kept_scores = scores[mask]
    orig_h, orig_w = orig_hw

    xywh_list = []
    score_list = []
    for (cx, cy, bw, bh), sc in zip(boxes_cxcywh, kept_scores):
        x1 = (cx - bw * 0.5 - pad_x) / scale
        y1 = (cy - bh * 0.5 - pad_y) / scale
        x2 = (cx + bw * 0.5 - pad_x) / scale
        y2 = (cy + bh * 0.5 - pad_y) / scale
        x1 = max(0.0, min(float(orig_w - 1), float(x1)))
        y1 = max(0.0, min(float(orig_h - 1), float(y1)))
        x2 = max(0.0, min(float(orig_w - 1), float(x2)))
        y2 = max(0.0, min(float(orig_h - 1), float(y2)))
        if (x2 - x1) > 1.0 and (y2 - y1) > 1.0:
            xywh_list.append([x1, y1, x2 - x1, y2 - y1])
            score_list.append(float(sc))

    if not xywh_list:
        return []

    indices = cv2.dnn.NMSBoxes(xywh_list, score_list, conf_thresh, iou_thresh)
    dets: List[Detection] = []
    if len(indices) > 0:
        for idx in np.array(indices).flatten():
            x, y, w, h = xywh_list[int(idx)]
            dets.append(Detection(x1=x, y1=y, x2=x + w, y2=y + h, score=score_list[int(idx)], class_id=person_class_id))
    dets.sort(key=lambda d: d.score, reverse=True)
    return dets


def preprocess_reid_crop(bgr_crop: np.ndarray, input_size: Tuple[int, int] = (256, 128)) -> np.ndarray:
    h, w = input_size
    rgb = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    chw = np.transpose(resized, (2, 0, 1)).astype(np.float32) / 255.0
    norm = (chw[None, ...] - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(norm, dtype=np.float32)


def l2_normalize(vec: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(norm, eps)


class BaseDetector(ABC):
    @abstractmethod
    def predict_raw(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run raw forward pass on preprocessed NCHW float32 tensor."""

    @abstractmethod
    def detect(self, bgr_frame: np.ndarray) -> List[Detection]:
        """Run end-to-end person detection on a BGR frame."""

    def close(self) -> None:
        return None


class BaseReIDExtractor(ABC):
    @abstractmethod
    def predict_raw(self, input_tensor: np.ndarray) -> np.ndarray:
        """Run raw forward pass on preprocessed NCHW float32 tensor."""

    @abstractmethod
    def extract(self, bgr_crop: np.ndarray) -> np.ndarray:
        """Return L2-normalized 1D float32 embedding for a person crop."""

    def close(self) -> None:
        return None
