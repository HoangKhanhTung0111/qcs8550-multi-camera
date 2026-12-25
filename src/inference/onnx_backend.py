"""ONNX Runtime CPU inference backends (FP32 reference)."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np
import onnxruntime as ort

from .base import (
    BaseDetector,
    BaseReIDExtractor,
    Detection,
    l2_normalize,
    postprocess_yolov8_persons,
    preprocess_reid_crop,
    preprocess_yolo,
)


def _create_cpu_session(model_path: str | Path, num_threads: int = 4) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = num_threads
    return ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])


class ONNXDetector(BaseDetector):
    def __init__(
        self,
        model_path: str | Path,
        input_size: Tuple[int, int] = (640, 640),
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        person_class_id: int = 0,
        num_threads: int = 4,
    ):
        self.model_path = str(model_path)
        self.input_size = tuple(input_size)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.person_class_id = person_class_id
        self.session = _create_cpu_session(model_path, num_threads=num_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def predict_raw(self, input_tensor: np.ndarray):
        outs = self.session.run(self.output_names, {self.input_name: input_tensor})
        return outs[0] if len(outs) == 1 else outs

    def detect(self, bgr_frame: np.ndarray) -> List[Detection]:
        inp, scale, pad_x, pad_y = preprocess_yolo(bgr_frame, self.input_size)
        raw = self.predict_raw(inp)
        return postprocess_yolov8_persons(
            raw,
            scale=scale,
            pad_x=pad_x,
            pad_y=pad_y,
            orig_hw=bgr_frame.shape[:2],
            person_class_id=self.person_class_id,
            conf_thresh=self.conf_thresh,
            iou_thresh=self.iou_thresh,
        )


class ONNXReIDExtractor(BaseReIDExtractor):
    def __init__(
        self,
        model_path: str | Path,
        input_size: Tuple[int, int] = (256, 128),
        num_threads: int = 4,
    ):
        self.model_path = str(model_path)
        self.input_size = tuple(input_size)
        self.session = _create_cpu_session(model_path, num_threads=num_threads)
        self.input_name = self.session.get_inputs()[0].name
        self.output_names = [o.name for o in self.session.get_outputs()]

    def predict_raw(self, input_tensor: np.ndarray):
        outs = self.session.run(self.output_names, {self.input_name: input_tensor})
        return outs[0] if len(outs) == 1 else outs

    def extract(self, bgr_crop: np.ndarray) -> np.ndarray:
        inp = preprocess_reid_crop(bgr_crop, self.input_size)
        raw = self.predict_raw(inp)
        return l2_normalize(raw.reshape(-1))
