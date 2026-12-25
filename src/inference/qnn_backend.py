"""Python ctypes wrapper for the native C++ QNN HTP v73 runner (libqnn_runner.so)."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import numpy as np

from .base import (
    BaseDetector,
    BaseReIDExtractor,
    Detection,
    l2_normalize,
    letterbox,
    postprocess_yolov8_persons,
    preprocess_reid_crop,
    preprocess_yolo,
)


class _CTensorInfo(ctypes.Structure):
    _fields_ = [
        ("name", ctypes.c_char * 128),
        ("rank", ctypes.c_uint32),
        ("dims", ctypes.c_uint32 * 8),
        ("data_type", ctypes.c_uint32),
        ("scale", ctypes.c_float),
        ("offset", ctypes.c_int32),
        ("num_elements", ctypes.c_uint64),
    ]


@dataclass
class TensorInfo:
    name: str
    dims: Tuple[int, ...]
    data_type: int
    scale: float
    offset: int
    num_elements: int


class QNNRunner:
    """Thin ctypes binding around libqnn_runner.so with pre-allocated output buffers."""

    def __init__(
        self,
        context_bin_path: str | Path,
        qnn_lib_dir: str | Path = "/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/aarch64-oe-linux-gcc11.2",
        runner_lib_path: str | Path = "cpp/qnn_engine/build/libqnn_runner.so",
        enable_burst: bool = True,
    ):
        self.lib_path = str(Path(runner_lib_path).resolve())
        self.lib = ctypes.CDLL(self.lib_path)

        self.lib.qnn_runner_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_int]
        self.lib.qnn_runner_create.restype = ctypes.c_void_p

        self.lib.qnn_runner_num_inputs.argtypes = [ctypes.c_void_p]
        self.lib.qnn_runner_num_inputs.restype = ctypes.c_int

        self.lib.qnn_runner_num_outputs.argtypes = [ctypes.c_void_p]
        self.lib.qnn_runner_num_outputs.restype = ctypes.c_int

        self.lib.qnn_runner_get_input_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_CTensorInfo)]
        self.lib.qnn_runner_get_input_info.restype = ctypes.c_int

        self.lib.qnn_runner_get_output_info.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(_CTensorInfo)]
        self.lib.qnn_runner_get_output_info.restype = ctypes.c_int

        self.lib.qnn_runner_infer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int,
        ]
        self.lib.qnn_runner_infer.restype = ctypes.c_int

        self.lib.qnn_runner_infer_u8.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.c_int,
            ctypes.POINTER(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int,
        ]
        self.lib.qnn_runner_infer_u8.restype = ctypes.c_int

        self.lib.qnn_runner_destroy.argtypes = [ctypes.c_void_p]
        self.lib.qnn_runner_destroy.restype = None

        ctx_path = str(Path(context_bin_path).resolve()).encode("utf-8")
        lib_dir = str(Path(qnn_lib_dir).resolve()).encode("utf-8")
        self._handle = self.lib.qnn_runner_create(ctx_path, lib_dir, 1 if enable_burst else 0)
        if not self._handle:
            raise RuntimeError(f"qnn_runner_create failed for {context_bin_path} (lib_dir={qnn_lib_dir})")

        self.input_infos: List[TensorInfo] = []
        for i in range(self.lib.qnn_runner_num_inputs(self._handle)):
            ci = _CTensorInfo()
            if self.lib.qnn_runner_get_input_info(self._handle, i, ctypes.byref(ci)) != 0:
                raise RuntimeError(f"Failed to query input tensor {i}")
            self.input_infos.append(
                TensorInfo(
                    name=ci.name.decode("utf-8", errors="ignore"),
                    dims=tuple(int(ci.dims[d]) for d in range(ci.rank)),
                    data_type=int(ci.data_type),
                    scale=float(ci.scale),
                    offset=int(ci.offset),
                    num_elements=int(ci.num_elements),
                )
            )

        self.output_infos: List[TensorInfo] = []
        self._output_buffers: List[np.ndarray] = []
        for i in range(self.lib.qnn_runner_num_outputs(self._handle)):
            ci = _CTensorInfo()
            if self.lib.qnn_runner_get_output_info(self._handle, i, ctypes.byref(ci)) != 0:
                raise RuntimeError(f"Failed to query output tensor {i}")
            info = TensorInfo(
                name=ci.name.decode("utf-8", errors="ignore"),
                dims=tuple(int(ci.dims[d]) for d in range(ci.rank)),
                data_type=int(ci.data_type),
                scale=float(ci.scale),
                offset=int(ci.offset),
                num_elements=int(ci.num_elements),
            )
            self.output_infos.append(info)
            self._output_buffers.append(np.empty(info.dims, dtype=np.float32))

        self._out_ptrs = (ctypes.POINTER(ctypes.c_float) * len(self._output_buffers))(
            *[buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for buf in self._output_buffers]
        )

    def infer(self, input_tensor: np.ndarray) -> List[np.ndarray]:
        arr = np.ascontiguousarray(input_tensor, dtype=np.float32)
        in_info = self.input_infos[0]
        if arr.size != in_info.num_elements:
            raise ValueError(f"Input element mismatch: got {arr.size} ({arr.shape}), expected {in_info.num_elements} ({in_info.dims})")
        in_ptrs = (ctypes.POINTER(ctypes.c_float) * 1)(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
        rc = self.lib.qnn_runner_infer(self._handle, in_ptrs, 1, self._out_ptrs, len(self._output_buffers))
        if rc != 0:
            raise RuntimeError(f"qnn_runner_infer failed with status {rc}")
        return self._output_buffers

    def infer_u8(self, input_tensor: np.ndarray) -> List[np.ndarray]:
        arr = np.ascontiguousarray(input_tensor, dtype=np.uint8)
        in_info = self.input_infos[0]
        if arr.size != in_info.num_elements:
            raise ValueError(f"Input element mismatch: got {arr.size} ({arr.shape}), expected {in_info.num_elements} ({in_info.dims})")
        in_ptrs = (ctypes.POINTER(ctypes.c_uint8) * 1)(arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
        rc = self.lib.qnn_runner_infer_u8(self._handle, in_ptrs, 1, self._out_ptrs, len(self._output_buffers))
        if rc != 0:
            raise RuntimeError(f"qnn_runner_infer_u8 failed with status {rc}")
        return self._output_buffers

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self.lib.qnn_runner_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


def _adapt_nchw_to_runner(nchw: np.ndarray, expected_dims: Tuple[int, ...]) -> np.ndarray:
    """Handle automatic NCHW <-> NHWC adaptation based on context binary input metadata."""
    if len(expected_dims) == 4 and expected_dims[-1] == 3 and expected_dims[1] != 3:
        return np.ascontiguousarray(np.transpose(nchw, (0, 2, 3, 1)), dtype=np.float32)
    return np.ascontiguousarray(nchw, dtype=np.float32)


class QNNDetector(BaseDetector):
    def __init__(
        self,
        context_bin_path: str | Path,
        qnn_lib_dir: str | Path = "/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/aarch64-oe-linux-gcc11.2",
        runner_lib_path: str | Path = "cpp/qnn_engine/build/libqnn_runner.so",
        input_size: Tuple[int, int] = (640, 640),
        conf_thresh: float = 0.35,
        iou_thresh: float = 0.45,
        person_class_id: int = 0,
        enable_burst: bool = True,
    ):
        self.input_size = tuple(input_size)
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.person_class_id = person_class_id
        self.runner = QNNRunner(
            context_bin_path=context_bin_path,
            qnn_lib_dir=qnn_lib_dir,
            runner_lib_path=runner_lib_path,
            enable_burst=enable_burst,
        )
        self.expected_in_dims = self.runner.input_infos[0].dims
        in_info = self.runner.input_infos[0]
        # Direct uint8 fast path when graph input is UFIXED_POINT_8 with scale=1/255, offset=0
        self._use_u8_fastpath = (
            in_info.data_type == 0x0408
            and in_info.offset == 0
            and abs(in_info.scale - (1.0 / 255.0)) < 1e-4
        )
        self._is_nhwc = len(self.expected_in_dims) == 4 and self.expected_in_dims[-1] == 3 and self.expected_in_dims[1] != 3

    def predict_raw(self, input_tensor: np.ndarray):
        adapted = _adapt_nchw_to_runner(input_tensor, self.expected_in_dims)
        outs = self.runner.infer(adapted)
        return outs[0] if len(outs) == 1 else outs

    def detect(self, bgr_frame: np.ndarray) -> List[Detection]:
        if self._use_u8_fastpath:
            lb, scale, pad_x, pad_y = letterbox(bgr_frame, self.input_size)
            rgb = lb[:, :, ::-1]  # BGR -> RGB view
            if self._is_nhwc:
                arr = np.ascontiguousarray(rgb[None, ...], dtype=np.uint8)
            else:
                arr = np.ascontiguousarray(np.transpose(rgb, (2, 0, 1))[None, ...], dtype=np.uint8)
            outs = self.runner.infer_u8(arr)
            raw = outs[0] if len(outs) == 1 else outs
        else:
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

    def close(self) -> None:
        self.runner.close()


class QNNReIDExtractor(BaseReIDExtractor):
    def __init__(
        self,
        context_bin_path: str | Path,
        qnn_lib_dir: str | Path = "/opt/qcom/qairt-new/qairt/2.48.0.260626/lib/aarch64-oe-linux-gcc11.2",
        runner_lib_path: str | Path = "cpp/qnn_engine/build/libqnn_runner.so",
        input_size: Tuple[int, int] = (256, 128),
        enable_burst: bool = True,
    ):
        self.input_size = tuple(input_size)
        self.runner = QNNRunner(
            context_bin_path=context_bin_path,
            qnn_lib_dir=qnn_lib_dir,
            runner_lib_path=runner_lib_path,
            enable_burst=enable_burst,
        )
        self.expected_in_dims = self.runner.input_infos[0].dims

    def predict_raw(self, input_tensor: np.ndarray):
        adapted = _adapt_nchw_to_runner(input_tensor, self.expected_in_dims)
        outs = self.runner.infer(adapted)
        return outs[0] if len(outs) == 1 else outs

    def extract(self, bgr_crop: np.ndarray) -> np.ndarray:
        inp = preprocess_reid_crop(bgr_crop, self.input_size)
        raw = self.predict_raw(inp)
        return l2_normalize(raw.reshape(-1))

    def close(self) -> None:
        self.runner.close()
