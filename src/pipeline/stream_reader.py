"""Multi-camera stream reader supporting GStreamer (filesrc/rtspsrc) with OpenCV fallback."""

from __future__ import annotations

import logging
import platform
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

_GST_AVAILABLE = False
try:
    import gi

    gi.require_version("Gst", "1.0")
    from gi.repository import Gst

    Gst.init(None)
    _GST_AVAILABLE = True
except Exception:
    Gst = None  # type: ignore[assignment]


def is_gstreamer_available() -> bool:
    return _GST_AVAILABLE


def resolve_backend(requested: str = "auto") -> str:
    req = requested.lower()
    if req == "auto":
        if _GST_AVAILABLE and platform.system().lower() == "linux":
            return "gstreamer"
        return "opencv"
    if req == "gstreamer" and not _GST_AVAILABLE:
        logger.warning("GStreamer (PyGObject) unavailable; falling back to OpenCV VideoCapture.")
        return "opencv"
    if req not in {"gstreamer", "opencv"}:
        raise ValueError(f"Unsupported stream backend: {requested}")
    return req


class CameraStream:
    """Single camera stream backed by GStreamer appsink or OpenCV VideoCapture."""

    def __init__(self, cam_id: str, source: str, backend: str = "auto", fps_hint: float = 25.0):
        self.cam_id = cam_id
        self.source = str(source)
        self.backend = resolve_backend(backend)
        self.fps_hint = fps_hint
        self.is_rtsp = self.source.lower().startswith("rtsp://")

        self._cap: Optional[cv2.VideoCapture] = None
        self._pipeline = None
        self._appsink = None
        self._eos = False
        self._opened = False

    def open(self) -> "CameraStream":
        if self._opened:
            return self
        if self.backend == "gstreamer":
            self._open_gstreamer()
        else:
            self._open_opencv()
        self._opened = True
        return self

    def _build_gst_pipeline_str(self) -> str:
        if self.is_rtsp:
            return (
                f'rtspsrc location="{self.source}" latency=100 ! '
                "decodebin ! videoconvert ! video/x-raw,format=BGR ! "
                "appsink name=sink emit-signals=false max-buffers=2 drop=true sync=false"
            )
        src_path = Path(self.source).resolve()
        if not src_path.exists():
            raise FileNotFoundError(f"Video source not found: {src_path}")
        return (
            f'filesrc location="{src_path}" ! '
            "decodebin ! videoconvert ! video/x-raw,format=BGR ! "
            "appsink name=sink emit-signals=false max-buffers=4 drop=false sync=false"
        )

    def _open_gstreamer(self) -> None:
        pipe_str = self._build_gst_pipeline_str()
        self._pipeline = Gst.parse_launch(pipe_str)
        self._appsink = self._pipeline.get_by_name("sink")
        if self._appsink is None:
            raise RuntimeError(f"[{self.cam_id}] Failed to get GStreamer appsink.")
        ret = self._pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            self._pipeline.set_state(Gst.State.NULL)
            raise RuntimeError(f"[{self.cam_id}] Failed to start GStreamer pipeline: {pipe_str}")
        self._eos = False

    def _open_opencv(self) -> None:
        src = self.source
        if not self.is_rtsp and not Path(src).exists():
            raise FileNotFoundError(f"Video source not found: {src}")
        self._cap = cv2.VideoCapture(src)
        if not self._cap.isOpened():
            raise RuntimeError(f"[{self.cam_id}] OpenCV failed to open source: {src}")
        fps = self._cap.get(cv2.CAP_PROP_FPS)
        if fps and fps > 0:
            self.fps_hint = float(fps)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        if not self._opened:
            self.open()
        if self.backend == "gstreamer":
            return self._read_gstreamer()
        assert self._cap is not None
        ok, frame = self._cap.read()
        return ok, (frame if ok else None)

    def _read_gstreamer(self) -> Tuple[bool, Optional[np.ndarray]]:
        if self._eos or self._appsink is None:
            return False, None
        sample = self._appsink.emit("try-pull-sample", 2 * Gst.SECOND)
        if sample is None:
            if self._appsink.is_eos():
                self._eos = True
            return False, None

        buf = sample.get_buffer()
        caps = sample.get_caps()
        structure = caps.get_structure(0)
        width = int(structure.get_value("width"))
        height = int(structure.get_value("height"))

        ok, map_info = buf.map(Gst.MapFlags.READ)
        if not ok:
            return False, None
        try:
            row_stride = map_info.size // height
            arr = np.frombuffer(map_info.data, dtype=np.uint8)
            if row_stride == width * 3:
                frame = arr.reshape((height, width, 3)).copy()
            else:
                frame = arr.reshape((height, row_stride))[:, : width * 3].reshape((height, width, 3)).copy()
        finally:
            buf.unmap(map_info)
        return True, frame

    def close(self) -> None:
        if self._pipeline is not None:
            self._pipeline.set_state(Gst.State.NULL)
            self._pipeline = None
            self._appsink = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        self._opened = False

    def __enter__(self) -> "CameraStream":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


class MultiCameraStreamReader:
    """Synchronized reader yielding (frame_idx, timestamp_s, {cam_id: bgr_frame})."""

    def __init__(
        self,
        cameras: List[Dict[str, str]],
        backend: str = "auto",
        fps: float = 25.0,
        max_frames: Optional[int] = None,
    ):
        self.backend = resolve_backend(backend)
        self.fps = float(fps)
        self.max_frames = max_frames
        self.streams: Dict[str, CameraStream] = {
            cam["id"]: CameraStream(cam["id"], cam["source"], backend=self.backend, fps_hint=self.fps)
            for cam in cameras
        }

    def open(self) -> "MultiCameraStreamReader":
        for stream in self.streams.values():
            stream.open()
        return self

    def close(self) -> None:
        for stream in self.streams.values():
            stream.close()

    def __enter__(self) -> "MultiCameraStreamReader":
        return self.open()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __iter__(self) -> Iterator[Tuple[int, float, Dict[str, np.ndarray]]]:
        frame_idx = 0
        while True:
            if self.max_frames is not None and frame_idx >= self.max_frames:
                break
            frames: Dict[str, np.ndarray] = {}
            all_ok = True
            for cam_id, stream in self.streams.items():
                ok, frame = stream.read()
                if not ok or frame is None:
                    all_ok = False
                    break
                frames[cam_id] = frame
            if not all_ok:
                break
            ts = frame_idx / self.fps if self.fps > 0 else 0.0
            yield frame_idx, ts, frames
            frame_idx += 1


def _cli_smoke_test() -> None:
    import argparse
    import yaml

    parser = argparse.ArgumentParser(description="Smoke-test synchronized multi-camera stream ingestion.")
    parser.add_argument("--config", type=Path, default=Path("configs/pipeline.yaml"))
    parser.add_argument("--backend", type=str, default="auto", choices=["auto", "gstreamer", "opencv"])
    parser.add_argument("--num-frames", type=int, default=50)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cams = cfg["dataset"]["cameras"]
    fps = float(cfg["dataset"].get("fps", 25.0))

    t0 = time.perf_counter()
    count = 0
    shapes = {}
    with MultiCameraStreamReader(cams, backend=args.backend, fps=fps, max_frames=args.num_frames) as reader:
        effective_backend = reader.backend
        for frame_idx, ts, frames in reader:
            count += 1
            if frame_idx == 0:
                shapes = {cid: tuple(f.shape) for cid, f in frames.items()}
                for cid, f in frames.items():
                    if f.size == 0 or float(f.std()) == 0.0:
                        raise RuntimeError(f"Invalid frame on {cid}: shape={f.shape}")

    elapsed = time.perf_counter() - t0
    agg_fps = (count * len(cams)) / max(elapsed, 1e-6)
    print(f"[OK] Backend={effective_backend} | Synced frames={count} | Streams={len(cams)}")
    print(f"     Shapes={shapes}")
    print(f"     Elapsed={elapsed:.3f}s | Sync FPS={count / max(elapsed, 1e-6):.1f} | Aggregate FPS={agg_fps:.1f}")


if __name__ == "__main__":
    _cli_smoke_test()
