"""End-to-end synchronized multi-camera tracking & ReID engine for QCS8550."""

from __future__ import annotations

import resource
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from src.inference.base import BaseDetector, BaseReIDExtractor
from src.inference.onnx_backend import ONNXDetector, ONNXReIDExtractor
from src.inference.qnn_backend import QNNDetector, QNNReIDExtractor
from src.reid.gallery import AdaptiveReIDPolicy, GlobalReIDManager
from src.reid.geometry import HomographyProjector
from src.tracking.bytetrack import ByteTracker

from .stream_reader import MultiCameraStreamReader
from .timeline_store import TimelineBuilder


def build_detector(cfg: Dict[str, Any], backend_override: Optional[str] = None) -> Tuple[BaseDetector, str]:
    rt = cfg["runtime"]
    det_cfg = cfg["models"]["detector"]
    backend = (backend_override or rt.get("detector_backend") or rt.get("backend", "qnn_htp_fp16")).lower()
    input_size = tuple(det_cfg.get("input_size", [640, 640]))
    conf = float(det_cfg.get("conf_threshold", 0.35))
    iou = float(det_cfg.get("iou_threshold", 0.45))
    cls_id = int(det_cfg.get("person_class_id", 0))

    if backend == "onnx_cpu":
        return ONNXDetector(
            det_cfg["onnx_path"],
            input_size=input_size,
            conf_thresh=conf,
            iou_thresh=iou,
            person_class_id=cls_id,
            num_threads=int(rt.get("onnx_threads", 4)),
        ), backend
    if backend == "qnn_htp_fp16":
        return QNNDetector(
            det_cfg["qnn_fp16_path"],
            qnn_lib_dir=rt["qnn_lib_dir"],
            runner_lib_path=rt["qnn_runner_lib"],
            input_size=input_size,
            conf_thresh=conf,
            iou_thresh=iou,
            person_class_id=cls_id,
            enable_burst=(rt.get("htp_perf_mode", "burst").lower() == "burst"),
        ), backend
    if backend == "qnn_htp_int8":
        return QNNDetector(
            det_cfg["qnn_int8_path"],
            qnn_lib_dir=rt["qnn_lib_dir"],
            runner_lib_path=rt["qnn_runner_lib"],
            input_size=input_size,
            conf_thresh=conf,
            iou_thresh=iou,
            person_class_id=cls_id,
            enable_burst=(rt.get("htp_perf_mode", "burst").lower() == "burst"),
        ), backend
    raise ValueError(f"Unsupported detector backend: {backend}")


def build_reid_extractor(cfg: Dict[str, Any], backend_override: Optional[str] = None) -> Tuple[BaseReIDExtractor, str]:
    rt = cfg["runtime"]
    reid_cfg = cfg["models"]["reid"]
    backend = (backend_override or rt.get("reid_backend") or rt.get("backend", "qnn_htp_int8")).lower()
    input_size = tuple(reid_cfg.get("input_size", [256, 128]))

    if backend == "onnx_cpu":
        return ONNXReIDExtractor(
            reid_cfg["onnx_path"],
            input_size=input_size,
            num_threads=int(rt.get("onnx_threads", 4)),
        ), backend
    if backend == "qnn_htp_fp16":
        return QNNReIDExtractor(
            reid_cfg["qnn_fp16_path"],
            qnn_lib_dir=rt["qnn_lib_dir"],
            runner_lib_path=rt["qnn_runner_lib"],
            input_size=input_size,
            enable_burst=(rt.get("htp_perf_mode", "burst").lower() == "burst"),
        ), backend
    if backend == "qnn_htp_int8":
        return QNNReIDExtractor(
            reid_cfg["qnn_int8_path"],
            qnn_lib_dir=rt["qnn_lib_dir"],
            runner_lib_path=rt["qnn_runner_lib"],
            input_size=input_size,
            enable_burst=(rt.get("htp_perf_mode", "burst").lower() == "burst"),
        ), backend
    raise ValueError(f"Unsupported ReID backend: {backend}")


class MultiCameraEngine:
    """Runs multi-stream GStreamer decode -> Detection -> ByteTrack -> Adaptive ReID -> Global Gallery -> Timeline."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        det_backend: Optional[str] = None,
        reid_backend: Optional[str] = None,
        stream_backend: Optional[str] = None,
        use_homography: Optional[bool] = None,
    ):
        self.cfg = cfg
        self.cameras: List[Dict[str, str]] = list(cfg["dataset"]["cameras"])
        self.cam_ids = [c["id"] for c in self.cameras]
        self.fps = float(cfg["dataset"].get("fps", 25.0))
        self.stream_backend = stream_backend or cfg["dataset"].get("stream_backend", "auto")

        self.detector, self.det_backend_name = build_detector(cfg, det_backend)
        self.reid, self.reid_backend_name = build_reid_extractor(cfg, reid_backend)

        tr_cfg = cfg["tracker"]
        self.trackers = {
            cid: ByteTracker(
                track_high_thresh=float(tr_cfg.get("track_high_thresh", 0.50)),
                track_low_thresh=float(tr_cfg.get("track_low_thresh", 0.15)),
                new_track_thresh=float(tr_cfg.get("new_track_thresh", 0.55)),
                match_thresh=float(tr_cfg.get("match_thresh", 0.80)),
                track_buffer=int(tr_cfg.get("track_buffer", 30)),
                min_box_area=float(tr_cfg.get("min_box_area", 100.0)),
            )
            for cid in self.cam_ids
        }

        r_cfg = cfg["reid"]
        self.use_homography = bool(r_cfg.get("use_homography", True) if use_homography is None else use_homography)
        projector = None
        calib_file = cfg["dataset"].get("calibration_file")
        if self.use_homography and calib_file:
            projector = HomographyProjector.from_file(calib_file)

        self.policy = AdaptiveReIDPolicy(
            adaptive_interval_frames=int(r_cfg.get("adaptive_interval_frames", 15)),
            reextract_on_new_track=bool(r_cfg.get("reextract_on_new_track", True)),
            reextract_on_reappear=bool(r_cfg.get("reextract_on_reappear", True)),
            min_crop_height=int(r_cfg.get("min_crop_height", 48)),
            min_crop_width=int(r_cfg.get("min_crop_width", 24)),
        )
        self.reid_manager = GlobalReIDManager(
            cosine_match_thresh=float(r_cfg.get("cosine_match_thresh", 0.62)),
            ema_alpha=float(r_cfg.get("ema_alpha", 0.25)),
            max_gallery_age_sec=float(r_cfg.get("max_gallery_age_sec", 120.0)),
            use_homography=self.use_homography,
            homography_max_dist_cells=float(r_cfg.get("homography_max_dist_cells", 12.0)),
            projector=projector,
        )
        self.timeline = TimelineBuilder(max_gap_frames=int(tr_cfg.get("track_buffer", 30)))

    def run(
        self,
        start_frame: int = 0,
        max_frames: Optional[int] = None,
        on_frame: Optional[Any] = None,
    ) -> Dict[str, Any]:
        end_frame = (start_frame + max_frames) if max_frames is not None else None
        t_decode: List[float] = []
        t_detect: List[float] = []
        t_track: List[float] = []
        t_reid: List[float] = []
        t_assoc: List[float] = []
        t_total: List[float] = []

        processed = 0
        wall_start = time.perf_counter()

        with MultiCameraStreamReader(
            self.cameras,
            backend=self.stream_backend,
            fps=self.fps,
            max_frames=end_frame,
        ) as reader:
            effective_stream_backend = reader.backend
            it = iter(reader)
            while True:
                td0 = time.perf_counter()
                try:
                    frame_idx, ts, frames = next(it)
                except StopIteration:
                    break
                decode_ms = (time.perf_counter() - td0) * 1000.0
                if frame_idx < start_frame:
                    continue

                tf0 = time.perf_counter()
                tracks_by_cam = {}
                new_embs: Dict[Tuple[str, int], np.ndarray] = {}
                det_ms = 0.0
                trk_ms = 0.0
                reid_ms = 0.0

                for cam_id in self.cam_ids:
                    frame = frames[cam_id]
                    t0 = time.perf_counter()
                    dets = self.detector.detect(frame)
                    det_ms += (time.perf_counter() - t0) * 1000.0

                    t1 = time.perf_counter()
                    tracks = self.trackers[cam_id].update(dets)
                    trk_ms += (time.perf_counter() - t1) * 1000.0
                    tracks_by_cam[cam_id] = tracks

                    h_img, w_img = frame.shape[:2]
                    t2 = time.perf_counter()
                    for tr in tracks:
                        if self.policy.should_extract(cam_id, tr, frame_idx):
                            x1, y1, x2, y2 = tr.tlbr
                            x1i, y1i = max(0, int(x1)), max(0, int(y1))
                            x2i, y2i = min(w_img, int(x2)), min(h_img, int(y2))
                            if x2i > x1i and y2i > y1i:
                                crop = frame[y1i:y2i, x1i:x2i]
                                new_embs[(cam_id, tr.track_id)] = self.reid.extract(crop)
                                self.policy.mark_extracted(cam_id, tr.track_id, frame_idx)
                    reid_ms += (time.perf_counter() - t2) * 1000.0

                ta0 = time.perf_counter()
                gid_map, ground_map = self.reid_manager.update_frame(ts, tracks_by_cam, new_embs)
                assoc_ms = (time.perf_counter() - ta0) * 1000.0

                for cam_id in self.cam_ids:
                    for tr in tracks_by_cam[cam_id]:
                        key = (cam_id, tr.track_id)
                        gid = gid_map.get(key)
                        if gid is None:
                            continue
                        self.timeline.record(
                            global_id=gid,
                            camera_id=cam_id,
                            local_track_id=tr.track_id,
                            frame_idx=frame_idx,
                            ts=ts,
                            xyxy=tr.tlbr,
                            conf=tr.score,
                            ground_pos=ground_map.get(key),
                        )

                total_ms = decode_ms + (time.perf_counter() - tf0) * 1000.0
                t_decode.append(decode_ms)
                t_detect.append(det_ms)
                t_track.append(trk_ms)
                t_reid.append(reid_ms)
                t_assoc.append(assoc_ms)
                t_total.append(total_ms)
                processed += 1

                if on_frame is not None:
                    on_frame(frame_idx, ts, frames, tracks_by_cam, gid_map)

        for gid, ident in self.reid_manager.identities.items():
            self.timeline.set_identity_embedding(gid, ident.embedding)

        wall_elapsed = time.perf_counter() - wall_start
        mean_total = float(np.mean(t_total)) if t_total else 0.0
        reid_stats = self.reid_manager.get_stats(self.policy)
        peak_rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)

        return {
            "stream_backend": effective_stream_backend,
            "detector_backend": self.det_backend_name,
            "reid_backend": self.reid_backend_name,
            "use_homography": self.use_homography,
            "num_cameras": len(self.cam_ids),
            "start_frame": start_frame,
            "processed_sync_frames": processed,
            "processed_camera_frames": processed * len(self.cam_ids),
            "wall_elapsed_s": round(wall_elapsed, 3),
            "timings_per_sync_step_ms": {
                "decode_ms": round(float(np.mean(t_decode)) if t_decode else 0.0, 3),
                "detect_4cam_ms": round(float(np.mean(t_detect)) if t_detect else 0.0, 3),
                "track_4cam_ms": round(float(np.mean(t_track)) if t_track else 0.0, 3),
                "reid_adaptive_ms": round(float(np.mean(t_reid)) if t_reid else 0.0, 3),
                "assoc_ms": round(float(np.mean(t_assoc)) if t_assoc else 0.0, 3),
                "total_ms": round(mean_total, 3),
            },
            "throughput": {
                "sync_fps": round(1000.0 / max(mean_total, 1e-6), 2),
                "aggregate_stream_fps": round((1000.0 * len(self.cam_ids)) / max(mean_total, 1e-6), 2),
            },
            "peak_rss_mb": peak_rss_mb,
            "reid_stats": reid_stats,
        }

    def close(self) -> None:
        self.detector.close()
        self.reid.close()
