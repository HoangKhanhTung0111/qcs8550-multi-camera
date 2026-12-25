"""Single-camera ByteTrack implementation (2-stage high/low confidence IoU association)."""

from __future__ import annotations

from enum import IntEnum
from typing import List, Optional, Tuple

import numpy as np

from src.inference.base import Detection

from .kalman import KalmanFilter, xyah_to_xyxy, xyxy_to_xyah
from .matching import iou_matrix, linear_sum_assignment


class TrackState(IntEnum):
    NEW = 0
    TRACKED = 1
    LOST = 2
    REMOVED = 3


class STrack:
    """Single-camera track state maintained by ByteTracker."""

    def __init__(self, tlbr: np.ndarray, score: float, track_id: int = -1):
        self._tlbr = np.asarray(tlbr, dtype=np.float32)
        self.score = float(score)
        self.track_id = track_id
        self.state = TrackState.NEW
        self.is_activated = False
        self.just_reappeared = False
        self.frame_id = 0
        self.start_frame = 0
        self.tracklet_len = 0
        self.mean: Optional[np.ndarray] = None
        self.covariance: Optional[np.ndarray] = None

    @property
    def tlbr(self) -> np.ndarray:
        if self.mean is None:
            return self._tlbr.copy()
        return xyah_to_xyxy(self.mean[:4])

    def activate(self, kf: KalmanFilter, frame_id: int, track_id: int) -> None:
        self.track_id = track_id
        self.mean, self.covariance = kf.initiate(xyxy_to_xyah(self._tlbr))
        self.tracklet_len = 1
        self.state = TrackState.TRACKED
        self.is_activated = True
        self.just_reappeared = False
        self.frame_id = frame_id
        self.start_frame = frame_id

    def predict(self, kf: KalmanFilter) -> None:
        if self.mean is None or self.covariance is None:
            return
        mean = self.mean.copy()
        if self.state != TrackState.TRACKED:
            mean[7] = 0.0  # Dampen height velocity while lost
        self.mean, self.covariance = kf.predict(mean, self.covariance)

    def update(self, new_det: "STrack", kf: KalmanFilter, frame_id: int) -> None:
        assert self.mean is not None and self.covariance is not None
        self.just_reappeared = self.state == TrackState.LOST
        self.mean, self.covariance = kf.update(self.mean, self.covariance, xyxy_to_xyah(new_det._tlbr))
        self._tlbr = new_det._tlbr.copy()
        self.score = new_det.score
        self.frame_id = frame_id
        self.tracklet_len += 1
        self.state = TrackState.TRACKED
        self.is_activated = True

    def mark_lost(self) -> None:
        self.state = TrackState.LOST
        self.just_reappeared = False

    def mark_removed(self) -> None:
        self.state = TrackState.REMOVED
        self.just_reappeared = False


def _match_iou(
    tracks: List[STrack], dets: List[STrack], max_cost: float
) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    t_boxes = np.stack([t.tlbr for t in tracks], axis=0)
    d_boxes = np.stack([d._tlbr for d in dets], axis=0)
    cost = 1.0 - iou_matrix(t_boxes, d_boxes)

    row_ind, col_ind = linear_sum_assignment(cost)
    matches: List[Tuple[int, int]] = []
    matched_t = set()
    matched_d = set()
    for r, c in zip(row_ind, col_ind):
        if cost[r, c] <= max_cost:
            matches.append((int(r), int(c)))
            matched_t.add(int(r))
            matched_d.add(int(c))

    unmatched_t = [i for i in range(len(tracks)) if i not in matched_t]
    unmatched_d = [j for j in range(len(dets)) if j not in matched_d]
    return matches, unmatched_t, unmatched_d


class ByteTracker:
    """Two-stage ByteTrack tracker for one camera stream."""

    def __init__(
        self,
        track_high_thresh: float = 0.50,
        track_low_thresh: float = 0.15,
        new_track_thresh: float = 0.55,
        match_thresh: float = 0.80,
        track_buffer: int = 30,
        min_box_area: float = 100.0,
    ):
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.match_thresh = match_thresh
        self.max_time_lost = track_buffer
        self.min_box_area = min_box_area

        self.kf = KalmanFilter()
        self.frame_id = 0
        self._next_id = 1
        self.tracked_stracks: List[STrack] = []
        self.lost_stracks: List[STrack] = []

    def _alloc_id(self) -> int:
        tid = self._next_id
        self._next_id += 1
        return tid

    def update(self, detections: List[Detection]) -> List[STrack]:
        self.frame_id += 1

        high_dets: List[STrack] = []
        low_dets: List[STrack] = []
        for det in detections:
            tlbr = det.as_xyxy()
            area = max(0.0, float(tlbr[2] - tlbr[0])) * max(0.0, float(tlbr[3] - tlbr[1]))
            if area < self.min_box_area:
                continue
            if det.score >= self.track_high_thresh:
                high_dets.append(STrack(tlbr, det.score))
            elif det.score >= self.track_low_thresh:
                low_dets.append(STrack(tlbr, det.score))

        # Predict active + lost tracks
        strack_pool = self.tracked_stracks + self.lost_stracks
        for t in strack_pool:
            t.predict(self.kf)
            t.just_reappeared = False

        # Stage 1: Match active + lost tracks with high-confidence detections
        matches1, u_pool, u_high = _match_iou(strack_pool, high_dets, max_cost=self.match_thresh)
        activated_stracks: List[STrack] = []
        refind_stracks: List[STrack] = []
        for ti, di in matches1:
            track = strack_pool[ti]
            det = high_dets[di]
            if track.state == TrackState.TRACKED:
                track.update(det, self.kf, self.frame_id)
                activated_stracks.append(track)
            else:
                track.update(det, self.kf, self.frame_id)
                refind_stracks.append(track)

        # Stage 2: Match remaining TRACKED tracks with low-confidence detections
        r_tracked = [strack_pool[i] for i in u_pool if strack_pool[i].state == TrackState.TRACKED]
        matches2, u_tracked2, _ = _match_iou(r_tracked, low_dets, max_cost=0.50)
        for ti, di in matches2:
            track = r_tracked[ti]
            det = low_dets[di]
            track.update(det, self.kf, self.frame_id)
            activated_stracks.append(track)

        lost_now: List[STrack] = []
        for i in u_tracked2:
            track = r_tracked[i]
            track.mark_lost()
            lost_now.append(track)

        # Stage 3: Initialize new tracks from remaining high-confidence detections
        for di in u_high:
            det = high_dets[di]
            if det.score >= self.new_track_thresh:
                det.activate(self.kf, self.frame_id, self._alloc_id())
                activated_stracks.append(det)

        # Keep still-lost tracks within buffer window
        active_ids = {t.track_id for t in activated_stracks + refind_stracks}
        next_lost: List[STrack] = []
        for t in self.lost_stracks + lost_now:
            if t.track_id in active_ids:
                continue
            if self.frame_id - t.frame_id > self.max_time_lost:
                t.mark_removed()
            else:
                next_lost.append(t)

        # Deduplicate active tracks preserving latest update
        dedup = {}
        for t in activated_stracks + refind_stracks:
            dedup[t.track_id] = t
        self.tracked_stracks = sorted(dedup.values(), key=lambda t: t.track_id)
        self.lost_stracks = next_lost
        return list(self.tracked_stracks)
