"""Cross-camera Global ReID gallery with Adaptive Keyframe extraction, EMA prototypes, and optional homography gating."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Set, Tuple

import numpy as np

from src.inference.base import l2_normalize
from src.tracking.bytetrack import STrack
from src.tracking.matching import linear_sum_assignment

from .geometry import HomographyProjector


@dataclass
class GlobalIdentity:
    global_id: int
    embedding: np.ndarray  # L2-normalized EMA prototype (D,)
    recent_embeddings: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=8))
    last_seen_ts: float = 0.0
    last_camera_id: str = ""
    last_ground_pos: Optional[np.ndarray] = None
    last_ground_ts: float = -1.0
    camera_positions: Dict[str, Tuple[np.ndarray, float]] = field(default_factory=dict)
    cameras_seen: Set[str] = field(default_factory=set)
    camera_local_map: Dict[str, int] = field(default_factory=dict)


class AdaptiveReIDPolicy:
    """Decides when to invoke the ReID NPU model to avoid redundant per-frame inference."""

    def __init__(
        self,
        adaptive_interval_frames: int = 15,
        reextract_on_new_track: bool = True,
        reextract_on_reappear: bool = True,
        min_crop_height: int = 48,
        min_crop_width: int = 24,
    ):
        self.interval = max(1, int(adaptive_interval_frames))
        self.on_new = bool(reextract_on_new_track)
        self.on_reappear = bool(reextract_on_reappear)
        self.min_h = int(min_crop_height)
        self.min_w = int(min_crop_width)

        self._last_extracted: Dict[Tuple[str, int], int] = {}
        self.total_observations = 0
        self.reid_extractions = 0

    def should_extract(self, cam_id: str, track: STrack, frame_idx: int) -> bool:
        self.total_observations += 1
        x1, y1, x2, y2 = track.tlbr
        if (x2 - x1) < self.min_w or (y2 - y1) < self.min_h:
            return False

        key = (cam_id, track.track_id)
        last = self._last_extracted.get(key)
        if last is None:
            return self.on_new
        if track.just_reappeared and self.on_reappear:
            return True
        return (frame_idx - last) >= self.interval

    def mark_extracted(self, cam_id: str, track_id: int, frame_idx: int) -> None:
        self._last_extracted[(cam_id, track_id)] = frame_idx
        self.reid_extractions += 1

    @property
    def skip_ratio(self) -> float:
        if self.total_observations == 0:
            return 0.0
        return 1.0 - (self.reid_extractions / self.total_observations)


class GlobalReIDManager:
    """Associates single-camera ByteTrack tracklets into unified cross-camera Global IDs."""

    def __init__(
        self,
        cosine_match_thresh: float = 0.62,
        ema_alpha: float = 0.25,
        max_gallery_age_sec: float = 120.0,
        use_homography: bool = True,
        homography_max_dist_cells: float = 12.0,
        homography_weight: float = 0.35,
        projector: Optional[HomographyProjector] = None,
        novelty_append_sim: float = 0.92,
    ):
        self.cosine_match_thresh = float(cosine_match_thresh)
        self.max_cost = 1.0 - self.cosine_match_thresh
        self.ema_alpha = float(ema_alpha)
        self.max_gallery_age_sec = float(max_gallery_age_sec)
        self.use_homography = bool(use_homography and projector is not None)
        self.homography_max_dist = float(homography_max_dist_cells)
        self.homography_weight = float(homography_weight)
        self.projector = projector
        self.novelty_append_sim = float(novelty_append_sim)

        self._next_global_id = 1
        self.identities: Dict[int, GlobalIdentity] = {}
        self.local_to_global: Dict[Tuple[str, int], int] = {}
        self.local_embeddings: Dict[Tuple[str, int], np.ndarray] = {}
        self.same_cam_collisions = 0

    def _alloc_gid(self) -> int:
        gid = self._next_global_id
        self._next_global_id += 1
        return gid

    @staticmethod
    def _appearance_distance(emb: np.ndarray, identity: GlobalIdentity) -> float:
        best_sim = float(np.dot(emb, identity.embedding))
        for prev in identity.recent_embeddings:
            s = float(np.dot(emb, prev))
            if s > best_sim:
                best_sim = s
        return 1.0 - float(np.clip(best_sim, -1.0, 1.0))

    def _spatial_cost_and_gate(
        self, ground_pos: Optional[np.ndarray], ts: float, identity: GlobalIdentity
    ) -> Tuple[Optional[float], bool]:
        if not self.use_homography or ground_pos is None:
            return None, True
        # Compare against the most recent position observed within 2.0 seconds (across any camera)
        best_dist = None
        for _, (pos, pts) in identity.camera_positions.items():
            if abs(ts - pts) <= 2.0:
                d = float(np.linalg.norm(ground_pos - pos))
                if best_dist is None or d < best_dist:
                    best_dist = d
        if best_dist is None:
            if identity.last_ground_pos is not None and abs(ts - identity.last_ground_ts) <= 2.0:
                best_dist = float(np.linalg.norm(ground_pos - identity.last_ground_pos))
        if best_dist is None:
            return None, True
        if best_dist > self.homography_max_dist:
            return None, False
        return best_dist / max(self.homography_max_dist, 1e-6), True

    def _update_identity(
        self,
        gid: int,
        cam_id: str,
        local_id: int,
        ts: float,
        emb: Optional[np.ndarray],
        ground_pos: Optional[np.ndarray],
    ) -> None:
        ident = self.identities[gid]
        ident.last_seen_ts = ts
        ident.last_camera_id = cam_id
        ident.cameras_seen.add(cam_id)
        ident.camera_local_map[cam_id] = local_id
        if ground_pos is not None:
            ident.last_ground_pos = ground_pos.copy()
            ident.last_ground_ts = ts
            ident.camera_positions[cam_id] = (ground_pos.copy(), ts)
        if emb is not None:
            updated = (1.0 - self.ema_alpha) * ident.embedding + self.ema_alpha * emb
            ident.embedding = l2_normalize(updated)
            if not ident.recent_embeddings or max(float(np.dot(emb, r)) for r in ident.recent_embeddings) < self.novelty_append_sim:
                ident.recent_embeddings.append(emb.copy())
            self.local_embeddings[(cam_id, local_id)] = emb.copy()

    def update_frame(
        self,
        ts: float,
        tracks_by_cam: Dict[str, List[STrack]],
        new_embeddings: Dict[Tuple[str, int], np.ndarray],
    ) -> Tuple[Dict[Tuple[str, int], int], Dict[Tuple[str, int], Optional[np.ndarray]]]:
        """Assign global IDs for all active tracks across all cameras in one synchronized frame."""
        # Precompute ground footpoints for active tracks
        ground_map: Dict[Tuple[str, int], Optional[np.ndarray]] = {}
        active_by_cam: Dict[str, Set[int]] = {}
        assigned: Dict[Tuple[str, int], int] = {}
        unassigned: List[Tuple[str, int, STrack, Optional[np.ndarray]]] = []

        for cam_id, tracks in tracks_by_cam.items():
            used_gids: Set[int] = set()
            for tr in tracks:
                key = (cam_id, tr.track_id)
                gp = self.projector.project_footpoint(cam_id, tr.tlbr) if self.projector else None
                ground_map[key] = gp
                emb = new_embeddings.get(key)
                if emb is not None:
                    emb = l2_normalize(emb)
                    new_embeddings[key] = emb

                if key in self.local_to_global:
                    gid = self.local_to_global[key]
                    if gid not in used_gids:
                        used_gids.add(gid)
                        assigned[key] = gid
                        self._update_identity(gid, cam_id, tr.track_id, ts, emb, gp)
                    else:
                        unassigned.append((cam_id, tr.track_id, tr, gp))
                else:
                    unassigned.append((cam_id, tr.track_id, tr, gp))
            active_by_cam[cam_id] = used_gids

        # Attempt cross-camera matching for unassigned tracks using Hungarian assignment
        if unassigned:
            # Candidate gallery IDs within age limit
            cand_ids = [
                gid
                for gid, ident in self.identities.items()
                if (ts - ident.last_seen_ts) <= self.max_gallery_age_sec
            ]

            if cand_ids:
                INF_COST = 1e6
                cost = np.full((len(unassigned), len(cand_ids)), INF_COST, dtype=np.float64)
                for i, (cam_id, local_id, tr, gp) in enumerate(unassigned):
                    emb = new_embeddings.get((cam_id, local_id), self.local_embeddings.get((cam_id, local_id)))
                    for j, gid in enumerate(cand_ids):
                        # Enforce same-camera exclusivity
                        if gid in active_by_cam.get(cam_id, set()):
                            continue
                        ident = self.identities[gid]
                        spatial_cost, spatial_ok = self._spatial_cost_and_gate(gp, ts, ident)
                        if not spatial_ok:
                            continue

                        if emb is not None:
                            app_cost = self._appearance_distance(emb, ident)
                            if spatial_cost is not None:
                                total_cost = (1.0 - self.homography_weight) * app_cost + self.homography_weight * spatial_cost
                            else:
                                total_cost = app_cost
                            if total_cost <= self.max_cost:
                                cost[i, j] = total_cost
                        elif spatial_cost is not None and spatial_cost <= 0.45:
                            # Fallback spatial match for very small crops awaiting first ReID extraction
                            cost[i, j] = spatial_cost

                rows, cols = linear_sum_assignment(cost)
                matched_u = set()
                # Process in ascending cost order to preserve same-camera exclusivity if two unassigned share cam
                pairs = sorted(((cost[r, c], int(r), int(c)) for r, c in zip(rows, cols)), key=lambda x: x[0])
                for c_val, r, c in pairs:
                    if c_val >= INF_COST * 0.5:
                        continue
                    cam_id, local_id, _, gp = unassigned[r]
                    gid = cand_ids[c]
                    if gid in active_by_cam[cam_id]:
                        continue
                    emb = new_embeddings.get((cam_id, local_id))
                    key = (cam_id, local_id)
                    self.local_to_global[key] = gid
                    active_by_cam[cam_id].add(gid)
                    assigned[key] = gid
                    self._update_identity(gid, cam_id, local_id, ts, emb, gp)
                    matched_u.add(r)

                unassigned_left = [u for idx, u in enumerate(unassigned) if idx not in matched_u]
            else:
                unassigned_left = unassigned

            # Allocate new Global IDs for remaining unmatched tracks that have an embedding (or fallback)
            for cam_id, local_id, _, gp in unassigned_left:
                key = (cam_id, local_id)
                emb = new_embeddings.get(key)
                if emb is None:
                    # Wait for first valid ReID crop before polluting gallery; assign provisional only if needed
                    emb_init = np.zeros(512, dtype=np.float32)
                    gid = self._alloc_gid()
                    self.identities[gid] = GlobalIdentity(
                        global_id=gid,
                        embedding=emb_init,
                        last_seen_ts=ts,
                        last_camera_id=cam_id,
                        last_ground_pos=gp.copy() if gp is not None else None,
                        last_ground_ts=ts if gp is not None else -1.0,
                        cameras_seen={cam_id},
                        camera_local_map={cam_id: local_id},
                    )
                    if gp is not None:
                        self.identities[gid].camera_positions[cam_id] = (gp.copy(), ts)
                else:
                    gid = self._alloc_gid()
                    ident = GlobalIdentity(
                        global_id=gid,
                        embedding=emb.copy(),
                        last_seen_ts=ts,
                        last_camera_id=cam_id,
                        last_ground_pos=gp.copy() if gp is not None else None,
                        last_ground_ts=ts if gp is not None else -1.0,
                        cameras_seen={cam_id},
                        camera_local_map={cam_id: local_id},
                    )
                    ident.recent_embeddings.append(emb.copy())
                    if gp is not None:
                        ident.camera_positions[cam_id] = (gp.copy(), ts)
                    self.identities[gid] = ident
                    self.local_embeddings[key] = emb.copy()

                self.local_to_global[key] = gid
                active_by_cam[cam_id].add(gid)
                assigned[key] = gid

        # Check invariant: no two active tracks in the same camera share a global_id
        for cam_id, tracks in tracks_by_cam.items():
            seen: Set[int] = set()
            for tr in tracks:
                gid = assigned[(cam_id, tr.track_id)]
                if gid in seen:
                    self.same_cam_collisions += 1
                seen.add(gid)

        return assigned, ground_map

    def get_stats(self, policy: Optional[AdaptiveReIDPolicy] = None) -> Dict:
        cross_cam = sum(1 for ident in self.identities.values() if len(ident.cameras_seen) >= 2)
        stats = {
            "num_global_ids": len(self.identities),
            "cross_cam_ids": cross_cam,
            "same_cam_collisions": self.same_cam_collisions,
            "cameras_per_id": {
                str(gid): sorted(ident.cameras_seen) for gid, ident in sorted(self.identities.items())
            },
        }
        if policy is not None:
            stats.update({
                "reid_extractions": policy.reid_extractions,
                "total_observations": policy.total_observations,
                "reid_skip_ratio": round(policy.skip_ratio, 4),
            })
        return stats
