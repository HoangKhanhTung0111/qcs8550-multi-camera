"""Cross-camera Global ReID gallery with Adaptive Keyframe extraction, EMA prototypes, and Multi-View Floor-Plane Fusion."""

from __future__ import annotations

from collections import Counter, deque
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
    recent_embeddings: Deque[np.ndarray] = field(default_factory=lambda: deque(maxlen=12))
    last_seen_ts: float = 0.0
    last_camera_id: str = ""
    last_ground_pos: Optional[np.ndarray] = None
    last_ground_ts: float = -1.0
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2, dtype=np.float32))
    camera_positions: Dict[str, Tuple[np.ndarray, float]] = field(default_factory=dict)
    cameras_seen: Set[str] = field(default_factory=set)
    camera_local_map: Dict[str, int] = field(default_factory=dict)


@dataclass
class _Cluster:
    members: List[Tuple[str, STrack, np.ndarray]]  # (cam_id, track, ground_pos)
    cameras: Set[str]
    pos: np.ndarray  # median (gx, gy)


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
    """Associates single-camera ByteTrack tracklets into unified cross-camera Global IDs.

    Supports two operating modes:
    - Calibrated Indoor Multi-View Fusion (`use_homography=True`): per-frame cross-camera
      floor-plane clustering + velocity-predicted Hungarian association + OSNet ReID re-entry.
    - Pure Appearance Mode (`use_homography=False`): non-overlapping camera ReID gallery
      using cosine similarity + EMA prototypes + same-camera exclusivity.
    """

    def __init__(
        self,
        cosine_match_thresh: float = 0.55,
        ema_alpha: float = 0.25,
        max_gallery_age_sec: float = 120.0,
        use_homography: bool = True,
        homography_max_dist_cells: float = 6.5,
        homography_weight: float = 0.50,
        projector: Optional[HomographyProjector] = None,
        novelty_append_sim: float = 0.90,
        max_speed_cells_per_sec: float = 10.0,
        active_window_sec: float = 1.5,
        reentry_cosine_thresh: float = 0.70,
    ):
        self.cosine_match_thresh = float(cosine_match_thresh)
        self.max_cost = 1.0 - self.cosine_match_thresh
        self.reentry_max_cost = 1.0 - float(reentry_cosine_thresh)
        self.ema_alpha = float(ema_alpha)
        self.max_gallery_age_sec = float(max_gallery_age_sec)
        self.use_homography = bool(use_homography and projector is not None)
        self.cluster_radius = float(homography_max_dist_cells)
        self.homography_max_dist = float(homography_max_dist_cells)
        self.homography_weight = float(homography_weight)
        self.projector = projector
        self.novelty_append_sim = float(novelty_append_sim)
        self.max_speed = float(max_speed_cells_per_sec)
        self.active_window_sec = float(active_window_sec)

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
        if float(np.linalg.norm(identity.embedding)) == 0.0:
            return 0.5
        best_sim = float(np.dot(emb, identity.embedding))
        for prev in identity.recent_embeddings:
            s = float(np.dot(emb, prev))
            if s > best_sim:
                best_sim = s
        return 1.0 - float(np.clip(best_sim, -1.0, 1.0))

    def _cluster_appearance_distance(self, cluster: _Cluster, identity: GlobalIdentity) -> Optional[float]:
        dists: List[float] = []
        for cam_id, tr, _ in cluster.members:
            emb = self.local_embeddings.get((cam_id, tr.track_id))
            if emb is not None:
                dists.append(self._appearance_distance(emb, identity))
        return min(dists) if dists else None

    def _update_identity(
        self,
        gid: int,
        cam_id: str,
        local_id: int,
        ts: float,
        emb: Optional[np.ndarray],
        ground_pos: Optional[np.ndarray],
        update_pos: bool = True,
    ) -> None:
        ident = self.identities[gid]
        ident.last_seen_ts = ts
        ident.last_camera_id = cam_id
        ident.cameras_seen.add(cam_id)
        ident.camera_local_map[cam_id] = local_id
        if update_pos and ground_pos is not None:
            ident.last_ground_pos = ground_pos.copy()
            ident.last_ground_ts = ts
            ident.camera_positions[cam_id] = (ground_pos.copy(), ts)
        if emb is not None:
            if float(np.linalg.norm(ident.embedding)) == 0.0:
                ident.embedding = emb.copy()
            else:
                updated = (1.0 - self.ema_alpha) * ident.embedding + self.ema_alpha * emb
                ident.embedding = l2_normalize(updated)
            if not ident.recent_embeddings or max(float(np.dot(emb, r)) for r in ident.recent_embeddings) < self.novelty_append_sim:
                ident.recent_embeddings.append(emb.copy())
            self.local_embeddings[(cam_id, local_id)] = emb.copy()

    def _cluster_multiview(self, observations: List[Tuple[str, STrack, np.ndarray]]) -> List[_Cluster]:
        # Sort by detector confidence so reliable views seed each physical-person cluster
        observations.sort(key=lambda x: x[1].score, reverse=True)
        clusters: List[_Cluster] = []

        for cam_id, tr, gp in observations:
            best_idx = -1
            best_dist = self.cluster_radius
            for idx, cl in enumerate(clusters):
                if cam_id in cl.cameras:
                    continue
                d = float(np.linalg.norm(gp - cl.pos))
                if d <= best_dist:
                    best_dist = d
                    best_idx = idx
            if best_idx >= 0:
                cl = clusters[best_idx]
                cl.members.append((cam_id, tr, gp))
                cl.cameras.add(cam_id)
                pts = np.stack([m[2] for m in cl.members], axis=0)
                cl.pos = np.median(pts, axis=0).astype(np.float32)
            else:
                clusters.append(_Cluster(members=[(cam_id, tr, gp)], cameras={cam_id}, pos=gp.copy()))
        return clusters

    def _update_frame_multiview(
        self,
        ts: float,
        tracks_by_cam: Dict[str, List[STrack]],
        new_embeddings: Dict[Tuple[str, int], np.ndarray],
    ) -> Tuple[Dict[Tuple[str, int], int], Dict[Tuple[str, int], Optional[np.ndarray]]]:
        ground_map: Dict[Tuple[str, int], Optional[np.ndarray]] = {}
        observations: List[Tuple[str, STrack, np.ndarray]] = []

        for cam_id, tracks in tracks_by_cam.items():
            for tr in tracks:
                key = (cam_id, tr.track_id)
                if key in new_embeddings:
                    emb = l2_normalize(new_embeddings[key])
                    new_embeddings[key] = emb
                    self.local_embeddings[key] = emb
                gp = self.projector.project_footpoint(cam_id, tr.tlbr) if self.projector else None
                ground_map[key] = gp
                if gp is not None:
                    observations.append((cam_id, tr, gp))

        clusters = self._cluster_multiview(observations)
        assigned: Dict[Tuple[str, int], int] = {}
        used_gids: Set[int] = set()
        matched_clusters: Set[int] = set()
        INF_COST = 1e6

        def apply_cluster_match(cl: _Cluster, gid: int) -> None:
            ident = self.identities[gid]
            dt = ts - ident.last_ground_ts if ident.last_ground_ts >= 0.0 else 0.0
            if ident.last_ground_pos is not None and 0.0 < dt <= 0.5:
                inst_vel = (cl.pos - ident.last_ground_pos) / dt
                speed = float(np.linalg.norm(inst_vel))
                if speed > self.max_speed:
                    inst_vel = inst_vel * (self.max_speed / max(speed, 1e-6))
                ident.velocity = (0.4 * inst_vel + 0.6 * ident.velocity).astype(np.float32)
            elif dt > 0.5:
                ident.velocity = np.zeros(2, dtype=np.float32)

            ident.last_ground_pos = cl.pos.copy()
            ident.last_ground_ts = ts
            ident.last_seen_ts = ts
            for cam_id, tr, gp in cl.members:
                key = (cam_id, tr.track_id)
                fresh_emb = new_embeddings.get(key)
                self._update_identity(gid, cam_id, tr.track_id, ts, fresh_emb, gp, update_pos=False)
                ident.camera_positions[cam_id] = (gp.copy(), ts)
                self.local_to_global[key] = gid
                assigned[key] = gid
            used_gids.add(gid)

        # Stage A: Match clusters to recently active identities via velocity-predicted floor distance + ReID
        active_ids = [
            gid
            for gid, ident in self.identities.items()
            if ident.last_ground_pos is not None and 0.0 <= (ts - ident.last_seen_ts) <= self.active_window_sec
        ]
        if clusters and active_ids:
            cost = np.full((len(clusters), len(active_ids)), INF_COST, dtype=np.float64)
            for i, cl in enumerate(clusters):
                prev_counts = Counter(
                    self.local_to_global[(cam_id, tr.track_id)]
                    for cam_id, tr, _ in cl.members
                    if (cam_id, tr.track_id) in self.local_to_global
                )
                for j, gid in enumerate(active_ids):
                    ident = self.identities[gid]
                    dt = max(0.0, ts - ident.last_ground_ts)
                    pred_pos = ident.last_ground_pos + ident.velocity * min(dt, 0.4)
                    d = float(np.linalg.norm(cl.pos - pred_pos))
                    gate = min(10.0, 4.0 + self.max_speed * dt)
                    if d > gate:
                        continue
                    app_dist = self._cluster_appearance_distance(cl, ident)
                    app_term = app_dist if app_dist is not None else 0.35
                    sticky_bonus = 0.28 * (prev_counts.get(gid, 0) / max(len(cl.members), 1))
                    cost[i, j] = 0.60 * (d / gate) + 0.40 * app_term - sticky_bonus

            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < INF_COST * 0.5:
                    apply_cluster_match(clusters[int(r)], active_ids[int(c)])
                    matched_clusters.add(int(r))

        # Stage B: Re-identify remaining unmatched clusters against dormant identities via ReID appearance
        unmatched_idxs = [i for i in range(len(clusters)) if i not in matched_clusters]
        dormant_ids = [
            gid
            for gid, ident in self.identities.items()
            if gid not in used_gids
            and self.active_window_sec < (ts - ident.last_seen_ts) <= self.max_gallery_age_sec
            and float(np.linalg.norm(ident.embedding)) > 0.0
        ]
        if unmatched_idxs and dormant_ids:
            cost_b = np.full((len(unmatched_idxs), len(dormant_ids)), INF_COST, dtype=np.float64)
            for row_i, ci in enumerate(unmatched_idxs):
                app_dists_found = False
                for j, gid in enumerate(dormant_ids):
                    app_dist = self._cluster_appearance_distance(clusters[ci], self.identities[gid])
                    if app_dist is not None and app_dist <= self.reentry_max_cost:
                        cost_b[row_i, j] = app_dist
                        app_dists_found = True
                if not app_dists_found:
                    continue

            rows, cols = linear_sum_assignment(cost_b)
            for r, c in zip(rows, cols):
                if cost_b[r, c] < INF_COST * 0.5:
                    ci = unmatched_idxs[int(r)]
                    apply_cluster_match(clusters[ci], dormant_ids[int(c)])
                    matched_clusters.add(ci)

        # Stage C: Spawn new Global IDs only for confirmed clusters (multi-view or stable tracklet)
        for ci, cl in enumerate(clusters):
            if ci in matched_clusters:
                continue
            confirmed = (
                (len(cl.members) >= 2 and any(tr.tracklet_len >= 2 for _, tr, _ in cl.members))
                or any(tr.tracklet_len >= 6 and tr.score >= 0.60 for _, tr, _ in cl.members)
            )
            if not confirmed:
                continue
            # Seed embedding from highest-confidence member that has an embedding
            seed_emb = np.zeros(512, dtype=np.float32)
            for cam_id, tr, _ in cl.members:
                e = self.local_embeddings.get((cam_id, tr.track_id))
                if e is not None:
                    seed_emb = e.copy()
                    break
            gid = self._alloc_gid()
            ident = GlobalIdentity(
                global_id=gid,
                embedding=seed_emb,
                last_seen_ts=ts,
                last_camera_id=cl.members[0][0],
                last_ground_pos=cl.pos.copy(),
                last_ground_ts=ts,
                cameras_seen=set(cl.cameras),
            )
            if float(np.linalg.norm(seed_emb)) > 0.0:
                ident.recent_embeddings.append(seed_emb.copy())
            self.identities[gid] = ident
            for cam_id, tr, gp in cl.members:
                key = (cam_id, tr.track_id)
                fresh_emb = new_embeddings.get(key)
                self._update_identity(gid, cam_id, tr.track_id, ts, fresh_emb, gp, update_pos=False)
                ident.camera_positions[cam_id] = (gp.copy(), ts)
                self.local_to_global[key] = gid
                assigned[key] = gid
            used_gids.add(gid)

        # Verify invariant: no two active tracks in the same camera share a global_id
        for cam_id, tracks in tracks_by_cam.items():
            seen: Set[int] = set()
            for tr in tracks:
                gid = assigned.get((cam_id, tr.track_id))
                if gid is None:
                    continue
                if gid in seen:
                    self.same_cam_collisions += 1
                seen.add(gid)

        return assigned, ground_map

    def _update_frame_appearance_only(
        self,
        ts: float,
        tracks_by_cam: Dict[str, List[STrack]],
        new_embeddings: Dict[Tuple[str, int], np.ndarray],
    ) -> Tuple[Dict[Tuple[str, int], int], Dict[Tuple[str, int], Optional[np.ndarray]]]:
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
                    self.local_embeddings[key] = emb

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

        if unassigned:
            cand_ids = [
                gid
                for gid, ident in self.identities.items()
                if (ts - ident.last_seen_ts) <= self.max_gallery_age_sec
            ]
            if cand_ids:
                INF_COST = 1e6
                cost = np.full((len(unassigned), len(cand_ids)), INF_COST, dtype=np.float64)
                for i, (cam_id, local_id, _, _) in enumerate(unassigned):
                    emb = self.local_embeddings.get((cam_id, local_id))
                    if emb is None:
                        continue
                    for j, gid in enumerate(cand_ids):
                        if gid in active_by_cam.get(cam_id, set()):
                            continue
                        app_cost = self._appearance_distance(emb, self.identities[gid])
                        if app_cost <= self.max_cost:
                            cost[i, j] = app_cost

                rows, cols = linear_sum_assignment(cost)
                matched_u = set()
                pairs = sorted(((cost[r, c], int(r), int(c)) for r, c in zip(rows, cols)), key=lambda x: x[0])
                for c_val, r, c in pairs:
                    if c_val >= INF_COST * 0.5:
                        continue
                    cam_id, local_id, _, gp = unassigned[r]
                    gid = cand_ids[c]
                    if gid in active_by_cam[cam_id]:
                        continue
                    key = (cam_id, local_id)
                    self.local_to_global[key] = gid
                    active_by_cam[cam_id].add(gid)
                    assigned[key] = gid
                    self._update_identity(gid, cam_id, local_id, ts, new_embeddings.get(key), gp)
                    matched_u.add(r)
                unassigned_left = [u for idx, u in enumerate(unassigned) if idx not in matched_u]
            else:
                unassigned_left = unassigned

            for cam_id, local_id, _, gp in unassigned_left:
                key = (cam_id, local_id)
                emb = self.local_embeddings.get(key)
                gid = self._alloc_gid()
                ident = GlobalIdentity(
                    global_id=gid,
                    embedding=emb.copy() if emb is not None else np.zeros(512, dtype=np.float32),
                    last_seen_ts=ts,
                    last_camera_id=cam_id,
                    last_ground_pos=gp.copy() if gp is not None else None,
                    last_ground_ts=ts if gp is not None else -1.0,
                    cameras_seen={cam_id},
                    camera_local_map={cam_id: local_id},
                )
                if emb is not None:
                    ident.recent_embeddings.append(emb.copy())
                self.identities[gid] = ident
                self.local_to_global[key] = gid
                active_by_cam[cam_id].add(gid)
                assigned[key] = gid

        for cam_id, tracks in tracks_by_cam.items():
            seen: Set[int] = set()
            for tr in tracks:
                gid = assigned[(cam_id, tr.track_id)]
                if gid in seen:
                    self.same_cam_collisions += 1
                seen.add(gid)

        return assigned, ground_map

    def update_frame(
        self,
        ts: float,
        tracks_by_cam: Dict[str, List[STrack]],
        new_embeddings: Dict[Tuple[str, int], np.ndarray],
    ) -> Tuple[Dict[Tuple[str, int], int], Dict[Tuple[str, int], Optional[np.ndarray]]]:
        """Assign global IDs for all active tracks across all cameras in one synchronized frame."""
        if self.use_homography:
            return self._update_frame_multiview(ts, tracks_by_cam, new_embeddings)
        return self._update_frame_appearance_only(ts, tracks_by_cam, new_embeddings)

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
