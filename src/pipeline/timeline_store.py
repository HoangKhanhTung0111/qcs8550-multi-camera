"""Track-2-ready Unified Trajectory Timeline exporter (JSON + indexed SQLite)."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class TimelineBuilder:
    """Collects per-frame tracked observations and merges contiguous segments per (global_id, camera, local_id)."""

    def __init__(self, max_gap_frames: int = 30):
        self.max_gap_frames = int(max_gap_frames)
        self._open_segments: Dict[Tuple[int, str, int], Dict[str, Any]] = {}
        self._closed_segments: List[Dict[str, Any]] = []
        self._embeddings: Dict[int, List[float]] = {}

    def record(
        self,
        global_id: int,
        camera_id: str,
        local_track_id: int,
        frame_idx: int,
        ts: float,
        xyxy: np.ndarray,
        conf: float,
        ground_pos: Optional[np.ndarray] = None,
    ) -> None:
        key = (int(global_id), str(camera_id), int(local_track_id))
        bbox_entry: Dict[str, Any] = {
            "frame": int(frame_idx),
            "ts": round(float(ts), 4),
            "xyxy": [round(float(v), 2) for v in xyxy],
            "conf": round(float(conf), 4),
        }
        if ground_pos is not None:
            bbox_entry["ground_xy"] = [round(float(ground_pos[0]), 2), round(float(ground_pos[1]), 2)]

        seg = self._open_segments.get(key)
        if seg is not None and (frame_idx - seg["end_frame"]) <= self.max_gap_frames:
            seg["end_frame"] = int(frame_idx)
            seg["end_ts"] = round(float(ts), 4)
            seg["bboxes"].append(bbox_entry)
            return

        if seg is not None:
            self._closed_segments.append(seg)

        self._open_segments[key] = {
            "global_id": int(global_id),
            "camera_id": str(camera_id),
            "local_track_id": int(local_track_id),
            "start_frame": int(frame_idx),
            "end_frame": int(frame_idx),
            "start_ts": round(float(ts), 4),
            "end_ts": round(float(ts), 4),
            "bboxes": [bbox_entry],
        }

    def set_identity_embedding(self, global_id: int, embedding: np.ndarray) -> None:
        vec = np.asarray(embedding, dtype=np.float32).reshape(-1)
        if vec.size > 0 and float(np.linalg.norm(vec)) > 0.0:
            self._embeddings[int(global_id)] = [round(float(x), 6) for x in vec]

    def finalize(self, dataset: str, cameras: List[str]) -> Dict[str, Any]:
        all_segs = self._closed_segments + list(self._open_segments.values())
        all_segs.sort(key=lambda s: (s["global_id"], s["start_frame"], s["camera_id"]))
        for seg in all_segs:
            seg["embedding"] = self._embeddings.get(seg["global_id"], [])

        return {
            "dataset": dataset,
            "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "cameras": list(cameras),
            "global_tracks": all_segs,
        }

    def export_json(self, path: str | Path, dataset: str, cameras: List[str]) -> Dict[str, Any]:
        payload = self.finalize(dataset, cameras)
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def export_sqlite(self, path: str | Path, payload: Dict[str, Any]) -> None:
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if out_path.exists():
            out_path.unlink()

        conn = sqlite3.connect(str(out_path))
        try:
            cur = conn.cursor()
            cur.executescript(
                """
                CREATE TABLE global_identities (
                    global_id INTEGER PRIMARY KEY,
                    cameras TEXT NOT NULL,
                    first_ts REAL NOT NULL,
                    last_ts REAL NOT NULL,
                    embedding_json TEXT NOT NULL
                );
                CREATE TABLE track_segments (
                    segment_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    global_id INTEGER NOT NULL,
                    camera_id TEXT NOT NULL,
                    local_track_id INTEGER NOT NULL,
                    start_frame INTEGER NOT NULL,
                    end_frame INTEGER NOT NULL,
                    start_ts REAL NOT NULL,
                    end_ts REAL NOT NULL,
                    num_boxes INTEGER NOT NULL,
                    FOREIGN KEY (global_id) REFERENCES global_identities(global_id)
                );
                CREATE TABLE detections (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    segment_id INTEGER NOT NULL,
                    global_id INTEGER NOT NULL,
                    camera_id TEXT NOT NULL,
                    frame INTEGER NOT NULL,
                    ts REAL NOT NULL,
                    x1 REAL NOT NULL,
                    y1 REAL NOT NULL,
                    x2 REAL NOT NULL,
                    y2 REAL NOT NULL,
                    conf REAL NOT NULL,
                    gx REAL,
                    gy REAL,
                    FOREIGN KEY (segment_id) REFERENCES track_segments(segment_id)
                );
                CREATE INDEX idx_segments_gid ON track_segments(global_id);
                CREATE INDEX idx_segments_cam_ts ON track_segments(camera_id, start_ts, end_ts);
                CREATE INDEX idx_dets_gid_frame ON detections(global_id, frame);
                """
            )

            # Aggregate global identities
            gid_meta: Dict[int, Dict[str, Any]] = {}
            for seg in payload["global_tracks"]:
                gid = seg["global_id"]
                info = gid_meta.setdefault(
                    gid,
                    {"cameras": set(), "first_ts": seg["start_ts"], "last_ts": seg["end_ts"], "embedding": seg["embedding"]},
                )
                info["cameras"].add(seg["camera_id"])
                info["first_ts"] = min(info["first_ts"], seg["start_ts"])
                info["last_ts"] = max(info["last_ts"], seg["end_ts"])
                if not info["embedding"] and seg["embedding"]:
                    info["embedding"] = seg["embedding"]

            for gid, info in sorted(gid_meta.items()):
                cur.execute(
                    "INSERT INTO global_identities(global_id, cameras, first_ts, last_ts, embedding_json) VALUES (?, ?, ?, ?, ?)",
                    (gid, json.dumps(sorted(info["cameras"])), info["first_ts"], info["last_ts"], json.dumps(info["embedding"])),
                )

            det_rows = []
            for seg in payload["global_tracks"]:
                cur.execute(
                    """
                    INSERT INTO track_segments(
                        global_id, camera_id, local_track_id, start_frame, end_frame, start_ts, end_ts, num_boxes
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        seg["global_id"],
                        seg["camera_id"],
                        seg["local_track_id"],
                        seg["start_frame"],
                        seg["end_frame"],
                        seg["start_ts"],
                        seg["end_ts"],
                        len(seg["bboxes"]),
                    ),
                )
                seg_id = cur.lastrowid
                for b in seg["bboxes"]:
                    gx, gy = (b["ground_xy"][0], b["ground_xy"][1]) if "ground_xy" in b else (None, None)
                    det_rows.append((
                        seg_id,
                        seg["global_id"],
                        seg["camera_id"],
                        b["frame"],
                        b["ts"],
                        b["xyxy"][0],
                        b["xyxy"][1],
                        b["xyxy"][2],
                        b["xyxy"][3],
                        b["conf"],
                        gx,
                        gy,
                    ))
            cur.executemany(
                """
                INSERT INTO detections(
                    segment_id, global_id, camera_id, frame, ts, x1, y1, x2, y2, conf, gx, gy
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                det_rows,
            )
            conn.commit()
        finally:
            conn.close()


def query_person_appearances(db_path: str | Path, global_id: int) -> List[Dict[str, Any]]:
    """Track-2 helper: return all camera appearances and time intervals for a given global_id."""
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT camera_id, local_track_id, start_frame, end_frame, start_ts, end_ts, num_boxes
            FROM track_segments
            WHERE global_id = ?
            ORDER BY start_ts ASC, camera_id ASC
            """,
            (int(global_id),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()
