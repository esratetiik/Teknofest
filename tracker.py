"""
Hafif KLT (optik akış) takipçisi. Bir referans bir karede DOĞRULANINCA, sonraki
birkaç karede tam eşleme yapmadan kutuyu optik akışla taşırız; her `reverify_every`
karede bir veya takip zayıflayınca tam eşlemeyle yeniden doğrularız.

Faydası: compute'u düşürür (Görev 2'deki optik akış birikimini yeniden kullanır)
ve kutuları kare boyunca stabilize ederek zamansal tutarlılık kazandırır.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple
import numpy as np
import cv2


@dataclass
class Track:
    object_id: int
    bbox: Tuple[float, float, float, float]
    confidence: float
    points: np.ndarray                 # (M,1,2) takip edilen iç noktalar
    age: int = 0                       # son doğrulamadan bu yana geçen kare
    box_offset: np.ndarray = field(default=None)  # noktaların kutu köşesine göre yerleşimi


class KLTTracker:
    def __init__(self, cfg):
        self.cfg = cfg
        self.prev_gray: Optional[np.ndarray] = None
        self.tracks: Dict[int, Track] = {}
        self.lk_params = dict(
            winSize=(cfg.lk_win_size, cfg.lk_win_size),
            maxLevel=cfg.lk_max_level,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

    def set_frame(self, gray: np.ndarray):
        self.prev_gray = gray

    def seed(self, object_id: int, bbox, confidence: float, gray: np.ndarray):
        """Doğrulanmış bir tespiti takibe al: kutu içinde iyi noktalar bul."""
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1 = max(x1, 0), max(y1, 0)
        x2, y2 = min(x2, gray.shape[1] - 1), min(y2, gray.shape[0] - 1)
        if x2 - x1 < 4 or y2 - y1 < 4:
            return
        roi = gray[y1:y2, x1:x2]
        pts = cv2.goodFeaturesToTrack(roi, maxCorners=80, qualityLevel=0.01,
                                      minDistance=5)
        if pts is None or len(pts) < self.cfg.min_track_points:
            return
        pts[:, 0, 0] += x1
        pts[:, 0, 1] += y1
        self.tracks[object_id] = Track(
            object_id=object_id, bbox=tuple(map(float, (x1, y1, x2, y2))),
            confidence=confidence, points=pts.astype(np.float32),
            box_offset=pts[:, 0, :] - np.array([x1, y1], np.float32),
        )

    def update(self, gray: np.ndarray) -> Dict[int, Track]:
        """Aktif takipleri yeni kareye taşır; kaybolanları düşürür.
        TÜM izlerin noktaları TEK optik-akış çağrısında işlenir (izleri ayrı ayrı
        çağırmak kare başına ~11 LK çağrısına ve ciddi darboğaza yol açıyordu)."""
        alive: Dict[int, Track] = {}
        if self.prev_gray is None or not self.tracks:
            self.prev_gray = gray
            self.tracks = {}
            return alive
        # Boyut değişiminde optik akış patlar; izleri sıfırla (çökme yerine graceful)
        if gray.shape != self.prev_gray.shape:
            self.prev_gray = gray
            self.tracks = {}
            return alive

        oids = list(self.tracks.keys())
        counts = [len(self.tracks[o].points) for o in oids]
        all_pts = np.concatenate([self.tracks[o].points for o in oids], axis=0)
        nxt, stt, _ = cv2.calcOpticalFlowPyrLK(
            self.prev_gray, gray, all_pts, None, **self.lk_params)

        off = 0
        for oid, c in zip(oids, counts):
            tr = self.tracks[oid]
            seg_next = nxt[off:off + c]
            seg_prev = tr.points
            good = stt[off:off + c].ravel() == 1
            off += c
            if good.sum() < self.cfg.min_track_points:
                continue
            gp = seg_next[good]
            disp = (gp[:, 0, :] - seg_prev[good][:, 0, :]).astype(np.float32)
            dx, dy = np.median(disp[:, 0]), np.median(disp[:, 1])
            x1, y1, x2, y2 = tr.bbox
            alive[oid] = Track(
                object_id=oid, bbox=(x1 + dx, y1 + dy, x2 + dx, y2 + dy),
                confidence=tr.confidence, points=gp.astype(np.float32), age=tr.age + 1,
            )

        self.tracks = alive
        self.prev_gray = gray
        return alive

    def needs_reverify(self, track: Track) -> bool:
        return track.age >= self.cfg.reverify_every

    def drop(self, object_id: int):
        self.tracks.pop(object_id, None)
