"""
Görev 3 boru hattı. Kare başına:
  1. Aktif takipleri optik akışla taşı (tam eşleme yapmadan)
  2. DINOv2 kapılama ile aday referans+bölgeleri seç
  3. Sadece adaylarda ince eşleme + RANSAC lokalizasyon
  4. Güven eşiğini geçenleri kabul et, takibe ekle
  5. object_id başına TEK kutu bırak (fazlası FP = mAP düşer)
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple
import time
import numpy as np
import cv2

from localization import estimate_bbox, confidence_score
from gating import Gating, NoGating
from tracker import KLTTracker
from modality import REPRESENTATIONS


@dataclass
class UndefinedDetection:
    object_id: int
    bbox: Tuple[float, float, float, float]   # (tlx, tly, brx, bry)
    confidence: float
    source: str                               # "match" | "track"


def _valid_frame(img) -> bool:
    """Kirli/bozuk girdiye karşı koruma: geçerli bir HxWx3 uint8 kare mi?"""
    return (isinstance(img, np.ndarray) and img.ndim == 3 and img.shape[2] == 3
            and img.shape[0] >= 16 and img.shape[1] >= 16 and img.dtype == np.uint8)


def _frame_signature(img: np.ndarray) -> int:
    """Ucuz donmuş/tekrar kare imzası: 16x16'ya indir, baytları hashle."""
    small = cv2.resize(img, (16, 16), interpolation=cv2.INTER_AREA)
    return hash(small.tobytes())


class Task3Pipeline:
    def __init__(self, cfg, references, encoder, matcher):
        self.cfg = cfg
        self.references = {r.object_id: r for r in references}
        self.matcher = matcher
        self.tracker = KLTTracker(cfg.tracker) if cfg.tracker.enabled else None
        if cfg.gating.enabled:
            self.gate = Gating(encoder, cfg.gating)
        else:
            self.gate = NoGating()
        # Zamanlama durumu
        self.frame_idx = 0
        self._last_match_frame: Dict[int, int] = {}   # oid -> son eşlendiği kare (açlık önleme)
        # Donmuş/tekrar kare tespiti (spec: donma/tekrar olur -> bedava yeniden kullan)
        self._last_sig = None
        self._last_result: List[UndefinedDetection] = []

    # --------------------------------------------------------------------- #
    def _attempt(self, ref_img, crop, ref, x1, y1, frame_gray):
        """Verilen (ön işlenmiş) ref/crop temsili üzerinde tek eşleme denemesi."""
        ref_pts, crop_pts, _c = self.matcher.match(ref_img, crop)
        if len(ref_pts) < 4:
            return None
        frame_pts = crop_pts + np.array([x1, y1], np.float32)   # kırpım -> tam kare
        res = estimate_bbox(
            ref.wh, ref_pts, frame_pts,
            (frame_gray.shape[1], frame_gray.shape[0]),
            self.cfg.matcher, self.cfg.localization,
        )
        if res is None:
            return None
        conf = confidence_score(res.n_inliers, res.inlier_ratio,
                                self.cfg.confidence, res.reproj_error)
        return UndefinedDetection(ref.object_id, res.bbox, conf, "match")

    def _match_one(self, ref, crop_box, frame_gray) -> UndefinedDetection | None:
        x1, y1, x2, y2 = crop_box
        crop = frame_gray[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        # 1. geçiş: ham gri-ton (aynı modalitede en iyisi)
        best = self._attempt(ref.gray, crop, ref, x1, y1, frame_gray)

        # 2. geçiş: ham zayıfsa modalite-değişmez temsilde yeniden dene
        mcfg = self.cfg.matcher
        weak = best is None or best.confidence < mcfg.cross_modal_skip_conf
        if mcfg.cross_modal_fallback and weak:
            rep = REPRESENTATIONS[mcfg.cross_modal_representation]
            alt = self._attempt(ref.gray_struct, rep(crop), ref, x1, y1, frame_gray)
            if alt is not None and (best is None or alt.confidence > best.confidence):
                best = alt

        if best is None or best.confidence < self.cfg.confidence.threshold:
            return None
        return best

    # --------------------------------------------------------------------- #
    def _priority(self, candidates, alive):
        """Eşleme bütçesini nereye harcayacağımızı sırala.

        Öncelik mantığı: izi OLMAYAN referansı bu karede eşleyemezsek onun için
        HİÇBİR kutu üretemeyiz (kaçırma). İzi olan referansı eşleyemezsek elimizde
        (eskiyen) iz kutusu var. Dolayısıyla:
            1) izsiz adaylar  (açlıktakiler en başa, sonra gating skoruna göre)
            2) izli ama reverify vakti gelmiş adaylar (yedek kutusu var, düşük öncelik)
        İzli ve reverify gerekmeyen adaylar hiç eşlenmez (sadece iz kutusu kullanılır).
        """
        untracked, reverify = [], []
        for c in candidates:
            tr = alive.get(c.object_id)
            if tr is None:
                untracked.append(c)
            elif self.tracker is not None and self.tracker.needs_reverify(tr):
                reverify.append(c)
            # izli & taze -> listeye alınmaz (eşleme yok)
        starv = self.cfg.scheduling.starvation_frames

        def untracked_key(c):
            stale = self.frame_idx - self._last_match_frame.get(c.object_id, -10**9)
            return (stale >= starv, c.score)          # açlıktakiler önce, sonra skor
        untracked.sort(key=untracked_key, reverse=True)
        reverify.sort(key=lambda c: c.score, reverse=True)
        return untracked + reverify

    def process_frame(self, frame_bgr: np.ndarray) -> List[UndefinedDetection]:
        self.frame_idx += 1
        # Kirli/bozuk kare -> boş sonuç (çökme yok; %13 kare kaybını önler)
        if not _valid_frame(frame_bgr):
            return []
        # Donmuş/tekrar kare -> önceki sonucu bedava yeniden kullan (eşleme atla)
        sig = _frame_signature(frame_bgr)
        if sig == self._last_sig:
            return self._last_result
        frame_gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        detections: Dict[int, UndefinedDetection] = {}

        # 1) Takip taşıma; taze izler için iz kutusunu doğrudan taban al
        alive = self.tracker.update(frame_gray) if self.tracker is not None else {}
        for oid, tr in alive.items():
            if self.tracker is None or not self.tracker.needs_reverify(tr):
                detections[oid] = UndefinedDetection(oid, tr.bbox, tr.confidence, "track")

        # 2) Kapılama + öncelik sırası
        candidates = self.gate.candidates(frame_bgr, list(self.references.values()))
        ordered = self._priority(candidates, alive)

        # 3) Eşleme bütçesini sırayla harca
        sch = self.cfg.scheduling
        budget_s = sch.budget_ms_per_frame / 1000.0
        t0 = time.perf_counter()
        n_matched = 0

        for cand in ordered:
            oid = cand.object_id
            over_time = sch.enabled and budget_s > 0 and (time.perf_counter() - t0) >= budget_s
            over_count = sch.max_matches_per_frame > 0 and n_matched >= sch.max_matches_per_frame
            if over_time or over_count:
                # ERTELE: izi olan referansın (eskiyen) iz kutusunu koru; izsiz atlanır
                # (sonraki karede açlık önceliğiyle en başa gelecek).
                tr = alive.get(oid)
                if tr is not None and oid not in detections:
                    detections[oid] = UndefinedDetection(oid, tr.bbox, tr.confidence, "track")
                continue

            ref = self.references[oid]
            det = self._match_one(ref, cand.crop_box, frame_gray)
            n_matched += 1
            self._last_match_frame[oid] = self.frame_idx

            if det is not None:
                if oid not in detections or det.confidence > detections[oid].confidence:
                    detections[oid] = det
                    if self.tracker is not None:
                        self.tracker.seed(oid, det.bbox, det.confidence, frame_gray)
            else:
                # eşleme başarısız ama iz varsa iz kutusunu koru (kaybetme)
                tr = alive.get(oid)
                if tr is not None and oid not in detections:
                    detections[oid] = UndefinedDetection(oid, tr.bbox, tr.confidence, "track")

        # object_id başına tek kutu zaten sağlandı
        result = list(detections.values())
        self._last_sig = sig
        self._last_result = result
        return result
