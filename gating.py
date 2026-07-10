"""
Kaba kapılama. Kare başına DINOv2 yoğun patch özelliklerini BİR KEZ çıkarır
(tüm referanslar arasında paylaşılır — asıl hız kazancı burada). Her referansın
global gömüsünü kare patch'leriyle kosinüs benzerliğine sokup:
  - tepe skoru  -> "bu referans bu karede muhtemelen var mı?" (yoksa pahalı eşlemeyi atla)
  - tepe konumu -> aday kırpım bölgesi
üretir. Bu aynı zamanda "referans oturumda hiç bulunmayabilir" senaryosunu
bedavaya ele alır.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import numpy as np
import cv2


@dataclass
class Candidate:
    object_id: int
    score: float
    crop_box: Tuple[int, int, int, int]   # tam kare koordinatında (x1,y1,x2,y2)


class Gating:
    def __init__(self, encoder, cfg):
        self.encoder = encoder
        self.cfg = cfg

    def _topk_peaks(self, heat: np.ndarray, wp: int):
        """Isı haritasından NMS'li top-K tepe (idx, score). Recall için: nesne
        global tepede değilse ikincil tepelerden yakalanır."""
        h = heat.astype(np.float32).copy()
        r = self.cfg.gate_nms_radius
        peaks = []
        for _ in range(max(1, self.cfg.gate_top_k)):
            idx = int(h.argmax())
            score = float(h.flat[idx])
            if score < self.cfg.gate_score_threshold:
                break
            peaks.append((idx, score))
            py, px = divmod(idx, wp)
            h[max(0, py - r):py + r + 1, max(0, px - r):px + r + 1] = -1e9
        return peaks

    def _crop_box(self, idx, wp, cell_h, cell_w, ref, W, H):
        py, px = divmod(idx, wp)
        cx = (px + 0.5) * cell_w
        cy = (py + 0.5) * cell_h
        rw, rh = ref.wh
        half_w = max(0.5 * rw * self.cfg.crop_margin_ratio, cell_w * 1.5)
        half_h = max(0.5 * rh * self.cfg.crop_margin_ratio, cell_h * 1.5)
        x1 = int(np.clip(cx - half_w, 0, W - 1)); y1 = int(np.clip(cy - half_h, 0, H - 1))
        x2 = int(np.clip(cx + half_w, 0, W - 1)); y2 = int(np.clip(cy + half_h, 0, H - 1))
        return (x1, y1, x2, y2)

    def candidates(self, frame_bgr: np.ndarray, references) -> List[Candidate]:
        H, W = frame_bgr.shape[:2]
        tokens, (hp, wp) = self.encoder.dense_tokens(frame_bgr)   # (hp,wp,C)
        flat = tokens.reshape(-1, tokens.shape[-1])               # (hp*wp, C)
        cell_h, cell_w = H / hp, W / wp

        out: List[Candidate] = []
        for ref in references:
            sims = flat @ ref.embedding                           # CLS benzerliği (zayıf)
            pe = getattr(ref, "patch_embedding", None)
            if pe is not None:
                # patch-patch benzerliği (aynı uzay -> çok daha güçlü); max al
                sims = np.maximum(sims, flat @ pe)
            for idx, score in self._topk_peaks(sims.reshape(hp, wp), wp):
                box = self._crop_box(idx, wp, cell_h, cell_w, ref, W, H)
                if box[2] - box[0] < 8 or box[3] - box[1] < 8:
                    continue
                out.append(Candidate(ref.object_id, score, box))
        return out


class NoGating:
    """Kapılama kapalıyken: her referans için tam kareyi aday döndür (yavaş)."""
    def candidates(self, frame_bgr, references):
        H, W = frame_bgr.shape[:2]
        return [Candidate(r.object_id, 1.0, (0, 0, W - 1, H - 1)) for r in references]
