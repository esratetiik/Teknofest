"""
Referans deposu. Oturum başında verilen referans nesne kırpımlarını yükler ve
her biri için:
  - DINOv2 global gömüsü (kaba kapılama / benzerlik için)
  - eşleme için gri-tonlu görüntü
  - modalite-normalize varyant (CLAHE) — termal<->RGB için sigorta
hazırlar. Bu, oturum başında BİR KEZ yapılır; kare döngüsünde tekrarlanmaz.
"""
from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import List
import numpy as np
import cv2

from modality import to_structural


@dataclass
class Reference:
    object_id: int
    name: str
    image_bgr: np.ndarray
    gray: np.ndarray            # eşleştiriciye giren ham gri
    gray_norm: np.ndarray       # CLAHE'li varyant
    gray_struct: np.ndarray     # modalite-değişmez yapısal temsil (çapraz-modalite yedeği)
    wh: tuple                   # (w, h)
    embedding: np.ndarray       # (C,) L2-normalize DINOv2 CLS gömü
    patch_embedding: np.ndarray = None  # (C,) L2-normalize ORTALAMA patch token
    #   (kare patch'leriyle AYNI uzay -> kapılama benzerliği çok daha güçlü)


def _clahe(gray: np.ndarray) -> np.ndarray:
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


class DinoEncoder:
    """DINOv2 sarmalayıcı. Ağırlıklar torch.hub cache'inden OFFLINE yüklenmeli."""
    def __init__(self, cfg):
        import torch
        self.torch = torch
        self.device = cfg.device
        self.patch = 14
        self.long_side = cfg.input_long_side
        # OFFLINE: repoyu ve ağırlıkları önceden indir; source='local' ile bağla.
        self.model = torch.hub.load("facebookresearch/dinov2", cfg.backbone)
        self.model = self.model.to(self.device).eval()
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def _prep(self, bgr: np.ndarray, long_side: int):
        h, w = bgr.shape[:2]
        s = long_side / max(h, w)
        nw, nh = int(round(w * s)), int(round(h * s))
        nw = max(self.patch, (nw // self.patch) * self.patch)
        nh = max(self.patch, (nh // self.patch) * self.patch)
        img = cv2.resize(bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        t = self.torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255.0
        t = (t.to(self.device) - self.mean) / self.std
        return t, (nh // self.patch, nw // self.patch)

    def global_embedding(self, bgr: np.ndarray) -> np.ndarray:
        t, _ = self._prep(bgr, self.long_side)
        with self.torch.no_grad():
            feat = self.model.forward_features(t)
            vec = feat["x_norm_clstoken"][0]
            vec = vec / (vec.norm() + 1e-8)
        return vec.detach().cpu().numpy().astype(np.float32)

    def dense_tokens(self, bgr: np.ndarray):
        """(Hp, Wp, C) L2-normalize patch token haritası + grid boyutu döndürür."""
        t, (hp, wp) = self._prep(bgr, self.long_side)
        with self.torch.no_grad():
            feat = self.model.forward_features(t)
            tok = feat["x_norm_patchtokens"][0]           # (Hp*Wp, C)
            tok = tok / (tok.norm(dim=-1, keepdim=True) + 1e-8)
        tok = tok.detach().cpu().numpy().astype(np.float32).reshape(hp, wp, -1)
        return tok, (hp, wp)

    def mean_patch_embedding(self, bgr: np.ndarray) -> np.ndarray:
        """Referansın ORTALAMA patch token'ı (L2-normalize). Kare patch token'larıyla
        AYNI temsil uzayında olduğundan kapılama benzerliği CLS'ten çok daha güçlüdür."""
        tok, _ = self.dense_tokens(bgr)
        v = tok.reshape(-1, tok.shape[-1]).mean(0)
        v = v / (np.linalg.norm(v) + 1e-8)
        return v.astype(np.float32)


def load_references(references_dir: str, encoder: "DinoEncoder") -> List[Reference]:
    refs: List[Reference] = []
    paths = sorted(
        p for p in Path(references_dir).iterdir()
        if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    )
    for oid, p in enumerate(paths):
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]
        refs.append(Reference(
            object_id=oid, name=p.stem, image_bgr=bgr, gray=gray,
            gray_norm=_clahe(gray), gray_struct=to_structural(gray), wh=(w, h),
            embedding=encoder.global_embedding(bgr),
            patch_embedding=encoder.mean_patch_embedding(bgr),
        ))
    return refs
