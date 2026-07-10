"""
Eşleştirici soyutlaması. Pipeline yalnızca `Matcher.match(...)` arayüzünü bilir;
altta hangi model olduğu (LoFTR / ELoFTR / XoFTR / MINIMA / LightGlue) buraya gömülü.
Böylece oturum temasına göre (ör. termal ağırlıklı) eşleştiriciyi tek satırda
değiştirebilirsin — geri kalan boru hattı aynı kalır.

match() sözleşmesi:
    girdi : ref_gray (H,W) uint8, crop_gray (H,W) uint8   [kare KIRPIMI]
    çıktı : (ref_pts (N,2), crop_pts (N,2), conf (N,))     [KIRPIM koordinatında]
Pipeline crop_pts'e kırpım ofsetini ekleyip tam kare koordinatına taşır.
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Tuple
import numpy as np


class Matcher(ABC):
    @abstractmethod
    def match(self, ref_gray: np.ndarray, crop_gray: np.ndarray
              ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        ...


def build_matcher(cfg) -> "Matcher":
    kind = cfg.kind
    if kind == "loftr":
        return LoFTRMatcher(cfg)
    if kind == "xoftr":
        return XoFTRMatcher(cfg)
    if kind in ("eloftr", "minima_eloftr"):
        return ExternalDetectorFreeMatcher(cfg)   # harici repo sarmalayıcısı
    if kind == "lightglue":
        return DiskLightGlueMatcher(cfg)
    raise ValueError(f"bilinmeyen matcher türü: {kind}")


# --------------------------------------------------------------------------- #
# Yardımcılar
# --------------------------------------------------------------------------- #
def _resize_long_side(img: np.ndarray, long_side: int):
    import cv2
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s >= 1.0:
        return img, 1.0
    new = (int(round(w * s)), int(round(h * s)))
    return cv2.resize(img, new, interpolation=cv2.INTER_AREA), s


def _resize_div(img: np.ndarray, long_side: int, div: int):
    """Uzun kenarı long_side'a küçült ve boyutları `div`'e bölünebilir yap.
    Detector-free eşleştiriciler (LoFTR/XoFTR) girdinin div'e bölünmesini ister.
    Dönen sx, sy ile çıktı noktaları orijinal koordinata geri ölçeklenir."""
    import cv2
    h, w = img.shape[:2]
    s = min(long_side / max(h, w), 1.0)
    nw = max(div, int(round(w * s)) // div * div)
    nh = max(div, int(round(h * s)) // div * div)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    return resized, nw / w, nh / h          # (resized, sx, sy)


# --------------------------------------------------------------------------- #
# 1) kornia LoFTR  (offline kurulumu en kolay varsayılan)
# --------------------------------------------------------------------------- #
class LoFTRMatcher(Matcher):
    def __init__(self, cfg):
        import torch
        from kornia.feature import LoFTR
        self.cfg = cfg
        self.torch = torch
        self.device = cfg.device
        self.model = LoFTR(pretrained="outdoor").to(self.device).eval()
        self.fp16 = cfg.fp16 and self.device.startswith("cuda")
        if self.fp16:
            self.model = self.model.half()

    def _to_tensor(self, gray: np.ndarray):
        t = self.torch.from_numpy(gray).float()[None, None] / 255.0
        t = t.to(self.device)
        return t.half() if self.fp16 else t

    def match(self, ref_gray, crop_gray):
        ls = self.cfg.match_input_long_side
        ref_r, sr = _resize_long_side(ref_gray, ls)
        crp_r, sc = _resize_long_side(crop_gray, ls)
        inp = {"image0": self._to_tensor(ref_r), "image1": self._to_tensor(crp_r)}
        with self.torch.no_grad():
            out = self.model(inp)
        k0 = out["keypoints0"].detach().cpu().numpy()
        k1 = out["keypoints1"].detach().cpu().numpy()
        conf = out["confidence"].detach().cpu().numpy()
        if len(k0):                       # küçültme ölçeğini geri al
            k0 = k0 / sr
            k1 = k1 / sc
        return k0.astype(np.float32), k1.astype(np.float32), conf.astype(np.float32)


# --------------------------------------------------------------------------- #
# 2) XoFTR  (termal↔RGB, OnderT/XoFTR — METU; LoFTR'den türetilmiş)
#    Çapraz-modalite oturumlarının ASIL çözümü. İki backend destekli.
# --------------------------------------------------------------------------- #
class XoFTRMatcher(Matcher):
    def __init__(self, cfg):
        import torch
        self.torch = torch
        self.cfg = cfg
        self.device = cfg.device
        self.fp16 = cfg.fp16 and self.device.startswith("cuda")
        self.xc = cfg.xoftr
        if self.xc.backend == "imm":
            self._load_imm()
        else:
            self._load_repo()

    # --- Model yükleme: image-matching-models paketi (en temiz) ---
    def _load_imm(self):
        from matching import get_matcher
        # OFFLINE: ağırlıkların önceden cache'lendiğinden emin ol.
        self.model = get_matcher("xoftr", device=self.device,
                                 pretrained_size=self.xc.pretrained_size)

    # --- Model yükleme: klonlanmış OnderT/XoFTR reposu (tam kontrol) ---
    def _load_repo(self):
        import sys
        torch = self.torch
        if self.xc.repo_path not in sys.path:
            sys.path.insert(0, self.xc.repo_path)
        # >>> BU 2 SATIRI klonladığın repoya göre teyit et (test_relative_pose.py'yi
        #     örnek al). XoFTR LoFTR'den türetildiği için arayüz batch tabanlıdır. <<<
        from src.xoftr import XoFTR                        # model sınıfı
        from src.config.default import get_cfg_defaults    # varsayılan config
        cfg = get_cfg_defaults()
        model = XoFTR(config=cfg.XOFTR if hasattr(cfg, "XOFTR") else cfg)
        sd = torch.load(self.xc.ckpt, map_location="cpu")
        model.load_state_dict(sd.get("state_dict", sd), strict=False)
        model = model.eval().to(self.device)
        if self.fp16:
            model = model.half()
        self.model = model

    # --- Backend'e göre ileri geçiş -> (mk0, mk1, mconf) [resized koordinat] ---
    def _forward_repo(self, img0, img1):
        torch = self.torch
        t0 = torch.from_numpy(img0)[None, None].float().to(self.device) / 255.0
        t1 = torch.from_numpy(img1)[None, None].float().to(self.device) / 255.0
        if self.fp16:
            t0, t1 = t0.half(), t1.half()
        batch = {"image0": t0, "image1": t1}
        with torch.no_grad():
            self.model(batch)                              # in-place doldurur
        return (batch["mkpts0_f"].detach().cpu().numpy(),
                batch["mkpts1_f"].detach().cpu().numpy(),
                batch["mconf"].detach().cpu().numpy())

    def _forward_imm(self, img0, img1):
        torch = self.torch
        # imm: matcher(img0, img1) -> (mkpts0, mkpts1, kpts0, kpts1, desc0, desc1)
        t0 = torch.from_numpy(img0)[None].repeat(3, 1, 1).float().to(self.device) / 255.0
        t1 = torch.from_numpy(img1)[None].repeat(3, 1, 1).float().to(self.device) / 255.0
        with torch.no_grad():
            out = self.model(t0, t1)
        mk0 = np.asarray(out[0], dtype=np.float32)
        mk1 = np.asarray(out[1], dtype=np.float32)
        mconf = np.ones(len(mk0), np.float32)              # imm ayrı mconf vermiyor
        return mk0, mk1, mconf

    def match(self, ref_gray, crop_gray):
        ls = self.cfg.match_input_long_side
        div = self.xc.divisible_by
        ref_r, sx0, sy0 = _resize_div(ref_gray, ls, div)
        crp_r, sx1, sy1 = _resize_div(crop_gray, ls, div)

        fwd = self._forward_imm if self.xc.backend == "imm" else self._forward_repo
        mk0, mk1, mconf = fwd(ref_r, crp_r)

        def _empty():
            e = np.zeros((0, 2), np.float32)
            return e, e, np.zeros((0,), np.float32)

        if len(mk0) == 0:
            return _empty()
        keep = mconf >= self.xc.mconf_threshold
        mk0, mk1, mconf = mk0[keep], mk1[keep], mconf[keep]
        if len(mk0) == 0:
            return _empty()

        mk0 = mk0 / np.array([sx0, sy0], np.float32)       # resized -> orijinal
        mk1 = mk1 / np.array([sx1, sy1], np.float32)
        return mk0.astype(np.float32), mk1.astype(np.float32), mconf.astype(np.float32)


# --------------------------------------------------------------------------- #
# 2b) Diğer harici detector-free (ELoFTR / MINIMA) — XoFTRMatcher'ı şablon al
# --------------------------------------------------------------------------- #
class ExternalDetectorFreeMatcher(Matcher):
    def __init__(self, cfg):
        self.cfg = cfg
        raise NotImplementedError(
            "ELoFTR/MINIMA sarmalayıcısı: XoFTRMatcher'ı şablon al. ELoFTR girdiyi "
            "32'ye bölünmüş ister ve yükleme sonrası reparameter(model) çağırır; "
            "MINIMA için ilgili checkpoint'i yükle. match() yine "
            "(ref_pts, crop_pts, conf) döndürmeli."
        )

    def match(self, ref_gray, crop_gray):  # pragma: no cover
        raise NotImplementedError


# --------------------------------------------------------------------------- #
# 3) Seyrek yol: DISK + LightGlue (kornia)
# --------------------------------------------------------------------------- #
class DiskLightGlueMatcher(Matcher):
    def __init__(self, cfg):
        import torch
        from kornia.feature import DISK, LightGlueMatcher, laf_from_center_scale_ori
        self.cfg = cfg
        self.torch = torch
        self.device = cfg.device
        self.disk = DISK.from_pretrained("depth").to(self.device).eval()
        self.lg = LightGlueMatcher("disk").to(self.device).eval()
        self._laf = laf_from_center_scale_ori

    def match(self, ref_gray, crop_gray):
        import cv2
        torch = self.torch
        ls = self.cfg.match_input_long_side
        ref_r, sr = _resize_long_side(ref_gray, ls)
        crp_r, sc = _resize_long_side(crop_gray, ls)

        def to_rgb_tensor(g):
            rgb = cv2.cvtColor(g, cv2.COLOR_GRAY2RGB)
            t = torch.from_numpy(rgb).permute(2, 0, 1).float()[None] / 255.0
            return t.to(self.device)

        with torch.no_grad():
            f0 = self.disk(to_rgb_tensor(ref_r), n=2048, pad_if_not_divisible=True)[0]
            f1 = self.disk(to_rgb_tensor(crp_r), n=2048, pad_if_not_divisible=True)[0]
            kps0, desc0 = f0.keypoints, f0.descriptors
            kps1, desc1 = f1.keypoints, f1.descriptors
            hw0 = torch.tensor(ref_r.shape[:2], device=self.device)
            hw1 = torch.tensor(crp_r.shape[:2], device=self.device)
            laf0 = self._laf(kps0[None], torch.ones(1, len(kps0), 1, 1, device=self.device))
            laf1 = self._laf(kps1[None], torch.ones(1, len(kps1), 1, 1, device=self.device))
            _, idxs = self.lg(desc0, desc1, laf0, laf1, hw1=hw1, hw2=hw0)

        idxs = idxs.detach().cpu().numpy()
        if len(idxs) == 0:
            e = np.zeros((0, 2), np.float32)
            return e, e, np.zeros((0,), np.float32)
        k0 = kps0.detach().cpu().numpy()[idxs[:, 0]] / sr
        k1 = kps1.detach().cpu().numpy()[idxs[:, 1]] / sc
        conf = np.ones(len(idxs), np.float32)
        return k0.astype(np.float32), k1.astype(np.float32), conf
