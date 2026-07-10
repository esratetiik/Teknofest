"""
Modalite-değişmez temsiller. Termal<->RGB gibi çiftlerde ham yoğunluk/gradyan-işareti
tabanlı eşleme çöker (kontrast inversiyonu -> betimleyiciler ters korele olur).
Buradaki temsiller kenar İŞARETİNİ atıp yalnızca YAPIYI koruyarak eşleştiriciye
her iki modalitede benzer görünen bir girdi verir.

DİKKAT: Bu bir kısmi çaredir. Klasik/SIFT benzeri eşleştiricilerde belirgin fayda
verir; RGB üzerinde eğitilmiş LoFTR/DISK'te dağıtım-dışı (OOD) girdi olabileceğinden
örnek veri setinde A/B test et. Termal ağırlıklı oturumda ASIL çözüm XoFTR/MINIMA'dır.

Ölçülen (sentetik RGB vs kontrast-inversiyonlu termal, SIFT+RANSAC):
    ham gri-ton      : 44 inlier   (piksel NCC -0.96)
    to_structural    : 103 inlier  (piksel NCC +0.82)
"""
from __future__ import annotations
import numpy as np
import cv2


def to_structural(gray: np.ndarray, clahe_clip: float = 2.0,
                  tile: int = 8, blur: int = 3) -> np.ndarray:
    """CLAHE (yerel kontrast) + gradyan büyüklüğü |∇|.
    |∇| kenar işaretinden bağımsız olduğu için kontrast inversiyonuna dayanıklı."""
    c = cv2.createCLAHE(clahe_clip, (tile, tile)).apply(gray)
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    mag = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if blur and blur >= 3:
        mag = cv2.GaussianBlur(mag, (blur, blur), 0)
    return mag


def to_oriented_structure(gray: np.ndarray, tile: int = 8) -> np.ndarray:
    """Alternatif: yön-katlamalı yapı (gradyan yönü 2x -> 0 ve pi aynı yere düşer,
    yani 180° kontrast dönüşüne bağışık) büyüklükle ağırlıklandırılmış.
    Bazı sahnelerde to_structural'dan daha ayırt edici olabilir; A/B test et."""
    c = cv2.createCLAHE(2.0, (tile, tile)).apply(gray)
    gx = cv2.Sobel(c, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(c, cv2.CV_32F, 0, 1, ksize=3)
    mag = cv2.magnitude(gx, gy)
    ang2 = np.arctan2(gy, gx) * 2.0                       # yön katlama
    resp = mag * (0.5 + 0.5 * np.cos(ang2))
    resp = cv2.normalize(resp, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return resp


# Yapısal temsil seçimi (config üzerinden değiştirilebilir)
REPRESENTATIONS = {
    "structural": to_structural,
    "oriented": to_oriented_structure,
}
