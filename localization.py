"""
Lokalizasyon çekirdeği: referans <-> kare eşleşmelerinden sıkı bir sınırlayıcı
kutu (bbox) üretir. Modelden bağımsızdır; yalnızca numpy + OpenCV kullanır,
bu yüzden hangi eşleştiriciyi seçersen seç bu katman değişmez.

Akış:
  1. findHomography(ref_pts -> frame_pts, RANSAC)
  2. Referans köşelerini H ile kareye projekte et -> dörtgen (quad)
  3. Dörtgeni doğrula (dışbükey mi, alan/en-boy makul mu)
  4. Eksen-hizalı bbox çıkar, kareye kırp
  5. Homografi güvenilmezse: inlier keypoint zarfına (extent) düş
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import cv2


# String -> OpenCV RANSAC yöntemi. USAC_MAGSAC hem daha hızlı hem daha doğru.
_RANSAC_METHODS = {
    "RANSAC": cv2.RANSAC,
    "USAC_MAGSAC": getattr(cv2, "USAC_MAGSAC", cv2.RANSAC),
    "USAC_DEFAULT": getattr(cv2, "USAC_DEFAULT", cv2.RANSAC),
}


@dataclass
class LocalizationResult:
    bbox: Tuple[float, float, float, float]   # (top_left_x, top_left_y, bottom_right_x, bottom_right_y)
    quad: Optional[np.ndarray]                # (4,2) projekte edilmiş köşeler; extent modunda None
    n_inliers: int
    inlier_ratio: float
    method: str                               # "homography" | "inlier_extent"
    homography: Optional[np.ndarray]          # (3,3) veya None
    reproj_error: float = 0.0                 # inlier ort. yeniden-projeksiyon hatası (px)
    ref_spread: float = 0.0                   # inlier ref-noktalarının kapladığı alan oranı


def _clip_bbox(bbox, frame_w: int, frame_h: int):
    x1, y1, x2, y2 = bbox
    x1 = float(np.clip(x1, 0, frame_w - 1))
    y1 = float(np.clip(y1, 0, frame_h - 1))
    x2 = float(np.clip(x2, 0, frame_w - 1))
    y2 = float(np.clip(y2, 0, frame_h - 1))
    if x2 < x1:
        x1, x2 = x2, x1
    if y2 < y1:
        y1, y2 = y2, y1
    return (x1, y1, x2, y2)


def _bbox_from_points(pts: np.ndarray):
    xs = pts[:, 0]
    ys = pts[:, 1]
    return (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))


def _quad_is_valid(quad: np.ndarray, frame_w: int, frame_h: int, cfg) -> bool:
    """Dejenerasyon ve absürt kutu filtresi."""
    # Alan (işaretli) -> dışbükeylik + kollaps kontrolü
    area = cv2.contourArea(quad.astype(np.float32))
    if area < cfg.min_area_px:
        return False
    if area > cfg.max_area_frac * frame_w * frame_h:
        return False
    if cfg.require_convex_quad and not cv2.isContourConvex(quad.astype(np.float32)):
        return False
    # En-boy oranı (eksen-hizalı bbox üzerinden)
    x1, y1, x2, y2 = _bbox_from_points(quad)
    w = max(x2 - x1, 1e-6)
    h = max(y2 - y1, 1e-6)
    ar = max(w / h, h / w)
    if ar > cfg.max_aspect_ratio:
        return False
    return True


def _hull_area(pts: np.ndarray) -> float:
    """Nokta kümesinin dışbükey zarf alanı. Eşdoğrusal/kümelenmiş kümede ~0."""
    if len(pts) < 3:
        return 0.0
    hull = cv2.convexHull(pts.astype(np.float32))
    return float(cv2.contourArea(hull))


def _mean_reproj_error(H, ref_pts: np.ndarray, frame_pts: np.ndarray) -> float:
    """Inlier'ları H ile projekte edip kare karşılıklarıyla ort. L2 hatası."""
    proj = cv2.perspectiveTransform(ref_pts.reshape(-1, 1, 2), H).reshape(-1, 2)
    return float(np.mean(np.linalg.norm(proj - frame_pts.reshape(-1, 2), axis=1)))


def _affine_det_positive(H) -> bool:
    """H'nin üst-sol 2x2 (afin) kısmının determinantı > 0 mı (yansıma/flip yok)."""
    return float(H[0, 0] * H[1, 1] - H[0, 1] * H[1, 0]) > 0.0


def estimate_bbox(
    ref_wh: Tuple[int, int],
    ref_pts: np.ndarray,       # (N,2) referans görüntüsündeki keypoint'ler
    frame_pts: np.ndarray,     # (N,2) TAM kare koordinatındaki karşılıkları
    frame_wh: Tuple[int, int],
    matcher_cfg,
    loc_cfg,
) -> Optional[LocalizationResult]:
    """
    Eşleşen nokta çiftlerinden bir tespit kutusu kestirir. Yeterli/güvenilir
    değilse None döner (=> tespit yok, precision korunur).

    ref_pts ve frame_pts aynı sırada, birebir karşılıklı olmalıdır.
    frame_pts TAM kare koordinatında olmalı (kırpım ofseti önceden eklenmiş).
    """
    ref_w, ref_h = ref_wh
    frame_w, frame_h = frame_wh
    n = len(ref_pts)
    if n < 4:
        return None

    ref_pts = np.asarray(ref_pts, dtype=np.float32).reshape(-1, 1, 2)
    frame_pts = np.asarray(frame_pts, dtype=np.float32).reshape(-1, 1, 2)

    method = _RANSAC_METHODS.get(getattr(matcher_cfg, "ransac_method", "RANSAC"),
                                 cv2.RANSAC)
    H, mask = cv2.findHomography(
        ref_pts, frame_pts, method, matcher_cfg.ransac_reproj_thresh,
        maxIters=getattr(matcher_cfg, "ransac_max_iters", 2000), confidence=0.999,
    )
    inlier_mask = None if mask is None else mask.ravel().astype(bool)
    n_inliers = int(inlier_mask.sum()) if inlier_mask is not None else 0
    inlier_ratio = n_inliers / max(n, 1)

    ok = (
        H is not None
        and n_inliers >= matcher_cfg.min_inliers
        and inlier_ratio >= matcher_cfg.min_inlier_ratio
    )

    ref_area = max(ref_w * ref_h, 1.0)
    ref_in = ref_pts.reshape(-1, 2)[inlier_mask] if inlier_mask is not None else ref_pts.reshape(-1, 2)
    frm_in = frame_pts.reshape(-1, 2)[inlier_mask] if inlier_mask is not None else frame_pts.reshape(-1, 2)
    # ref-uzayındaki yayılım her iki yolda da kullanılır (dejenere/kümelenme guard'ı)
    ref_spread = _hull_area(ref_in) / ref_area if len(ref_in) >= 3 else 0.0

    if ok:
        # --- Geometrik doğrulama: tesadüfi/dejenere homografiyi ele ---
        reproj = _mean_reproj_error(H, ref_in, frm_in)
        spread_ok = ref_spread >= loc_cfg.min_ref_spread_frac
        reproj_ok = reproj <= loc_cfg.max_reproj_error
        scale_ok = (not loc_cfg.require_positive_scale) or _affine_det_positive(H)

        if reproj_ok and spread_ok and scale_ok:
            corners = np.array(
                [[0, 0], [ref_w, 0], [ref_w, ref_h], [0, ref_h]], dtype=np.float32
            ).reshape(-1, 1, 2)
            quad = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
            if _quad_is_valid(quad, frame_w, frame_h, loc_cfg):
                bbox = _clip_bbox(_bbox_from_points(quad), frame_w, frame_h)
                return LocalizationResult(
                    bbox=bbox, quad=quad, n_inliers=n_inliers,
                    inlier_ratio=inlier_ratio, method="homography", homography=H,
                    reproj_error=reproj, ref_spread=ref_spread,
                )

    # --- Yedek: inlier keypoint zarfı ---
    # DİKKAT: yedek yolu da inlier ORANI + REF-YAYILIMI ile kapılanır; aksi halde
    # tesadüfi/eşdoğrusal bir inlier kümesinden yanlış kutu (false positive) yayılabilir.
    if (loc_cfg.fallback_to_inlier_extent
            and n_inliers >= matcher_cfg.min_inliers
            and inlier_ratio >= matcher_cfg.min_inlier_ratio
            and ref_spread >= loc_cfg.min_ref_spread_frac):
        pts = frm_in
        if len(pts) >= matcher_cfg.min_inliers and _hull_area(pts) > loc_cfg.min_area_px:
            bbox = _clip_bbox(_bbox_from_points(pts), frame_w, frame_h)
            x1, y1, x2, y2 = bbox
            if (x2 - x1) * (y2 - y1) >= loc_cfg.min_area_px:
                return LocalizationResult(
                    bbox=bbox, quad=None, n_inliers=n_inliers,
                    inlier_ratio=inlier_ratio, method="inlier_extent", homography=None,
                    reproj_error=matcher_cfg.ransac_reproj_thresh, ref_spread=ref_spread,
                )
    return None


def confidence_score(n_inliers: int, inlier_ratio: float, conf_cfg,
                     reproj_error: float = 0.0) -> float:
    s = (
        conf_cfg.w_inliers * min(n_inliers / conf_cfg.inlier_norm, 1.0)
        + conf_cfg.w_ratio * float(inlier_ratio)
    )
    # Geometrik kalite cezası: reproj hatası soft eşiğe yaklaştıkça güven düşer.
    soft = max(conf_cfg.reproj_soft_px, 1e-6)
    geo = max(0.0, 1.0 - float(reproj_error) / soft)
    return float(np.clip(s * geo, 0.0, 1.0))


def iou(box_a, box_b) -> float:
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0
