"""
Görev 3 — REFERANS TEŞHİS aracı.

"4 referanstan 1'i bulunuyor" gibi recall sorununda, HER referansın boru hattında
NEREDE düştüğünü ölçer. Eşikleri körlemesine gevşetmek yerine kök nedeni bulmak için.

Her kare, her referans için (EŞİKLERDEN BAĞIMSIZ olarak tüm aşamalar denenir):
  1. kapılama skoru (DINOv2 kosinüs tepe)      -> kapılama recall'ı
  2. eşleşme sayısı (matcher ham çıktı)         -> matcher gücü
  3. inlier / oran / reproj (estimate_bbox)      -> geometrik doğrulama
  4. güven (confidence_score)                    -> gönderim eşiği
Sonra referans başına: ulaşılan EN İLERİ aşama + olası neden raporlanır.

KULLANIM (gerçek modeller):
    python diagnose.py --video ucus.mp4 --references ./refs --max-frames 300
Plumbing (torch'suz):
    python diagnose.py --video ucus.mp4 --references ./refs --mock --max-frames 50
"""
from __future__ import annotations
import argparse
import numpy as np
import cv2
import ssl
ssl._create_default_https_context = ssl._create_unverified_context

from localization import estimate_bbox, confidence_score
from test_video import iter_frames


def _peak_crop(tokens_shape, peak_idx, ref_wh, frame_wh, margin=1.6):
    """Kapılama tepesinden aday kırpım kutusu (gating.py ile aynı mantık)."""
    hp, wp = tokens_shape
    H, W = frame_wh
    py, px = divmod(peak_idx, wp)
    cx = (px + 0.5) * (W / wp)
    cy = (py + 0.5) * (H / hp)
    rw, rh = ref_wh
    hw = max(0.5 * rw * margin, (W / wp) * 1.5)
    hh = max(0.5 * rh * margin, (H / hp) * 1.5)
    x1 = int(np.clip(cx - hw, 0, W - 1)); y1 = int(np.clip(cy - hh, 0, H - 1))
    x2 = int(np.clip(cx + hw, 0, W - 1)); y2 = int(np.clip(cy + hh, 0, H - 1))
    return x1, y1, x2, y2


def diagnose(cfg, source, references_dir, fps, max_frames, mock):
    if not mock:
        from reference_store import DinoEncoder, load_references
        from matcher import build_matcher
        enc = DinoEncoder(cfg.gating)
        refs = load_references(references_dir, enc)
        matcher = build_matcher(cfg.matcher)
    else:
        enc, refs, matcher = _mock_setup(references_dir, cfg)

    # referans başına en iyi değerler
    S = {r.object_id: dict(name=r.name, wh=r.wh, frames_gated=0, max_gate=0.0,
                           max_matches=0, max_inliers=0, best_ratio=0.0,
                           best_reproj=99.0, best_conf=0.0, detections=0) for r in refs}

    n_frames = 0
    for i, frame in iter_frames(source, fps, max_frames):
        n_frames += 1
        tokens, (hp, wp) = enc.dense_tokens(frame)
        flat = tokens.reshape(-1, tokens.shape[-1])
        H, W = frame.shape[:2]
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        for r in refs:
            sims = flat @ r.embedding
            peak = int(sims.argmax()); score = float(sims[peak])
            s = S[r.object_id]
            s["max_gate"] = max(s["max_gate"], score)
            if score >= cfg.gating.gate_score_threshold:
                s["frames_gated"] += 1
            # EŞİKTEN BAĞIMSIZ: tepe bölgesini yine de eşle (teşhis için)
            x1, y1, x2, y2 = _peak_crop((hp, wp), peak, r.wh, (H, W))
            crop = gray[y1:y2, x1:x2]
            if crop.size == 0:
                continue
            rp, cp, _ = matcher.match(r.gray, crop)
            s["max_matches"] = max(s["max_matches"], len(rp))
            if len(rp) >= 4:
                fp = cp + np.array([x1, y1], np.float32)
                res = estimate_bbox(r.wh, rp, fp, (W, H), cfg.matcher, cfg.localization)
                if res is not None:
                    s["max_inliers"] = max(s["max_inliers"], res.n_inliers)
                    s["best_ratio"] = max(s["best_ratio"], res.inlier_ratio)
                    s["best_reproj"] = min(s["best_reproj"], res.reproj_error)
                    c = confidence_score(res.n_inliers, res.inlier_ratio,
                                         cfg.confidence, res.reproj_error)
                    s["best_conf"] = max(s["best_conf"], c)
                    if c >= cfg.confidence.threshold:
                        s["detections"] += 1

    _report(S, n_frames, cfg)


def _report(S, n_frames, cfg):
    gt = cfg.gating.gate_score_threshold
    mi = cfg.matcher.min_inliers
    ct = cfg.confidence.threshold
    print("=" * 78)
    print(f"REFERANS TEŞHİSİ  ({n_frames} kare)  eşikler: gate≥{gt} inliers≥{mi} conf≥{ct}")
    print("=" * 78)
    hdr = f"{'ref':<14}{'maxGate':>8}{'gated':>7}{'maxMatch':>9}{'maxInl':>8}{'bestConf':>9}{'tespit':>7}"
    print(hdr)
    for oid, s in S.items():
        print(f"{s['name'][:13]:<14}{s['max_gate']:>8.2f}{s['frames_gated']:>7}"
              f"{s['max_matches']:>9}{s['max_inliers']:>8}{s['best_conf']:>9.2f}{s['detections']:>7}")
    print("-" * 78)
    print("TEŞHİS (referans başına ulaşılan en ileri aşama):")
    for oid, s in S.items():
        if s["detections"] > 0:
            reason = f"OK — {s['detections']} karede tespit edildi"
        elif s["max_gate"] < gt:
            reason = (f"KAPILAMA'da düştü (max skor {s['max_gate']:.2f} < {gt}). "
                      f"-> gate_score_threshold düşür / çok-ölçekli referans / cross-domain referans")
        elif s["max_matches"] < mi:
            reason = (f"EŞLEME'de düştü (max {s['max_matches']} eşleşme < {mi} inlier gereği). "
                      f"-> XoFTR (cross-modal) / çok-ölçek / min_inliers düşür")
        elif s["max_inliers"] < mi:
            reason = (f"GEOMETRİK doğrulamada düştü (max {s['max_inliers']} inlier < {mi}). "
                      f"-> min_inliers/min_inlier_ratio düşür veya reproj gevşet")
        elif s["best_conf"] < ct:
            reason = (f"GÜVEN eşiğinde düştü (best {s['best_conf']:.2f} < {ct}). "
                      f"-> confidence.threshold düşür (harness ile kalibre et)")
        else:
            reason = "belirsiz — ara değerler yeterli ama tespit yok (zamanlama/scheduling?)"
        print(f"  #{oid} {s['name'][:20]:<20}: {reason}")
    print("=" * 78)


def _mock_setup(references_dir, cfg):
    import os
    from dataclasses import dataclass
    from modality import to_structural

    @dataclass
    class Ref:
        object_id: int; name: str; wh: tuple
        gray: np.ndarray; gray_struct: np.ndarray; embedding: np.ndarray

    rng = np.random.default_rng(0)
    refs = []
    files = sorted(f for f in os.listdir(references_dir)
                   if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")))
    for i, f in enumerate(files):
        g = cv2.imread(os.path.join(references_dir, f), cv2.IMREAD_GRAYSCALE)
        if g is None:
            continue
        emb = rng.standard_normal(384).astype(np.float32); emb /= np.linalg.norm(emb)
        refs.append(Ref(i, os.path.splitext(f)[0], (g.shape[1], g.shape[0]),
                        g, to_structural(g), emb))

    class MockEnc:
        def dense_tokens(self, bgr):
            hp, wp = 24, 32
            t = rng.standard_normal((hp, wp, 384)).astype(np.float32)
            t /= np.linalg.norm(t, axis=-1, keepdims=True) + 1e-8
            return t, (hp, wp)

    class MockMatcher:
        def match(self, ref_gray, crop_gray):
            ch, cw = crop_gray.shape[:2]
            gx, gy = np.meshgrid(np.linspace(0, ref_gray.shape[1], 6),
                                 np.linspace(0, ref_gray.shape[0], 6))
            rp = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
            rw, rh = cw // 2, ch // 2
            cp = (rp * [rw / max(1, ref_gray.shape[1]), rh / max(1, ref_gray.shape[0])]
                  + [cw // 4, ch // 4]).astype(np.float32) + rng.normal(0, 0.6, rp.shape).astype(np.float32)
            return rp, cp, np.ones(len(rp), np.float32)

    return MockEnc(), refs, MockMatcher()


def main():
    from config import DEFAULT
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="video VEYA kare klasörü")
    ap.add_argument("--references", default="./refs")
    ap.add_argument("--fps", type=float, default=7.5)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()
    diagnose(DEFAULT, args.video, args.references, args.fps, args.max_frames, args.mock)


if __name__ == "__main__":
    main()
