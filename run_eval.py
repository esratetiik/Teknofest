"""
Görev 3 değerlendirme koşum aracı.

KULLANIM
--------
A) Elindeki tahminleri değerlendir (kalibrasyon döngüsü):
     python run_eval.py --gt gt.json --pred preds.json --calibrate

B) Boru hattını örnek veri seti üzerinde offline oynatıp tahmin üret + değerlendir
   (torch/kornia/DINOv2 gerekir):
     python run_eval.py --gt gt.json --frames ./sample_frames --references ./references --calibrate

JSON ŞEMASI
-----------
Ground truth (gt.json):
  { "<frame_id>": [ {"object_id": 0, "bbox": [x1,y1,x2,y2]}, ... ], ... }

Tahminler (preds.json) — sıralı AP için güven alanı önerilir:
  { "<frame_id>": [ {"object_id": 0, "bbox": [x1,y1,x2,y2], "confidence": 0.83}, ... ], ... }

Gönderim formatından (Şekil 17, güven YOK) yüklerken güven 1.0 varsayılır;
bu durumda yalnızca operasyon-noktası metrikleri anlamlıdır (sıralı AP değil).
"""
from __future__ import annotations
import argparse
import json
from typing import Dict, List

from evaluation import (Detection, Predictions, GroundTruth,
                        compute_map, operating_point, sweep, best_operating_point)


# --------------------------------------------------------------------------- #
# Yükleme / dönüştürme
# --------------------------------------------------------------------------- #
def _parse_records(raw: dict) -> Dict[str, List[Detection]]:
    out: Dict[str, List[Detection]] = {}
    for frame, dets in raw.items():
        lst = []
        for d in dets:
            if "bbox" in d:
                bbox = tuple(map(float, d["bbox"]))
            else:  # gönderim formatı (Şekil 17)
                bbox = (float(d["top_left_x"]), float(d["top_left_y"]),
                        float(d["bottom_right_x"]), float(d["bottom_right_y"]))
            lst.append(Detection(int(d["object_id"]), bbox,
                                 float(d.get("confidence", 1.0))))
        out[frame] = lst
    return out


def load_json_records(path: str) -> Dict[str, List[Detection]]:
    with open(path, "r", encoding="utf-8") as f:
        return _parse_records(json.load(f))


def predictions_from_submissions(submissions: List[dict]) -> Predictions:
    """Boru hattının ürettiği gönderim paketleri listesinden (Şekil 17) eval formatı.
    'confidence' taşımak için paketlere onu eklemen önerilir (gönderirken çıkar)."""
    out: Predictions = {}
    for pkg in submissions:
        frame = pkg["frame"]
        out.setdefault(frame, [])
        for o in pkg.get("detected_undefined_objects", []):
            bbox = (float(o["top_left_x"]), float(o["top_left_y"]),
                    float(o["bottom_right_x"]), float(o["bottom_right_y"]))
            out[frame].append(Detection(int(o["object_id"]), bbox,
                                        float(o.get("confidence", 1.0))))
    return out


# --------------------------------------------------------------------------- #
# Boru hattını offline oynat (torch gerekir)
# --------------------------------------------------------------------------- #
def replay_pipeline(gt: GroundTruth, frames_dir: str, references_dir: str,
                    cfg=None) -> Predictions:
    """Örnek kareleri boru hattından geçirip tahmin üretir.
    frames_dir içinde <frame_id>.jpg/png bulunmalı (gt anahtarlarıyla eşleşen)."""
    import os
    import cv2
    from config import DEFAULT
    from reference_store import DinoEncoder, load_references
    from matcher import build_matcher
    from pipeline import Task3Pipeline

    cfg = cfg or DEFAULT
    cfg.references_dir = references_dir
    encoder = DinoEncoder(cfg.gating)
    refs = load_references(references_dir, encoder)
    pipe = Task3Pipeline(cfg, refs, encoder, build_matcher(cfg.matcher))

    preds: Predictions = {}
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
    for frame_id in gt.keys():                       # gt sırasını takip et
        path = None
        for e in exts:
            cand = os.path.join(frames_dir, f"{frame_id}{e}")
            if os.path.exists(cand):
                path = cand; break
        if path is None:
            preds[frame_id] = []
            continue
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        dets = pipe.process_frame(img)
        preds[frame_id] = [Detection(d.object_id, d.bbox, d.confidence) for d in dets]
    return preds


# --------------------------------------------------------------------------- #
# Rapor
# --------------------------------------------------------------------------- #
def report(predictions: Predictions, gt: GroundTruth, iou_thresh: float = 0.5,
           calibrate: bool = False):
    m = compute_map(predictions, gt, iou_thresh)
    print("=" * 60)
    print(f"mAP@IoU{iou_thresh}  (güvenle-sıralı, model kalitesi)")
    print(f"  mAP                     : {m['mAP']:.4f}")
    print(f"  GT'li object_id sayısı  : {m['n_object_ids_with_gt']}")
    print(f"  absent-referans FP      : {m['fp_absent_references']}")
    if m["per_object_ap"]:
        worst = sorted(m["per_object_ap"].items(), key=lambda x: x[1])[:5]
        print("  en düşük AP'li 5 obje   :",
              ", ".join(f"#{o}={a:.2f}" for o, a in worst))

    op = operating_point(predictions, gt, iou_thresh, conf_threshold=0.0)
    print("-" * 60)
    print("Operasyon noktası @eşik 0.0 (tüm tahminler gönderilirse)")
    print(f"  P={op['precision']:.3f}  R={op['recall']:.3f}  F1={op['f1']:.3f}"
          f"  (TP={op['tp']} FP={op['fp']} FN={op['fn']})")

    if calibrate:
        print("-" * 60)
        print("Eşik taraması (gönderim güven alanı taşımadığından GERÇEK skoru bu belirler)")
        rows = sweep(predictions, gt, iou_thresh)
        print(f"  {'eşik':>5} {'P':>6} {'R':>6} {'F1':>6}   TP/FP/FN")
        for r in rows:
            print(f"  {r['conf_threshold']:>5.2f} {r['precision']:>6.3f} "
                  f"{r['recall']:>6.3f} {r['f1']:>6.3f}   "
                  f"{r['tp']}/{r['fp']}/{r['fn']}")
        best = best_operating_point(rows, "f1")
        print(f"\n  >> ÖNERİLEN confidence.threshold = {best['conf_threshold']:.2f}"
              f"  (F1={best['f1']:.3f}, P={best['precision']:.3f}, R={best['recall']:.3f})")
    print("=" * 60)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="ground truth json")
    ap.add_argument("--pred", help="tahmin json (verilmezse --frames ile üret)")
    ap.add_argument("--frames", help="örnek kare klasörü (boru hattını oynatmak için)")
    ap.add_argument("--references", help="referans klasörü (--frames ile)")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--calibrate", action="store_true", help="eşik taraması yap")
    args = ap.parse_args()

    gt = load_json_records(args.gt)
    if args.pred:
        preds = load_json_records(args.pred)
    elif args.frames and args.references:
        preds = replay_pipeline(gt, args.frames, args.references)
    else:
        ap.error("ya --pred ver ya da --frames + --references ver")
    report(preds, gt, args.iou, args.calibrate)


if __name__ == "__main__":
    main()
