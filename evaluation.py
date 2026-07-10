"""
Görev 3 için yerel mAP değerlendirme çekirdeği (modelden bağımsız, saf numpy).

Şartname (Bölüm 9.3): Görev 3 puanlaması Görev 1 ile aynı mAP yöntemi, IoU eşiği 0.5.
Görev 3'te "sınıf" = referansın object_id'si. Her object_id kendi kimliğidir.

İKİ METRİK (ikisini de ölç, farkı bil):
  1) mAP (güvenle-sıralı VOC AP): detektörün eşikten BAĞIMSIZ kalitesi.
     Model/eşleştirici kıyaslamak için kullan (LoFTR vs XoFTR vs RoMa).
  2) Operasyon-noktası (precision/recall/F1): gönderim formatında GÜVEN ALANI YOK
     (Şekil 17), yani organizatör senin operasyon noktanı puanlar. Gerçek yarışma
     skorunu bu yansıtır. `sweep()` ile en iyi confidence.threshold'u bul.

Görev 1 puanlama mantığı (örneklerden) burada birebir uygulanır:
  - Bir GT kutusu en fazla bir tespitle eşleşir; fazlası FP (Örnek 4)
  - IoU < 0.5 => FP (Örnek 3)
  - Yanlış sınıf => o sınıf için FP (Örnek 2)
  - Kaçırılan GT => FN (Örnek 6)
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np


BBox = Tuple[float, float, float, float]


@dataclass
class Detection:
    object_id: int
    bbox: BBox
    confidence: float = 1.0


# frame_id -> tespit/GT listesi
Predictions = Dict[str, List[Detection]]
GroundTruth = Dict[str, List[Detection]]


def iou(a: BBox, b: BBox) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ub = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = ua + ub - inter
    return inter / union if union > 0 else 0.0


def _voc_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
    """VOC 'all-points' AP: monotonik PR zarfının altındaki alan."""
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):          # sağdan monotonik yap
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _match_class(preds: List[Tuple[str, Detection]],
                 gt_by_frame: Dict[str, List[BBox]],
                 iou_thresh: float) -> Tuple[np.ndarray, np.ndarray, int]:
    """Tek object_id için güvene göre sıralı greedy eşleme -> tp/fp dizileri."""
    n_gt = sum(len(v) for v in gt_by_frame.values())
    matched = {f: np.zeros(len(v), bool) for f, v in gt_by_frame.items()}
    preds = sorted(preds, key=lambda x: x[1].confidence, reverse=True)
    tp = np.zeros(len(preds)); fp = np.zeros(len(preds))
    for i, (frame, det) in enumerate(preds):
        gts = gt_by_frame.get(frame, [])
        best_iou, best_j = 0.0, -1
        for j, gb in enumerate(gts):
            if matched[frame][j]:
                continue
            v = iou(det.bbox, gb)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= iou_thresh and best_j >= 0:
            tp[i] = 1; matched[frame][best_j] = True
        else:
            fp[i] = 1
    return tp, fp, n_gt


def compute_map(predictions: Predictions, ground_truth: GroundTruth,
                iou_thresh: float = 0.5) -> dict:
    """Güvenle-sıralı per-object_id AP + mAP. Eşikten bağımsız model kalitesi.

    mAP, GT'de görünen object_id'ler üzerinden ortalanır (standart VOC).
    Hiç GT'si olmayan (oturumda belirmeyen) referanslara yapılan tespitler saf
    FP'dir; bunların mAP'e etkisi belirsiz olduğundan ayrıca 'fp_absent' raporlanır.
    """
    obj_ids = set()
    gt_index: Dict[int, Dict[str, List[BBox]]] = {}
    for frame, dets in ground_truth.items():
        for d in dets:
            obj_ids.add(d.object_id)
            gt_index.setdefault(d.object_id, {}).setdefault(frame, []).append(d.bbox)

    pred_index: Dict[int, List[Tuple[str, Detection]]] = {}
    for frame, dets in predictions.items():
        for d in dets:
            pred_index.setdefault(d.object_id, []).append((frame, d))

    aps: Dict[int, float] = {}
    for oid in sorted(obj_ids):
        preds = pred_index.get(oid, [])
        gt_by_frame = gt_index.get(oid, {})
        tp, fp, n_gt = _match_class(preds, gt_by_frame, iou_thresh)
        if n_gt == 0:
            continue
        if len(preds) == 0:
            aps[oid] = 0.0
            continue
        tp_c = np.cumsum(tp); fp_c = np.cumsum(fp)
        rec = tp_c / n_gt
        prec = tp_c / np.maximum(tp_c + fp_c, 1e-9)
        aps[oid] = _voc_ap(rec, prec)

    # oturumda hiç belirmeyen referanslara yapılan tespitler
    absent_ids = set(pred_index) - obj_ids
    fp_absent = sum(len(pred_index[o]) for o in absent_ids)

    mAP = float(np.mean(list(aps.values()))) if aps else 0.0
    return {
        "mAP": mAP,
        "per_object_ap": aps,
        "n_object_ids_with_gt": len(aps),
        "fp_absent_references": fp_absent,
        "iou_thresh": iou_thresh,
    }


def operating_point(predictions: Predictions, ground_truth: GroundTruth,
                    iou_thresh: float = 0.5, conf_threshold: float = 0.0) -> dict:
    """Belirli bir gönderim eşiğinde TP/FP/FN + precision/recall/F1.
    Gönderim formatında güven yok -> gerçek yarışma skorunu bu yansıtır."""
    tp = fp = fn = 0
    frames = set(predictions) | set(ground_truth)
    for frame in frames:
        gts = [d.bbox for d in ground_truth.get(frame, [])]
        # object_id başına GT'yi ayır (sınıf-duyarlı eşleme)
        gt_by_oid: Dict[int, List[BBox]] = {}
        for d in ground_truth.get(frame, []):
            gt_by_oid.setdefault(d.object_id, []).append(d.bbox)
        matched = {o: np.zeros(len(v), bool) for o, v in gt_by_oid.items()}

        dets = [d for d in predictions.get(frame, []) if d.confidence >= conf_threshold]
        dets.sort(key=lambda d: d.confidence, reverse=True)
        for d in dets:
            gb = gt_by_oid.get(d.object_id, [])
            best_iou, best_j = 0.0, -1
            for j, box in enumerate(gb):
                if matched[d.object_id][j]:
                    continue
                v = iou(d.bbox, box)
                if v > best_iou:
                    best_iou, best_j = v, j
            if best_iou >= iou_thresh and best_j >= 0:
                tp += 1; matched[d.object_id][best_j] = True
            else:
                fp += 1
        fn += sum(int((~m).sum()) for m in matched.values())

    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"conf_threshold": conf_threshold, "tp": tp, "fp": fp, "fn": fn,
            "precision": prec, "recall": rec, "f1": f1}


def sweep(predictions: Predictions, ground_truth: GroundTruth,
          iou_thresh: float = 0.5, thresholds=None) -> List[dict]:
    """confidence.threshold taraması. En iyi F1'i (veya kendi metriğini) veren
    operasyon noktasını bulmak için. Gönderim eşiğini buna göre ayarla."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.0, 0.96, 0.05), 2)
    return [operating_point(predictions, ground_truth, iou_thresh, float(t))
            for t in thresholds]


def best_operating_point(sweep_rows: List[dict], key: str = "f1") -> dict:
    return max(sweep_rows, key=lambda r: r[key])
