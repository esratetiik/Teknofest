"""
Dayanıklı sunucu istemcisi + çıktı paketleyici.

Yerel ağ kesintisine karşı tasarım (şartname kısıtlarıyla):
  - Sıralı protokol (2.1.3): sonuç göndermeden sıradaki kare alınamaz -> kesintide
    ileri atlanamaz, tek doğru davranış yeniden bağlanana kadar BEKLEMEK.
  - Kare başına gönderim limiti (2.1.3): limit üstü = geçici ban; "ilk sonuç sayılır".
    Bu yüzden POST retry sayısı `submission_limit_per_frame`'in ALTINDA tutulur.
  - 60 dk sabit pencere: retry'ler oturum bitiş anını (deadline) aşmaz.

Her istek: retry + üstel backoff + jitter. Tekrarlayan hatada oturum (bağlantı
havuzu) tazelenir. Sürekli kesintide `wait_for_server` ile sunucu geri gelene
kadar yoklanır. Tek bir ağ hatası ARTIK tüm döngüyü çökertmez.

JSON formatı: Şekil 17. Görev 3'ün katkısı `detected_undefined_objects`.
NOT: kare listesindeki sağlık anahtarı bazen "health_status" bazen
"gps_health_status" -> ikisine de toleranslı.
"""
from __future__ import annotations
import json
import logging
import os
import random
import time
from typing import List, Optional

import numpy as np
import cv2
import requests
from requests.adapters import HTTPAdapter

log = logging.getLogger("task3.net")


class NetworkError(Exception):
    """Retry'ler tükendikten sonra kalıcı ağ hatası."""


# --------------------------------------------------------------------------- #
# Çıktı paketleyici (Şekil 17)
# --------------------------------------------------------------------------- #
def build_undefined_objects(detections) -> List[dict]:
    items = []
    for d in detections:
        x1, y1, x2, y2 = d.bbox
        items.append({
            "object_id": int(d.object_id),
            "top_left_x": float(x1), "top_left_y": float(y1),
            "bottom_right_x": float(x2), "bottom_right_y": float(y2),
        })
    return items


def build_result_package(user_url, frame_url, undefined_objects,
                         detected_objects=None, detected_translations=None) -> dict:
    return {
        "user": user_url,
        "frame": frame_url,
        "detected_objects": detected_objects or [],
        "detected_translations": detected_translations or [],
        "detected_undefined_objects": undefined_objects,
    }


def health_of(frame_meta: dict) -> int:
    return int(frame_meta.get("gps_health_status", frame_meta.get("health_status", 1)))


# --------------------------------------------------------------------------- #
# Dayanıklı istemci
# --------------------------------------------------------------------------- #
class CompetitionClient:
    def __init__(self, cfg):
        self.cfg = cfg
        self.session = self._new_session()

    def _new_session(self) -> requests.Session:
        s = requests.Session()
        # transport seviyesinde retry KAPALI; uygulama seviyesinde kendimiz yönetiyoruz
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4, max_retries=0)
        s.mount("http://", adapter)
        s.mount("https://", adapter)
        return s

    def _timeout(self):
        return (self.cfg.connect_timeout_s, self.cfg.read_timeout_s)

    def _once(self, method, url, **kw):
        r = self.session.request(method, url, timeout=self._timeout(), **kw)
        r.raise_for_status()
        return r

    def _request(self, method, url, *, retries=None, deadline=None, **kw):
        """Tek istek + retry/backoff. Tükenirse NetworkError."""
        retries = self.cfg.max_retries_per_request if retries is None else retries
        last = None
        for attempt in range(retries + 1):
            if deadline is not None and time.time() >= deadline:
                raise NetworkError(f"{method} {url}: oturum penceresi doldu")
            try:
                return self._once(method, url, **kw)
            except (requests.ConnectionError, requests.Timeout,
                    requests.HTTPError) as e:
                last = e
                delay = min(self.cfg.backoff_max_s,
                            self.cfg.backoff_base_s * (2 ** attempt))
                delay += random.uniform(0.0, 0.3)                   # jitter
                log.warning("%s %s deneme %d/%d başarısız: %s (%.1fs sonra tekrar)",
                            method, url, attempt + 1, retries + 1, e, delay)
                if attempt >= 1:                                    # bağlantı ölmüş olabilir
                    self.session = self._new_session()
                time.sleep(delay)
        raise NetworkError(f"{method} {url}: {retries+1} denemede başarısız: {last}")

    def wait_for_server(self, deadline=None) -> bool:
        """Sürekli kesintide: sunucu geri gelene kadar yokla. Sıralı protokolde
        ilerleyemediğimiz için beklemek doğru davranıştır. Deadline'a kadar True/False."""
        url = self.cfg.base_url + self.cfg.health_endpoint
        while True:
            if deadline is not None and time.time() >= deadline:
                return False
            try:
                self._once("GET", url)
                log.info("sunucu tekrar erişilebilir; kaldığın yerden devam")
                return True
            except Exception as e:                                 # noqa: BLE001
                log.error("sunucu erişilemiyor, yeniden bağlanılıyor... (%s)", e)
                self.session = self._new_session()
                time.sleep(self.cfg.outage_poll_s)

    # --- Yüksek seviye uçlar ---
    def get_frame_list(self, session_url: str, deadline=None) -> List[dict]:
        return self._request("GET", session_url, deadline=deadline).json()

    def fetch_image(self, image_url: str, deadline=None) -> np.ndarray:
        r = self._request("GET", image_url, deadline=deadline)
        img = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise NetworkError(f"bozuk görüntü: {image_url}")
        return img

    def post_prediction(self, payload: dict, deadline=None) -> bool:
        url = self.cfg.base_url + self.cfg.predictions_endpoint
        # POST retry'yi ban limitinin altında tut ("ilk sonuç sayılır" olsa da)
        retries = max(0, min(self.cfg.max_retries_per_request,
                             self.cfg.submission_limit_per_frame - 1))
        r = self._request("POST", url, json=payload, retries=retries, deadline=deadline)
        return r.status_code in (200, 201)


# --------------------------------------------------------------------------- #
# İlerleme checkpoint'i (süreç çökerse kaldığın yerden devam)
# --------------------------------------------------------------------------- #
def load_checkpoint(path: str) -> Optional[int]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return int(json.load(f).get("last_done_index", -1))
    except Exception:                                              # noqa: BLE001
        return None


def save_checkpoint(path: str, index: int, frame_id: str = ""):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"last_done_index": index, "frame_id": frame_id,
                   "ts": time.time()}, f)
    os.replace(tmp, path)                                          # atomik yaz
