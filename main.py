"""
Görev 3 oturum döngüsü — ağ kesintisine dayanıklı.

Kullanım:
    python main.py --session http://<sunucu>/session/<id>/

Dayanıklılık ilkeleri:
  - Tek bir ağ hatası ASLA tüm döngüyü çökertmez (her istek retry+backoff'lu).
  - Sürekli kesintide sunucu geri gelene kadar beklenir (sıralı protokol: ileri atlanamaz).
  - process_frame TAM BİR KEZ çalışır (retry takipçi durumunu bozmasın).
  - Görüntü alınamazsa bile boş sonuç gönderilip ilerlenir (kare puansız kalır ama akış durmaz).
  - Her kare sonrası checkpoint yazılır; süreç çökerse kaldığın yerden devam.
  - Tüm retry'ler 60 dk oturum penceresini (deadline) aşmaz.
"""
from __future__ import annotations
import argparse
import logging
import time

from config import DEFAULT
from reference_store import DinoEncoder, load_references
from matcher import build_matcher
from pipeline import Task3Pipeline
from client import (CompetitionClient, NetworkError, build_undefined_objects,
                    build_result_package, load_checkpoint, save_checkpoint)

log = logging.getLogger("task3")


# --------------------------------------------------------------------------- #
def _fetch_with_recovery(client, image_url, deadline):
    """Görüntüyü getir; kalıcı hatada sunucuyu bekleyip bir kez daha dene.
    Yine olmazsa None (-> boş sonuç gönderip ilerle). YAN ETKİSİZ (retry güvenli)."""
    try:
        return client.fetch_image(image_url, deadline)
    except NetworkError:
        if client.wait_for_server(deadline):
            try:
                return client.fetch_image(image_url, deadline)
            except NetworkError:
                return None
        return None


def _submit_with_recovery(client, payload, deadline) -> bool:
    """Sonucu gönder; sıralı protokolde ilerlemek için BAŞARANA kadar (veya
    oturum bitene kadar) dener. Kesintide sunucuyu bekler."""
    while time.time() < deadline:
        try:
            client.post_prediction(payload, deadline)
            return True
        except NetworkError:
            if not client.wait_for_server(deadline):
                return False
    return False


# --------------------------------------------------------------------------- #
def run(session_url: str, cfg=DEFAULT):
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    deadline = time.time() + cfg.server.session_minutes * 60.0

    encoder = DinoEncoder(cfg.gating)
    references = load_references(cfg.references_dir, encoder)
    log.info("%d referans yüklendi: %s", len(references), [r.name for r in references])
    pipe = Task3Pipeline(cfg, references, encoder, build_matcher(cfg.matcher))
    client = CompetitionClient(cfg.server)

    # Kare listesi (kesintiye dayanıklı)
    try:
        frames = client.get_frame_list(session_url, deadline)
    except NetworkError:
        if not client.wait_for_server(deadline):
            log.error("oturum başında sunucuya ulaşılamadı; çıkılıyor")
            return
        frames = client.get_frame_list(session_url, deadline)
    log.info("%d kare alınacak", len(frames))

    # Checkpoint'ten devam
    start = 0
    ck = load_checkpoint(cfg.server.checkpoint_path)
    if ck is not None and ck >= 0:
        start = ck + 1
        log.info("checkpoint bulundu; %d. kareden devam", start)

    t0 = time.time()
    for i in range(start, len(frames)):
        if time.time() >= deadline:
            log.warning("oturum penceresi doldu; %d/%d karede dur-uldu", i, len(frames))
            break
        meta = frames[i]
        frame_url = meta.get("url", "")

        # 1) Görüntü (yan etkisiz, retry güvenli)
        img = _fetch_with_recovery(client, meta.get("image_url", ""), deadline)

        # 2) İşle (TAM BİR KEZ; hata olsa bile çökme, boş sonuç gönder)
        undefined = []
        if img is not None:
            try:
                dets = pipe.process_frame(img)
                undefined = build_undefined_objects(dets)
            except Exception:                                    # noqa: BLE001
                log.exception("kare %d işlenirken hata; boş sonuç gönderilecek", i)

        # 3) Gönder (sıralı protokol: başarana kadar / oturum bitene kadar)
        payload = build_result_package(cfg.server.user_url, frame_url, undefined)
        if not _submit_with_recovery(client, payload, deadline):
            log.error("kare %d gönderilemedi ve oturum bitti; çıkılıyor", i)
            break

        save_checkpoint(cfg.server.checkpoint_path, i, frame_url)
        if (i + 1) % 50 == 0:
            fps = (i + 1 - start) / max(time.time() - t0, 1e-6)
            log.info("[%d/%d] %.2f fps, son karede %d tespit",
                     i + 1, len(frames), fps, len(undefined))

    log.info("bitti: %d kare, toplam %.1f sn", len(frames) - start, time.time() - t0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--session", required=True, help="oturum kare-listesi URL'i")
    args = ap.parse_args()
    run(args.session)
