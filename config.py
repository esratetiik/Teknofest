"""
TEKNOFEST 2026 - Görev 3 (Görüntü Eşleme) yapılandırması.

Tüm eşik ve parametreler tek yerde. Yarışma öncesi paylaşılan "örnek veri seti"
üzerinde bunları kalibre et; körlemesine bırakma. Özellikle:
  - MATCH_MIN_INLIERS ve CONF_THRESHOLD  -> precision'ı (dolayısıyla mAP'i) belirler
  - GATE_SCORE_THRESHOLD                  -> hız/kapsama dengesini belirler
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Literal


@dataclass
class GatingConfig:
    enabled: bool = True
    backbone: str = "dinov2_vits14"      # vits14 hafif; VRAM izin verirse vitb14
    device: str = "cpu"
    input_long_side: int = 672           # kareyi bu uzun kenara göre küçült (14'ün katı olsun)
    # Bir referansın karede "muhtemelen var" sayılması için gereken en düşük
    # kaba benzerlik tepe skoru. DÜŞÜK tutuldu (0.40->0.30) çünkü CLS-tabanlı
    # kapılama ~0.4 gibi zayıf skorlar veriyordu ve referanslar eşiğe yapışıyordu.
    # patch-token metriğiyle skorlar YÜKSELİR -> diagnose.py ile yeniden kalibre et:
    # "maxGate" sütununu oku, en zor referansın maxGate'inin biraz ALTINA ayarla.
    gate_score_threshold: float = 0.30
    # Referans başına kaç aday bölge (top-K tepe, NMS'li). >1 recall'ı artırır:
    # nesne global tepede değilse ikincil tepelerden yakalanır.
    gate_top_k: int = 3
    # NMS bastırma yarıçapı (patch-grid hücresi cinsinden)
    gate_nms_radius: int = 2
    # Aday bölge kırpımı: tepe etrafında referans boyutunun kaç katı alınsın.
    crop_margin_ratio: float = 1.5


@dataclass
class XoFTRConfig:
    """XoFTR (termal↔RGB, OnderT/XoFTR — METU). İki backend:
      - "repo": klonlanmış OnderT/XoFTR reposu (tam kontrol, offline için güvenli)
      - "imm" : image-matching-models paketi (en temiz API)
    Ağırlıklar (weights_xoftr_640/840.ckpt) yarışma öncesi İNDİRİLİP yerelde olmalı."""
    backend: str = "repo"                 # "repo" | "imm"
    repo_path: str = "./third_party/XoFTR"
    ckpt: str = "./third_party/XoFTR/weights/weights_xoftr_640.ckpt"
    pretrained_size: int = 640            # 640 | 840
    divisible_by: int = 8                 # XoFTR girdisi 8'e bölünebilir olmalı
    mconf_threshold: float = 0.3          # XoFTR eşleşme güveni alt eşiği


@dataclass
class MatcherConfig:
    # "loftr" | "eloftr" | "lightglue" | "xoftr" | "minima_eloftr"
    # Varsayılan: kornia LoFTR (offline kurulumu kolay). Çapraz-modalite ağırlıklı
    # oturumlarda "xoftr" / "minima_eloftr"e geç.
    kind: Literal["loftr", "eloftr", "lightglue", "xoftr", "minima_eloftr"] = "loftr"
    device: str = "cpu"
    fp16: bool = True
    match_input_long_side: int = 640     # ince eşleme çözünürlüğü (VRAM'e göre ayarla)
    # RANSAC / geometrik doğrulama
    ransac_reproj_thresh: float = 4.0    # piksel
    ransac_method: str = "USAC_MAGSAC"   # "USAC_MAGSAC" (hızlı+doğru) | "RANSAC"
    ransac_max_iters: int = 1000         # varsayılan 2000 -> yarıya (worst-case sınırı)
    min_inliers: int = 15                # bunun altı = tespit yok
    min_inlier_ratio: float = 0.20
    # --- Çapraz-modalite (termal<->RGB) yedeği ---
    # Ham geçiş zayıf kalırsa yapısal temsilde (modality.py) yeniden dene.
    # ASIL çözüm XoFTR/MINIMA (kind="xoftr"); bu yedek onu kullanamadığında devreye girer.
    cross_modal_fallback: bool = True
    cross_modal_representation: str = "structural"   # "structural" | "oriented"
    # Ham geçiş bu güvenin üstündeyse yapısal geçişi atla (çift eşleme maliyetini önle)
    cross_modal_skip_conf: float = 0.60
    # XoFTR alt-yapılandırması (kind="xoftr" olduğunda kullanılır)
    xoftr: "XoFTRConfig" = field(default_factory=XoFTRConfig)


@dataclass
class LocalizationConfig:
    # Kestirilen dörtgenin geçerlilik kontrolleri (dejenerasyon/absürt kutu engeli)
    min_area_px: float = 64.0            # 8x8'den küçük kutuları at
    max_area_frac: float = 0.9           # kare alanının %90'ından büyük kutuyu at
    max_aspect_ratio: float = 12.0       # çok ince/uzun kutuları at
    require_convex_quad: bool = True
    # --- Geometrik doğrulama (yanlış/tesadüfi homografiye karşı) ---
    # Inlier'ların ortalama yeniden-projeksiyon hatası bu pikselin üstündeyse reddet.
    max_reproj_error: float = 3.0
    # Inlier ref-noktaları referans alanının en az bu kadarını kaplamalı; aksi halde
    # H yalnızca küçük bir bölgeden kestirilmiş olur ve uzak köşelere ekstrapolasyonu
    # güvenilmezdir (kümelenme/eşdoğrusallık engeli).
    min_ref_spread_frac: float = 0.05
    # H'nin afin kısmının determinantı > 0 olmalı (yansıma/flip engeli).
    require_positive_scale: bool = True
    # Homografi başarısızsa inlier keypoint zarfına (extent) düş
    fallback_to_inlier_extent: bool = True


@dataclass
class ConfidenceConfig:
    # score = w_inliers * min(inliers / inlier_norm, 1) + w_ratio * inlier_ratio
    # ardından yeniden-projeksiyon hatasıyla yumuşak ceza (geometrik kalite)
    w_inliers: float = 0.6
    w_ratio: float = 0.4
    inlier_norm: float = 60.0
    # reproj_error bu piksele yaklaştıkça güven doğrusal olarak düşer (0'da ceza yok)
    reproj_soft_px: float = 4.0
    # Sunucuya gönderim eşiği. Yüksek eşik = daha az FP = daha iyi precision.
    threshold: float = 0.35


@dataclass
class TrackerConfig:
    enabled: bool = True
    # Doğrulanmış tespiti tam eşleme yapmadan kaç kare KLT ile taşıyalım
    reverify_every: int = 8
    # KLT sağlıklı takip için gereken min iyi nokta sayısı
    min_track_points: int = 8
    lk_win_size: int = 21
    lk_max_level: int = 3


@dataclass
class SchedulingConfig:
    """Kare başına zaman bütçesi. 7.5 FPS bir SON TARİH DEĞİL (protokol çekmeli,
    hız puanlanmıyor). Gerçek kısıt: 60 dk / 2250 kare ≈ 1.6 sn/kare ORTALAMA.
    Bir sahne kesmesinde tüm izler birden düşerse o karede yük sivrilir; bu
    zamanlayıcı sivrilmeyi keser: bütçe dolunca kalan adaylar ertelenir, izi olan
    referanslar (eskiyen) iz kutusunu korur, izi olmayanlar sonraki karede öncelik alır."""
    enabled: bool = True
    # Kare başına EŞLEMEYE ayrılan bütçe (I/O + gating hariç). Ortalama 1.6 sn'nin
    # altında tut; kalibrasyonla ayarla. 0 = sınırsız (sadece sayı sınırı geçerli).
    budget_ms_per_frame: float = 1000.0
    # Kare başına sert eşleme üst sınırı (0 = sınırsız). Bütçeye ek güvenlik.
    max_matches_per_frame: int = 0
    # Bir referans bu kadar karedir hiç eşlenmediyse (izsiz), açlığı önlemek için
    # öncelik listesinin başına alınır.
    starvation_frames: int = 15


@dataclass
class ServerConfig:
    base_url: str = "http://127.0.0.25:5000"     # yarışma günü verilecek
    frames_endpoint: str = "/frames/"
    predictions_endpoint: str = "/predictions/"
    health_endpoint: str = "/"                    # yeniden-bağlanma yoklaması için
    user_url: str = "http://127.0.0.25:5000/users/1/"
    # Ayrı bağlantı/okuma zaman aşımları: kesintiyi HIZLI algıla (kısa connect),
    # yavaş ama canlı sunucuya tolerans (uzun read).
    connect_timeout_s: float = 3.0
    read_timeout_s: float = 10.0
    request_timeout_s: float = 10.0               # (geri uyumluluk)
    # Retry + üstel backoff (anlık kesinti tüm döngüyü çökertmesin)
    max_retries_per_request: int = 4
    backoff_base_s: float = 0.5
    backoff_max_s: float = 8.0
    # Sürekli kesintide sunucuyu yoklama aralığı (sıralı protokol: beklemek gerek)
    outage_poll_s: float = 2.0
    # Kare başına sunucu gönderim limiti (ban riski): retry'yi bunun ALTINDA tut
    submission_limit_per_frame: int = 3
    # Süreç çökerse kaldığın yerden devam için ilerleme dosyası
    checkpoint_path: str = "./task3_progress.json"
    # Oturum penceresi (dk): retry'ler bu süreyi aşmasın
    session_minutes: float = 60.0


@dataclass
class Config:
    references_dir: str = "./references"          # oturum başı verilen referans kırpımları
    gating: GatingConfig = field(default_factory=GatingConfig)
    matcher: MatcherConfig = field(default_factory=MatcherConfig)
    localization: LocalizationConfig = field(default_factory=LocalizationConfig)
    confidence: ConfidenceConfig = field(default_factory=ConfidenceConfig)
    tracker: TrackerConfig = field(default_factory=TrackerConfig)
    scheduling: SchedulingConfig = field(default_factory=SchedulingConfig)
    server: ServerConfig = field(default_factory=ServerConfig)


DEFAULT = Config()
