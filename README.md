# TEKNOFEST 2026 — Görev 3 (Görüntü Eşleme)

Referans nesneleri (oturum başında verilen, önceden görülmemiş kırpımlar) hava
aracı karelerinde bulup **bbox + object_id** döndüren tek-atışlık örnek eşleme
boru hattı. Puanlama mAP@IoU0.5. Klasik detektör eğitilemez (nesneler novel);
bu bir **eşleme + geometrik doğrulama + güven kapısı** problemidir.

## Boru hattı (kare başına)
1. **Takip** — doğrulanmış tespitleri KLT optik akışla taşı (eşleme yok) → hız + stabilite
2. **Kapılama** — DINOv2 yoğun özellikleri BİR KEZ; her referans için kaba benzerlik
   → "var mı?" (yoksa atla) + aday bölge. Çapraz-modaliteye ve "referans yok"a dayanıklı.
3. **Zamanlama** — kare başına eşleme bütçesi + öncelik sırası; bütçe dolunca kalan
   adaylar ertelenir (izliler iz kutusunu korur, izsizler sonraki karede öncelik alır).
4. **İnce eşleme** — sadece adaylarda LoFTR/ELoFTR/XoFTR → nokta karşılıkları
   - Çapraz-modalite (termal↔RGB) yedeği: ham geçiş zayıfsa modalite-değişmez
     yapısal temsilde (modality.py) yeniden dene.
5. **Lokalizasyon + doğrulama** — RANSAC homografi → köşe projeksiyonu → bbox.
   Geometrik doğrulama: yeniden-projeksiyon hatası, ref-uzayı yayılımı (dejenere/
   kümelenme guard'ı), ölçek işareti, dörtgen geçerliliği. Yedek yol da oran+yayılımla kapılı.
6. **Güven kapısı** — inlier sayısı/oranı × reproj cezası → eşik altı gönderilmez (precision = mAP)
7. object_id başına **TEK** kutu (fazlası FP)

## Ağ kesintisi dayanıklılığı (client.py + main.py)
Yerel ağ koparsa tek bir hata tüm oturumu çökertmemeli. Şartname kısıtlarıyla:
- Her istek: retry + üstel backoff + jitter; tekrarlayan hatada oturum tazelenir.
- Sürekli kesintide `wait_for_server` ile sunucu dönene kadar beklenir (sıralı
  protokol: sonuç göndermeden ilerlenemez, atlamak yerine beklemek doğru).
- POST retry `submission_limit_per_frame` altında tutulur (ban riski; "ilk sonuç sayılır").
- `process_frame` tam bir kez çalışır (retry takipçi durumunu bozmaz).
- Görüntü alınamazsa boş sonuç gönderilip ilerlenir; her kare sonrası atomik
  checkpoint yazılır (süreç çökerse kaldığın yerden devam).
- Tüm retry'ler 60 dk oturum penceresini (deadline) aşmaz.

## Dosyalar
| dosya | görev |
|---|---|
| `config.py` | tüm eşikler/parametreler (örnek veri setinde KALİBRE ET) |
| `reference_store.py` | referans yükleme + DINOv2 gömü + yapısal temsil (oturum başı, bir kez) |
| `gating.py` | DINOv2 kaba kapılama + aday bölge |
| `modality.py` | modalite-değişmez temsiller (termal↔RGB için) |
| `matcher.py` | eşleştirici soyutlaması + LoFTR / DISK-LightGlue + **XoFTR (termal↔RGB, bağlı)** |
| `localization.py` | RANSAC homografi → bbox, geometrik doğrulama, IoU, güven (modelden bağımsız çekirdek) |
| `tracker.py` | KLT takipçi |
| `pipeline.py` | orkestrasyon + zamanlama |
| `client.py` | **dayanıklı** sunucu API (retry/backoff/reconnect) + JSON paketleyici |
| `main.py` | oturum döngüsü |
| `evaluation.py` | yerel mAP + operasyon-noktası metrikleri (modelden bağımsız çekirdek) |
| `run_eval.py` | değerlendirme CLI'si: rapor + eşik taraması + boru hattı oynatma |
| `test_video.py` | **VİDEO ile offline test**: kutulu çıktı videosu + predictions.json |
| `diagnose.py` | **REFERANS TEŞHİSİ**: her referansın boru hattında nerede düştüğünü ölçer |

## Kurulum (İNTERNETSİZ makine)
`requirements.txt`'i **önceden** indir/kur. DINOv2 ağırlığını cache'le ve offline
yükle. Çapraz-modalite ağırlıklı oturumlar için XoFTR / MINIMA-ELoFTR bağla.

## Kalibrasyon (en önemli adım)
Yarışma öncesi paylaşılan örnek veri setinde ölç ve ayarla:
- `matcher.min_inliers`, `matcher.min_inlier_ratio`, `confidence.threshold` → precision/mAP
- `localization.max_reproj_error`, `min_ref_spread_frac` → false positive kontrolü
- `gating.gate_score_threshold` → hız/kapsama
- `scheduling.budget_ms_per_frame` → 60 dk'da 2250 kareyi bitirecek şekilde
- termal oturumlarda `matcher.kind = "xoftr"` (bkz. requirements.txt XoFTR kurulumu)


## Stres testi bulguları ve düzeltmeleri (ölçülmüş)
2250 kare yükü + kaos veri + bellek profili ile stres testi yapıldı. Bulgular ve
uygulanan düzeltmeler (hepsi önce/sonra ölçüldü):

| Boyut | Bulgu (önce) | Düzeltme | Sonra |
|---|---|---|---|
| **Hız** | orkestrasyon overhead p50=66ms, **max=571ms**; opt.akış izler ayrı ayrı (2218 çağrı), findHomography maxIters=2000 | takipçide **toplu optik-akış** (tek LK çağrısı) + **USAC_MAGSAC**, maxIters=1000 | p50=**36ms**, **max=67ms** (8.5× kuyruk); 2250 projeksiyon 225s→**82s** |
| **Kaos/kirlilik** | **%13 çökme** (700'de 92): malformed/boyut-değişimi/minik kareler | `process_frame`'de **geçerlilik guard'ı** + takipçide **boyut-değişim guard'ı** + **donmuş-kare tespiti** | **0 çökme** |
| **Bellek** | (ölçüm) | durum sözlükleri referans sayısıyla sınırlı | **düz** (~3.7MB, 0 sızıntı; last_match_frame 12'de sabitleniyor) |

Ek kazanç: donmuş/tekrar kareler (spec: donma olur) artık imza-hash ile tespit edilip
önceki sonuç bedava yeniden kullanılıyor → hem hız hem zamansal tutarlılık.

NOT: Bu ölçümler ORKESTRASYON overhead'idir (mock matcher). Gerçek GPU matcher
(LoFTR/XoFTR ~50-200ms) baskın maliyet olacak; ama artık orkestrasyon onu ikiye
katlamıyor ve kuyruk sivrilmeleri yok. Gerçek bellek sızıntısı riski torch/CUDA
katmanında (tensörleri serbest bırakma, fragmentasyon) — `torch.no_grad` her yerde
kullanılıyor; yarışma makinesinde uzun-koşu VRAM'ini `nvidia-smi` ile izle.

## Recall sorunu -> once TESHIS (referans bulunamiyorsa)
"N referanstan biri bulunuyor" ise esikleri korlemesine gevsetme; nerede
dustugunu olc:
```
python diagnose.py --video ucus.mp4 --references ./refs --max-frames 300
```
Rapor referans basina: max kapilama skoru / eslesme / inlier / guven + kesin neden.
- KAPILAMA'da dusuyorsa -> gate_score_threshold dusur / gate_top_k artir / cok-olcek
- ESLEME'de dusuyorsa   -> XoFTR (cross-modal) / cok-olcek referans / min_inliers dusur
- GUVEN'de dusuyorsa    -> confidence.threshold (run_eval.py ile kalibre et)

Kapilama artik referans basina top-K tepe (NMS'li) uretir -> nesne global tepede
olmasa da ikincil tepelerden yakalanir (recall artisi).

## Video ile offline test (sunucusuz uçtan uca)
Sistemi gerçek görüntüde denemenin en hızlı yolu:
```
# 1) referans kırp (bir kareden):
python test_video.py --make-ref ucus.mp4 --frame 120 --bbox 800 400 950 520 --out ./refs
# 2) videoyu boru hattından geçir (gerçek modeller):
python test_video.py --video ucus.mp4 --references ./refs --out ./vid_out --save-vis
# 3) annotated.mp4'ü gözle izle; etiketin varsa:
python run_eval.py --gt gt.json --pred vid_out/predictions.json --calibrate
```
`--mock` ile torch olmadan harness plumbing'i denenebilir.

## Değerlendirme / kalibrasyon (en yüksek ROI)
Gönderim formatında (Şekil 17) GÜVEN ALANI YOK → organizatör senin operasyon
noktanı puanlar. Yani `confidence.threshold` skoru DOĞRUDAN belirler.

```
# elindeki tahminlerle:
python run_eval.py --gt gt.json --pred preds.json --calibrate
# boru hattını örnek sette oynatıp üret + değerlendir (torch gerekir):
python run_eval.py --gt gt.json --frames ./sample_frames --references ./refs --calibrate
```
Çıktı: mAP (model kalitesi) + eşik taraması + önerilen confidence.threshold.
Yeni matcher/model denerken karşılaştırma metriğin budur.

## Doğrulanmış çekirdek (numpy/cv2 birim testleriyle)
- `localization.py`: temiz eşleşme (%30 outlier) → IoU 0.98; eşdoğrusal/kümelenmiş/
  düşük-oranlı/tesadüfi durumlar → reddedilir; reproj hatası → güven cezası
- `tracker.py`: kayan yama → sıfır kayma
- `pipeline.py` zamanlama: kare başına bütçe + açlık önleme (round-robin adalet)
- `evaluation.py`: Görev 1 örnek vakaları (IoU<0.5, çoklu tespit, kaçırma, yanlış sınıf) doğru sayılıyor
- `client.py`/`main.py` dayanıklılık: retry/backoff, wait_for_server (deadline'lı), fetch/submit kurtarma, checkpoint
- `matcher.py` XoFTR: koordinat geri-ölçekleme + mconf filtresi
Model bağımlı katmanlar (torch/kornia/DINOv2) yarışma makinende çalışacak şekilde yazıldı.
