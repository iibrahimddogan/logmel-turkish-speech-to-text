# Kendi Ses Kayıtları Kılavuzu — 2 Kişilik Diyalog (Özgünlük a & b)

`sentences.txt` dosyasında **2 kişilik (K1 = İbrahim, K2 = Arkadaşı) 20 satırlık** doğal bir diyalog bulunuyor (10 cümle K1, 10 cümle K2). Türkçe'nin 32 harfinin tamamını (`ç, ğ, ı, ö, ş, ü, â, î, û` dahil) kapsar.

## 1. Kayıt Planı (Toplam 40 klip — kişi başı 20 klip)
1. **Sessiz Ortam (`my_recordings/quiet/`):**
   - Sessiz bir odada sırayla okuyup `01.wav`, `02.wav`, ..., `20.wav` olarak kaydedin.
   - Tek numaralar (`01, 03, ..., 19`) **K1**, çift numaralar (`02, 04, ..., 20`) **K2** tarafından okunur.
2. **Gürültülü Ortam (`my_recordings/noisy/`):**
   - Aynı 20 cümleyi gürültülü bir ortamda (kafe, pencere açık trafik sesi veya arkada TV/kafe gürültüsü açıkken) yine `01.wav` ... `20.wav` olarak kaydedin.

> **Format notu:** `.wav`, `.mp3`, `.flac`, `.ogg` veya `.m4a` olabilir; örnekleme hızı veya stereo/mono olması fark etmez. `infer_my_recordings.py` tüm dosyaları sıfırdan `src/dsp.py` hattımızla 16 kHz mono'ya çevirir.

## 2. Değerlendirmeyi Çalıştırma
```bash
.venv/bin/python infer_my_recordings.py
```

Çıktılar otomatik olarak ortam (`quiet` vs `noisy`), konuşmacı (`K1` vs `K2`) ve **2×2 kırılım** (`quiet/K1`, `quiet/K2`, `noisy/K1`, `noisy/K2`) bazında `results/my_recordings_results.csv`, `results/my_recordings_summary.json` ve `plots/my_recordings_comparison.png` dosyalarına kaydedilir.
