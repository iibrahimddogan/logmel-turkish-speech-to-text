---
tags: [ktu, sinyaller-ve-sistemler, asr, ana-sayfa]
---

# Log-Mel Tabanlı Ses Analizi ve CNN-BiLSTM-CTC ile Metne Dönüştürme

> [!abstract] Proje Özeti
> **Ders:** KTÜ Bilgisayar Mühendisliği — Sinyaller ve Sistemler Dönem Projesi
> **Hedef:** Ham Türkçe ses sinyalinden **sıfırdan matematiksel yöntemlerle** Log-Mel spektrogramı çıkarıp, **CNN-BiLSTM-CTC** derin öğrenme mimarisiyle metne dönüştürmek (ASR) ve sinyal işleme parametrelerinin / gürültü koşullarının etkisini analiz etmek.
> **Donanım:** Fedora Linux + NVIDIA RTX 5080 (16 GB VRAM, PyTorch + CUDA 13.2)

## Not Haritası (İçindekiler)

1. [[01 - Sinyaller ve Sistemler Matematiği (Log-Mel)]] — Pre-emphasis, çerçeveleme, Hann penceresi, Euler DFT, Mel filtre bankası, dB dönüşümü ve `TODO 1–5` rehberi
2. [[02 - Veri Seti (Common Voice 27.0 TR)]] — İstatistikler, Türkçe alfabe kuralları (`â, î, û`), konuşmacı yanlılığı ve rapor `1.1.2` tablosu
3. [[03 - Mimari (CNN - BiLSTM - CTC)]] — 2D CNN boyut geçişleri, BiLSTM, CTC Loss, Greedy/Beam Decoding, CER & WER
4. [[04 - Özgünlük Deneyleri ve Rapor Planı]] — KTÜ puanlama (50/30/10/10), özgünlük kriterleri (a–e) ve yazım kuralları
5. [[05 - Ortam ve Komutlar (Fedora + RTX 5080)]] — Sanal ortam, klasör yapısı ve günlük çalıştırma komutları

---

## İlerleme Takibi

- [x] Ortam kurulumu (Fedora + RTX 5080 + PyTorch CUDA 13.2)
- [x] Veri setinin `data/cv_tr` klasörüne açılması ve 16 kHz önbelleğin üretilmesi (`64.719` klip / `71.60` saat, `28.6 sn`)
- [x] `src/dsp.py` sıfırdan DSP hattı + Polyphase FIR resampler (312×–445× hızlanma) ve `test_dsp.py` doğrulaması (`r = 1.00000000`, `MAE = 0.000839 dB`)
- [x] Türkçe metin temizleme + 34 sınıflı karakter sözlüğü (`â, î, û` korunarak)
- [x] `CNNBiLSTMCTC` modeli (`4.76M` param) ve 16 klipte Overfit (Sanity Check) testi (`CER %0.00`)
- [x] Tam eğitim (`baseline`, 41.311 klip, 30 epoch, 11.1 dk → Dev CER `%21.00`, Test CER `%23.95`)
- [x] Faz 4: Nihai test, demografik kırılım, AWGN SNR eğrisi (`∞, 20, 10, 5, 0 dB`) ve 462.612 harflik fonem karışıklık analizi
- [x] Faz 5: 6 DSP parametre ablasyonu (`baseline`, `win256`, `win800`, `mel40`, `mel128`, `nopre`) ve birleşik karşılaştırma grafikleri
- [x] Faz 6: Kendi ses kayıtlarının (`k1` + `k2`, toplam **80 klip**: `44.1 kHz FLAC` & `48 kHz M4A`) sıfırdan DSP + 6 model ile değerlendirilmesi (`quiet/K2 %17.77`, `quiet/K1 %27.53`, `noisy/K1 %56.36→%51.31 [nopre]`, `noisy/K2 %100.00→%95.47 [win800]`)
- [x] Faz 7: KTÜ dönem projesi raporunun (`Rapor_Ibrahim_Dogan_443576.docx` & `.pdf`) tamamlanması

---

## Temel Kural (Hoca Yönergesi)

> [!important] Neyin Matematiğini Kendimiz Yazıyoruz?
> - **Sıfırdan matematikle (hazır ses kütüphanesi YOK):** Mono + DC giderme + normalizasyon, Pencerelemeli Sinc yeniden örnekleme, Ön Vurgulama (Pre-emphasis), Çerçeveleme, Hann Penceresi, Euler DFT, HTK Mel Üçgen Filtre Bankası, Desibel (Log10) dönüşümü.
> - **Hazır kütüphane serbest:** Diskten `.mp3` okuma (`soundfile`), derin öğrenme katmanları (`PyTorch`: `Conv2d`, `LSTM`, `CTCLoss`), metrikler (`jiwer`: CER/WER).
