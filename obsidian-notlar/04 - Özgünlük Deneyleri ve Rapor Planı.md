---
tags: [rapor, ktu, ozgunluk, deneyler]
---

# KTÜ Rapor Yapısı ve Özgünlük Deney Planı

← [[00 - Ana Sayfa]] | Önceki: [[03 - Mimari (CNN - BiLSTM - CTC)]] | Sonraki: [[05 - Ortam ve Komutlar (Fedora + RTX 5080)]]

## Rapor Puanlama Dağılımı ve Format Kuralları

| Bölüm | Puan | İçerik |
|---|---:|---|
| **1. Algoritmalar ve Yazılım Mimarileri** | **50p** | Literatür (HMM-GMM, DeepSpeech, CNN-BiLSTM-CTC, Conformer, Whisper), veri seti seçimi, deney/metrik planı, Use-Case ve Component diyagramları |
| **2. Özgünlük** | **30p** | Aşağıdaki (a)–(e) kriterlerinin deneysel kanıtları ve yorumları |
| **3. Proje Takvimi** | **10p** | Kilometre taşları ve tarihleri |
| **4. Referanslar** | **10p** | Metin içi numaralı atıflar (IEEE formatı önerilir) |

> [!warning] Biçim Kuralları
> - Yazı tipi: **Times New Roman, 12 pt**, satır aralığı: **1 satır**
> - Maksimum **10 sayfa** *(Kapak ve İçindekiler hariç)*
> - Kapak sayfası, İçindekiler, Referanslar ve ardışık sayfa numaraları zorunlu.

---

## Özgünlük (30p) Kriterleri ve Yapacağımız Deneyler

### (a) Öğrencinin Kendi Kaydettiği Sesleri Kullanması (TAMAMLANDI ✓)
- **20 standart Türkçe test cümlesi** (`my_recordings/sentences.txt`, 32 Türkçe harfin tamamı: `ç, ğ, ı, ö, ş, ü, â, î, û`).
- **80 gerçek kayıt** (`2 konuşmacı × 2 ortam × 20 cümle`):
  - `K1` (İbrahim, Fedora GNOME Ses Kaydedici, `44.1 kHz` stereo FLAC): `k1_quiet/01..20.flac`, `k1_noisy/01..20.flac`
  - `K2` (Arkadaş, Windows Ses Kaydedici, `48 kHz` stereo M4A): `k2_quiet/01..20.m4a`, `k2_noisy/01..20.m4a`

### (b) Farklı Ses, Ortam, Konuşmacı ve Gürültü Koşullarını Karşılaştırma (TAMAMLANDI ✓)
1. **Gerçek ortam & konuşmacı 2×2 matrisi (`baseline` — `plots/my_recordings_comparison.png`, `plots/my_recordings_2x2_spectrograms.png`):**
   - `quiet / K2` (`SNR≈21.3 dB`, taban `-50.6 dBFS`): **CER `%17.77` | WER `%75.17`**
   - `quiet / K1` (`SNR≈24.6 dB`, taban `-53.0 dBFS`): **CER `%27.53` | WER `%83.89`**
   - `noisy / K1` (`SNR≈13.0 dB`, taban `-42.9 dBFS`): **CER `%56.36` | WER `%98.66`**
   - `noisy / K2` (`SNR≈7.4 dB`, taban `-32.9 dBFS`): **CER `%100.00` | WER `%100.00`** *(20/20 `<blank>` çöküşü; ilk 351 ms dijital sessizlik kırpılınca `%98.69` → asıl neden ağır geniş bant gürültü)*
2. **6 DSP Modelinin Gerçek Kayıtlardaki Dayanıklılığı (`results/my_recordings_ablation.csv`):**
   - Sessiz ortalama en iyi: **`mel40` `%22.13` CER** (`nopre` `%22.56`, `baseline` `%22.65`, `win800` `%22.82`)
   - Gürültülü `K1` en iyi: **`nopre` `%51.31` CER** (`baseline`'a göre **-5.05 puan**!) ve **`win800` `%51.92` CER** (`baseline`'a göre **-4.44 puan**!)
   - Gürültülü `K2` (`SNR≈7.4 dB`) `<blank>`'ten kurtulanlar: **`win800` `%95.47`**, **`nopre` `%96.25`**
3. **Common Voice `test_clean.csv` Demografi & Sentetik AWGN Eğrisi:** *(aşağıdaki `(d) & (e)` ve yukarıdaki tabloda)*

### (c) Log-Mel Spektrumunu Doğru Elde Etme ve Parametre Etkisi
1. **Doğrulama kanıtı (TAMAMLANDI ✓):** Sıfırdan yazdığımız `ManualLogMelExtractor` çıktısı `torchaudio` ile **Pearson $r = 1.00000000$**, **MAE $= 0.000839\text{ dB}$**, **0 boş Mel filtresi** ile örtüştü (`plots/step1_dogrulama.png`).
2. **Parametre Ablasyon Sonuçları (`test_clean.csv`, n=11.842 — TAMAMLANDI ✓):**
   *(Kavramsal not: Gerçek frekans çözünürlüğünü `n_fft` değil pencere süresi `win_length` belirler; `n_fft >= win_length` 2'nin kuvveti seçilir.)*

   | Deney | `win_length` | `n_fft` | `n_mels` | `preemph` | Boş Mel | Parametre | Dev CER | Test CER | Test WER |
   |---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
   | `baseline` | 400 (25 ms) | 512 | 80 | 0.97 | 0 | 4.76M | %21.00 | %23.95 | %75.14 |
   | `win256` | 256 (16 ms) | 256 | 80 | 0.97 | **2** | 4.76M | %21.95 | %25.00 | %77.28 |
   | `win800` | 800 (50 ms) | 1024 | 80 | 0.97 | 0 | 4.76M | **%20.75** | %23.78 | %75.15 |
   | `mel40` | 400 (25 ms) | 512 | 40 | 0.97 | 0 | **3.45M** | %20.89 | %23.79 | %74.98 |
   | `mel128` | 400 (25 ms) | 512 | 128 | 0.97 | **1** | 6.34M | %22.02 | %25.02 | %77.15 |
   | `nopre` | 400 (25 ms) | 512 | 80 | **0.00** | 0 | 4.76M | %20.85 | **%23.76** | **%74.97** |

### (d) & (e) Sonuç Analizi ve Ses–Metin Dönüşüm Değerlendirmesi (TAMAMLANDI ✓)
- **AWGN Gürültü Sonuçları (`baseline`, `plots/snr_vs_cer_wer.png`):**
  - Temiz ($\infty$ dB): CER `%23.95` / WER `%75.15`
  - `20 dB`: CER `%40.28` / WER `%90.01`
  - `10 dB`: CER `%77.29` / WER `%98.66`
  - `5 dB`: CER `%96.43` / WER `%99.89`
  - `0 dB`: CER `%99.84` / WER `%100.00`
- **Demografik Kırılım (`plots/demographic_cer_wer.png`):** Erkek `%23.51` CER (`n=3240`), Kadın `%24.33` CER (`n=740`), Belirtilmemiş `%24.08` CER (`n=7862`).
- **Karakter & Fonem Hata Analizi (`plots/confusion_pairs.png`, 462.612 harf):** Değiştirme `%58.6` (`64.945`), Silme `%31.3` (`34.649`), Ekleme `%10.1` (`11.193`). En sık karışan çiftler: `e↔i (3256)`, `a↔e (3184)`, `m↔n (2086)`, `l↔r (1460)`, `ı↔i (1246)`, `a↔o (1058)`, `t↔d (876)`, `u↔ü (463)`, `s↔ş (428)`, `k↔g (339)`.
