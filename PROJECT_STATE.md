# PROJECT_STATE.md — Devir ve Durum Belgesi

> **Son güncelleme:** 2026-12-21 20:50
> **Amaç:** Bu dosya, oturumlar arası kesintisiz geçiş için hazırlanmıştır. Yeni oturum bu dosyayı okuduktan sonra doğrudan **"7. Tam Şu An Kaldığımız Yer"** bölümünden devam etmelidir.

---

## 1. Kullanıcı Profili ve Çalışma Kuralları (MUTLAKA UY)

- **Öğrenci:** İbrahim — Karadeniz Teknik Üniversitesi (KTÜ), Bilgisayar Mühendisliği.
- **Dil ve Üslup:** Türkçe yanıt ver. Gereksiz dolgu yapma ama **her adımda ne yaptığını ve arkasındaki matematiği sezgisel olarak, sayısal örneklerle ve ayrıntılı biçimde anlat** (sadece formül yığma, "neden böyle yapıyoruz?" sorusunu hep yanıtla).
- **Kod Yazma İş Bölümü:** İbrahim kodu kendisi yazmak istemiyor; tüm dosyaları sen doğrudan oluştur/düzenle ve terminal komutlarını (onayla/açıklayarak) sen çalıştır. Ancak her değişikliğin ne yaptığını ve verinin boyut/matematik dönüşümlerini ayrıntılı açıkla.
- **HOCA KURALI (KRİTİK — İHLAL ETME):**
  - **Sıfırdan matematikle yazılması zorunlu olanlar (hazır ses kütüphanesi YASAK):**
    1. Mono dönüştürme + DC giderme + tepe normalizasyonu
    2. Pencerelemeli Sinc (Windowed-Sinc) ile yeniden örnekleme (`48/32 kHz → 16 kHz`)
    3. Ön vurgulama (Pre-emphasis: $y[n] = x[n] - \alpha x[n-1]$)
    4. Çerçeveleme (Framing, reflect padding + `unfold`)
    5. Hann penceresi ($0.5(1 - \cos(2\pi n / L))$)
    6. Euler DFT (matris çarpımı ile `cos_basis` / `sin_basis` — `torch.fft` bile kullanmıyoruz!) ve Güç Spektrumu ($Re^2 + Im^2$)
    7. HTK Mel üçgen filtre bankası ($m = 2595 \log_{10}(1 + f/700)$)
    8. Desibel dönüşümü ($10 \log_{10}(\max(E, 10^{-10}))$) + `top_db = 80` + klip bazlı Z-score normalizasyonu
  - **Hazır kütüphane serbest olanlar:**
    - Diskten MP3/WAV okuma (`soundfile` veya yedek `ffprobe`/`ffmpeg` — dönüşüm/resampling yaptırmadan ham okuma!)
    - Derin öğrenme katmanları (`torch.nn`: `Conv2d`, `BatchNorm2d`, `LSTM`, `Linear`, `CTCLoss`)
    - Metrikler (`jiwer`: `cer`, `wer`)
    - `torchaudio`: **YALNIZCA** `test_dsp.py` içinde sıfırdan yazdığımız matematiğin doğruluğunu ispatlamak için referans olarak kullanılır; eğitim veya çıkarım (inference) hattında kullanılmaz!
- **Türkçe Alfabe Kuralı:**
  - Python'un standart `.lower()` metodu `"İ"` harfini bozar (`'i\u0307'`). Her zaman önce `replace("İ", "i").replace("I", "ı").lower()` uygulanır.
  - Common Voice Türkçe datasheet önerisi gereği şapkalı ünlüler **`â, î, û`** korunur (düz `a, ı, u` yapılmaz).
  - Kesme işaretleri (`' ’ ‘ \``) **silinir** (`Almanya'nın → almanyanın`). Rakam veya Türkçe dışı harf (`q, w, x` vb.) içeren cümleler ses-metin uyumsuzluğu yaratmamak için **atılır** (`None`).
  - **Sözlük (34 sınıf):** `0: "<blank>"`, `1..32: "abcçdefgğhıijklmnoöprsştuüvyzâîû"`, `33: " "`.
- **Obsidian Notları:** Proje klasöründeki `obsidian-notlar/` bir Obsidian Vault'tur (00–05 notları). Önemli aşamalar tamamlandıkça ilgili notlardaki ilerleme kutucukları ve deney sonuçları güncellenebilir.

---

## 2. Ders ve KTÜ Rapor Gereksinimleri

- **Ders:** Sinyaller ve Sistemler Dönem Projesi
- **Proje Başlığı:** Log-Mel Tabanlı Ses Analizi ve CNN-BiLSTM-CTC ile Metne Dönüştürme (Türkçe ASR)
- **Yönerge Dosyası:** Proje kök dizininde `Proje_Sinyaller_26.pdf` mevcuttur (rapor yazarken bunu mutlaka inceleyip birebir kontrol et).
- **Rapor Puanlama Dağılımı:**
  1. **Algoritmalar ve Yazılım Mimarileri (50 puan):**
     - `1.1.1` Literatür ve aday yöntemler (MFCC+HMM/GMM, DeepSpeech, CNN-BiLSTM-CTC, Conformer, wav2vec2/Whisper; Türkçe konuşma/duygu analizi CNN-BiLSTM çalışmaları)
     - `1.1.2` Aday veri setleri karşılaştırması (Common Voice 27.0 TR [seçildi], Google FLEURS tr_tr, MediaSpeech TR, Özgün kendi kayıtlarımız [seçildi])
     - `1.1.3` Deney tasarımı ve değerlendirme metrikleri (CER, WER, SNR, Pearson r, MAE)
     - `1.2.1` Use-Case diyagramı
     - `1.2.2` Component diyagramı
  2. **Özgünlük (30 puan):**
     - `(a)` Öğrencinin kendi kaydettiği sesleri kullanması
     - `(b)` Farklı ses, ortam (sessiz/gürültülü), konuşmacı ve gürültü koşullarını (AWGN SNR: ∞, 20, 10, 5, 0 dB + cinsiyet/yaş kırılımı) karşılaştırma
     - `(c)` Log-Mel spektrumunu sıfırdan doğru elde etme (`r > 0.9999`) ve DSP parametrelerinin etkisini ölçme (`win_length`, `n_mels`, `preemph`)
     - `(d)` Sonuç analizi (eğitim/doğrulama eğrileri, parametre & SNR karşılaştırma grafikleri)
     - `(e)` Ses–metin dönüşüm değerlendirmesi (gerçek vs tahmin hata analizi tablosu, karışan fonemler: `p/b`, `t/d`, `s/ş`, `k/g`)
  3. **Proje Takvimi (10 puan):** Kilometre taşları ve tarihler
  4. **Referanslar (10 puan):** Metin içi numaralı atıflar (IEEE formatı)
- **Biçim Kuralları:** Times New Roman 12 pt, 1 satır aralığı, maksimum **10 sayfa** (Kapak ve İçindekiler hariç), Kapak sayfası + İçindekiler + Referanslar + ardışık sayfa numaraları zorunlu.

---

## 3. Donanım ve Yazılım Ortamı (Doğrulanmış)

- **Makine:** ASUS ProArt, Fedora Linux
- **CPU / RAM:** 16 çekirdek CPU, 32 GB RAM
- **GPU:** NVIDIA GeForce RTX 5080 (16 GB VRAM, Blackwell `sm_120`, Driver `620.73.04`, CUDA UMD `13.5`)
- **Proje Klasörü:** `~/Projects/Signals and Systems`
- **Sanal Ortam:** `.venv/` (Python **3.15**)
  - Aktifleştirme: `source .venv/bin/activate`
  - Kurulu paketler: `torch 2.15.0+cu132`, `torchaudio 2.11.1`, `soundfile 0.14.0`, `jiwer 4.0.0`, `pandas 3.1.2`, `matplotlib 3.11.2`, `numpy 2.5.5`, `jupyterlab`, `datacollective`
  - Not: `bfloat16` (`autocast`) RTX 5080'de donanımsal desteklidir; ancak `nn.CTCLoss` sayısal kararlılık için her zaman `log_probs.float()` ile hesaplanır.

---

## 4. Veri Seti Künyesi ve Doğrulanmış İstatistikler

- **Veri Seti:** Mozilla Common Voice Scripted Speech 27.0 (Türkçe)
- **Dataset ID:** `cmu5wkah500c2o10719lem8m8` | **Lisans:** CC0-1.0
- **Ham Arşiv:** `data/raw/common-voice-scripted-speech-27-0-turkis-b14760fe.tar.gz` (2.79 GB)
- **Açılmış Konum:** `data/cv_tr/cv-corpus-27.0-2026-09-11/tr/` (`src/dsp.py` içindeki `find_cv_root()` otomatik bulur)
- **Genel Özellikler:** Toplam 135.77 saat (130.22 saat validated), 1.840 konuşmacı, ortalama klip süresi 3.855 sn, MP3 (32 kHz veya 48 kHz).
- **Resmî Bölme Özelliği:** Konuşmacı-ayrık (speaker-disjoint) ve cümle başına tek klip içerir (bu yüzden validated kliplerin ~%53.6'sı resmi bölmelerdedir). Yaş/cinsiyet yanlılığı mevcuttur (60'lı yaşlarda 12 kişi %20, 80'li yaşlarda 2 kişi %9.7 klip okumuş; cinsiyet %42.1 erkek, %32.0 kadın, %25.9 belirtilmemiş) → test aşamasında demografik kırılım analizi yapılacaktır.
- **Metin Temizleme Sonuçları (`clean_text` ile ölçülen gerçek sayılar):**
  | Bölme | Toplam Klip | Temiz Kalan | Atılan (rakam/yabancı harf) | Kayıp Oranı |
  |---|---:|---:|---:|---:|
  | `train.tsv` | 41.343 | **41.317** | 26 | %0.06 |
  | `dev.tsv` | 11.591 | **11.566** | 25 | %0.22 |
  | `test.tsv` | 11.874 | **11.845** | 29 | %0.24 |

---

## 5. Mevcut Dosya Envanteri ve Mimari Özeti

~~~text
~/Projects/Signals and Systems/
├── .venv/                         # Python 3.15 + PyTorch 2.15.0 (CUDA 13.2)
├── Proje_Sinyaller_26.pdf         # KTÜ proje ve rapor yönergesi
├── PROJECT_STATE.md               # Bu devir belgesi
├── data/
│   ├── raw/                       # .tar.gz arşivi
│   ├── cv_tr/cv-corpus-27.0-2026-09-11/tr/   # Açılmış TSV ve clips/*.mp3
│   └── cache_16k/                 # TAMAMLANDI ✓ (7.9 GB, 64.719 wav + train/dev/test_clean.csv)
├── src/
│   ├── __init__.py                # Paket tanımı (boş)
│   ├── dsp.py                     # Sıfırdan DSP hattı (Polyphase FIR resampler: 312–445x hız ✓)
│   ├── text_utils.py              # Türkçe temizleme, 34 sınıf, encode/decode, CTC collapse
│   ├── model.py                   # CNNBiLSTMCTC (4.76M param), SpecAugment, normalize_log_mel
│   └── dataset.py                 # TurkishASRDataset + collate_batch
├── checkpoints/
│   ├── baseline/                  # TAMAMLANDI ✓ (Ep28 Dev CER 21.00%, Test CER 23.95%)
│   ├── win256/                    # TAMAMLANDI ✓ (Ep29 Dev CER 21.95%, Test CER 25.00%)
│   ├── win800/                    # TAMAMLANDI ✓ (Ep28 Dev CER 20.75%, Test CER 23.78%)
│   ├── mel40/                     # TAMAMLANDI ✓ (Ep27 Dev CER 20.89%, Test CER 23.79%)
│   ├── mel128/                    # TAMAMLANDI ✓ (Ep30 Dev CER 22.02%, Test CER 25.02%)
│   └── nopre/                     # TAMAMLANDI ✓ (Ep29 Dev CER 20.85%, Test CER 23.76%)
├── results/                       # Faz 4 & Faz 5 tüm CSV & JSON sonuçları (TAMAMLANDI ✓)
├── plots/                         # step1, 6 model eğrisi, Faz 4 (4 grafik), Faz 5 (3 grafik)
├── my_recordings/
│   ├── sentences.txt              # 20 standart Türkçe test cümlesi (HAZIR ✓)
│   └── README.md                  # Kayıt ve çalıştırma kılavuzu (HAZIR ✓)
├── obsidian-notlar/               # 00–05 Obsidian notları (GÜNCELLENDİ ✓)
├── test_dsp.py                    # Sıfırdan Log-Mel vs torchaudio doğrulama (GEÇTİ ✓, r=1.00000000)
├── test_overlift.py               # 16 kliplik Overfit sanity check (GEÇTİ ✓)
├── prepare_cache.py               # 16 kHz WAV önbelleği (GÜNCELLENDİ ve TAMAMLANDI ✓)
├── train.py                       # Tam eğitim betiği (bf16, OneCycleLR, SpecAugment, CLI ablasyon)
├── evaluate.py                    # Faz 4 test, demografi, AWGN SNR ve hata analizi (TAMAMLANDI ✓)
├── summarize_ablations.py         # Faz 5 birleşik 6 ablasyon özeti ve grafikleri (HAZIR ✓)
└── infer_my_recordings.py         # Faz 6 kendi ses kayıtları çıkarım betiği (HAZIR ✓)
~~~

*(Temizlik notu: `src/test_utils.py` diye yanlışlıkla oluşturulmuş boş bir dosya varsa silinebilir.)*

### Model Mimarisi (`src/model.py` — `CNNBiLSTMCTC`, 4.763.234 parametre)
- **Girdi:** `(B, 1, n_mels, T)` — padding'den **önce** klip bazlı Z-score normalize edilmiş, sonra sağdan `0.0` ile pad edilmiş Log-Mel.
- **2D CNN:**
  - `Conv2d(1 → 32, k=3, s=2, p=1) + BatchNorm2d + ReLU` → `(B, 32, F/2, T/2)`
  - `Conv2d(32 → 64, k=3, s=2, p=1) + BatchNorm2d + ReLU` → `(B, 64, F/4, T/4)`
  - Çıktı uzunluk formülü: `l1 = (L + 1) // 2; l2 = (l1 + 1) // 2` (`n_mels=80 → 20`, 40 ms adım = 25 adım/sn).
- **Reshape:** `(B, T_out, 64 * F_out)` (`n_mels=80` için `1280`).
- **BiLSTM:** 2 katmanlı, `hidden_size=256` (çift yönlü → `512`), `pack_padded_sequence` ile pad'ler maskelenir.
- **Sınıflandırıcı:** `Dropout(0.2) → Linear(512 → 34) → log_softmax → permute(1, 0, 2)` → `(T_out, B, 34)`.
- **Kayıp ve Çözücü:** `nn.CTCLoss(blank=0, zero_infinity=True)` + `greedy_decode`.

---

## 6. Tamamlanan ve Doğrulanan Test Sonuçları

### Adım 1 — Sıfırdan DSP Doğrulaması (`python test_dsp.py`) — GEÇTİ ✓
- Test klibi: `common_voice_tr_38066910.mp3` — *"Macide biraz hızlandı, fakat kalabalıkta onları kaybeder gibi oldu."*
- Ham: `(1, 178560) @ 32000 Hz` → Bizim pencerelemeli sinc ile: `(89280,) @ 16000 Hz` (5.58 sn).
- Çıktı şekli: Bizim `(80, 559)` vs `torchaudio` `(80, 559)` (`preemph=0.0`, `mel_scale="htk"`, `norm=None`, `top_db=80.0`).
- Boş Mel filtresi: **0**
- **Pearson r:** `0.99999988` (hedef `> 0.9999`)
- **MAE:** `0.000839 dB` (hedef `< 0.01 dB`), Maks. hata: `0.105541 dB`
- Grafik kaydedildi: `plots/step1_dogrulama.png`

### Adım 2 — 16 Klipte Overfit / Sanity Check (`python test_overlift.py`) — GEÇTİ ✓
- Cihaz: RTX 5080, Batch: `(16, 1, 80, 775)`, 300 epoch = **7.97 sn**.
- Eğri:
  - Epoch 1: `Loss 12.6929 | CER 105.52% | WER 101.33%`
  - Epoch 25–50 (CTC blank platosu): `Loss 3.0312 | CER 100.00%`
  - Epoch 100: `Loss 2.6497 | CER 95.46%`
  - Epoch 200: `Loss 0.8106 | CER 34.12%`
  - Epoch 250: `Loss 0.1321 | CER 0.79% | WER 5.33%`
  - **Epoch 300: `Loss 0.0273 | CER 0.00% | WER 0.00%`**
- 16 klibin tamamı (Türkçe harfleriyle birlikte) harfiyen doğru tahmin edildi.

### Adım 3 — Polyphase FIR Resampler + 16 kHz Önbellek (`prepare_cache.py`) — TAMAMLANDI ✓
- `src/dsp.py` `manual_resample`: tam sayı seyreltme ($M \in \{2, 3\}$) için `float64` önbellekli Yarım-Bant / $M$-Bant Polyphase FIR ayrıştırması eklendi (`M=2`: 65→33 etkin katsayı, **444.8×** hızlanma `90.2→0.20 ms`; `M=3`: 97→65 etkin katsayı, **312.5×** hızlanma `114.6→0.37 ms`; maks. fark `9.54e-7`).
- Güncellenmiş `test_dsp.py`: **Pearson r = `1.00000000`**, **MAE = `0.000839 dB`**, boş filtre **0**.
- `prepare_cache.py` (16 işçi + atomik yazım + bozuk WAV koruması) **28.6 saniyede** tamamlandı (`7.9 GB`):
  - `train_clean.csv`: **41.311 klip | 45.08 saat**
  - `dev_clean.csv`: **11.566 klip | 12.04 saat**
  - `test_clean.csv`: **11.842 klip | 14.48 saat** (Toplam **64.719 klip | 71.60 saat**)

### Adım 4 — Temel Model (`baseline`) Eğitimi ve Faz 4 Değerlendirmesi (`evaluate.py`) — TAMAMLANDI ✓
- **Eğitim (`baseline`, 30 epoch, 11.1 dk, 21.8 sn/epoch):** En iyi Epoch 28 → **Dev CER: `%21.00` | Dev WER: `%70.40`** (`Dev Loss` min Epoch 16: `0.8309`).
- **Temiz Test (`test_clean.csv`, 11.842 klip, 14.48 saat):**
  - **Test CER: `%23.95` | Test WER: `%75.15` | Tam Eşleşme: `%7.83`**
- **Demografik Kırılım (`results/baseline_demographics.csv`, `plots/demographic_cer_wer.png`):**
  - Cinsiyet: Erkek (`n=3.240`) `%23.51` CER / `%74.16` WER; Kadın (`n=740`) `%24.33` CER / `%76.76` WER; Belirtilmemiş (`n=7.862`) `%24.08` CER / `%75.37` WER.
  - Yaş: 10'lar `%28.32`, 20'ler `%24.39`, 30'lar `%22.76`, 40'lar `%23.38`, 50'ler `%16.25`, 60'lar `%18.23`, Bilinmiyor `%24.15` CER.
- **AWGN Gürültü Eğrisi (`results/baseline_snr.csv`, `plots/snr_vs_cer_wer.png`, `plots/awgn_spectrogram_comparison.png`):**
  - `∞ dB`: CER `%23.95` / WER `%75.15`
  - `20 dB`: CER `%40.28` / WER `%90.01`
  - `10 dB`: CER `%77.29` / WER `%98.66`
  - `5 dB`: CER `%96.43` / WER `%99.89`
  - `0 dB`: CER `%99.84` / WER `%100.00`
- **Hata & Fonem Analizi (`results/baseline_eval.json`, `plots/confusion_pairs.png`):**
  - `462.612` referans harf → Değiştirme (S): `64.945 (%58.6)`, Silme (D): `34.649 (%31.3)`, Ekleme (I): `11.193 (%10.1)`. Boşluk silme `7.311`, ekleme `2.944`.
  - En sık fonem karışıklıkları: `e↔i (3256)`, `a↔e (3184)`, `m↔n (2086)`, `l↔r (1460)`, `ı↔i (1246)`, `a↔o (1058)`, `t↔d (876)`, `u↔ü (463)`, `s↔ş (428)`, `k↔g (339)`.

### Adım 5 — Faz 5 Ablasyon Deneyleri (6/6 TAMAMLANDI ✓ — `results/ablation_summary.csv`)
| Deney | `win_length` | `n_fft` | `n_mels` | `preemph` | Boş Mel | Parametre | En İyi Ep | Dev CER | Dev WER | **Test CER** | **Test WER** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 400 (25 ms) | 512 | 80 | 0.97 | 0 | 4.76M | 28 | %21.00 | %70.40 | **%23.95** | **%75.14** |
| `win256` | 256 (16 ms) | 256 | 80 | 0.97 | **2** | 4.76M | 29 | %21.95 | %72.18 | **%25.00** | **%77.28** |
| `win800` | 800 (50 ms) | 1024 | 80 | 0.97 | 0 | 4.76M | 28 | **%20.75** | %70.02 | **%23.78** | **%75.15** |
| `mel40` | 400 (25 ms) | 512 | 40 | 0.97 | 0 | **3.45M** | 27 | %20.89 | **%69.84** | **%23.79** | **%74.98** |
| `mel128` | 400 (25 ms) | 512 | 128 | 0.97 | **1** | 6.34M | 30 | %22.02 | %72.28 | **%25.02** | **%77.15** |
| `nopre` | 400 (25 ms) | 512 | 80 | **0.00** | 0 | 4.76M | 29 | %20.85 | %70.28 | **%23.76** | **%74.97** |

- Üretilen grafikler: `plots/ablation_comparison.png`, `plots/ablation_curves.png`, `plots/ablation_spectrograms.png`.

### Adım 6 — Faz 6 Kendi Ses Kayıtları (2 Konuşmacı × 2 Ortam × 20 Cümle = 80 Klip — TAMAMLANDI ✓)
- `K1` (İbrahim, Fedora GNOME Ses Kaydedici, `44.1 kHz` FLAC): `my_recordings/k1_quiet/01..20.flac`, `my_recordings/k1_noisy/01..20.flac`.
- `K2` (Arkadaş, Windows Ses Kaydedici, `48 kHz` M4A): `my_recordings/k2_quiet/01..20.m4a`, `my_recordings/k2_noisy/01..20.m4a` *(ZIP arşivleri `my_recordings/_archives/` altında)*.
- **Akustik profiller & `baseline` 2×2 sonuçları (`results/my_recordings_results.csv`, `plots/my_recordings_comparison.png`, `plots/my_recordings_2x2_spectrograms.png`):**
  - `quiet / K2` (`48 kHz`, taban `-50.6 dBFS`, tahmini SNR `≈21.3 dB`): **CER `%17.77` | WER `%75.17`**
  - `quiet / K1` (`44.1 kHz`, taban `-53.0 dBFS`, tahmini SNR `≈24.6 dB`): **CER `%27.53` | WER `%83.89`**
  - `noisy / K1` (`44.1 kHz`, taban `-42.9 dBFS`, tahmini SNR `≈13.0 dB`): **CER `%56.36` | WER `%98.66`**
  - `noisy / K2` (`48 kHz`, taban `-32.9 dBFS`, tahmini SNR `≈7.4 dB`): **CER `%100.00` | WER `%100.00`** *(20/20 `<blank>` çöküşü; ilk 351 ms dijital sıfır kırpılınca `%98.69` → asıl neden ağır geniş bant gürültü)*.
- **6 Ablasyon Modelinin Gerçek Kayıtlardaki CER Değerleri (`results/my_recordings_ablation.csv`):**
  - `baseline`: quiet/K1 `%27.53`, noisy/K1 `%56.36`, quiet/K2 `%17.77`, noisy/K2 `%100.00`, quiet ort **`%22.65`**
  - `win256`: quiet/K1 `%31.18`, noisy/K1 `%61.06`, quiet/K2 `%21.17`, noisy/K2 `%98.95`, quiet ort `%26.18`
  - `win800`: quiet/K1 `%27.79`, noisy/K1 **`%51.92`**, quiet/K2 `%17.86`, noisy/K2 **`%95.47`**, quiet ort `%22.82`
  - `mel40`: quiet/K1 **`%25.35`**, noisy/K1 `%55.31`, quiet/K2 `%18.90`, noisy/K2 `%99.83`, quiet ort **`%22.13`**
  - `mel128`: quiet/K1 `%29.62`, noisy/K1 `%58.28`, quiet/K2 `%19.69`, noisy/K2 `%98.26`, quiet ort `%24.65`
  - `nopre`: quiet/K1 `%27.00`, noisy/K1 **`%51.31`**, quiet/K2 `%18.12`, noisy/K2 `%96.25`, quiet ort `%22.56`

---

## 7. Tam Şu An Kaldığımız Yer (HEMEN YAPILACAK İLK İŞLER)

**Tüm deneyler (Faz 1–6: DSP doğrulama, overfit, baseline, test/demografi/AWGN/fonem, 6'lı ablasyon, 80 gerçek kayıtlı 2×2 analiz) ve Obsidian notları %100 TAMAMLANDI ✓!** Kalan tek aşama:

1. **Faz 7 — KTÜ Raporu ve UML Diyagramları:**
   - `Proje_Sinyaller_26.pdf` şablonuna birebir uygun şekilde (Times New Roman 12 pt, 1 satır aralığı, maks. 10 sayfa + Kapak + İçindekiler + IEEE Referanslar) nihai raporu ve Use-Case + Component UML diyagramlarını hazırla.

---

## 8. Kalan Fazlar (Yol Haritası)

### Faz 4 — Nihai Test, Demografi, AWGN Gürültü ve Hata Analizi (`evaluate.py`)
`checkpoints/baseline/best.pt` üzerinde `data/cache_16k/test_clean.csv` (11.845 klip) kullanarak:
1. **Genel Test Skoru:** Test CER ve WER (Greedy; istenirse basit prefix Beam Search ile karşılaştırma).
2. **Demografik Kırılım Analizi (Özgünlük b):** `gender` (`male_masculine`, `female_feminine`, `unknown`) ve `age` grupları bazında ayrı ayrı CER/WER tablosu + grafik.
3. **Sentetik Gürültü — SNR vs CER/WER Eğrisi (Özgünlük b):**
   - Test seslerine 16 kHz zaman alanında yazılımsal **AWGN (Eklemeli Beyaz Gauss Gürültüsü)** ekle:
     $$\text{SNR}_{\text{dB}} = 10 \log_{10}\left(\frac{P_{\text{sinyal}}}{P_{\text{gürültü}}}\right) \in \{\infty,\; 20,\; 10,\; 5,\; 0\}\text{ dB}$$
   - Her SNR seviyesinde CER/WER ölç ve `plots/snr_vs_cer_wer.png` grafiğini üret + aynı klibin temiz vs 0 dB Log-Mel spektrogramını yan yana çiz.
4. **Hata Analizi Tablosu (Özgünlük d & e):** Gerçek vs tahmin örnekleri; en çok karışan harf çiftleri (`p/b`, `t/d`, `s/ş`, `k/g`, `ı/i`, `o/ö`, `u/ü`) ve ek/boşluk hatalarının analizi.

### Faz 5 — Sinyaller ve Sistemler Parametre Ablasyon Deneyleri (Özgünlük c)
**Kavramsal not (rapor için kritik!):** Gerçek frekans çözünürlüğünü `n_fft` değil **pencere uzunluğu (`win_length`)** belirler (25 ms → ~40 Hz; Hann ana lobu ~80 Hz). Sıfır ekleme (`n_fft > win_length`) yeni bilgi eklemez, sadece bin aralığını daraltır (ara değerleme). `n_fft = 1 << (win_length - 1).bit_length()` kuralı ile `win_length <= n_fft` şartı korunur.

`train.py` ile çalıştırılacak deney matrisi:
| Deney (`--run_name`) | `win_length` | `n_fft` | `n_mels` | `preemph` | Boş Mel Filtresi | Not |
|---|---:|---:|---:|---:|---:|---|
| `baseline` | 400 (25 ms) | 512 | 80 | 0.97 | 0 | Ana referans |
| `win256` | 256 (16 ms) | 256 | 80 | 0.97 | 2 | Yüksek zaman / düşük frekans çözünürlüğü (raporda 2 boş filtreyi belirt!) |
| `win800` | 800 (50 ms) | 1024 | 80 | 0.97 | 0 | Düşük zaman / yüksek frekans çözünürlüğü |
| `mel40` | 400 (25 ms) | 512 | 40 | 0.97 | 0 | Kaba frekans temsili |
| `mel128` | 400 (25 ms) | 512 | 128 | 0.97 | 1 | İnce frekans temsili (1 boş filtreyi belirt!) |
| `nopre` | 400 (25 ms) | 512 | 80 | 0.00 | 0 | Ön vurgulama etkisinin ölçümü |

Tüm ablasyonların Dev/Test CER & WER sonuçlarını tek bir karşılaştırma tablosu ve çubuk grafik (`plots/ablation_comparison.png`) hâline getir.

### Faz 6 — Kendi Ses Kayıtları ve Gerçek Ortam Deneyleri (Özgünlük a & b)
1. Türkçe'nin tüm karakteristik seslerini (`ç, ğ, ı, ö, ş, ü, â` ve sert/yumuşak ünsüzleri) içeren **15–20 standart test cümlesi** listesi hazırla (`my_recordings/sentences.txt`).
2. İbrahim kendi sesini (i) **sessiz oda** ve (ii) **arka plan gürültülü ortam** koşullarında `.wav` olarak kaydedecek; mümkünse 1–2 farklı konuşmacı (farklı cinsiyet/ses tonu) da eklenebilir.
3. `infer_my_recordings.py` yaz: `my_recordings/` içindeki kayıtları sıfırdan `src/dsp.py` ile işleyip `baseline` modeliyle çözsün, sessiz vs gürültülü ortam CER/WER karşılaştırması ve örnek spektrogramlar üretsin.

### Faz 7 — Rapor ve Sunum Hazırlığı
- `Proje_Sinyaller_26.pdf` yönergesindeki tüm başlıkları, tabloları, grafikleri (`plots/`), Use-Case ve Component diyagramlarını, literatür taramasını ve IEEE referanslarını eksiksiz hazırlayıp Times New Roman 12pt / maks. 10 sayfa kuralına uygun şekilde teslimata hazırla.
- `obsidian-notlar/` içindeki not 01, 02, 04'ün güncel kavramsal düzeltmeleri (gerçek frekans çözünürlüğü vs bin aralığı, konuşmacı-ayrık split açıklaması, `win_length` tabanlı ablasyon tablosu) içerdiğini kontrol et ve ilerleme kutucuklarını güncelle.
