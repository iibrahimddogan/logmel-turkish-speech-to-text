---
tags: [fedora, rtx5080, kurulum, komutlar]
---

# Ortam ve Komutlar (Fedora + RTX 5080)

← [[00 - Ana Sayfa]] | Önceki: [[04 - Özgünlük Deneyleri ve Rapor Planı]]

## Donanım ve Yazılım Yığını

- **İşletim Sistemi:** Fedora Linux
- **GPU:** NVIDIA GeForce RTX 5080 (16 GB VRAM, Blackwell `sm_120`, Driver 620.73.04)
- **PyTorch:** `2.15.0+cu132` (CUDA 13.2)
- **Kütüphaneler:** `torch`, `torchaudio` (sadece doğrulama), `soundfile`, `jiwer`, `pandas`, `matplotlib`, `datacollective`

---

## Proje Klasör Yapısı

~~~text
~/Projects/Signals and Systems/
├── .venv/                   # Python 3.15 sanal ortamı
├── obsidian-notlar/         # Bu Obsidian Vault klasörü
├── data/
│   ├── raw/                 # İndirilen common-voice-27.0 .tar.gz arşivi
│   └── cv_tr/               # Açılmış TSV ve clips/*.mp3 dosyaları
├── src/
│   ├── dsp.py               # Sıfırdan matematiksel Log-Mel (TODO 1–5)
│   ├── text_utils.py        # Türkçe temizleme + 34 sınıflı karakter sözlüğü
│   └── model.py             # CNN-BiLSTM-CTC + Greedy/Beam çözücü
├── checkpoints/             # Kaydedilen en iyi model ağırlıkları (.pt)
├── plots/                   # Rapor için üretilen yüksek DPI grafikler
├── my_recordings/           # Kendi kaydettiğin .wav test sesleri
├── test_dsp.py              # Log-Mel matematik doğrulama betiği
└── train.py                 # Tam eğitim betiği
~~~

---

## Sık Kullanılan Terminal Komutları

### Sanal Ortamı Aktif Etme
~~~bash
cd ~/Projects/"Signals and Systems"
source .venv/bin/activate
~~~

### Veri Setini Açma (Tek Seferlik)
~~~bash
mkdir -p data/raw data/cv_tr src checkpoints plots my_recordings
tar -xzf data/raw/*.tar.gz -C data/cv_tr
~~~

### GPU Sağlamlık Testi
~~~bash
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0))"
~~~

### Sıfırdan Log-Mel Doğrulama Testi
~~~bash
python test_dsp.py
~~~
