---
tags: [veri-seti, common-voice, turkce, asr]
---

# Veri Seti Analizi: Common Voice Scripted Speech 27.0 (Türkçe)

← [[00 - Ana Sayfa]] | Önceki: [[01 - Sinyaller ve Sistemler Matematiği (Log-Mel)]] | Sonraki: [[03 - Mimari (CNN - BiLSTM - CTC)]]

## Temel Künye (Rapor 1.1.2 İçin Hazır)

| Özellik | Değer |
|---|---|
| **Sürüm / Tarih** | `cv-corpus-27.0-2026-09-11` (Yayın: 17 Eylül 2026) |
| **Dataset ID** | `cmu5wkah500c2o10719lem8m8` |
| **Lisans** | CC0-1.0 (Kamuya açık; konuşmacı kimliği tespiti ve yeniden paylaşım yasak) |
| **Toplam Süre** | 135.77 saat (130.22 saat doğrulanmış / *validated*) |
| **Klip / Konuşmacı** | 126.794 toplam klip (121.612 doğrulanmış) — **1.840 konuşmacı** |
| **Ortalama Klip Süresi** | **3.855 saniye** (CTC eğitimi için ideal uzunluk) |
| **Format / Boyut** | MP3 / 2.79 GB (`.tar.gz`) |

### Resmi Model Bölünmeleri (Splits — Konuşmacı-Ayrık / Speaker-Disjoint)

Resmî bölmeler **konuşmacı-ayrık** (aynı konuşmacı yalnızca tek bir bölmede bulunur) ve cümle başına tek klip içerecek şekilde oluşturulmuştur; bu nedenle doğrulanmış kliplerin ~%53.6'sı resmi bölmelerde yer alır.

| Bölüm | Ham Klip | Temiz + Süre Filtreli (`0.4–12 sn`) | Doğrulanmış Süre | Kullanım Amacı |
|---|---:|---:|---:|---|
| `train.tsv` | 41.343 | **41.311** | **45.08 saat** | Model eğitimi |
| `dev.tsv` | 11.591 | **11.566** | **12.04 saat** | Doğrulama ve DSP ablasyon seçimi |
| `test.tsv` | 11.874 | **11.842** | **14.48 saat** | Nihai test, AWGN gürültü ve demografik kırılım |
| **Toplam** | **64.808** | **64.719** | **71.60 saat** | 16 kHz mono WAV önbelleği (`7.9 GB`) |

---

## Kritik Teknik ve Akademik Notlar

> [!warning] 1. Türkçe Küçük Harf ve `â, î, û` Kuralı
> - Python'da standart `"İ".lower()` ifadesi `'i\u0307'` (birleştirici nokta) üretir ve karakter sözlüğünü bozar! Önce `replace("İ", "i").replace("I", "ı").lower()` yapılmalıdır.
> - Datasheet, Arapça/Farsça kökenli kelimelerdeki **`â, î, û`** karakterlerinin `a, ı, u`'ya çevrilmemesini önerir (anlam ve tonlama değişir).
> - **Karakter Sözlüğümüz (34 Sınıf):** `0: <blank>` + 29 resmi Türkçe harf + `â, î, û` + boşluk (`" "`).

> [!note] 2. Veri Setinde Konuşmacı Yanlılığı (Speaker Bias)
> Demografik tablolara göre:
> - **Cinsiyet:** %42.1 erkek (460 konuşmacı), %32.0 kadın (102 konuşmacı), %25.9 belirtilmemiş.
> - **Yaş yanlılığı:** 60'lı yaşlarda sadece **12 konuşmacı 25.334 klip (%20)**, 80'li yaşlarda ise sadece **2 konuşmacı 12.300 klip (%9.7)** okumuştur.
> - **Karar:** Bu yanlılığı en aza indirmek için ham `validated.tsv` yerine konuşmacı dengesi gözetilmiş resmi `train.tsv / dev.tsv / test.tsv` bölünmeleri kullanılacaktır. Ayrıca test aşamasında cinsiyet/yaş kırılımlı CER analizi rapora eklenecektir.

---

## Rapor `1.1.2` Aday Veri Setleri Karşılaştırma Tablosu

| Veri Seti | Dil | Süre | Değerlendirme ve Seçim Nedeni |
|---|---|---|---|
| **Common Voice 27.0 (TR)** | Türkçe | 135.77 sa | **Seçildi (Ana Veri Seti):** Geniş konuşmacı çeşitliliği, hazır train/dev/test, CC0 lisansı, 3.85 sn ortalama süre. |
| **Google FLEURS (`tr_tr`)** | Türkçe | ~10–12 sa | **Opsiyonel Dış Test:** Sıfırdan eğitim için küçük, ancak farklı kayıt ortamında genelleme testi için uygun. |
| **MediaSpeech (TR)** | Türkçe | ~10 sa | **Elendi:** Haber spikeri ağırlıklı (tek alan) ve sıfırdan eğitim için süre yetersiz. |
| **Özgün Kendi Kayıtlarımız** | Türkçe | 15–20 cümle × farklı ortam/konuşmacı | **Seçildi (Özgün Test):** Sessiz/gürültülü ortam, farklı konuşmacı ve SNR deneyleri için oluşturulacak. |
