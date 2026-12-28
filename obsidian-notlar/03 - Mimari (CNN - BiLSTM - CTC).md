---
tags: [derin-ogrenme, cnn, bilstm, ctc, asr]
---

# Model Mimarisi: CNN + BiLSTM + CTC

← [[00 - Ana Sayfa]] | Önceki: [[02 - Veri Seti (Common Voice 27.0 TR)]] | Sonraki: [[04 - Özgünlük Deneyleri ve Rapor Planı]]

## Veri Akışı ve Tensör Boyutları

~~~text
Girdi Log-Mel Spektrogramı : (B, 1, 80, T)          # B: batch, 80: Mel bandı, T: çerçeve (10 ms)
        │
        ▼  Conv2d(1 -> 32, k=3, s=2, p=1) + BN + ReLU
                           : (B, 32, 40, T/2)
        │
        ▼  Conv2d(32 -> 64, k=3, s=2, p=1) + BN + ReLU
                           : (B, 64, 20, T/4)       # 1 çıktı adımı ≈ 40 ms
        │
        ▼  Permute + Reshape (Frekans × Kanal birleştirme)
                           : (B, T/4, 1280)         # 64 × 20 = 1280 özellik
        │
        ▼  2 Katmanlı BiLSTM (hidden=256 × 2 yön)
                           : (B, T/4, 512)
        │
        ▼  Linear(512 -> 34) + LogSoftmax
                           : (T/4, B, 34)           # CTC Loss'un beklediği biçim
~~~

---

## Her Bileşenin Görevi

### 1. 2D CNN (Yerel Zaman–Frekans Özellik Çıkarıcı)
- Log-Mel spektrogramını tek kanallı bir görüntü gibi işler.
- Yerel formant eğimlerini, harmonik örüntüleri ve fonem geçişlerini çıkarır.
- İki adet `stride=2` katmanı zaman eksenini **4x** küçültür ($T' = \lceil \lceil T/2 \rceil / 2 \rceil$).
  - 10 ms'lik çerçeveler 40 ms'lik adımlara dönüşür (saniyede 25 adım).
  - Türkçe konuşma hızı ortalama 12–15 karakter/sn olduğundan $T' > L_{\text{hedef}}$ şartı güvenle korunur (CTC çökmez).

### 2. BiLSTM (Çift Yönlü Sıralı Bağlam)
- Bir harfin akustik telaffuzu kendisinden önceki ve sonraki harflerden etkilenir (*koartikülasyon*).
- İleri (`forward`) ve geri (`backward`) LSTM katmanları birleşerek her zaman adımında tüm cümle bağlamını görür.

### 3. CTC Loss (Connectionist Temporal Classification)
> [!info] CTC Neden Şart?
> Ses kaydında hangi milisaniyede hangi harfin başladığı/bittiği etiketli değildir (hizalama yok). CTC, tüm geçerli hizalamaların olasılıklarını dinamik programlama (Forward–Backward) ile toplayarak hizasız eğitim yapmamızı sağlar.

- **`<blank>` (indeks 0) tokeni:** Boşluk karakteri (`" "`) ile karıştırılmamalıdır! `<blank>`, *"bu zaman adımında yeni harf üretme / sessizlik / tekrar ayırıcı"* demektir.
- **Daraltma Kuralı ($\mathcal{B}$):** Ardışık aynı harfler tekilleştirilir, ardından `<blank>` (`_`) atılır:
  - `m m _ e r r _ h a b a` $\xrightarrow{\mathcal{B}}$ `merhaba`
  - Çift harf üretmek için araya `<blank>` gerekir: `a n _ n e` $\xrightarrow{\mathcal{B}}$ `anne`

### 4. Çözümleme (Decoding) ve Metrikler
- **Greedy Decoding:** Her zaman adımında en yüksek olasılıklı karakteri (`argmax`) seçip daraltma kuralını uygular (çok hızlı).
- **Beam Search Decoding (Opsiyonel geliştirme):** En olası $K$ aday yolu paralel tutar, özellikle benzer sesli kelimelerde WER'i düşürür.
- **Değerlendirme Metrikleri (Levenshtein / Edit Distance):**
  $$\text{CER} = \frac{S_c + D_c + I_c}{N_c}, \qquad \text{WER} = \frac{S_w + D_w + I_w}{N_w}$$
  *(S: ikame/substitution, D: silme/deletion, I: ekleme/insertion, N: referans uzunluğu)*

> [!tip] Overfit (Ezberleme) Kontrolü
> Tam eğitime başlamadan önce sadece **16 klip** üzerinde 200 epoch eğitim yapılır. Loss $\approx 0$ ve CER $\to \%0$ iniyorsa tüm matematik + mimari + CTC boru hattı hatasızdır.
