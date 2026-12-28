---
tags: [dsp, log-mel, stft, dft, matematik]
---

# Sinyaller ve Sistemler Matematiği (Ham Sesten Log-Mel'e)

← [[00 - Ana Sayfa]] | Sonraki: [[02 - Veri Seti (Common Voice 27.0 TR)]]

## Büyük Resim

MP3 (48 kHz) → Mono + DC + Normalizasyon → 16 kHz'e Yeniden Örnekleme → Ön Vurgulama → Çerçeveleme (25 ms / 10 ms) → Hann Penceresi → DFT → Güç → Mel Filtreleri → Log (dB) → **80 × T'lik "resim"**

> [!question] Neden ham sesi doğrudan sinir ağına vermiyoruz?
> - 1 saniyelik ses = **16.000 sayı**. Bu sayıların tek tek anlamı yok, hava basıncının anlık değerleri.
> - Aynı "a" harfini iki kişi söylediğinde **dalga şekilleri çok farklıdır**, ama **hangi frekanslarda enerji olduğu** (formantlar) benzerdir.
> - Yani konuşmanın bilgisi **frekansta** saklı. Log-Mel bu bilgiyi çıkarır: 1 saniye → 80 × 101 = **8.080 sayılık** bir resim. Bunu CNN bir fotoğraf gibi okur.

---

## 1. Mono, DC Giderme, Normalizasyon

- **Mono:** Stereo ise iki kanalın ortalaması alınır: $x = (L + R)/2$
- **DC giderme:** $x[n] \leftarrow x[n] - \bar{x}$. Ucuz mikrofonlar sinyali sıfırın biraz üstüne kaydırabilir (örneğin hep +0,02). Bu kayma spektrumda **0 Hz'de sahte enerji** olarak görünür.
- **Normalizasyon:** $x \leftarrow x / \max|x|$. Sessiz ve yüksek kayıtlar aynı ölçeğe gelir ([-1, 1]).

---

## 2. Yeniden Örnekleme (48 kHz → 16 kHz)

> [!info] Nyquist Kuralı
> $f_s$ örnekleme hızıyla en fazla $f_s/2$ frekansı temsil edebilirsin.
> 16 kHz → en yüksek 8 kHz. Konuşmanın neredeyse tüm bilgisi 8 kHz'in altında (telefon zaten 3,4 kHz'e kadar iletir).

**Neden "her 3 örnekten birini al" yanlış?**
48 kHz'lik seste 10 kHz'lik bir bileşen (örneğin "s" sesinin tıslaması) olsun. Doğrudan seyreltirsen 16 kHz'lik sistem bunu temsil edemez ve **katlanır (aliasing)**: 16 − 10 = **6 kHz'de sahte bir ton** olarak görünür. Yanlış bir ses uydurmuş olursun.

**Çözüm:** Önce 8 kHz'in üstünü kesen bir **alçak geçiren filtre** uygula, sonra seyrelt.
- İdeal alçak geçiren filtrenin dürtü yanıtı **sinc** fonksiyonudur: $\text{sinc}(x) = \sin(\pi x)/(\pi x)$
- Sinc sonsuz uzunluktadır. Pencereyle kesilir, bu yüzden adı **pencerelemeli sinc**.
- Sinyaller dersindeki karşılığı: zamanda konvolüsyon = frekansta çarpma.

---

## 3. Ön Vurgulama (Pre-emphasis) — `TODO 1`

$$y[n] = x[n] - 0.97 \cdot x[n-1]$$

**Sezgi:** "Şu anki örnekten bir öncekini (neredeyse tamamen) çıkar."
- **Yavaş değişen sinyal** (alçak frekans): ardışık örnekler birbirine yakındır, çıkarınca neredeyse sıfır kalır.
  Örnek: [0.80, 0.81] → 0.81 − 0.97·0.80 = **0.034** (bastırıldı)
- **Hızlı değişen sinyal** (yüksek frekans): ardışık örnekler zıt işaretlidir, çıkarınca büyür.
  Örnek: [+0.5, −0.5] → −0.5 − 0.97·0.5 = **−0.985** (yaklaşık 2 katına çıktı)

**Frekans yanıtı:** $|H(e^{j\omega})| = |1 - 0.97e^{-j\omega}|$

| Frekans | Kazanç | dB |
|---|---|---|
| 0 Hz | 0,03 | −30 dB |
| 8 kHz (ω = π) | 1,97 | +5,9 dB |

**Neden gerekli?** İnsan sesinin spektrumu yükseldikçe oktav başına yaklaşık 6 dB düşer (ses tellerinin doğası). "s, ş, f, t" gibi ünsüzlerin bilgisi yüksek frekansta ve zayıf kalır. Ön vurgulama onları öne çıkarır.

> [!note] Ders bağlantısı
> Bu bir **FIR, doğrusal ve zamanla değişmeyen (LTI)** filtre. Z-dönüşümü $H(z) = 1 - 0.97z^{-1}$, sıfırı $z = 0.97$'de (birim çembere çok yakın, 0 Hz'i neredeyse siler).

~~~python
# TODO 1
y = torch.cat([x[:1], x[1:] - self.preemph * x[:-1]])
~~~

---

## 4. Çerçeveleme (Framing)

Konuşma sürekli değişir, ama **20–30 ms içinde yaklaşık sabit** kalır (ağız o kadar hızlı şekil değiştiremez). Bu yüzden sinyali kısa parçalara böleriz, **film kareleri** gibi.

| Parametre | Örnek | Süre |
|---|---|---|
| `win_length` | 400 | 25 ms |
| `hop_length` | 160 | 10 ms |
| Örtüşme | 240 | %60 |

- Kenarlara `win_length // 2` kadar yansıtmalı dolgu (reflect padding) eklenir ki ilk ve son kare de ortalansın.
- **Kare sayısı:** $T = 1 + \lfloor N / \text{hop} \rfloor$ → 1 s = 16.000 örnek → **101 kare**
- **Örtüşme neden var?** Bir sonraki adımdaki Hann penceresi karenin kenarlarını bastırıyor. Örtüşme olmasa kenarlardaki sesler kaybolurdu.

---

## 5. Hann Penceresi — `TODO 2`

$$w[n] = 0.5\left(1 - \cos\frac{2\pi n}{L}\right), \quad n = 0, \dots, L-1$$

**Sorun: Spektral sızıntı.** DFT, verdiğin karenin **sonsuza kadar tekrar ettiğini** varsayar. Kareyi rastgele bir yerden kestiğinde sonu ile başı uymaz ve birleşim yerinde bir **uçurum** oluşur. Ani sıçramalar çok sayıda yüksek frekans içerir, bu yüzden spektrumda gerçekte olmayan enerji belirir.

**Çözüm:** Kareyi kenarlarda 0'a inen, ortada 1 olan bir çanla çarp. Uçurum kalmaz.

| Pencere | Ana lob genişliği | En yüksek yan lob |
|---|---|---|
| Dikdörtgen (hiç pencere yok) | ~2 bin | −13 dB |
| **Hann** | ~4 bin | **−31 dB** |

**Bedel:** Ana lob genişler, yani birbirine çok yakın iki frekansı ayırmak zorlaşır. Sızıntıdan kurtulmak için bu bedeli ödemeye değer.

~~~python
# TODO 2  (n = 0..L-1)
n = torch.arange(L, dtype=torch.float32)
window = 0.5 * (1 - torch.cos(2 * torch.pi * n / L))
~~~

---

## 6. DFT (Euler ile) — `TODO 3`

$$X[k] = \sum_{n=0}^{N-1} x[n]\, e^{-j 2\pi k n / N}$$

Euler: $e^{-j\theta} = \cos\theta - j\sin\theta$, yani

$$\text{Re}\{X[k]\} = \sum x[n]\cos\left(\tfrac{2\pi kn}{N}\right), \quad \text{Im}\{X[k]\} = -\sum x[n]\sin\left(\tfrac{2\pi kn}{N}\right)$$

**Sezgi: "Çarp ve topla" = benzerlik testi.**
- Sinyali $k$. frekanstaki bir **test dalgasıyla** çarpıp toplarsın.
- Sinyalde o frekans **varsa** çarpımlar hep aynı işarette olur ve toplam **büyür**.
- **Yoksa** artılar ve eksiler birbirini götürür, toplam yaklaşık **0** olur.

**Neden hem cos hem sin?** Sinyalin fazını bilmiyoruz. Saf bir sin dalgasını cos ile test edersen sonuç **0** çıkar: frekans var ama "yok" dersin. İkisini birlikte kullanınca faz ne olursa olsun yakalarsın:

$$P[k] = \text{Re}^2 + \text{Im}^2 \quad \text{(güç, fazdan bağımsız)}$$

**Sayısal örnek:** 1000 Hz'lik bir sinüs, $f_s$ = 16 kHz, N = 512 → bin aralığı 16000/512 = 31,25 Hz → tepe **k = 1000 / 31,25 = 32**'de çıkar.

**Matris olarak:** `frames (T×512) @ cos_basis (512×257)` → (T×257). Yalnızca k = 0…256 hesaplanır, çünkü gerçek sinyalde spektrumun üst yarısı alt yarının aynasıdır (N/2 + 1 = 257).

> [!warning] Bin aralığı ≠ çözünürlük
> - 400 örneklik kare 512'ye sıfırla doldurulur (`n_fft = 512`). Bin aralığı **31,25 Hz** olur.
> - Ama **gerçek frekans çözünürlüğü pencere süresiyle** belirlenir: 1 / 0,025 s = **40 Hz**. Hann ana lobu ile yaklaşık **80 Hz**.
> - Sıfır doldurma **yeni bilgi eklemez**, sadece spektrumu daha sık örnekler (ara değer üretir).
> - Çözünürlüğü artırmak için **pencereyi uzatmak** gerekir. Bu da zaman çözünürlüğünü düşürür. Bu ödünleşim (belirsizlik ilkesi) parametre deneylerinin konusu.

~~~python
# TODO 3
real  = frames @ self.cos_basis
imag  = -(frames @ self.sin_basis)
power = real**2 + imag**2
~~~

---

## 7. Mel Filtre Bankası — `TODO 4a / 4b`

$$m = 2595 \log_{10}\left(1 + \frac{f}{700}\right), \qquad f = 700\left(10^{m/2595} - 1\right)$$

**Sezgi:** Kulak, alçak frekanslarda küçük farkları duyar, yüksek frekanslarda duymaz.

| Fark | Hz farkı | Mel farkı |
|---|---|---|
| 200 → 400 Hz | 200 | ~**226 mel** |
| 6200 → 6400 Hz | 200 | ~**32 mel** |

Aynı 200 Hz'lik fark, alçak bölgede yaklaşık **7 kat daha "duyulur"**. 1 kHz'in altında mel yaklaşık doğrusaldır, üstünde logaritmik (1000 Hz = 1000 mel, 8000 Hz = 2840 mel).

**Filtre bankasının kurulması:**
1. 0 ile 2840 mel arasına **eşit aralıklı 82 nokta** koy (80 filtre + 2 uç). Her adım yaklaşık 35 mel.
2. Noktaları Hz'e geri çevir. Alçak bölgede **sık** (yaklaşık 22 Hz arayla), yüksek bölgede **seyrek** (yaklaşık 266 Hz arayla) olurlar.
3. Ardışık her üç nokta (sol, merkez, sağ) bir **üçgen filtre** tanımlar.
4. `power (T×257) @ fb (257×80)` → **(T×80)**. Her filtre, kendi bölgesindeki bin güçlerinin ağırlıklı toplamıdır.

> [!warning] Boş filtre
> Filtre aralığı bin aralığından (31,25 Hz) küçük kalırsa bazı filtrelerin içine hiçbir bin düşmez ve o satır hep 0 olur.
> - 512 / 80 → 0 boş filtre ✅
> - 512 / 128 → 1 boş
> - 256 / 80 → 2 boş
> - 256 / 128 → 14 boş ❌

~~~python
# TODO 4a / 4b
def hz_to_mel(f): return 2595.0 * torch.log10(1.0 + f / 700.0)
def mel_to_hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
~~~

---

## 8. Logaritma (Desibel) — `TODO 5`

$$\text{dB} = 10 \log_{10}\big(\max(E,\ 10^{-10})\big)$$

**Neden?**
1. **Kulak logaritmik duyar.** Enerjiyi 10 katına çıkarmak "biraz daha yüksek" gelir, 10 kat yüksek gelmez.
2. **Dinamik aralığı sıkıştırır.** Güç değerleri 0,000001 ile 1000 arasında değişir. Logaritmada bu −60 ile +30 dB arası olur (1000 → +30 dB, 0,001 → −30 dB). Sinir ağı küçük sayıları artık görebilir.
3. **Çarpımı toplama çevirir:** $\log(cE) = \log c + \log E$. Mikrofon kazancı (c) spektrogramı yalnızca **sabit bir miktar kaydırır**. Bunu normalizasyon veya CNN kolayca telafi eder.

- `1e-10` alt sınırı log(0) = −∞ olmasın diye var.
- `top_db = 80`: en yüksek değerin 80 dB altındaki her şey kırpılır (gürültü tabanı).

~~~python
# TODO 5
log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
~~~

---

## Sonuç

1 saniyelik ses → **80 (mel) × 101 (kare)** boyutunda bir resim. Dikey eksen frekans, yatay eksen zaman, renk enerji (dB).

## Parametreler ve Etkileri (Deneyler İçin)

| Parametre | Küçük | Büyük |
|---|---|---|
| `win_length` | İyi zaman, kötü frekans çözünürlüğü | İyi frekans, kötü zaman çözünürlüğü (hızlı ünsüzler bulanıklaşır) |
| `n_mels` | Kaba spektrum, daha az bilgi | Daha fazla detay, boş filtre riski |
| `hop_length` | Daha çok kare, yavaş eğitim | Daha az kare, CTC uzunluğu yetmeyebilir |
| `preemph` | 0 → yüksek frekanslar zayıf kalır | 0,97 standart |

## TODO Haritası

| TODO | Adım | Durum |
|---|---|---|
| 0 | Polyphase Yarım-Bant / $M$-Bant Pencerelemeli Sinc Resampling (`312×–445×` hızlanma) | [x] |
| 1 | Ön vurgulama (`preemph=0.97`) | [x] |
| 2 | Hann penceresi (periyodik form) | [x] |
| 3 | Euler DFT + güç spektrumu (`frames @ cos_basis / sin_basis`) | [x] |
| 4a/4b | HTK Hz ↔ Mel üçgen filtre bankası | [x] |
| 5 | dB dönüşümü (`top_db=80`) + klip bazlı Z-score | [x] |

Doğrulama sonucu (`python test_dsp.py`): **Pearson r = `1.00000000`** (hedef `> 0.9999`), **MAE = `0.000839 dB`** (hedef `< 0.01 dB`), boş Mel filtresi = **0** ✓