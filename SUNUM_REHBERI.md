# Sunum Rehberi: Log-Mel Tabanlı Ses Analizi ve CNN-BiLSTM-CTC ile Metne Dönüştürme

**Öğrenci:** İbrahim Doğan (`443576`)
**Ders:** KTÜ Bilgisayar Mühendisliği — Sinyaller ve Sistemler Dönem Projesi
**Rapor:** `sinyalsistemrapor443576.pdf`

---

## Bu Dosyayı Nasıl Kullanmalısın? (Hiçbir Şey Bilmiyorsan 3 Adım)

Bu rehber **"projeyle ilgili hiçbir şey bilmiyorum"** diyen biri için sıfırdan yazıldı. Her kavramı önce günlük hayattan bir benzetmeyle, sonra küçük bir sayısal örnekle, en son da **"hoca sorarsa 1 cümleyle ne diyeceksin?"** şeklinde anlattım.

Sunumdan önce sırayla şöyle çalış:

1. **1. Okuma (15 dakika):** Sadece **Bölüm 1, 2 ve 3**'ü oku. Projenin ne yaptığını ve sesin nasıl "fotoğrafa" çevrildiğini kafanda oturt.
2. **2. Okuma (20 dakika):** **Bölüm 4, 5 ve 6**'yı oku. Yapay zekanın o fotoğrafı nasıl yazıya çevirdiğini ve deney sonuçlarımızın *"neden böyle çıktığını"* gör.
3. **3. Prova (15 dakika):** **Bölüm 8**'deki 11 slaytlık konuşma metnini sesli oku, **Bölüm 7**'deki canlı demo komutlarını bir kez terminalde dene, **Bölüm 9**'daki 20 soruya göz at. Sunuma girmeden 15 dakika önce sadece **Bölüm 10**'daki tek sayfalık kopya kağıdına bak.

---

## İçindekiler

- [Bölüm 1: 2 Dakikalık Büyük Resim ("Bu Proje Tek Cümlede Ne Yapıyor?")](#bölüm-1-2-dakikalık-büyük-resim)
- [Bölüm 2: Sıfırdan Ses ve Sinyal Temelleri ("Bilgisayar Sesi Nasıl Görür?")](#bölüm-2-sıfırdan-ses-ve-sinyal-temelleri)
- [Bölüm 3: Projenin Kalbi — Sıfırdan Log-Mel Spektrogramı (`src/dsp.py`, 8 Adım)](#bölüm-3-projenin-kalbi--sıfırdan-log-mel-spektrogramı)
- [Bölüm 4: Yapay Zeka Mimarisi — CNN + BiLSTM + CTC (`src/model.py`)](#bölüm-4-yapay-zeka-mimarisi--cnn--bilstm--ctc)
- [Bölüm 5: Veri Seti ve Başarı Ölçütleri (CER, WER, SNR — Sayısal Hesaplı)](#bölüm-5-veri-seti-ve-başarı-ölçütleri)
- [Bölüm 6: Tüm Deney Sonuçları ve "Neden Böyle Oldu?" Analizi](#bölüm-6-tüm-deney-sonuçları-ve-neden-böyle-oldu-analizi)
- [Bölüm 7: Proje Dosyaları Haritası ve Canlı Demo Rehberi](#bölüm-7-proje-dosyaları-haritası-ve-canlı-demo-rehberi)
- [Bölüm 8: Slayt Slayt Hazır Sunum Planı ve Doğal Konuşma Metni (11 Slayt)](#bölüm-8-slayt-slayt-hazır-sunum-planı-ve-doğal-konuşma-metni)
- [Bölüm 9: Hoca Soru-Cevap Kalkanı (En Muhtemel 20 Zor Soru ve Net Cevapları)](#bölüm-9-hoca-soru-cevap-kalkanı-20-zor-soru)
- [Bölüm 10: Sunumdan 15 Dakika Önce Bakılacak Tek Sayfalık Kopya Kağıdı](#bölüm-10-sunumdan-15-dakika-önce-bakılacak-tek-sayfalık-kopya-kağıdı)

---

## Bölüm 1: 2 Dakikalık Büyük Resim

**Tek cümleyle proje:** Türkçe konuşulan bir ses kaydını alıp, önce **kendi yazdığımız matematiksel formüllerle** bir "ses fotoğrafına" (Log-Mel spektrogramı) çeviriyoruz; sonra bu fotoğrafı bir yapay zeka modeline (CNN-BiLSTM-CTC) okutup **Türkçe metne** dönüştürüyoruz.

Bunu bir insan gibi düşünürsen akış çok basit:

```text
  [1] MİKROFON / SES DOSYASI
      Örn: 4 saniyelik "sinyaller ve sistemler dersinde ses işleme çalışıyoruz"
      (64.000 adet sayı listesi)
               │
               ▼
  [2] SIFIRDAN SİNYAL İŞLEME (src/dsp.py)  ◄── Hoca'nın en çok baktığı yer!
      Sesi temizle, 16 kHz'e indir, parçalara böl, frekanslarını bul,
      insan kulağına uygun "ısı haritası / ses fotoğrafı" çıkar.
      Çıktı: 80 × 400 boyutunda Log-Mel Spektrogramı
               │
               ▼
  [3] YAPAY ZEKA GÖZLERİ: 2D CNN (src/model.py)
      Fotoğrafa bakıp küçük desenleri yakalar (ünlü çizgileri, patlamalı ünsüzler).
      Fotoğrafı 4 kat küçültür → 100 zaman adımı (her adım 40 milisaniye).
               │
               ▼
  [4] YAPAY ZEKA HAFIZASI: BiLSTM (src/model.py)
      Cümleyi hem baştan sona hem sondan başa okur.
      Tek bir anı değil, önceki ve sonraki seslerle birlikte bağlamı anlar.
               │
               ▼
  [5] HARF TEMİZLEYİCİ: CTC (src/text_utils.py)
      Tekrar eden harfleri birleştirir, <blank> işaretlerini siler.
               │
               ▼
  [6] ÇIKTI: TÜRKÇE METİN
      "sinyaller ve sistenler dersinde sesişleme çalışıyoruz"
```

### Hocanın 1 Numaralı Altın Kuralı (Bunu Mutlaka Vurgula!)

Bu proje bir Yapay Zeka dersi projesi değil, **Sinyaller ve Sistemler** dersi projesi. Bu yüzden hoca şunu istiyor:

- **YASAK olanlar (eğitimde ve tahmin/inference sırasında):** Hazır ses işleme kütüphaneleri kullanmak **yasak** (`librosa`, `scipy.signal`, `torchaudio` yok). Biz işi bir adım öteye götürüp `torch.fft` (hazır Fourier fonksiyonu) bile kullanmadık!
- **SIFIRDAN yazdığımız kısım (`src/dsp.py`):** Mono yapma, DC giderme, normalizasyon, Pencerelemeli Sinc yeniden örnekleme, Ön vurgulama, Çerçeveleme, Hann penceresi, Euler DFT (kosinüs ve sinüs matris çarpımı), Güç spektrumu, HTK Mel üçgen filtre bankası ve Desibel (log10) dönüşümü.
- **SERBEST olanlar:** Diskten MP3/FLAC/M4A dosyasını ham sayı olarak okumak (`soundfile` / yedek `ffmpeg`), derin öğrenme katmanları (`PyTorch`: `Conv2d`, `LSTM`, `CTCLoss`) ve hata oranı ölçümü (`jiwer`: CER/WER).
- **Peki `torchaudio` nerede kullanıldı?** Sadece `test_dsp.py` dosyasında bir **"hesap makinesi kontrolü"** olarak! Kendi yazdığımız matematiğin doğru olduğunu ispatlamak için aynı ses dosyasını hem bizim koddan hem `torchaudio`'dan geçirdik. İkisi neredeyse atom düzeyinde aynı çıktı: **Pearson korelasyonu `r = 1.00000000`**, ortalama mutlak hata **`MAE = 0.000839 dB`**.

> **Hoca sorarsa 1 cümle:** "Eğitim ve test hattında hiçbir hazır DSP kütüphanesi, hatta `torch.fft` bile kullanmadık; `torchaudio`'yu yalnızca `test_dsp.py`'de kendi matematiğimizin doğruluğunu kanıtlamak için referans olarak kullandık ve `r = 1.00000000` elde ettik."

---

## Bölüm 2: Sıfırdan Ses ve Sinyal Temelleri

### 2.1. Ses Bilgisayara Nasıl Girer?

Ses dediğimiz şey havadaki **basınç dalgalanmalarıdır**. Biri konuştuğunda ses telleri titrer, hava moleküllerini iter-çeker. Mikrofon bu titreşimi elektrik voltajına, bilgisayar da bunu **`-1` ile `+1` arasında bir sayı listesine** çevirir.

Saniyede kaç tane sayı kaydettiğimize **örnekleme frekansı (sample rate)** denir. Bunu bir video kameranın FPS'i (saniyedeki kare sayısı) gibi düşün:

| Kaynak | Örnekleme Frekansı | Anlamı |
|---|---|---|
| Common Voice MP3 | `32.000 Hz` veya `48.000 Hz` | Saniyede 32.000 veya 48.000 sayı |
| Benim Fedora kayıtlarım (K1, FLAC) | `44.100 Hz` | CD kalitesi, saniyede 44.100 sayı |
| Arkadaşımın Windows kayıtları (K2, M4A) | `48.000 Hz` | Video/stüdyo kalitesi, saniyede 48.000 sayı |
| **Bizim projedeki ortak standart** | **`16.000 Hz`** | Saniyede 16.000 sayı |

### 2.2. Neden `16.000 Hz` Seçtik? (Nyquist Teoremi)

Bir insanın kulağı `20 Hz` ile `20.000 Hz` arasını duyar ama **konuşmanın anlaşılması için gereken her şey `0 – 8.000 Hz` arasındadır**:
- Kalın sesler ve ünlüler (`a, e, i, o, u`) genelde `100 Hz – 3.000 Hz` arasındadır.
- Keskin, ıslıklı ünsüzler (`s, ş, f, ç`) `4.000 Hz – 8.000 Hz` arasındadır.

**Nyquist Teoremi** basitçe şunu der: *"En yüksek `F` frekanslı bir dalgayı hatasız yakalamak için saniyede en az `2 × F` kez fotoğraf çekmelisin."*

- Bizim için en yüksek önemli frekans: `8.000 Hz`
- Minimum örnekleme frekansı: `2 × 8.000 = 16.000 Hz`

Daha yüksek tutarsak (`48.000 Hz`), konuşma tanımaya neredeyse hiç ek fayda sağlamadan dosya boyutunu ve işlem yükünü **3 kat** büyütmüş oluruz.

> **Örnek:** 4 saniyelik bir ses klibi `16.000 Hz`'de tam olarak `4 × 16.000 = 64.000` adet ondalıklı sayıdan oluşan tek boyutlu bir dizidir.

---

## Bölüm 3: Projenin Kalbi — Sıfırdan Log-Mel Spektrogramı

Bu bölümün tamamı [`src/dsp.py`](file:///home/ibrahim/Projects/Signals%20and%20Systems/src/dsp.py) dosyasındadır. Bir ses dosyası girdiğinde sırasıyla **8 adımdan** geçer.

### Adım 1 — Ham Ses Okuma (`load_audio_raw`)

- **Günlük benzetme:** Sıkıştırılmış bir ZIP paketini açıp içindeki defteri masaya koymak. Defterde yazanlara dokunmuyoruz.
- **Ne yapıyor:** `soundfile` (MP3/M4A okuyamazsa yedek `ffmpeg`) sadece dosyadaki sıkıştırmayı çözüp ham `float32` sayı dizisini ve örnekleme hızını (`orig_sr`) döndürür. Yeniden örnekleme veya filtreleme **yaptırmıyoruz**.
- **Hoca sorarsa 1 cümle:** "`soundfile` ve yedek `ffmpeg` sadece diskteki sıkıştırılmış dosyayı ham sayı dizisine açar, hiçbir sinyal işleme yapmaz."

---

### Adım 2 — Mono, DC Giderme ve Tepe Normalizasyonu (`manual_to_mono_and_normalize`)

- **Günlük benzetme:** Stereo bir şarkıyı tek hoparlörden dinlemek, sonra tartının darasını alıp herkesi aynı ses yüksekliğine getirmek.
- **Ne yapıyor (3 küçük işlem):**
  1. **Mono yapma:** Stereo (sol + sağ 2 kanal) ise ortalamasını alır, tek kanala indirir.
  2. **DC giderme (`x = x - x.mean()`):** Bazı ucuz mikrofonlar ses dalgasını `0` ekseni yerine biraz yukarıya (örneğin `+0.5` civarına) kaydırır. Bu kayma Fourier analizinde `0 Hz`'de sahte bir dev tepe yaratır. Ortalamayı çıkararak dalgayı tam `0`'ın etrafına oturtuyoruz.
  3. **Tepe normalizasyonu (`x = x / max(|x|)`):** Biri fısıldamış (`±0.05`), biri bağırmış (`±0.95`) olabilir. En büyük mutlak değere bölerek tüm kayıtları `[-1, +1]` aralığına getiriyoruz.

> **Örnek (4 sayılık el hesabı):**
> Mikrofondan gelen ham dizi: `[0.5, 0.9, 0.7, 0.3]`
> 1. Ortalama (DC kayma): `(0.5 + 0.9 + 0.7 + 0.3) / 4 = 0.6`
> 2. DC giderme (`x - 0.6`): `[-0.1, +0.3, +0.1, -0.3]`
> 3. Tepe değer (`max(|x|)`): `0.3`
> 4. Tepe normalizasyonu (`x / 0.3`): **`[-0.33, +1.00, +0.33, -1.00]`**

> **Hoca sorarsa 1 cümle:** "DC giderme `0 Hz`'deki sahte mikrofon kaymasını temizler, tepe normalizasyonu ise fısıltı ve yüksek sesli kayıtları aynı `[-1, +1]` ölçeğine taşır."

---

### Adım 3 — Pencerelemeli Sinc ile `16 kHz`'e İndirme (`manual_resample`) + Polyphase FIR Hızlandırma

- **Günlük benzetme (Aliasing nedir?):** Filmlerde hızlı dönen araba tekerleğine baktığında tekerlek bazen **yavaşlamış veya tersine dönüyor** gibi görünür. Neden? Çünkü kamera saniyede yeterince kare (FPS) çekemiyordur! İşte buna **aliasing (frekans katlanması)** denir.
- **Seste ne olur?** `32.000 Hz`'lik bir sesi doğrudan "her 2 sayıdan 1'ini silerek" `16.000 Hz`'e indirirsen, `8.000 – 16.000 Hz` arasındaki yüksek frekanslı gürültüler kaybolmaz; **aynalanıp `0 – 8.000 Hz` içine sahte cızırtı olarak geri döner.**
- **Çözüm (Windowed-Sinc Alçak Geçiren Filtre):** Önce `8.000 Hz`'in üstünü temizleyen bir **alçak geçiren filtre** (`sinc` fonksiyonu × `Hann` penceresi) uyguluyoruz, sonra yeni hızda (`16.000 Hz`) örnekliyoruz.
- **Bizim Yaptığımız Akıllı Hızlandırma (Polyphase FIR):**
  - Common Voice kliplerinin hepsi `32 kHz` (`M = 2` kat küçülme) veya `48 kHz` (`M = 3` kat küçülme).
  - Tam sayı oranlarda `sinc(k / M)` fonksiyonu matematiksel olarak `k = ±M, ±2M, ...` noktalarında **tam `0`** olur! Sıfırla çarpmak boşuna zaman kaybıdır.
  - Filtre katsayılarını **bir kez `float64` hassasiyetinde** hesaplayıp önbelleğe aldık ve sıfır olan katsayıları atladık:
    - **`M = 2` (`32 → 16 kHz`):** 65 katsayıdan **33 etkin katsayı** kaldı → **444.8× hızlanma** (`90.20 ms → 0.20 ms`)
    - **`M = 3` (`48 → 16 kHz`):** 97 katsayıdan **65 etkin katsayı** kaldı → **312.5× hızlanma** (`114.61 ms → 0.37 ms`)
  - **Büyük kazanç:** `64.719` klibin (`71.60 saat`) tamamını `prepare_cache.py` ile sadece **28.6 saniyede** `16 kHz` önbelleğe aldık (`7.9 GB`).
  - Benim `44.1 kHz` FLAC kayıtlarım gibi tam sayı olmayan oranlarda kod otomatik olarak genel Pencerelemeli Sinc yolunu kullanır.

> **Hoca sorarsa 1 cümle:** "Aliasing'i önlemek için doğrudan örnek atlamak yerine Hann pencerelemeli Sinc alçak geçiren filtresi yazdık; tam sayı oranlarda (`M=2, 3`) sıfır geçişlerini atlayan çok-fazlı (polyphase) FIR yapısıyla işlemi 312–445 kat hızlandırdık."

---

### Adım 4 — Ön Vurgulama / Pre-emphasis (`y[n] = x[n] - 0.97 * x[n - 1]`)

- **Günlük benzetme:** Müzik çalarda bas sesler çok güçlü, tiz sesler çok kısıktır. Ekolayzırdan biraz "tiz (treble)" açmak gibidir.
- **Neden yapılır?** İnsan konuşmasında ünlüler (`a, e, o`) düşük frekanslı ve çok güçlüdür; ünsüzler (`s, ş, f, t, ç`) yüksek frekanslı ve çok zayıftır. Bir örnekten bir önceki örneğin `%97`'sini çıkarınca yavaş değişen (bas) kısımlar bastırılır, hızlı değişen (tiz) kısımlar öne çıkar.
- **Bizim deney sürprizimiz:** Literatürde hep `α = 0.97` önerilir ama biz bunu kapatıp (`nopre`, `α = 0.0`) denediğimizde **daha iyi sonuç aldık!** Çünkü MP3 sıkıştırma tıslaması ve oda gürültüsü de yüksek frekanstadır; ön vurgulama bazen konuşmayla birlikte gürültüyü de büyütür.

> **Örnek (4 sayılık el hesabı, `α = 0.97`):**
> - **Yavaş değişen bas sinyal (ünlü gibi):** `x = [1, 1, 1, 1]`
>   `y = [1, 1 - 0.97, 1 - 0.97, 1 - 0.97] = [1.00, 0.03, 0.03, 0.03]` → **Bastırıldı!**
> - **Hızlı değişen tiz sinyal (ünsüz gibi):** `x = [1, -1, 1, -1]`
>   `y = [1, -1 - 0.97, 1 - (-0.97), -1 - 0.97] = [1.00, -1.97, +1.97, -1.97]` → **Neredeyse 2 kat güçlendi!**

> **Hoca sorarsa 1 cümle:** "Pre-emphasis basit bir yüksek geçiren filtredir, zayıf ünsüzleri güçlendirir; ancak ablasyonumuzda `α=0` (`nopre`) MP3 ve oda tıslamasını büyütmediği için daha iyi test ve gürültü skoru verdi."

---

### Adım 5 — Çerçeveleme / Framing (`win_length = 400`, `hop_length = 160`)

- **Günlük benzetme:** 4 saniyelik bir cümlede 40 tane farklı harf vardır. Hepsinin tek seferde fotoğrafını çekersen bütün harfler birbirine karışıp bulanık bir çorba olur. Bunun yerine sesi küçük, üst üste binen dilimlere bölüyoruz — sanki bir filmi kare kare incelemek gibi.
- **Projedeki sayılar (`16.000 Hz`'de):**
  - **Pencere uzunluğu (`win_length = 400` örnek):** `400 / 16.000 = 0.025 sn = 25 ms`. İnsan ağzı 25 milisaniyede çok değişmez, yani ses o dilimde "sabit (quasi-stationary)" kabul edilir.
  - **Kayma adımı (`hop_length = 160` örnek):** `160 / 16.000 = 0.010 sn = 10 ms`. Her seferinde 10 ms ileri kayıyoruz.
  - **Örtüşme (Overlap):** `25 ms - 10 ms = 15 ms` (`%60` örtüşme). Böylece tam sınırda kalan bir harf asla kesilip kaybolmaz.
  - **Yansıtmalı dolgu (reflect padding):** Başa ve sona `win_length // 2 = 200` örnek ayna görüntüsü eklenir ki klibin ilk ve son milisaniyesi de ortalanmış pencereye girsin.

> **Örnek:** 4.00 saniyelik bir klip (`64.000` örnek), 10 ms adımlarla bölündüğünde yaklaşık **`T = 401` çerçeve** üretir. Matris boyutu: `(401, 400)`.

---

### Adım 6 — Hann Penceresi ve Zero-Padding (`400 → 512`)

- **Günlük benzetme (Spektral sızıntı nedir?):** Bir ses dalgasını makasla küt diye kesersen başı ve sonu bıçak gibi dik iner. Fourier analizi o dik kenarı "gerçek sesin içinde çok tiz bir ses varmış" sanıp sahte frekanslar uydurur. Buna **spektral sızıntı (spectral leakage)** denir.
- **Hann Penceresi:** `w[n] = 0.5 * (1 - cos(2πn / L))`. Çan şeklinde bir eğridir: kenarlarda **`0`**, tam ortada **`1`**. Her çerçeveyi bununla çarpınca kenarlar yumuşakça sıfıra iner, sahte frekanslar yok olur.
- **Zero-Padding (`400 → 512`):** Pencereden sonra her çerçevenin sonuna `112` tane sıfır ekleyip uzunluğu `n_fft = 512` (2'nin kuvveti) yapıyoruz.

> **HOCANIN EN SEVDİĞİ TUZAK (DİKKAT!):**
> *"Frekans çözünürlüğünü `n_fft` mi belirler, `win_length` mi?"*
> **CEVAP:** Gerçek frekans çözünürlüğünü **`win_length`** belirler! (`25 ms → ~40 Hz`, Hann ana lobuyla `~80 Hz`.)
> `n_fft`'yi büyütmek (sona sıfır eklemek) sinyale **yeni bilgi eklemez**; sadece frekans eksenindeki noktaların arasını sıklaştırır (`16.000 / 512 = 31.25 Hz` aralık, yani pürüzsüz ara değerleme / interpolation).
> - Kısa pencere (`win256`, 16 ms): Zamanı net görür ama frekansı bulanık görür.
> - Uzun pencere (`win800`, 50 ms): Frekansı (özellikle ünlüleri) çok net görür ama hızlı ünsüz geçişlerinde zamanı bulanık görür.

---

### Adım 7 — Euler DFT ve Güç Spektrumu (`torch.fft` bile YOK!)

- **Günlük benzetme:** Elinde bir meyve suyu karışımı (smoothie) var; Fourier dönüşümü sana bunun içinde **"%40 muz, %35 çilek, %25 portakal"** olduğunu söyler. Sesi saf sinüs ve kosinüs dalgalarına ayırır.
- **Formül (Euler özdeşliği):**
  ```text
  e^(-j * 2*pi*k*n / N) = cos(2*pi*k*n / N) - j * sin(2*pi*k*n / N)
  ```
- **Kodda nasıl yazdık? (`src/dsp.py`):**
  ```python
  real  = frames @ self.cos_basis      # (T, 257)
  imag  = -(frames @ self.sin_basis)   # (T, 257)
  power = real.pow(2) + imag.pow(2)    # (T, 257)
  ```
- **Neden `512` değil de `257` frekans kutusu (bin) var?** Çünkü gerçek (reel) ses sinyallerinde negatif frekanslar pozitiflerin ayna görüntüsüdür; sadece `n_fft // 2 + 1 = 257` tanesi (`0 Hz` ile `8.000 Hz` arası) yeterlidir.
- **Neden `Re² + Im²`?** Faz bilgisini atıp her frekansın saf **enerjisini (gücünü)** elde etmek için.

> **Hoca sorarsa 1 cümle:** "`torch.fft` bile kullanmadan Euler formülüyle `cos_basis` ve `sin_basis` matrisleri oluşturup doğrudan matris çarpımıyla DFT ve güç spektrumu (`Re² + Im²`) hesapladık."

---

### Adım 8 — HTK Mel Üçgen Filtre Bankası, Desibel, Z-Score ve `torchaudio` İspatı

1. **İnsan kulağı lineer değildir (Mel ölçeği):**
   - `200 Hz` ile `400 Hz` arasındaki fark kulağa **1 tam oktav (büyük fark)** gibi gelir.
   - `7.000 Hz` ile `7.200 Hz` arasındaki fark kulağa **neredeyse aynı ses** gibi gelir.
   - Bu yüzden **HTK Mel formülü** kullanırız: `m = 2595 * log10(1 + f / 700)`.
   - `257` DFT kutusunun üstüne **80 tane üçgen filtre** koyarız: düşük frekanslarda **dar ve sık** (ünlü formantlarını ayırt etmek için), yüksek frekanslarda **geniş** üçgenler. Boyut: `(T, 257) @ (257, 80) → (T, 80)`.

2. **Boş Mel Filtresi nedir? (Raporumuzdaki `Şekil 3` üst-orta!):**
   - `win256` ayarında `n_fft = 256` olduğu için iki DFT kutusu arası `16.000 / 256 = 62.5 Hz` olur. Düşük frekanstaki Mel üçgenleri o kadar dardır ki bazen **içine tek bir DFT kutusu bile düşmez** → o filtrenin satırı tamamen `0` olur!
   - `win256`'da **2 boş Mel filtresi** çıktı (rapordaki `Şekil 3` üst-ortada en altta görünen **iki siyah yatay çizgi**!), `mel128`'de **1 boş Mel filtresi** çıktı. İkisinde de test hatası yaklaşık 1 puan kötüleşti.

3. **Desibel (`10 * log10`) ve `top_db = 80`:**
   - İnsan kulağı ses şiddetini de logaritmik algılar (10 kat enerji = 10 dB).
   - `log_mel = 10 * log10(max(mel, 1e-10))`. Buradaki `1e-10` sayısı `log(0) = -sonsuz` çökmesini önlemek içindir.
   - `top_db = 80`: En yüksek tepenin 80 dB altındaki duyulmaz sessizlik gürültüsünü kesip sabitler.

4. **Z-Score Normalizasyonu (`normalize_log_mel`) — PADDING'DEN ÖNCE!**
   - Her spektrogramı `(spec - mean) / (std + 1e-6)` ile ortalaması `0`, standart sapması `1` olacak şekilde ölçekliyoruz ki yapay zeka kolay öğrensin.
   - **Kritik detay:** Bunu batch içinde sağa sıfır (padding) eklemeden **önce** yapıyoruz; yoksa sıfırlar klibin ortalamasını bozar!

5. **Doğrulama İspatı (`test_dsp.py`, `plots/step1_dogrulama.png`):**
   - Test klibi: `common_voice_tr_38066910.mp3` (*"Macide biraz hızlandı, fakat kalabalıkta onları kaybeder gibi oldu."*)
   - Bizim çıktı boyutu: `(80, 559)` vs `torchaudio`: `(80, 559)`
   - Boş Mel filtresi: **`0`**
   - **Pearson korelasyonu:** **`r = 1.00000000`** *(hedef > 0.9999)*
   - **Ortalama mutlak hata (MAE):** **`0.000839 dB`** *(hedef < 0.01 dB)*

---

## Bölüm 4: Yapay Zeka Mimarisi — CNN + BiLSTM + CTC

Şimdi elimizde 4 saniyelik bir sesin **`(1, 80, 400)`** boyutunda siyah-beyaz bir fotoğrafı (Log-Mel spektrogramı) var: `80` satır (frekans), `400` sütun (zaman, her sütun 10 ms).

Bu fotoğrafı [`src/model.py`](file:///home/ibrahim/Projects/Signals%20and%20Systems/src/model.py) içindeki **`CNNBiLSTMCTC`** modeline (`4.763.234` parametre) veriyoruz:

```text
  Girdi Spektrogram : (Batch, 1, 80, 400)     [1 kanal, 80 Mel, 400 x 10 ms]
          │
          ▼  Conv2d(1 → 32, k=3, s=2, p=1) + BatchNorm2d + ReLU
  1. CNN Çıktısı    : (Batch, 32, 40, 200)    [2 kat küçüldü]
          │
          ▼  Conv2d(32 → 64, k=3, s=2, p=1) + BatchNorm2d + ReLU
  2. CNN Çıktısı    : (Batch, 64, 20, 100)    [toplam 4 kat küçüldü → 1 adım = 40 ms]
          │
          ▼  Permute + Reshape (64 × 20 = 1280)
  Dizi Haline Getir : (Batch, 100, 1280)      [100 zaman adımı, her adımda 1280 özellik]
          │
          ▼  2 Katmanlı BiLSTM (ileri 256 + geri 256 = 512)
  BiLSTM Çıktısı    : (Batch, 100, 512)       [geçmiş + gelecek bağlamlı]
          │
          ▼  Dropout(0.2) → Linear(512 → 34) → LogSoftmax
  Harf Olasılıkları : (100, Batch, 34)        [CTCLoss'un beklediği (T, B, C) sırası]
```

### 4.1. 2D CNN (Gözler — Yerel Desen Avcısı)
- Spektrograma **tıpkı bir fotoğraf gibi** bakar.
- Yatay koyu/parlak şeritler **ünlüleri** (formantları), dikey ani patlamalar **sert ünsüzleri** (`p, t, k`) gösterir.
- İki adet `stride=2` konvolüsyon hem frekansı (`80 → 20`) hem zamanı (`400 → 100`) **4 kat küçültür**. Artık her zaman adımı `40 ms` (saniyede 25 adım).

### 4.2. BiLSTM (Hafıza — Geçmişe ve Geleceğe Bakan Okuyucu)
- Tek bir `40 ms`'lik ana bakarak harf tahmin etmek zordur (örneğin `t` ile `d` veya `a` ile `e`).
- **Tek yönlü LSTM** sadece geçmişe bakar. **BiLSTM (Çift Yönlü LSTM)** ise cümleyi aynı anda **hem baştan sona (`256` nöron) hem sondan başa (`256` nöron)** okuyup sonuçları birleştirir (`512` özellik).
- `pack_padded_sequence`: Batch'teki kısa kliplerin sonuna eklediğimiz sıfırların (padding) geriye doğru okuyan LSTM'i şaşırtmaması için gerçek uzunluğu bildiririz.

### 4.3. Linear + 34 Sınıflı Türkçe Alfabe (`src/text_utils.py`)
Her `40 ms`'lik adım için model şu **34 sınıfın** olasılığını üretir:
- **`0`**: `<blank>` *(CTC'nin özel "burada harf yok / ayırıcı" işareti)*
- **`1..32`**: `"abcçdefgğhıijklmnoöprsştuüvyzâîû"` *(29 Türkçe harf + Common Voice'un önerdiği `â, î, û`)*
- **`33`**: `" "` *(kelime boşluğu)*

> **Türkçe'ye özel yakaladığımız bug:** Python'un standart `"İ".lower()` komutu bozuk 2 karakterli `'i\u0307'` üretir, `"I".lower()` ise Türkçe `'ı'` yerine İngilizce `'i'` yapar! Biz önce `text.replace("İ", "i").replace("I", "ı").lower()` uygulayan `tr_lower` yazdık. Kesme işaretlerini sildik (`Almanya'nın → almanyanın`), rakam veya `q, w, x` içeren cümleleri eledik.

### 4.4. CTC (Connectionist Temporal Classification) — Hizalamasız Öğrenme

Eski sistemlerde eğitim için *"0.12–0.18 sn arası 's', 0.18–0.26 sn arası 'e'"* diye elle etiket gerekirdi. **CTC sayesinde buna hiç gerek yok!** Modele sadece ses ve cümle metni verilir; `nn.CTCLoss` tüm olası hizalamaların toplam olasılığını maksimize eder.

**Çözme kuralı (`ctc_greedy_collapse`) iki satırdır:**
1. Ardışık aynı harfleri teke indir.
2. `<blank>` (`-` olarak gösterelim) işaretlerini sil.

> **Örnek A (`"selam"`):**
> Modelin 13 adımda tahmini: `[s, s, -, e, e, e, -, l, -, a, a, m, m]`
> 1. Ardışık tekrarları teke indir: `[s, -, e, -, l, -, a, m]`
> 2. `<blank>` sil: **`"selam"`**

> **Örnek B (`<blank>` NEDEN DAHİYANE? Çift harfli `"anne"` kelimesi!):**
> - `<blank>` olmasaydı: `[a, n, n, e]` daraltınca **`"ane"`** olurdu, `"anne"` asla yazılamazdı!
> - `<blank>` sayesinde: `[a, n, -, n, e]` → arada `-` olduğu için iki `n` birleşmez, `-` silinince **`"anne"`** çıkar!
> - **Unutma:** `<blank>` (ID `0`) ile kelime arası boşluk `" "` (ID `33`) **tamamen farklı iki şeydir!**

### 4.5. Eğitim Nasıl Yapıldı? (`train.py`, `test_overlift.py`)
- **Önce Sanity Check (`test_overlift.py`):** *"Modelin kodu doğru mu, gerçekten öğrenebiliyor mu?"* diye sadece **16 klip** üzerinde **300 epoch** (`7.97 sn`!) çalıştırdık.
  - Epoch 1: `Loss 12.69 | CER %105.52`
  - Epoch 25–50 (**meşhur CTC blank platosu**): `Loss 3.03 | CER %100.00` (model önce her şeye blank der, sonra birden çözülür!)
  - Epoch 200: `Loss 0.81 | CER %34.12`
  - **Epoch 300: `Loss 0.0273 | CER %0.00 | WER %0.00`** — 16 klibin tamamını harfiyen ezberledi → kod hatasız!
- **SpecAugment:** Sadece eğitim sırasında spektrogramın rastgele 2 yatay frekans bandını ve 2 dikey zaman bandını siyahla boyuyoruz (`0.0`). Model piksel ezberlemek yerine bağlamdan çıkarmayı öğreniyor.
- **Donanım & Süre:** `RTX 5080 (16 GB)` üzerinde `AdamW`, `OneCycleLR` ve `bfloat16` kullandık (`CTCLoss` sayısal kararlılık için hep `float32` hesaplandı). `41.311` kliplik **30 epoch** `baseline` eğitimi sadece **11.1 dakika** sürdü (epoch başına ~21.8 sn)!

---

## Bölüm 5: Veri Seti ve Başarı Ölçütleri

### 5.1. Neden Mozilla Common Voice 27.0 Türkçe Seçtik?
Türkçe için 3 hazır veri setini inceledik:
- **Google FLEURS (`tr_tr`)** ve **MediaSpeech TR:** Yaklaşık **10 saat** oldukları için sıfırdan eğitilen bir sinir ağı için çok küçük kalıyorlardı.
- **Mozilla Common Voice 27.0 Türkçe (`CC0-1.0`):** Toplam **135.77 saat**, **1.840 konuşmacı**, ortalama klip süresi `3.85 sn`. Sıfırdan eğitim için yeterince büyük ve açık lisanslı olduğu için bunu seçtik.

**Neden rastgele bölmedik? (Konuşmacı-Ayrık Bölme / Speaker-Disjoint Split):**
Veri setinde bazı gönüllüler çok fazla kayıt okumuş (örneğin 60'lı yaşlardan 12 kişi kliplerin %20'sini, 80'li yaşlardan 2 kişi %9.7'sini okumuş). Rastgele bölseydik aynı kişinin sesi hem eğitimde hem testte olurdu; model konuşma tanımak yerine **kişinin sesini ezberlerdi (veri sızıntısı / data leakage)**. Bu yüzden Mozilla'nın resmi `train / dev / test` bölmelerini kullandık.

| Veri Seti / Bölme | Ham Klip | Temiz Klip | Toplam Süre | Kullanım Amacı |
|---|---:|---:|---:|---|
| Common Voice 27.0 (`train`) | 41.343 | **41.311** | **45.08 saat** | Model eğitimi (0.4–12 sn filtresi) |
| Common Voice 27.0 (`dev`) | 11.591 | **11.566** | **12.04 saat** | Doğrulama & en iyi epoch seçimi |
| Common Voice 27.0 (`test`) | 11.874 | **11.842** | **14.48 saat** | Nihai test, AWGN gürültü & demografi |
| **Kendi Ses Kayıtlarımız** | 80 | **80** | **5.80 dk** | 2 konuşmacı × 2 ortam (sessiz/gürültülü) |

*(Toplam Common Voice önbelleği: `64.719` klip / `71.60` saat / `7.9 GB`.)*

### 5.2. Başarı Ölçütleri: CER ve WER (Gerçek Cümleyle El Hesabı!)

Modelin yaptığı hataları **Levenshtein (düzenleme) mesafesi** ile sayıyoruz:
- **S (Substitution / Değiştirme):** Yanlış harf/kelime yazdı (`e` yerine `i`).
- **D (Deletion / Silme):** Olması gereken harfi/kelimeyi yuttu.
- **I (Insertion / Ekleme):** Olmayan bir harf/kelime uydurdu.

```text
CER = (S + D + I) / N_karakter     (Karakter Hata Oranı — 0% mükemmel)
WER = (S + D + I) / N_kelime       (Kelime Hata Oranı — 0% mükemmel)
```

> **GERÇEK ÖRNEK (Arkadaşım K2, Sessiz Ortam, Cümle #01):**
> - **Gerçek:** `"sinyaller ve sistemler dersinde ses işleme çalışıyoruz"` *(54 karakter, 7 kelime)*
> - **Tahmin:** `"sinyaller ve sistenler dersinde sesişleme çalışıyoruz"`
> - **Harf bazında (CER):** Sadece **2 küçük hata** var (`m → n` değiştirme + `ses işleme` arasındaki 1 boşluk silme).
>   `CER = 2 / 54 = %3.7` *(neredeyse mükemmel!)*
> - **Kelime bazında (WER):** `"sistemler"`, `"ses"` ve `"işleme"` olmak üzere **3 kelime** bozuldu!
>   `WER = 3 / 7 = %42.9`!

İşte **"CER %23.95 iken WER neden %75.15?"** sorusunun cevabı budur! Türkçe **sondan eklemeli** bir dil olduğu için kelimeler uzundur (`sevilmemektedir` gibi). Bir kelimede tek bir harf veya boşluk hatası yapılınca `WER` o kelimenin tamamını `%100 yanlış` sayar. Ayrıca modelimizde **harici bir Türkçe dil modeli / sözlük (Language Model)** yok; tamamen duyduğu sesten doğrudan harf üretiyor.

### 5.3. Gürültü Ölçüsü: SNR (`dB`) Nedir?

**SNR (Signal-to-Noise Ratio / Sinyal-Gürültü Oranı)**, konuşma enerjisinin arka plan gürültüsü enerjisine oranıdır:

```text
SNR_dB = 10 * log10(P_sinyal / P_gurultu)
```

| SNR Seviyesi | Anlamı (Sinyal / Gürültü Güç Oranı) | Günlük Hayat Karşılığı |
|---|---|---|
| **∞ dB** | Gürültü yok | Sessiz stüdyo / temiz kayıt |
| **20 dB** | Sinyal, gürültüden **100 kat** güçlü | Sessiz oda, hafif klima/bilgisayar fanı |
| **10 dB** | Sinyal, gürültüden **10 kat** güçlü | Hafif kalabalık kafe / açık pencere |
| **5 dB** | Sinyal, gürültüden **3.16 kat** güçlü | Gürültülü sokak / yüksek arka plan sesi |
| **0 dB** | Sinyal ve gürültü **eşit (1:1)** | Konuşmak kadar gürültü olan çok ağır ortam |

---

## Bölüm 6: Tüm Deney Sonuçları ve "Neden Böyle Oldu?" Analizi

### 6.1. Deney 1 — 6'lı DSP Parametre Ablasyonu (`Tablo 2`)

*"Sinyaller ve Sistemler parametreleri (`win_length`, `n_mels`, `preemph`) gerçekten sonucu etkiliyor mu?"* sorusuna cevap vermek için **6 ayrı modeli** sıfırdan 30'ar epoch eğittik (`results/ablation_summary.csv`):

| Deney | `win_length` | `n_fft` | `n_mels` | `preemph` | Boş Mel | Parametre | En İyi Ep | Dev CER | **Test CER** | **Test WER** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` | 400 (25 ms) | 512 | 80 | 0.97 | 0 | 4.76M | 28 | %21.00 | **%23.95** | %75.14 |
| `win256` | 256 (16 ms) | 256 | 80 | 0.97 | **2** | 4.76M | 29 | %21.95 | **%25.00** | %77.28 |
| `win800` | 800 (50 ms) | 1024 | 80 | 0.97 | 0 | 4.76M | 28 | **%20.75** | **%23.78** | %75.15 |
| `mel40` | 400 (25 ms) | 512 | 40 | 0.97 | 0 | **3.45M** | 27 | %20.89 | **%23.79** | %74.98 |
| `mel128` | 400 (25 ms) | 512 | 128 | 0.97 | **1** | 6.34M | 30 | %22.02 | **%25.02** | %77.15 |
| `nopre` | 400 (25 ms) | 512 | 80 | **0.00** | 0 | 4.76M | 29 | %20.85 | **%23.76** | **%74.97** |

**Grafikte ne gösteriyoruz?**
- `plots/ablation_spectrograms.png` (rapordaki `Şekil 3`): Aynı cümlenin 6 farklı ayardaki spektrogramı.
- `plots/ablation_comparison.png` & `plots/ablation_curves.png`: Çubuk grafik ve eğitim eğrileri.

**Her satırın "Neden?" hikayesi:**
1. **`win256` (%25.00 — en kötülerden):** Pencere 16 ms'ye inince frekans çözünürlüğü düştü ve `n_fft=256` (`62.5 Hz` bin aralığı) nedeniyle alt bantta **2 boş Mel filtresi** oluştu (`Şekil 3` üst-ortadaki iki siyah çizgi). Bu iki bant sıfır kaldığı için model ~1 puan kaybetti.
2. **`mel128` (%25.02 — en kötü):** `n_mels=128` yapılınca hem **1 boş Mel filtresi** oluştu hem de LSTM giriş katmanı büyüdü (`4.76M → 6.34M` parametre, **%33 daha ağır**). Daha fazla parametre veriye aşırı uyum (overfitting) eğilimi gösterdi ve test hatasını ~1 puan artırdı.
3. **`win800` (%23.78, en iyi Dev CER %20.75):** 50 ms'lik uzun pencere frekans çözünürlüğünü 2 katına çıkardı; ünlü seslerin harmonik çizgileri (`Şekil 3` sağ-üst) çok daha keskin göründü.
4. **`mel40` (%23.79, en hafif model 3.45M):** Parametre sayısını **%28 küçülttüğü** halde `baseline`'dan bile iyi (`%23.79` vs `%23.95`) sonuç verdi → gömülü/mobil cihazlar için en verimli ayar!
5. **`nopre` (%23.76 — en iyi Test CER & WER):** Ön vurgulama kapatıldığında (`α = 0.0`) MP3 sıkıştırmasının yüksek frekanslı tıslaması büyütülmediği için en iyi genel test sonucunu verdi.

---

### 6.2. Deney 2 — AWGN Sentetik Gürültü Testi (`Şekil 4`)

`test_clean.csv` (11.842 klip) seslerine yazılımsal olarak Beyaz Gauss Gürültüsü (AWGN) ekleyip `baseline` modelini ölçtük (`plots/snr_vs_cer_wer.png`, `plots/awgn_spectrogram_comparison.png`):

| SNR Seviyesi | Test CER | Test WER | Yorum |
|---|---:|---:|---|
| **Temiz (∞ dB)** | **%23.95** | %75.15 | Normal performans |
| **20 dB** | **%40.28** | %90.01 | Hafif gürültüde bile **+16.3 puan** kayıp |
| **10 dB** | **%77.29** | %98.66 | Sert kırılma — konuşma büyük ölçüde kayboluyor |
| **5 dB** | **%96.43** | %99.89 | Neredeyse tamamen çökme |
| **0 dB** | **%99.84** | %100.00 | Model çoğunlukla boş (`<blank>`) üretiyor |

**Neden bu kadar hızlı düştü?** Çünkü model sadece **temiz** Common Voice kayıtlarıyla eğitildi; eğitimde hiç gürültü ekleme (Noise Augmentation) yapmadık. Bu da bize gerçek hayattaki gürültülü kayıtların (`noisy/K2`) neden çöktüğünü önceden tahmin etme imkanı verdi!

---

### 6.3. Deney 3 — Demografi ve Harf Hata Analizi (`Tablo 4`)

- **Cinsiyet kırılımı (`plots/demographic_cer_wer.png`):**
  - Erkek (`n=3.240`): **%23.51** CER | Kadın (`n=740`): **%24.33** CER | Belirtilmemiş (`n=7.862`): **%24.08** CER.
  - Fark sadece `~0.8` puan → model cinsiyet açısından dengeli.
- **Yaş kırılımı:**
  - En iyi: **50'li yaşlar (%16.25)** ve **60'lı yaşlar (%18.23)** (daha yavaş, tane tane okuma).
  - En yüksek hata: **10'lu yaşlar (%28.32)** (daha hızlı, yutulan konuşma).
- **462.612 harflik hata anatomisi (`plots/confusion_pairs.png`):**
  - Toplam `110.787` harf hatasının dağılımı:
    - **Değiştirme (S):** `64.945` (**%58.6**) — en büyük kalem!
    - **Silme (D):** `34.649` (**%31.3**) — boşluk silme tek başına `7.311` kez!
    - **Ekleme (I):** `11.193` (**%10.1**) — boşluk ekleme `2.944` kez.
  - En çok karışan harf çiftleri:
    - **Ünlüler:** `e ↔ i` (3.256), `a ↔ e` (3.184), `ı ↔ i` (1.246), `a ↔ o` (1.058), `u ↔ ü` (463) *(formant frekansları birbirine yakın!)*
    - **Ünsüzler:** `m ↔ n` (2.086), `l ↔ r` (1.460), `t ↔ d` (876), `s ↔ ş` (428), `k ↔ g` (339) *(ağız çıkış yerleri veya titreşim özellikleri çok benzer!)*

**Gerçek cümle tahmin örnekleri (`Tablo 4`):**

| Gerçek Cümle | Model Tahmini (Greedy) | CER | Ne Gösteriyor? |
|---|---|---:|---|
| `sorun çözmek yerine sorun yaratıyorum` | `sorun çözmek yerine sorun yaratıyorum` | **%0.0** | Tam doğru! |
| `bu gemilerin büyük kırmızı gözleri vardı` | `bo gemi yerin büyük kırmazın gözlere vardı` | %15.0 | Ünlü karışması (`u↔o`, `ı↔a`), boşluk |
| `bu nedenle okulda da pek sevilmemektedir` | `bu nedenne okulda da pekseverinemektedir` | %15.0 | Boşluk silme, `l→n`, `l→r` |
| `yalnız şunu da ilave etti` | `yamussunda inav etti` | %40.0 | Hızlı konuşma, `ş→s` |
| `filmin üçüncü hikâyesidir` | `demin içinci kâisidir` | %40.0 | `ü→i`; ama **şapkalı `â` doğru!** |

*(Ek gözlem: `baseline` eğitiminde Dev Loss 16. epoch'ta en düşük `0.8309` iken Dev CER **28. epoch'ta `%21.00`**'e kadar düşmeye devam etti. Bunun nedeni CTC kaybının olasılık keskinliğine duyarlı olması, yani model doğru harfi söylemeye devam ederken yanlış anlardaki "özgüveninin" artmasıdır.)*

---

### 6.4. Deney 4 — 80 Kendi Ses Kaydımız (`Tablo 3`, 2 Konuşmacı × 2 Ortam)

**32 Türkçe harfin tamamını** içeren 20 cümle yazdık (`my_recordings/sentences.txt`). İki farklı kişi, iki farklı işletim sistemi/mikrofon ve iki farklı ortamda okudular:
- **K1 (Ben — İbrahim):** Fedora GNOME Ses Kaydedici, `44.1 kHz` FLAC (`k1_quiet/01..20.flac`, `k1_noisy/01..20.flac`)
- **K2 (Arkadaşım):** Windows Ses Kaydedici, `48 kHz` M4A (`k2_quiet/01..20.m4a`, `k2_noisy/01..20.m4a`)

| Grup | Gürültü Tabanı | Tahmini SNR | `baseline` | `win256` | `win800` | `mel40` | `mel128` | `nopre` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `quiet / K1` | `-53.0 dBFS` | `~24.6 dB` | %27.53 | %31.18 | %27.79 | **%25.35** | %29.62 | %27.00 |
| `quiet / K2` | `-50.6 dBFS` | `~21.3 dB` | **%17.77** | %21.17 | %17.86 | %18.90 | %19.69 | %18.12 |
| *Sessiz Ort.* | — | — | %22.65 | %26.18 | %22.82 | **%22.13** | %24.65 | %22.56 |
| `noisy / K1` | `-42.9 dBFS` | `~13.0 dB` | %56.36 | %61.06 | **%51.92** | %55.31 | %58.28 | **%51.31** |
| `noisy / K2` | `-32.9 dBFS` | `~7.4 dB` | %100.00 | %98.95 | **%95.47** | %99.83 | %98.26 | **%96.25** |

*(Grafikler: `plots/my_recordings_comparison.png`, `plots/my_recordings_2x2_spectrograms.png`.)*

**Bu tablodaki 3 altın çıkarım (jüri bayılır!):**
1. **Gerçek ortamda başarılı genelleme:** Sessiz ortamda K2 **`%17.77` CER** ile Common Voice test ortalamasından (`%23.95`) bile iyi çıktı! Sessiz ortalama `%22.65` (`mel40` ile `%22.13`).
2. **DSP ablasyonunun gerçek dünyadaki kanıtı (`noisy/K1`):** Gürültülü `K1` kayıtlarında (`~13 dB SNR`) `baseline` `%56.36` iken, yüksek frekans gürültüsünü büyütmeyen **`nopre` `%51.31` (-5.05 puan)** ve uzun pencereli **`win800` `%51.92` (-4.44 puan)** belirgin şekilde daha iyi çalıştı!
3. **AWGN teorisiyle birebir örtüşme (`noisy/K2`):** `K2` gürültülü kayıtlarında arka plan gürültüsü çok ağır olduğu için (`~7.4 dB SNR`, AWGN grafiğindeki `5–10 dB` uçurumu!) `baseline` 20/20 klipte boş (`<blank>`) çıktı verdi (`%100.00` CER). *(Başındaki `351 ms` dijital sıfırı kırpıp kontrol ettik, sadece `%98.69` oldu — yani sebep dosya hatası değil, gerçekten ağır geniş bant gürültüydü!)* Yine de `win800` (`%95.47`) ve `nopre` (`%96.25`) kısmen harf üretebildi.

---

## Bölüm 7: Proje Dosyaları Haritası ve Canlı Demo Rehberi

### 7.1. Hangi Dosya Ne İşe Yarıyor?

| Dosya | 1 Cümlelik Görevi |
|---|---|
| `src/dsp.py` | **Projenin kalbi:** Sıfırdan mono, DC giderme, normalizasyon, Polyphase/Windowed-Sinc resample, pre-emphasis, framing, Hann, Euler DFT, HTK Mel, dB. |
| `src/text_utils.py` | Türkçe küçük harf (`İ→i`, `I→ı`), şapkalı ünlüleri (`â, î, û`) koruyan 34 sınıflı sözlük ve CTC daraltma kuralı. |
| `src/model.py` | `CNNBiLSTMCTC` (`4.76M` param), `normalize_log_mel` (Z-score) ve `SpecAugment`. |
| `src/dataset.py` | 16 kHz WAV'ları okuyup `src/dsp.py`'den geçiren ve GPU batch'lerine paketleyen PyTorch `Dataset`. |
| `prepare_cache.py` | 64.719 Common Voice MP3 dosyasını `src/dsp.py` ile 28.6 saniyede `16 kHz` WAV önbelleğine çeviren betik. |
| `test_dsp.py` | Bizim Log-Mel kodumuzu `torchaudio` ile kıyaslayıp `r = 1.00000000` ispatlayan doğrulama testi. |
| `test_overlift.py` | 16 klipte 300 epoch'luk sanity check (`CER %0.00`). |
| `train.py` | Tam eğitim ve DSP ablasyon betiği (`bf16`, `OneCycleLR`, `SpecAugment`). |
| `evaluate.py` | Test seti, cinsiyet/yaş demografi, AWGN SNR eğrisi ve harf hata analizi betiği. |
| `summarize_ablations.py` | 6 modelin sonuçlarını tek tabloda ve karşılaştırma grafiklerinde toplayan betik. |
| `infer_my_recordings.py` | 80 kendi ses kaydımızı (veya tek bir ses dosyasını `--single` ile) sıfırdan DSP ile metne çeviren betik. |
| `build_report.py` | `sinyalsistemrapor443576.pdf` / `.docx` raporunu üreten betik. |

### 7.2. Canlı Demo Komutları (Sunumda Terminalden Çalıştır!)

Sunumdan önce terminali proje klasöründe aç (`cd "~/Projects/Signals and Systems"`), sonra sırayla şu 3 komutu çalıştırabilirsin:

```bash
# 1) Sıfırdan DSP matematiğimizin torchaudio ile birebir uyuştuğunu kanıtla (~2 sn)
.venv/bin/python test_dsp.py

# 2) Arkadaşımın sessiz kaydını canlı olarak metne çevir (en iyi örnek: %3.7 CER!)
.venv/bin/python infer_my_recordings.py --single my_recordings/k2_quiet/01.m4a

# 3) Benim sessiz kaydımı canlı olarak metne çevir (%9.8 CER)
.venv/bin/python infer_my_recordings.py --single my_recordings/k1_quiet/03.flac
```

**Ekranda ne göreceksin?**
- **Komut 2 (`k2_quiet/01.m4a`):**
  - Gerçek: `sinyaller ve sistemler dersinde ses işleme çalışıyoruz`
  - Tahmin: `sinyaller ve sistenler dersinde sesişleme çalışıyoruz` *(48 kHz M4A → sıfırdan 16 kHz → Log-Mel → model!)*
- **Komut 3 (`k1_quiet/03.flac`):**
  - Gerçek: `sabah erken kalkıp pencereyi açtım ve dışarı baktım`
  - Tahmin: `sabahaeken kalkıp bence eye açtım ve dışarı baktım` *(44.1 kHz FLAC → genel windowed-sinc → 16 kHz → Log-Mel → model!)*

---

## Bölüm 8: Slayt Slayt Hazır Sunum Planı ve Doğal Konuşma Metni

*(11 slayt, toplam ~8–10 dakika. Her slayt için ekranda ne olacağı ve kelime kelime okuyabileceğin doğal konuşma metni aşağıdadır.)*

---

### Slayt 1 — Kapak (~25 sn)
- **Ekranda:** Proje başlığı, `443576 - İbrahim Doğan`, `Sinyaller ve Sistemler Dönem Projesi`, `KTÜ Bilgisayar Mühendisliği`.
- **Konuşma metni:**
  > "Merhaba hocam, arkadaşlar. Ben İbrahim Doğan, numaram 443576. Bugün Sinyaller ve Sistemler dersi dönem projem olan *Log-Mel Tabanlı Ses Analizi ve CNN-BiLSTM-CTC ile Metne Dönüştürme* çalışmamı sunacağım. Kısaca özetlemek gerekirse, ham Türkçe ses kayıtlarını hazır ses kütüphanesi kullanmadan sıfırdan matematikle işleyip bir ses fotoğrafına çevirdik, sonra bu fotoğrafı derin öğrenme modeliyle Türkçe yazıya dönüştürdük."

---

### Slayt 2 — Problem ve Yöntem Seçimi (~45 sn)
- **Ekranda:** Kısa karşılaştırma: `Eski (HMM-GMM)` vs `Hazır Büyük (Whisper)` vs `Bizim (Sıfırdan Log-Mel + CNN-BiLSTM-CTC)`.
- **Konuşma metni:**
  > "Konuşma tanımada eskiden MFCC ve HMM-GMM gibi yöntemler kullanılıyordu ama her harfin zaman hizalaması ve ayrı sözlük gerektiği için kurulumu zordu. Günümüzde Whisper gibi dev hazır modeller daha yüksek doğruluk verebiliyor ama hem çok ağır donanım istiyorlar hem de ses işleme adımları kapalı olduğu için Sinyaller ve Sistemler parametrelerini incelemeye uygun değiller. Proje yönergesindeki Türkçe Konuşma Duygu Tanıma projesi Log-Mel + CNN-BiLSTM kullanıp tek bir duygu sınıfı üretiyordu; biz aynı omurgaya hizalama gerektirmeyen CTC katmanını ekleyerek doğrudan metin çıktısı aldık."

---

### Slayt 3 — Veri Seti ve Türkçe Alfabe (~45 sn)
- **Ekranda:** `Tablo 1` özeti (`Common Voice 27.0 TR: train 41.311 / dev 11.566 / test 11.842`, `Kendi kayıtlarımız: 80 klip`, `34 sınıf`).
- **Konuşma metni:**
  > "Veri seti olarak FLEURS ve MediaSpeech yaklaşık 10 saat olduğu için küçük kaldı; bu yüzden 135.77 saatlik Mozilla Common Voice 27.0 Türkçe veri setini seçtik. Aynı konuşmacının hem eğitimde hem testte yer alıp ezbere yol açmaması için resmi konuşmacı-ayrık bölmeleri kullandık. Metinlerde Python'un küçük harf kuralı Türkçe 'İ' ve 'I' harflerini bozduğu için kendi dönüşümümüzü yazdık, rakamlı ve yabancı harfli cümleleri eledik, şapkalı ünlüleri koruyarak CTC blank işaretiyle birlikte 34 sınıflı bir alfabe oluşturduk."

---

### Slayt 4 — Yazılım Mimarisi (~45 sn)
- **Ekranda:** `plots/uml_usecase.png` ve `plots/uml_component.png`.
- **Konuşma metni:**
  > "Yazılım mimarisinde iki aktörümüz var: veri hazırlayıp model eğiten araştırmacı ve kendi sesini test eden konuşmacı. Bileşen diyagramında da görüldüğü gibi diskten ham ses okuma işini soundfile veya ffmpeg yapıyor; ancak tüm sinyal işleme matematiği tek bir `src/dsp.py` modülünde duruyor. Hem eğitim hem de kendi ses kayıtlarımızın testi aynı sıfırdan DSP hattından geçiyor. Modeli Fedora Linux üzerinde PyTorch ve RTX 5080 ile eğittik."

---

### Slayt 5 — Sıfırdan DSP Hattı ve Doğrulama (~70 sn)
- **Ekranda:** 8 adımlı akış kutusu + `plots/step1_dogrulama.png` (`r = 1.00000000`, `MAE = 0.000839 dB`, `Polyphase 312–445×`).
- **Konuşma metni:**
  > "Projenin Sinyaller ve Sistemler açısından kalbi bu kısım. Ham ses önce mono yapılıyor, DC kayması çıkarılıp tepe normalizasyonuyla `[-1, 1]` aralığına getiriliyor. Ardından aliasing yani frekans katlanması oluşmasın diye Hann pencerelemeli Sinc alçak geçiren filtresiyle 16 kHz'e indiriliyor. Burada 32 ve 48 kHz gibi tam sayı oranlarda Sinc'in sıfır geçişlerini atlayan polyphase FIR yapısını kullandık ve işlemi 312 ile 445 kat hızlandırarak 64 bin klibi 28.6 saniyede hazırladık. Sonra ön vurgulama, 25 ms'lik çerçeveler, spektral sızıntıyı önleyen Hann penceresi ve `torch.fft` bile kullanmadan matris çarpımıyla Euler DFT uyguladık. HTK Mel üçgen filtre bankası ve `10*log10` ile 80 bantlı Log-Mel spektrogramını elde ettik. Sonucu sadece test amaçlı `torchaudio` ile kıyasladığımızda `r = 1.00000000` ve `MAE = 0.000839 dB` çıktı."

---

### Slayt 6 — Model Mimarisi: CNN-BiLSTM-CTC (~55 sn)
- **Ekranda:** 4 saniyelik klibin boyut diyagramı (`(1, 80, 400) → (64, 20, 100) → (100, 1280) → (100, 512) → (100, 34)`) + `"anne"` örneği (`[a, n, -, n, e]`).
- **Konuşma metni:**
  > "Çıkardığımız 80'e 400 boyutundaki spektrogramı modelimize tek kanallı bir görüntü gibi veriyoruz. İki adet 2D CNN katmanı yerel desenleri yakalayıp boyutu 4 kat küçültüyor; yani artık her zaman adımı 40 milisaniye oluyor. Sonra iki katmanlı BiLSTM cümleyi hem ileri hem geri okuyarak bağlamı çıkarıyor. En sonda 34 sınıflı çıkış ve CTC var. CTC'de özel bir `<blank>` sembolü bulunuyor: ardışık aynı harfleri teke indirip `<blank>`leri sildiğimizde örneğin `[a, n, blank, n, e]` dizisinden 'anne' kelimesini yazabiliyoruz. İlk olarak 16 klipte yaptığımız ezberleme testi 300 epoch sonunda `%0.00` CER ile geçerek kodumuzun hatasız çalıştığını gösterdi."

---

### Slayt 7 — 6'lı DSP Ablasyon Deneyleri (~60 sn)
- **Ekranda:** `plots/ablation_spectrograms.png` + `Tablo 2` (`baseline`, `win256`, `win800`, `mel40`, `mel128`, `nopre`).
- **Konuşma metni:**
  > "Parametrelerin etkisini görmek için 6 farklı DSP ayarıyla modeli 30'ar epoch eğittik. Spektrogramda da görebileceğiniz gibi `win256` ayarında kısa pencere ve düşük `n_fft` yüzünden alt frekansta 2 adet boş Mel filtresi oluştu; bu da hatayı 1 puan kötüleştirdi. `mel128`'de de 1 boş filtre ve büyüyen model boyutu ezberlemeye yol açtı. Uzun pencereli `win800` ünlüleri daha net ayırıp en iyi doğrulama skorunu verdi. `mel40` ise yüzde 28 daha hafif bir modelle çok iyi sonuç aldı. Ön vurgulamasız `nopre` ayarı da MP3'teki yüksek frekans tıslamasını büyütmediği için `%23.76` ile en iyi test sonucunu elde etti."

---

### Slayt 8 — AWGN Gürültü, Demografi ve Hata Analizi (~55 sn)
- **Ekranda:** `plots/snr_vs_cer_wer.png` + `plots/confusion_pairs.png` + cinsiyet/yaş kısa maddeleri.
- **Konuşma metni:**
  > "Temiz test setinde baseline modelimiz `%23.95` CER aldı. Erkek ve kadın konuşmacılar arasında fark sadece 0.8 puan çıktı. Yaşlarda 50 ve 60'lı yaşlar daha yavaş okuduğu için `%16–18` civarı hata verirken, 10'lu yaşlar `%28.32` ile en yüksek hatayı verdi. Sentetik beyaz gürültü (AWGN) eklediğimizde ise 20 dB'de hata `%40.28`'e, 10 dB'de `%77.29`'a fırladı ve 0 dB'de neredeyse tamamen çöktü. Hataların yüzde 58.6'sı harf değiştirme; en çok birbirine akustik olarak benzeyen `e-i`, `a-e`, `m-n`, `l-r` ve `t-d` gibi çiftler karıştı."

---

### Slayt 9 — Kendi 80 Ses Kaydımız (2 Konuşmacı × 2 Ortam) (~55 sn)
- **Ekranda:** `plots/my_recordings_comparison.png` + `Tablo 3`.
- **Konuşma metni:**
  > "Özgünlük kapsamında 32 Türkçe harfin hepsini içeren 20 cümle yazdık. Ben Fedora'da 44.1 kHz FLAC olarak, bir arkadaşım da Windows'ta 48 kHz M4A olarak hem sessiz odada hem gürültülü ortamda okuyup 80 kayıt aldık. Sessiz ortamda arkadaşımın kayıtları `%17.77` CER ile Common Voice test ortalamasından bile iyi çıktı. Benim gürültülü kayıtlarımda `baseline` `%56.36` iken, yüksek frekans gürültüsünü büyütmeyen `nopre` `%51.31` ve `win800` `%51.92` ile yaklaşık 5 puan daha iyi performans gösterdi. Arkadaşımın gürültülü kayıtlarında ise ortam çok ağır olduğu için (tahmini 7.4 dB SNR) baseline boş çıktı üretti; bu da AWGN eğrisindeki 5–10 dB kırılmasıyla birebir örtüştü."

---

### Slayt 10 — Canlı Demo / Tahmin Örnekleri (~45 sn)
- **Ekranda:** `Tablo 4` örnekleri ve/veya terminalde canlı demo.
- **Konuşma metni:**
  > "Burada test setinden gerçek tahmin örneklerini görebilirsiniz; örneğin *'sorun çözmek yerine sorun yaratıyorum'* cümlesini hiç hatasız bildi, *'filmin üçüncü hikâyesidir'* cümlesinde şapkalı 'â' harfini bile doğru çıkardı. Şimdi terminalden tek bir komutla kendi kayıtlarımızdan birini sıfırdan DSP hattımızla canlı olarak metne çevirelim." *(Bölüm 7.2'deki komutu çalıştır.)*

---

### Slayt 11 — Sonuç ve Gelecek Çalışmalar (~30 sn)
- **Ekranda:** 3 kısa madde: Neyi başardık, neden WER yüksek, sonraki adımlar.
- **Konuşma metni:**
  > "Özetle; hiçbir hazır DSP kütüphanesi kullanmadan matematiksel olarak doğrulanmış (`r = 1.00000000`) bir Log-Mel hattı kurduk, 6 DSP ablasyonu ve 80 kendi kaydımızla parametrelerin gerçek dünyadaki etkisini gösterdik. Modelimiz temiz ve orta sessiz ortamlarda harf bazında anlamlı metin üretiyor; Türkçe kelimeler uzun olduğu için tek harf hatası kelimeyi bozup WER'i yükseltiyor. Bir sonraki adımda eğitim sırasında gürültü ekleme (noise augmentation) yaparak gürültü dayanıklılığını artırabilir ve CTC üstüne Türkçe dil modelli bir Beam Search ekleyerek WER değerini ciddi oranda düşürebiliriz. Teşekkür ederim, sorularınızı alabilirim."

---

## Bölüm 9: Hoca Soru-Cevap Kalkanı (20 Zor Soru)

**S1: Hazır kütüphaneyi nerede kullandınız, nerede kullanmadınız?**
> Sinyal işleme (mono, DC, normalizasyon, Sinc resampling, pre-emphasis, framing, Hann, Euler DFT, Mel bank, dB) tamamen `src/dsp.py` içinde sıfırdan yazıldı; `torch.fft` bile kullanmadık. Hazır kütüphaneleri sadece ham dosya okuma (`soundfile/ffmpeg`), derin öğrenme katmanları (`PyTorch`) ve CER/WER hesabı (`jiwer`) için kullandık. `torchaudio` ise sadece `test_dsp.py`'de doğrulama referansıdır.

**S2: Neden MFCC değil de Log-Mel spektrogramı kullandınız?**
> MFCC, Log-Mel'e fazladan DCT uygulayıp korelasyonu kırar; bu eski HMM-GMM modelleri için gerekliydi. Modern 2D CNN'ler zaten komşu frekans bantlarındaki ilişkileri kendisi öğrenebildiği için bilgi kaybı olmayan Log-Mel daha uygundur.

**S3: Neden 16 kHz seçtiniz? Aliasing nedir?**
> Konuşmanın anlaşılabilir frekansları `0–8 kHz` arasındadır; Nyquist teoremine göre `2 × 8 = 16 kHz` yeterlidir. Filtrelemeden örnek atlanırsa `8 kHz` üstündeki frekanslar alt banda katlanarak sahte gürültü oluşturur (aliasing). Bunu Hann pencerelemeli Sinc alçak geçiren filtresiyle önledik.

**S4: Hann penceresi neden gerekli? Spektral sızıntı nedir?**
> Çerçeveyi küt diye kesersek kenarlarda ani sıçramalar oluşur ve DFT bunu sahte yüksek frekans enerjisi gibi algılar (spektral sızıntı). Hann penceresi kenarları yumuşakça sıfıra indirerek bunu azaltır.

**S5: Frekans çözünürlüğünü `n_fft` mi `win_length` mi belirler?** *(Tuzak soru!)*
> Gerçek frekans çözünürlüğünü **`win_length`** belirler (`25 ms → ~40 Hz`, Hann ana lobuyla `~80 Hz`). `n_fft`'yi büyütmek (zero-padding) sadece frekans ekseninde daha sık nokta (ara değerleme) üretir, yeni bilgi eklemez.

**S6: `win256` ve `mel128`'de boş Mel filtresi nasıl oluştu?**
> Bir Mel üçgen filtresi komşu iki DFT frekans kutusu arasındaki boşluğa denk gelecek kadar daralırsa içine hiç DFT kutusu düşmez ve o filtrenin tüm ağırlıkları sıfır olur. `win256`'da (`n_fft=256`, bin aralığı `62.5 Hz`) 2, `mel128`'de 1 boş filtre oluştu; ikisi de test CER'ini ~1 puan kötüleştirdi.

**S7: Pre-emphasis klasik olarak faydalı bilinir, neden `nopre` en iyi çıktı?**
> Pre-emphasis (`y[n] = x[n] - 0.97 x[n-1]`) yüksek frekansları güçlendirir. Ancak MP3 sıkıştırma tıslaması ve arka plan oda gürültüsü de yüksek frekanstadır. `nopre` (`α=0`) bu gürültüyü büyütmediği için hem test setinde (`%23.76`) hem de gürültülü K1 kayıtlarında (`%51.31` vs `%56.36`) daha iyi çıktı.

**S8: `torch.fft` bile kullanmadan DFT'yi nasıl hesapladınız?**
> Euler formülünü kullanarak `cos(2πkn/N)` ve `sin(2πkn/N)` baz matrislerini önceden oluşturduk. Her çerçeveyle matris çarpımı yaparak reel (`Re`) ve sanal (`Im`) kısımları bulduk, güç spektrumunu `Re² + Im²` olarak aldık. Reel sinyal simetrik olduğu için sadece `n_fft//2 + 1` bin hesapladık.

**S9: 2D CNN ses için neden kullanıldı?**
> Log-Mel spektrogramı `(frekans × zaman)` boyutunda bir 2D görüntü gibidir. 2D CNN hem yerel ünlü/ünsüz desenlerini yakalar hem de iki `stride=2` katmanıyla boyutu 4 kat küçülterek BiLSTM'in işlem yükünü azaltır.

**S10: Neden tek yönlü LSTM değil de BiLSTM kullandınız?**
> Konuşmada bir harfin doğru anlaşılması hem önceki hem sonraki sesten etkilenir (koartikülasyon). BiLSTM cümleyi hem soldan sağa hem sağdan sola okuyup birleştirdiği için daha iyi bağlam yakalar.

**S11: CTC `<blank>` ile kelime arası boşluk `" "` arasındaki fark nedir?**
> `" "` (ID `33`) kelimeleri ayıran gerçek bir karakterdir. `<blank>` (ID `0`) ise tekrar eden harfleri ayırmak ve "harf yok" demek için kullanılan özel CTC işaretidir; en sonda silinir. Örneğin `[a, n, <blank>, n, e]` daraltılınca `"anne"` olur.

**S12: CER %23.95 iken WER neden %75.15? Model kötü mü?**
> Hayır; Türkçe sondan eklemeli bir dil olduğu için kelimeler uzundur. Tek bir harf veya boşluk hatası bile `WER`'de tüm kelimeyi yanlış sayar (örneğin K2 cümle #01'de CER sadece `%3.7` iken WER `%42.9`!). Ayrıca modelimizde henüz harici bir Türkçe dil modeli/sözlük yoktur.

**S13: Neden Whisper veya wav2vec2 kullanmadınız?**
> Hazır büyük modeller kara kutudur ve milyonlarca/milyarlarca parametreyle yüksek donanım ister. Bizim dersimizin amacı Log-Mel sinyal işleme matematiğini sıfırdan yazıp parametre etkilerini gözlemlemekti.

**S14: `noisy/K2` kayıtlarında baseline neden `%100` hata verdi?**
> Tahmini SNR `~7.4 dB`'dir ve bizim AWGN deneyimizde de modelin `5–10 dB` aralığında çöktüğünü zaten göstermiştik. Model sadece temiz veriyle eğitildiği için ağır gürültüde her adımda en güvenli sınıf olan `<blank>`'i seçti. Baştaki 351 ms dijital sıfırı kırptığımızda da sonuç `%98.69` kaldı; yani sorun dosya değil, ağır gürültüydü.

**S15: Polyphase FIR resampler nasıl 312–445 kat hızlandı?**
> `32→16 kHz (M=2)` ve `48→16 kHz (M=3)` gibi tam sayı oranlarda Sinc çekirdeğinin ağırlıkları her çıkış örneğinde aynıdır ve `k = ±M, ±2M...` noktalarında tam sıfırdır. Çekirdeği `float64`'te bir kez hesaplayıp önbelleğe aldık ve sıfırları atlayarak (`M=2`: 65→33, `M=3`: 97→65 etkin katsayı) CPU dostu bitişik toplama yaptık.

**S16: Common Voice'u neden rastgele bölmediniz?**
> Bazı konuşmacılar çok fazla kayıt okumuş. Rastgele bölseydik aynı ses eğitim ve testte birden olurdu, model konuşma tanımak yerine konuşmacıyı ezberlerdi. Resmi konuşmacı-ayrık bölmelerle bunu önledik.

**S17: Dev Loss 16. epoch'ta artarken Dev CER 28. epoch'ta neden düştü?**
> CTC loss olasılık değerlerinin logaritmasına bakar; model doğru harfleri daha sık tahmin etmeye devam ederken (CER düşerken) bazı belirsiz/yanlış adımlarda aşırı özgüvenli olmaya başladığı için loss hafif yükselir.

**S18: Bu sistemi geliştirmek için sonraki 3 adım ne olurdu?**
> 1) Eğitim sırasında rastgele arka plan gürültüsü eklemek (Noise Augmentation), 2) Greedy decoding yerine Türkçe dil modelli Beam Search kullanmak, 3) Daha büyük Türkçe ses verisiyle (veya SpecAugment + Conformer gibi daha modern bir omurgayla) eğitmek.

**S19: Use-Case ve Component diyagramlarını 30 saniyede özetler misin?**
> Use-Case'de Araştırmacı/Öğrenci ve Test Konuşmacısı olmak üzere iki aktör var; tüm ana işlemler ortak `Sıfırdan Log-Mel Spektrogram Çıkar` adımını `<<include>>` eder. Component diyagramında ise ses okuma, sıfırdan DSP, DSP doğrulama, veri yükleyici, CNN-BiLSTM-CTC model/eğitim, değerlendirme ve disk deposu olmak üzere 7 modül yer alır.

**S20: Türkçe'ye özel hangi zorluklarla karşılaştınız?**
> Üç tane: 1) Python `.lower()` metodunun `"İ"` ve `"I"` harflerini bozması (`tr_lower` ile çözdük), 2) Şapkalı ünlülerin (`â, î, û`) korunması gerekliliği (34 sınıfa ekledik), 3) Sondan eklemeli uzun kelimeler nedeniyle WER'in CER'den çok daha yüksek çıkması.

---

## Bölüm 10: Sunumdan 15 Dakika Önce Bakılacak Tek Sayfalık Kopya Kağıdı

| Başlık | Akılda Tutulacak Tek Bilgi / Sayı |
|---|---|
| **Altın Kural** | Hazır DSP yok (`torch.fft` bile yok). `torchaudio` sadece `test_dsp.py`'de kontrol için. |
| **DSP Doğrulama** | **`r = 1.00000000`**, **`MAE = 0.000839 dB`**, **0** boş Mel filtresi. |
| **Polyphase FIR** | `M=2`: **444.8×** hız (65→33), `M=3`: **312.5×** hız (97→65). `64.719` klip = **28.6 sn** (`7.9 GB`). |
| **Standart DSP Ayarı** | `16 kHz`, `preemph=0.97`, `win=400 (25 ms)`, `hop=160 (10 ms)`, `n_fft=512`, `n_mels=80`, `top_db=80`. |
| **Çözünürlük Tuzağı** | Frekans çözünürlüğünü `n_fft` değil **`win_length`** belirler! |
| **Model** | 2D CNN (`4×` küçültme, `40 ms`/adım) + 2×BiLSTM (`256×2=512`) + `Linear(512→34)` (**4.76M** param). |
| **Türkçe Alfabe** | **34 sınıf:** `0: <blank>`, `1..32: abc...zâîû`, `33: " "` (boşluk). `<blank> ≠ " "` (`"anne"`!). |
| **Veri Seti** | Common Voice 27.0 TR (`135.77 sa`): train **41.311** (`45.08 sa`), dev **11.566**, test **11.842**. |
| **Overfit & Eğitim** | 16 klip, 300 epoch = `7.97 sn` → **CER %0.00**. Baseline 30 ep = **11.1 dk** (RTX 5080). |
| **Baseline Skorları** | Dev CER **%21.00** (Ep 28) \| Test CER **%23.95** \| Test WER **%75.15** \| Tam eşleşme **%7.83**. |
| **6'lı Ablasyon (Test CER)** | `nopre` **%23.76** (en iyi) · `win800` **%23.78** (en iyi Dev `%20.75`) · `mel40` **%23.79** (`3.45M`) · `baseline` **%23.95** · `win256` **%25.00** (2 boş Mel) · `mel128` **%25.02** (1 boş Mel, `6.34M`). |
| **AWGN Gürültü** | `∞: %23.95` → `20 dB: %40.28` → `10 dB: %77.29` → `5 dB: %96.43` → `0 dB: %99.84`. |
| **Demografi** | Erkek `%23.51`, Kadın `%24.33` \| 50'ler `%16.25`, 60'lar `%18.23`, 10'lar `%28.32`. |
| **Hata Anatomisi** | S `%58.6`, D `%31.3`, I `%10.1` \| En sık karışanlar: `e↔i, a↔e, m↔n, l↔r, ı↔i, t↔d, s↔ş`. |
| **80 Kendi Kaydımız** | `quiet/K2` **%17.77** · `quiet/K1` **%27.53** (`mel40 %25.35`) · `noisy/K1` `%56.36 →` **`nopre %51.31` / `win800 %51.92`** · `noisy/K2` `%100.00 →` **`win800 %95.47`**. |
| **Canlı Demo** | `.venv/bin/python infer_my_recordings.py --single my_recordings/k2_quiet/01.m4a` |
