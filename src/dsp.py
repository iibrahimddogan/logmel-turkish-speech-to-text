import json
import math
import subprocess
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
from torch import nn


def find_cv_root(base_dir: str = "data/cv_tr") -> Path:
    """data/cv_tr altında train.tsv dosyasının bulunduğu gerçek klasörü otomatik bulur."""
    base = Path(base_dir)
    matches = list(base.rglob("train.tsv"))
    if not matches:
        raise FileNotFoundError(
            f"'{base_dir}' altında train.tsv bulunamadı. Veri setinin açıldığından emin ol."
        )
    return matches[0].parent


def _ffmpeg_decode(path: str) -> tuple[torch.Tensor, int]:
    """soundfile MP3 okuyamazsa devreye giren yedek okuyucu (dönüşüm yapmaz, ham okur)."""
    probe = subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(path)],
        capture_output=True,
        check=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    sr = int(stream["sample_rate"])
    ch = int(stream["channels"])

    raw = subprocess.run(
        ["ffmpeg", "-v", "quiet", "-i", str(path), "-f", "f32le", "-"],
        capture_output=True,
        check=True,
    ).stdout
    audio = np.frombuffer(raw, dtype=np.float32).reshape(-1, ch).T  # (kanal, örnek)
    return torch.from_numpy(audio.copy()), sr


def load_audio_raw(path: str) -> tuple[torch.Tensor, int]:
    """
    Ses dosyasını diskten ham float32 örnekler olarak okur.
    Döndürür: (waveform [kanal, örnek], sample_rate)
    """
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        waveform = torch.from_numpy(data.T.copy())  # (örnek, kanal) -> (kanal, örnek)
        return waveform, sr
    except sf.LibsndfileError:
        return _ffmpeg_decode(str(path))


def manual_to_mono_and_normalize(waveform: torch.Tensor) -> torch.Tensor:
    """
    1) Çok kanallıysa kanalların ortalamasını alarak mono (1D) yapar.
    2) DC bileşenini (ortalama kaymayı) çıkarır.
    3) Tepe değere bölerek [-1, 1] aralığına normalize eder.
    """
    if waveform.ndim == 2:
        x = waveform.mean(dim=0)
    else:
        x = waveform.clone()

    # DC giderme: 0 Hz'deki sahte enerjiyi temizler
    x = x - x.mean()

    # Tepe normalizasyonu: çok kısık ve çok yüksek kayıtları aynı ölçeğe getirir
    peak = x.abs().max()
    if peak > 1e-8:
        x = x / peak
    return x


_SINC_KERNEL_CACHE: dict[
    tuple[int, int, torch.device, torch.dtype],
    tuple[torch.Tensor, list[tuple[int, int, float]]],
] = {}


def _get_decimation_sinc_kernel(
    factor: int,
    lowpass_width: int,
    device: torch.device,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, list[tuple[int, int, float]]]:
    """
    Tam sayı seyreltme oranı (factor = orig_sr // target_sr) için 1D Pencerelemeli Sinc
    (Hann × Sinc) alçak geçiren FIR çekirdeğini ve sıfır olmayan çok-fazlı (polyphase)
    katsayı listesini hesaplar ve önbelleğe alır.

    Çekirdek boyutu: 2 * (lowpass_width * factor) + 1 (ör. M=2 -> 65, M=3 -> 97).
    M-bant özelliği gereği k = ±M, ±2M, ... noktalarında sinc(k/M) = 0 olduğundan
    bu katsayılar matematiksel olarak sıfırdır ve polyphase listesinde atlanır.
    """
    key = (factor, lowpass_width, device, dtype)
    cached = _SINC_KERNEL_CACHE.get(key)
    if cached is None:
        cutoff = 1.0 / factor
        half_width = lowpass_width * factor
        # Çekirdek yalnızca bir kez hesaplandığından float64 hassasiyetinde üretilir;
        # böylece k = ±M, ±2M, ... noktalarındaki sinc(k/M) = 0 sıfır geçişleri tam korunur.
        offsets = torch.arange(-half_width, half_width + 1, dtype=torch.float64, device=device)

        # İdeal alçak geçiren filtre (sinc) × Hann penceresi
        sinc_val = torch.sinc(offsets * cutoff) * cutoff
        window = 0.5 * (1.0 + torch.cos(math.pi * offsets / half_width))
        weights = sinc_val * window

        # DC kazancının tam 1.0 olması için normalize et
        weights = weights / weights.sum().clamp(min=1e-12)

        # Sıfır olmayan katsayıları (faz p, kaydırma shift, ağırlık w_k) üçlülerine ayır
        # (M=2 yarım-bant filtrede 65 -> 33, M=3 filtrede 97 -> 65 etkin katsayı kalır)
        poly_taps: list[tuple[int, int, float]] = []
        for idx_k, w_val in enumerate(weights.detach().cpu().tolist()):
            if abs(w_val) > 1e-12:
                poly_taps.append((idx_k % factor, idx_k // factor, w_val))

        kernel = weights.to(dtype=dtype).view(1, 1, -1)
        cached = (kernel, poly_taps)
        _SINC_KERNEL_CACHE[key] = cached
    return cached


def manual_resample(
    x: torch.Tensor,
    orig_sr: int,
    target_sr: int = 16000,
    lowpass_width: int = 16,
) -> torch.Tensor:
    """
    Pencerelemeli Sinc (Windowed-Sinc) alçak geçiren filtre ile yeniden örnekleme.
    Aliasing (frekans katlanması) oluşmadan 48/32 kHz -> 16 kHz dönüşümü yapar.

    Hızlı yol (tam sayı seyreltme): orig_sr, target_sr'nin tam katıysa (ör. M=2 veya M=3)
    tüm çıkış örneklerinde filtre ağırlıkları özdeştir; çok-fazlı (polyphase) FIR
    konvolüsyonu + M kat seyreltme ile genel yöntemle matematiksel olarak özdeş sonuç
    ~180 kat daha hızlı üretilir.
    """
    if orig_sr == target_sr or x.numel() == 0:
        return x

    # Hızlı yol: Tam sayı oranda downsampling (ör. 32 kHz -> 16 kHz [M=2], 48 kHz -> 16 kHz [M=3])
    if orig_sr > target_sr and orig_sr % target_sr == 0:
        factor = orig_sr // target_sr
        half_width = lowpass_width * factor
        kernel, poly_taps = _get_decimation_sinc_kernel(
            factor=factor,
            lowpass_width=lowpass_width,
            device=x.device,
            dtype=x.dtype,
        )
        # GPU'da tek çekirdekli F.conv1d; CPU'da bitişik bellekli polyphase FIR (SIMD dostu)
        if x.is_cuda:
            y = F.conv1d(x.view(1, 1, -1), kernel, stride=factor, padding=half_width)
            return y.view(-1)

        xp = F.pad(x, (half_width, half_width))
        out_len = (x.shape[0] - 1) // factor + 1
        phases = [xp[p::factor].contiguous() for p in range(factor)]
        y = torch.zeros(out_len, dtype=x.dtype, device=x.device)
        for p, shift, w_val in poly_taps:
            y.add_(phases[p][shift : shift + out_len], alpha=w_val)
        return y

    # Genel yol: Tam sayı olmayan oranlar (ör. 44.1 kHz -> 16 kHz) veya upsampling
    ratio = target_sr / orig_sr          # Örn: 16000 / 44100
    cutoff = min(1.0, ratio)             # Downsampling'de Nyquist üstünü keser
    orig_len = x.shape[0]
    new_len = round(orig_len * ratio)

    # Yeni örneklerin orijinal sinyal üzerindeki ondalıklı konumları
    t = torch.arange(new_len, dtype=torch.float32, device=x.device) / ratio

    # Filtre yarı genişliği (örnek cinsinden): cutoff küçüldükçe filtre zamanda genişler
    half_width = math.ceil(lowpass_width / cutoff)
    offsets = torch.arange(-half_width, half_width + 1, device=x.device)

    # Her yeni nokta için çevresindeki (2*half_width + 1) orijinal örneğin indeksleri
    t_floor = torch.floor(t).long()
    idx = t_floor[:, None] + offsets[None, :]     # (new_len, kernel_size)
    u = t[:, None] - idx.float()                  # Mesafe: yeni konum - komşu indeks

    # İdeal alçak geçiren filtre (sinc) × Hann penceresi
    sinc_val = torch.sinc(u * cutoff) * cutoff
    window = 0.5 * (1.0 + torch.cos(math.pi * u / half_width)) * (u.abs() <= half_width)
    weights = sinc_val * window

    # DC kazancının tam 1.0 olması için satır bazlı normalize
    weights = weights / weights.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    # Sinyal sınırlarının dışına taşan indeksleri sıfırla (zero-padding)
    valid = (idx >= 0) & (idx < orig_len)
    safe_idx = idx.clamp(0, orig_len - 1)
    gathered = x[safe_idx] * valid

    return (gathered * weights).sum(dim=-1)


class ManualLogMelExtractor(nn.Module):
    """
    Ham 16 kHz mono sesten sıfırdan matematiksel yöntemlerle Log-Mel spektrogramı çıkarır.
    Hazır STFT / FFT / Mel fonksiyonu kullanmaz; tüm adımlar temel tensör işlemleriyle yapılır.
    """

    # register_buffer ile eklenen alanların tipleri (tip denetleyicisi için)
    window: torch.Tensor
    cos_basis: torch.Tensor
    sin_basis: torch.Tensor
    mel_fb: torch.Tensor

    def __init__(
        self,
        sample_rate: int = 16000,
        win_length: int = 400,     # 25 ms @ 16 kHz
        hop_length: int = 160,     # 10 ms @ 16 kHz
        n_fft: int = 512,          # >= win_length, 2'nin kuvveti
        n_mels: int = 80,
        f_min: float = 0.0,
        f_max: float | None = None,
        preemph: float = 0.97,
        top_db: float | None = 80.0,
    ):
        super().__init__()
        if win_length > n_fft:
            raise ValueError(f"win_length ({win_length}) n_fft ({n_fft}) değerinden büyük olamaz.")

        self.sample_rate = sample_rate
        self.win_length = win_length
        self.hop_length = hop_length
        self.n_fft = n_fft
        self.n_mels = n_mels
        self.f_min = f_min
        self.f_max = sample_rate / 2.0 if f_max is None else f_max
        self.preemph = preemph
        self.top_db = top_db

        # 1) Hann penceresi (periyodik form: payda L)
        n = torch.arange(win_length, dtype=torch.float32)
        hann = 0.5 * (1.0 - torch.cos(2.0 * math.pi * n / win_length))
        self.register_buffer("window", hann)

        # 2) Euler DFT baz matrisleri: cos(2πkn/N) ve sin(2πkn/N)
        # Sadece tek taraflı spektrum (k = 0 .. N/2) yeterli, çünkü ses gerçek (reel) sinyaldir.
        n_freqs = n_fft // 2 + 1
        n_idx = torch.arange(n_fft, dtype=torch.float32)[:, None]   # (n_fft, 1)
        k_idx = torch.arange(n_freqs, dtype=torch.float32)[None, :] # (1, n_freqs)
        angles = 2.0 * math.pi * n_idx * k_idx / n_fft              # (n_fft, n_freqs)
        self.register_buffer("cos_basis", torch.cos(angles))
        self.register_buffer("sin_basis", torch.sin(angles))

        # 3) HTK Mel üçgen filtre bankası: (n_freqs, n_mels)
        mel_fb = self._build_mel_filterbank(n_freqs)
        self.register_buffer("mel_fb", mel_fb)

    @staticmethod
    def hz_to_mel(f: torch.Tensor | float) -> torch.Tensor:
        f_t = torch.as_tensor(f, dtype=torch.float32)
        return 2595.0 * torch.log10(1.0 + f_t / 700.0)

    @staticmethod
    def mel_to_hz(m: torch.Tensor | float) -> torch.Tensor:
        m_t = torch.as_tensor(m, dtype=torch.float32)
        return 700.0 * (10.0 ** (m_t / 2595.0) - 1.0)

    def _build_mel_filterbank(self, n_freqs: int) -> torch.Tensor:
        # Her DFT kutusunun (bin) karşılık geldiği Hz değeri: 0, Δf, 2Δf, ..., fs/2
        freqs = torch.linspace(0.0, self.sample_rate / 2.0, n_freqs)

        # Mel ekseninde eşit aralıklı (n_mels + 2) nokta koy ve Hz'e geri çevir
        mel_min = self.hz_to_mel(self.f_min)
        mel_max = self.hz_to_mel(self.f_max)
        mel_points = torch.linspace(mel_min.item(), mel_max.item(), self.n_mels + 2)
        hz_points = self.mel_to_hz(mel_points)

        # Ardışık her (sol, merkez, sağ) üçlüsü bir üçgen filtre oluşturur
        fb = torch.zeros(n_freqs, self.n_mels, dtype=torch.float32)
        for m in range(self.n_mels):
            f_left = hz_points[m]
            f_center = hz_points[m + 1]
            f_right = hz_points[m + 2]

            rising = (freqs - f_left) / (f_center - f_left)    # 0 -> 1 yükselir
            falling = (f_right - freqs) / (f_right - f_center) # 1 -> 0 iner
            fb[:, m] = torch.clamp(torch.minimum(rising, falling), min=0.0)

        return fb

    def count_empty_mel_filters(self) -> int:
        """Hiçbir DFT bin'i içine düşmeyen (tamamı sıfır) Mel filtresi sayısını döndürür."""
        return int((self.mel_fb.sum(dim=0) == 0).sum().item())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Girdi : x -> 1D ham ses tensörü, şekil (N,) @ sample_rate
        Çıktı : log_mel -> şekil (n_mels, T)  [frekans x zaman]
        """
        # Adım 1: Ön Vurgulama (Pre-emphasis) -> y[n] = x[n] - alpha * x[n-1]
        if self.preemph > 0.0:
            x = torch.cat([x[:1], x[1:] - self.preemph * x[:-1]])

        # Adım 2: Çerçeveleme (Framing)
        # Başına ve sonuna win_length // 2 kadar yansıtmalı dolgu (reflect padding)
        pad = self.win_length // 2
        x_padded = F.pad(x.unsqueeze(0), (pad, pad), mode="reflect").squeeze(0)
        frames = x_padded.unfold(0, self.win_length, self.hop_length)  # (T, win_length)

        # Adım 3: Hann penceresi ile çarpma (spektral sızıntıyı azaltır)
        frames = frames * self.window  # (T, win_length)

        # Sıfır doldurma (zero-padding): win_length -> n_fft (ör. 400 -> 512)
        if self.n_fft > self.win_length:
            frames = F.pad(frames, (0, self.n_fft - self.win_length))  # (T, n_fft)

        # Adım 4: Euler DFT -> X[k] = Re + j*Im ve Güç Spektrumu = Re^2 + Im^2
        real = frames @ self.cos_basis           # (T, n_freqs)
        imag = -(frames @ self.sin_basis)        # (T, n_freqs)
        power = real.pow(2) + imag.pow(2)        # (T, n_freqs)

        # Adım 5: Mel filtre bankası uygulaması
        mel = power @ self.mel_fb                # (T, n_mels)

        # Adım 6: Desibel (Log10) dönüşümü ve dinamik aralık kırpma (top_db)
        log_mel = 10.0 * torch.log10(torch.clamp(mel, min=1e-10))
        if self.top_db is not None:
            log_mel = torch.clamp(log_mel, min=log_mel.max() - self.top_db)

        return log_mel.T  # (n_mels, T) -> CNN'in beklediği (frekans, zaman) düzeni


def extract_log_mel_from_file(
    path: str,
    extractor: ManualLogMelExtractor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Bir ses dosyasını uçtan uca işler; hem 16 kHz mono sesi hem Log-Mel'i döndürür."""
    raw, sr = load_audio_raw(path)
    mono = manual_to_mono_and_normalize(raw)
    wav_16k = manual_resample(mono, orig_sr=sr, target_sr=extractor.sample_rate)
    log_mel = extractor(wav_16k)
    return wav_16k, log_mel
