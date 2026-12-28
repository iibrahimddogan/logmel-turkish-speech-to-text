import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.text_utils import VOCAB, ctc_greedy_collapse


def normalize_log_mel(spec: torch.Tensor) -> torch.Tensor:
    """
    Klip bazlı Z-score normalizasyonu (CMVN):
    Her spektrogramı ortalama=0, standart sapma=1 olacak şekilde ölçekler.
    DİKKAT: Padding (sıfır dolgusu) yapılmadan ÖNCE, her klip kendi uzunluğundayken uygulanır!
    """
    mean = spec.mean()
    std = spec.std()
    return (spec - mean) / (std + 1e-6)


class SpecAugment(nn.Module):
    """
    Eğitim sırasında rastgele frekans ve zaman bantlarını 0'layarak (maskeleyerek)
    modelin ezberlemesini (overfitting) önler ve gürültüye karşı dayanıklılık kazandırır.
    """

    def __init__(
        self,
        freq_mask_param: int = 12,
        time_mask_param: int = 30,
        num_freq_masks: int = 2,
        num_time_masks: int = 2,
    ):
        super().__init__()
        self.freq_mask_param = freq_mask_param
        self.time_mask_param = time_mask_param
        self.num_freq_masks = num_freq_masks
        self.num_time_masks = num_time_masks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 1, F, T) — sadece eğitim (train) modunda çalışır
        if not self.training:
            return x
        x = x.clone()
        B, _, F_dim, T_dim = x.shape

        for b in range(B):
            for _ in range(self.num_freq_masks):
                f = int(torch.randint(0, min(self.freq_mask_param, F_dim) + 1, (1,)).item())
                if f > 0:
                    f0 = int(torch.randint(0, F_dim - f + 1, (1,)).item())
                    x[b, :, f0 : f0 + f, :] = 0.0

            for _ in range(self.num_time_masks):
                t = int(torch.randint(0, min(self.time_mask_param, T_dim) + 1, (1,)).item())
                if t > 0:
                    t0 = int(torch.randint(0, T_dim - t + 1, (1,)).item())
                    x[b, :, :, t0 : t0 + t] = 0.0
        return x


class CNNBiLSTMCTC(nn.Module):
    """
    Log-Mel Spektrogram -> 2D CNN (4x alt örnekleme) -> 2 Katmanlı BiLSTM -> Linear -> LogSoftmax.
    """

    def __init__(
        self,
        n_mels: int = 80,
        num_classes: int = len(VOCAB),
        lstm_hidden: int = 256,
        lstm_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_mels = n_mels
        self.num_classes = num_classes

        # 2D CNN: Spektrogramı 1 kanallı bir görüntü gibi işler.
        # İki adet stride=2 katmanı hem frekans hem zaman boyutunu 4x küçültür.
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # n_mels = 40 / 80 / 128 ablasyonlarına otomatik uyum sağlar
        freq_out = self.calc_out_length(n_mels)
        lstm_input_size = 64 * freq_out  # n_mels=80 için: 64 * 20 = 1280

        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        self.dropout = nn.Dropout(dropout)
        # Bidirectional olduğu için her adımda ileri (256) + geri (256) = 512 özellik gelir
        self.classifier = nn.Linear(lstm_hidden * 2, num_classes)

    @staticmethod
    def calc_out_length(in_len: torch.Tensor | int) -> torch.Tensor | int:
        """
        İki adet Conv2d(k=3, s=2, p=1) sonrası çıktı uzunluğu:
        Her katman: floor((L + 2*1 - 3) / 2) + 1 = (L + 1) // 2
        """
        l1 = (in_len + 1) // 2
        l2 = (l1 + 1) // 2
        return l2

    def forward(
        self,
        specs: torch.Tensor,
        spec_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Girdiler:
          specs        : (B, 1, n_mels, T) — normalize + 0-pad edilmiş Log-Mel batch'i
          spec_lengths : (B,)              — her klibin padding öncesi gerçek kare sayısı
        Çıktılar:
          log_probs    : (T_out, B, num_classes) — PyTorch CTCLoss'un beklediği eksen sırası
          out_lengths  : (B,)                    — CNN sonrası her klibin gerçek adım sayısı
        """
        # 1) 2D CNN: (B, 1, F, T) -> (B, 64, F/4, T/4)
        x = self.cnn(specs)
        B, C, F_out, T_out = x.shape

        # 2) Zaman eksenini öne alıp (kanal × frekans) eksenlerini tek vektörde birleştir
        # (B, 64, 20, T_out) -> (B, T_out, 64, 20) -> (B, T_out, 1280)
        x = x.permute(0, 3, 1, 2).contiguous().view(B, T_out, C * F_out)

        # 3) Gerçek uzunluklara göre paketleyerek BiLSTM'e ver (padding kısımları geri yönü kirletmesin)
        out_lengths = self.calc_out_length(spec_lengths).clamp(min=1, max=T_out)
        packed = pack_padded_sequence(
            x, out_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        x, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T_out)
        # x şekli: (B, T_out, 512)

        # 4) Her zaman adımı için 34 sınıfın log-olasılığını hesapla
        logits = self.classifier(self.dropout(x))       # (B, T_out, 34)
        log_probs = F.log_softmax(logits, dim=-1)       # (B, T_out, 34)

        # CTCLoss (T, B, C) sırası ister
        return log_probs.permute(1, 0, 2), out_lengths

    @torch.no_grad()
    def greedy_decode(
        self,
        log_probs: torch.Tensor,
        out_lengths: torch.Tensor,
    ) -> list[str]:
        """Her zaman adımında en yüksek olasılıklı sınıfı (argmax) seçer ve CTC daraltması uygular."""
        # log_probs: (T_out, B, C) -> pred_ids: (B, T_out)
        pred_ids = log_probs.argmax(dim=-1).transpose(0, 1)
        results = []
        for ids, length in zip(pred_ids, out_lengths):
            results.append(ctc_greedy_collapse(ids[: int(length.item())].tolist()))
        return results
