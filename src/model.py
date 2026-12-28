from typing import overload

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.text_utils import VOCAB, ctc_greedy_collapse


def normalize_log_mel(spec: torch.Tensor) -> torch.Tensor:
    # Z-score normalizasyonu (CMVN)
    mean = spec.mean()
    std = spec.std()
    return (spec - mean) / (std + 1e-6)


class SpecAugment(nn.Module):
    # Frekans ve zaman maskeleme (sadece eğitimde)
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
        if not self.training:
            return x
        x = x.clone()
        B, _, F_dim, T_dim = x.shape

        for b in range(B):
            # Frekans maskesi
            for _ in range(self.num_freq_masks):
                f = int(torch.randint(0, min(self.freq_mask_param, F_dim) + 1, (1,)).item())
                if f > 0:
                    f0 = int(torch.randint(0, F_dim - f + 1, (1,)).item())
                    x[b, :, f0 : f0 + f, :] = 0.0

            # Zaman maskesi
            for _ in range(self.num_time_masks):
                t = int(torch.randint(0, min(self.time_mask_param, T_dim) + 1, (1,)).item())
                if t > 0:
                    t0 = int(torch.randint(0, T_dim - t + 1, (1,)).item())
                    x[b, :, :, t0 : t0 + t] = 0.0
        return x


class CNNBiLSTMCTC(nn.Module):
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

        # 2D CNN (4x alt örnekleme)
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
        )

        # BiLSTM (çift yönlü)
        freq_out = self.calc_out_length(n_mels)
        lstm_input_size = 64 * freq_out

        self.lstm = nn.LSTM(
            input_size=lstm_input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if lstm_layers > 1 else 0.0,
        )

        # Sınıflandırıcı
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(lstm_hidden * 2, num_classes)

    @overload
    @staticmethod
    def calc_out_length(in_len: int) -> int: ...

    @overload
    @staticmethod
    def calc_out_length(in_len: torch.Tensor) -> torch.Tensor: ...

    @staticmethod
    def calc_out_length(in_len: torch.Tensor | int) -> torch.Tensor | int:
        # CNN çıktı uzunluğu
        l1 = (in_len + 1) // 2
        l2 = (l1 + 1) // 2
        return l2

    def forward(
        self,
        specs: torch.Tensor,
        spec_lengths: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 2D CNN
        x = self.cnn(specs)
        B, C, F_out, T_out = x.shape

        # Reshape: (B, T_out, C * F_out)
        x = x.permute(0, 3, 1, 2).contiguous().view(B, T_out, C * F_out)

        # BiLSTM (pad maskeleme)
        out_lengths = self.calc_out_length(spec_lengths).clamp(min=1, max=T_out)
        packed = pack_padded_sequence(
            x, out_lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.lstm(packed)
        x, _ = pad_packed_sequence(packed_out, batch_first=True, total_length=T_out)

        # Linear + LogSoftmax -> (T_out, B, 34)
        logits = self.classifier(self.dropout(x))
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs.permute(1, 0, 2), out_lengths

    @torch.no_grad()
    def greedy_decode(
        self,
        log_probs: torch.Tensor,
        out_lengths: torch.Tensor,
    ) -> list[str]:
        # Greedy argmax + CTC collapse
        pred_ids = log_probs.argmax(dim=-1).transpose(0, 1)
        results = []
        for ids, length in zip(pred_ids, out_lengths):
            results.append(ctc_greedy_collapse(ids[: int(length.item())].tolist()))
        return results
