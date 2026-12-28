import pandas as pd
import soundfile as sf
import torch
from torch.utils.data import Dataset

from src.dsp import ManualLogMelExtractor
from src.model import CNNBiLSTMCTC, normalize_log_mel
from src.text_utils import encode_text


class TurkishASRDataset(Dataset):
    """
    Önbellekteki 16 kHz mono sesleri okur, bizim sıfırdan ManualLogMelExtractor ile
    Log-Mel spektrogramı çıkarır ve klip bazlı Z-score normalizasyonu uygular.
    """

    def __init__(self, csv_path: str, extractor: ManualLogMelExtractor):
        df = pd.read_csv(csv_path)
        self.extractor = extractor

        # CTC şartını baştan garantiye al: CNN sonrası adım sayısı > karakter sayısı + 2
        keep_rows: list[tuple[str, str]] = []
        for wav_path, text, duration in zip(
            df["wav_path"].astype(str),
            df["text"].astype(str),
            df["duration"].astype(float),
        ):
            n_frames = int(duration * extractor.sample_rate) // extractor.hop_length + 1
            out_len = int(CNNBiLSTMCTC.calc_out_length(n_frames))
            if out_len > len(text) + 2:
                keep_rows.append((wav_path, text))

        self.samples = keep_rows

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        wav_path, text = self.samples[idx]
        data, _ = sf.read(wav_path, dtype="float32")
        wav = torch.from_numpy(data)

        with torch.no_grad():
            spec = self.extractor(wav)         # (n_mels, T)
            spec = normalize_log_mel(spec)     # Padding'den önce Z-score normalizasyonu

        target = torch.tensor(encode_text(text), dtype=torch.long)
        return spec, target, text


def collate_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor, str]],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, list[str]]:
    """
    Farklı uzunluktaki klipleri tek bir GPU tensöründe toplar:
      - En uzun klibe göre sağdan 0.0 ile doldurur (pad).
      - Gerçek uzunlukları (spec_lengths) ayrı vektörde saklar ki BiLSTM ve CTC bilsin.
      - Hedef metin indekslerini CTCLoss'un beklediği gibi uç uca 1D ekler.
    """
    n_mels = batch[0][0].shape[0]
    spec_lengths = torch.tensor([item[0].shape[1] for item in batch], dtype=torch.long)
    max_t = int(spec_lengths.max().item())

    specs = torch.zeros(len(batch), 1, n_mels, max_t, dtype=torch.float32)
    targets_list = []
    target_lengths = []
    texts = []

    for i, (spec, target, text) in enumerate(batch):
        specs[i, 0, :, : spec.shape[1]] = spec
        targets_list.append(target)
        target_lengths.append(len(target))
        texts.append(text)

    targets = torch.cat(targets_list)
    target_lengths = torch.tensor(target_lengths, dtype=torch.long)
    return specs, spec_lengths, targets, target_lengths, texts
