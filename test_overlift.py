import time
import pandas as pd
import torch
import torch.nn as nn
from jiwer import cer, wer

from src.dsp import (
    ManualLogMelExtractor,
    extract_log_mel_from_file,
    find_cv_root,
)
from src.model import CNNBiLSTMCTC, normalize_log_mel
from src.text_utils import BLANK_IDX, clean_text, encode_text


def inspect_splits(cv_root):
    print("--- Veri Seti Metin Temizleme Özeti ---")
    for split in ["train", "dev", "test"]:
        df = pd.read_csv(cv_root / f"{split}.tsv", sep="\t", usecols=["path", "sentence"])
        total = len(df)
        cleaned = df["sentence"].map(clean_text)
        kept = cleaned.notna().sum()
        dropped = total - kept
        print(f"{split:5s}: toplam={total:6d} | temiz={kept:6d} | atılan={dropped:4d} (%{100*dropped/total:.2f})")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    cv_root = find_cv_root("data/cv_tr")
    inspect_splits(cv_root)

    # 1) train.tsv'den temiz ve makul uzunlukta 16 klip seç
    df = pd.read_csv(cv_root / "train.tsv", sep="\t", usecols=["path", "sentence"], nrows=200)
    df["clean"] = df["sentence"].map(clean_text)
    df = df.dropna(subset=["clean"]).reset_index(drop=True)

    extractor = ManualLogMelExtractor(
        sample_rate=16000,
        win_length=400,
        hop_length=160,
        n_fft=512,
        n_mels=80,
        preemph=0.97,
        top_db=80.0,
    )

    specs = []
    texts = []
    targets_list = []

    print("\n16 klip yükleniyor ve sıfırdan Log-Mel çıkarılıyor...")
    for _, row in df.iterrows():
        audio_path = cv_root / "clips" / row["path"]
        _, log_mel = extract_log_mel_from_file(str(audio_path), extractor)
        text = row["clean"]
        encoded = encode_text(text)

        # CTC şartı: CNN sonrası adım sayısı hedef karakter sayısından büyük olmalı
        out_len = CNNBiLSTMCTC.calc_out_length(log_mel.shape[1])
        if out_len <= len(encoded) + 2:
            continue

        # Padding'den ÖNCE klip bazlı Z-score normalizasyonu
        specs.append(normalize_log_mel(log_mel))
        texts.append(text)
        targets_list.append(torch.tensor(encoded, dtype=torch.long))
        if len(specs) == 16:
            break

    # 2) Batch oluştur: en uzun klibe göre sağdan 0 ile pad et
    spec_lengths = torch.tensor([s.shape[1] for s in specs], dtype=torch.long)
    max_t = int(spec_lengths.max().item())
    batch_specs = torch.zeros(len(specs), 1, extractor.n_mels, max_t, dtype=torch.float32)
    for i, s in enumerate(specs):
        batch_specs[i, 0, :, : s.shape[1]] = s

    target_lengths = torch.tensor([len(t) for t in targets_list], dtype=torch.long)
    targets_concat = torch.cat(targets_list)

    # GPU'ya taşı
    batch_specs = batch_specs.to(device)
    spec_lengths = spec_lengths.to(device)
    targets_concat = targets_concat.to(device)
    target_lengths = target_lengths.to(device)

    # 3) Overfit testi: dropout=0.0 ile modelin 16 klibi tamamen ezberleyip ezberleyemediğine bak
    torch.manual_seed(42)
    model = CNNBiLSTMCTC(n_mels=80, lstm_hidden=256, lstm_layers=2, dropout=0.0).to(device)
    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0.0)

    num_params = sum(p.numel() for p in model.parameters())
    print(f"Batch şekli       : {tuple(batch_specs.shape)}")
    print(f"Model parametresi : {num_params:,}")
    print("\n--- 16 Klip Overfit (Sanity Check) Başlıyor ---")

    t0 = time.time()
    for epoch in range(1, 301):
        model.train()
        optimizer.zero_grad()
        log_probs, out_lengths = model(batch_specs, spec_lengths)
        loss = criterion(log_probs, targets_concat, out_lengths, target_lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()

        if epoch in (1, 25, 50, 100, 150, 200, 250, 300):
            model.eval()
            preds = model.greedy_decode(log_probs, out_lengths)
            cur_cer = cer(texts, preds)
            cur_wer = wer(texts, preds)
            print(
                f"Epoch {epoch:3d} | Loss: {loss.item():.4f} | "
                f"CER: {cur_cer*100:6.2f}% | WER: {cur_wer*100:6.2f}%"
            )

    print(f"\nToplam süre: {time.time() - t0:.2f} sn")
    print("\n--- Örnek Tahminler (İlk 5 Klip) ---")
    model.eval()
    log_probs, out_lengths = model(batch_specs, spec_lengths)
    preds = model.greedy_decode(log_probs, out_lengths)
    for i in range(5):
        print(f"[{i+1}] GERÇEK: {texts[i]}")
        print(f"    TAHMİN: {preds[i]}")


if __name__ == "__main__":
    main()
