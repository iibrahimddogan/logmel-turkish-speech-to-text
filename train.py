import argparse
import csv
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from jiwer import cer, wer
from torch.utils.data import DataLoader

from src.dataset import TurkishASRDataset, collate_batch
from src.dsp import ManualLogMelExtractor
from src.model import CNNBiLSTMCTC, SpecAugment
from src.text_utils import BLANK_IDX


def _worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)


def train_one_epoch(
    model: CNNBiLSTMCTC,
    spec_aug: SpecAugment,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
    use_bf16: bool,
) -> float:
    model.train()
    spec_aug.train()
    total_loss = 0.0
    steps = 0

    for specs, spec_lengths, targets, target_lengths, _ in loader:
        specs = specs.to(device, non_blocking=True)
        spec_lengths = spec_lengths.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        target_lengths = target_lengths.to(device, non_blocking=True)

        # SpecAugment: sadece eğitimde rastgele frekans/zaman bantlarını maskeler
        specs = spec_aug(specs)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            log_probs, out_lengths = model(specs, spec_lengths)

        # CTCLoss kararlılık için her zaman float32 ile hesaplanır
        loss = criterion(log_probs.float(), targets, out_lengths, target_lengths)
        if not torch.isfinite(loss):
            continue

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        scheduler.step()

        total_loss += loss.item()
        steps += 1

    return total_loss / max(steps, 1)


@torch.no_grad()
def evaluate(
    model: CNNBiLSTMCTC,
    loader: DataLoader,
    criterion: nn.CTCLoss,
    device: torch.device,
    use_bf16: bool,
) -> tuple[float, float, float, list[tuple[str, str]]]:
    model.eval()
    total_loss = 0.0
    steps = 0
    all_refs: list[str] = []
    all_preds: list[str] = []

    for specs, spec_lengths, targets, target_lengths, texts in loader:
        specs = specs.to(device, non_blocking=True)
        spec_lengths = spec_lengths.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        target_lengths = target_lengths.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            log_probs, out_lengths = model(specs, spec_lengths)

        loss = criterion(log_probs.float(), targets, out_lengths, target_lengths)
        if torch.isfinite(loss):
            total_loss += loss.item()
            steps += 1

        preds = model.greedy_decode(log_probs, out_lengths)
        all_refs.extend(texts)
        all_preds.extend(preds)

    dev_loss = total_loss / max(steps, 1)
    dev_cer = cer(all_refs, all_preds)
    dev_wer = wer(all_refs, all_preds)
    examples = list(zip(all_refs[:3], all_preds[:3]))
    return dev_loss, dev_cer, dev_wer, examples


def save_training_plot(history: list[dict], run_name: str) -> None:
    Path("plots").mkdir(exist_ok=True)
    epochs = [h["epoch"] for h in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), constrained_layout=True)
    ax1.plot(epochs, [h["train_loss"] for h in history], label="Train Loss")
    ax1.plot(epochs, [h["dev_loss"] for h in history], label="Dev Loss")
    ax1.set_title(f"{run_name} — CTC Loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, [h["dev_cer"] * 100 for h in history], label="Dev CER (%)")
    ax2.plot(epochs, [h["dev_wer"] * 100 for h in history], label="Dev WER (%)")
    ax2.set_title(f"{run_name} — Hata Oranları (Greedy)")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Hata (%)")
    ax2.legend()
    ax2.grid(alpha=0.3)

    out_path = Path(f"plots/{run_name}_curves.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Eğitim grafiği kaydedildi: {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Türkçe CNN-BiLSTM-CTC ASR Eğitimi")
    p.add_argument("--run_name", type=str, default="baseline")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--workers", type=int, default=6)
    # DSP (Sinyaller ve Sistemler ablasyon parametreleri)
    p.add_argument("--win_length", type=int, default=400)
    p.add_argument("--hop_length", type=int, default=160)
    p.add_argument("--n_fft", type=int, default=512)
    p.add_argument("--n_mels", type=int, default=80)
    p.add_argument("--preemph", type=float, default=0.97)
    # Model hiperparametreleri
    p.add_argument("--lstm_hidden", type=int, default=256)
    p.add_argument("--lstm_layers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.2)
    return p.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    print(f"=== Deney: {args.run_name} ===")
    print(f"Cihaz: {device} | bf16: {use_bf16}")
    print(
        f"DSP  : win={args.win_length}, hop={args.hop_length}, "
        f"n_fft={args.n_fft}, n_mels={args.n_mels}, preemph={args.preemph}"
    )

    extractor = ManualLogMelExtractor(
        sample_rate=16000,
        win_length=args.win_length,
        hop_length=args.hop_length,
        n_fft=args.n_fft,
        n_mels=args.n_mels,
        preemph=args.preemph,
        top_db=80.0,
    )
    empty_filters = extractor.count_empty_mel_filters()
    if empty_filters > 0:
        print(f"UYARI: Bu (n_fft={args.n_fft}, n_mels={args.n_mels}) kombinasyonunda {empty_filters} boş Mel filtresi var!")

    train_ds = TurkishASRDataset("data/cache_16k/train_clean.csv", extractor)
    dev_ds = TurkishASRDataset("data/cache_16k/dev_clean.csv", extractor)
    print(f"Veri : train={len(train_ds)} klip | dev={len(dev_ds)} klip")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=_worker_init,
        collate_fn=collate_batch,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
        persistent_workers=args.workers > 0,
        worker_init_fn=_worker_init,
        collate_fn=collate_batch,
    )

    model = CNNBiLSTMCTC(
        n_mels=args.n_mels,
        lstm_hidden=args.lstm_hidden,
        lstm_layers=args.lstm_layers,
        dropout=args.dropout,
    ).to(device)
    spec_aug = SpecAugment(
        freq_mask_param=max(4, args.n_mels // 6),
        time_mask_param=30,
        num_freq_masks=2,
        num_time_masks=2,
    )

    criterion = nn.CTCLoss(blank=BLANK_IDX, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=args.lr,
        epochs=args.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.1,
    )

    ckpt_dir = Path("checkpoints") / args.run_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    history_path = ckpt_dir / "history.csv"

    best_cer = float("inf")
    history: list[dict] = []

    print(f"Model: {sum(p.numel() for p in model.parameters()):,} parametre\n")

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(
            model, spec_aug, train_loader, criterion, optimizer, scheduler, device, use_bf16
        )
        dev_loss, dev_cer, dev_wer, examples = evaluate(
            model, dev_loader, criterion, device, use_bf16
        )
        sec = time.time() - t0
        cur_lr = optimizer.param_groups[0]["lr"]

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "dev_loss": round(dev_loss, 4),
            "dev_cer": round(dev_cer, 5),
            "dev_wer": round(dev_wer, 5),
            "lr": round(cur_lr, 6),
            "sec": round(sec, 1),
        }
        history.append(row)

        mark = ""
        if dev_cer < best_cer:
            best_cer = dev_cer
            mark = "  <-- EN İYİ"
            torch.save(
                {
                    "epoch": epoch,
                    "model_state": model.state_dict(),
                    "config": vars(args),
                    "dev_cer": dev_cer,
                    "dev_wer": dev_wer,
                },
                ckpt_dir / "best.pt",
            )

        print(
            f"Epoch {epoch:2d}/{args.epochs} ({sec:4.1f}s) | "
            f"Train: {train_loss:.4f} | Dev: {dev_loss:.4f} | "
            f"CER: {dev_cer*100:5.2f}% | WER: {dev_wer*100:5.2f}% | "
            f"LR: {cur_lr:.2e}{mark}"
        )

        # Her 5 epoch'ta ve ilk/son epoch'ta modelin neler yazdığını canlı gör
        if epoch in (1, args.epochs) or epoch % 5 == 0:
            for ref, pred in examples:
                print(f"   GERÇEK: {ref}")
                print(f"   TAHMİN: {pred}")

        # Her epoch sonunda history.csv güncelle (yarıda kesilse bile veri kaybolmasın)
        with open(history_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row.keys()))
            writer.writeheader()
            writer.writerows(history)

    save_training_plot(history, args.run_name)
    print(f"\nEğitim bitti ✓ | En iyi Dev CER: {best_cer*100:.2f}% | Kayıt: {ckpt_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
