import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from jiwer import cer, wer

from evaluate import run_inference
from src.dsp import ManualLogMelExtractor
from src.model import CNNBiLSTMCTC

ABLATION_RUNS = [
    ("baseline", "baseline\nwin=400\nmel=80, pre=.97"),
    ("win256", "win256\nwin=256 (16ms)\n2 boş filtre"),
    ("win800", "win800\nwin=800 (50ms)\nn_fft=1024"),
    ("mel40", "mel40\nn_mels=40\n3.45M param"),
    ("mel128", "mel128\nn_mels=128\n1 boş filtre"),
    ("nopre", "nopre\npreemph=0.0\nwin=400, mel=80"),
]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    Path("results").mkdir(exist_ok=True)
    Path("plots").mkdir(exist_ok=True)

    summary_rows = []
    histories: dict[str, pd.DataFrame] = {}

    # Spektrogram karşılaştırması için temiz test setinden tek bir örnek klip al
    test_df = pd.read_csv("data/cache_16k/test_clean.csv")
    sample_row = test_df[(test_df["duration"] >= 3.5) & (test_df["duration"] <= 5.0)].iloc[0]
    sample_wav_data, _ = sf.read(sample_row["wav_path"], dtype="float32")
    sample_wav = torch.from_numpy(sample_wav_data)
    specs_for_plot: list[tuple[str, str, np.ndarray]] = []

    print("=== Faz 5: 6 DSP Konfigürasyonu Birleşik Değerlendirme ===\n")
    for run_name, short_label in ABLATION_RUNS:
        ckpt_path = Path("checkpoints") / run_name / "best.pt"
        hist_path = Path("checkpoints") / run_name / "history.csv"
        if not ckpt_path.exists():
            print(f"[ATLANDI] {ckpt_path} bulunamadı.")
            continue

        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = ckpt["config"]
        extractor = ManualLogMelExtractor(
            sample_rate=16000,
            win_length=cfg["win_length"],
            hop_length=cfg["hop_length"],
            n_fft=cfg["n_fft"],
            n_mels=cfg["n_mels"],
            preemph=cfg["preemph"],
            top_db=80.0,
        )
        empty_mel = extractor.count_empty_mel_filters()
        model = CNNBiLSTMCTC(
            n_mels=cfg["n_mels"],
            lstm_hidden=cfg["lstm_hidden"],
            lstm_layers=cfg["lstm_layers"],
            dropout=cfg["dropout"],
        ).to(device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        n_params = sum(p.numel() for p in model.parameters())

        # Aynı örnek ses için Log-Mel spektrogramını çıkar
        with torch.no_grad():
            sp = extractor(sample_wav).numpy()
        specs_for_plot.append((run_name, f"{run_name} (win={cfg['win_length']}, n_fft={cfg['n_fft']}, mel={cfg['n_mels']}, pre={cfg['preemph']})", sp))

        # Test seti (11.842 klip) üzerinde değerlendir
        t0 = time.time()
        test_rows = run_inference(
            model,
            "data/cache_16k/test_clean.csv",
            extractor,
            device,
            use_bf16,
            snr_db=None,
            batch_size=64,
            workers=10,
        )
        test_cer = cer([r["ref"] for r in test_rows], [r["pred"] for r in test_rows])
        test_wer = wer([r["ref"] for r in test_rows], [r["pred"] for r in test_rows])

        if hist_path.exists():
            histories[run_name] = pd.read_csv(hist_path)

        row = {
            "run_name": run_name,
            "label": short_label.replace("\n", " "),
            "win_length": cfg["win_length"],
            "win_ms": round(cfg["win_length"] / 16.0, 1),
            "n_fft": cfg["n_fft"],
            "n_mels": cfg["n_mels"],
            "preemph": cfg["preemph"],
            "empty_mel_filters": empty_mel,
            "params": n_params,
            "best_epoch": int(ckpt["epoch"]),
            "dev_cer": round(float(ckpt["dev_cer"]), 5),
            "dev_wer": round(float(ckpt["dev_wer"]), 5),
            "test_cer": round(float(test_cer), 5),
            "test_wer": round(float(test_wer), 5),
        }
        summary_rows.append(row)
        print(
            f"  {run_name:10s} | win={cfg['win_length']:3d} n_fft={cfg['n_fft']:4d} "
            f"mel={cfg['n_mels']:3d} pre={cfg['preemph']:.2f} empty={empty_mel} | "
            f"Dev CER={row['dev_cer']*100:5.2f}% WER={row['dev_wer']*100:5.2f}% | "
            f"Test CER={row['test_cer']*100:5.2f}% WER={row['test_wer']*100:5.2f}% ({time.time()-t0:.1f}s)"
        )

    df = pd.DataFrame(summary_rows)
    df.to_csv("results/ablation_summary.csv", index=False)
    with open("results/ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, ensure_ascii=False, indent=2)

    # 1) Çubuk grafik: Dev vs Test CER ve WER karşılaştırması
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.2), constrained_layout=True)
    x = np.arange(len(df))
    w = 0.36
    xlabels = [dict(ABLATION_RUNS)[r] for r in df["run_name"]]

    b1 = ax1.bar(x - w / 2, df["dev_cer"] * 100, w, label="Dev CER (%)", color="#4299e1")
    b2 = ax1.bar(x + w / 2, df["test_cer"] * 100, w, label="Test CER (%)", color="#1a365d")
    ax1.set_xticks(x)
    ax1.set_xticklabels(xlabels, fontsize=8)
    ax1.set_ylabel("CER (%)")
    ax1.set_title("DSP Parametre Ablasyonu — Karakter Hata Oranı (CER)")
    ax1.set_ylim(0, max(df["test_cer"].max() * 100 + 6, 32))
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.4, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    b3 = ax2.bar(x - w / 2, df["dev_wer"] * 100, w, label="Dev WER (%)", color="#ed8936")
    b4 = ax2.bar(x + w / 2, df["test_wer"] * 100, w, label="Test WER (%)", color="#9c4221")
    ax2.set_xticks(x)
    ax2.set_xticklabels(xlabels, fontsize=8)
    ax2.set_ylabel("WER (%)")
    ax2.set_title("DSP Parametre Ablasyonu — Kelime Hata Oranı (WER)")
    ax2.set_ylim(0, max(df["test_wer"].max() * 100 + 10, 90))
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    fig.savefig("plots/ablation_comparison.png", dpi=150)
    plt.close(fig)

    # 2) Öğrenme eğrileri: 6 ablasyonun Dev CER & Dev Loss eğrileri tek grafikte
    if histories:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)
        for run_name, _ in ABLATION_RUNS:
            if run_name in histories:
                hdf = histories[run_name]
                lw = 2.4 if run_name == "baseline" else 1.6
                ax1.plot(hdf["epoch"], hdf["dev_cer"] * 100, label=run_name, linewidth=lw)
                ax2.plot(hdf["epoch"], hdf["dev_loss"], label=run_name, linewidth=lw)
        ax1.set_title("Ablasyon Deneyleri — Dev CER (%) Eğrileri")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Dev CER (%)")
        ax1.grid(alpha=0.3)
        ax1.legend()

        ax2.set_title("Ablasyon Deneyleri — Dev CTC Loss Eğrileri")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Dev Loss")
        ax2.grid(alpha=0.3)
        ax2.legend()
        fig.savefig("plots/ablation_curves.png", dpi=150)
        plt.close(fig)

    # 3) Aynı sesin 6 farklı DSP parametresiyle Log-Mel spektrogramı (2x3)
    if specs_for_plot:
        fig, axes = plt.subplots(2, 3, figsize=(14, 7.2), constrained_layout=True)
        for ax, (rname, title, sp) in zip(axes.flat, specs_for_plot):
            im = ax.imshow(sp, origin="lower", aspect="auto", cmap="magma")
            ax.set_title(title, fontsize=9)
            ax.set_xlabel("Zaman Karesi (10 ms)")
            ax.set_ylabel("Mel Bandı")
            fig.colorbar(im, ax=ax, label="dB", fraction=0.046, pad=0.03)
        fig.suptitle(f"Aynı Ses Klibi Üzerinde DSP Parametrelerinin Etkisi — \"{sample_row['text']}\"", fontsize=11, fontweight="bold")
        fig.savefig("plots/ablation_spectrograms.png", dpi=150)
        plt.close(fig)

    print("\nAblasyon özeti tamamlandı ✓")
    print("Kaydedildi: results/ablation_summary.csv, plots/ablation_comparison.png, plots/ablation_curves.png, plots/ablation_spectrograms.png")


if __name__ == "__main__":
    main()
