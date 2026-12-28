import argparse
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import torch
from jiwer import cer, wer
from torch.utils.data import DataLoader, Dataset

from src.dsp import ManualLogMelExtractor
from src.model import CNNBiLSTMCTC, normalize_log_mel


def _worker_init(_worker_id: int) -> None:
    torch.set_num_threads(1)


def add_awgn(wav: torch.Tensor, snr_db: float, seed: int) -> torch.Tensor:
    """
    Zaman alanında 16 kHz sinyale hedef SNR (dB) değerinde Eklemeli Beyaz Gauss Gürültüsü (AWGN) ekler.
    Formül: SNR_dB = 10 * log10(P_sinyal / P_gürültü) => P_gürültü = P_sinyal / 10^(SNR_dB / 10)
    """
    sig_power = wav.pow(2).mean().clamp(min=1e-12)
    target_noise_power = sig_power / (10.0 ** (snr_db / 10.0))

    gen = torch.Generator(device=wav.device)
    gen.manual_seed(seed)
    noise = torch.randn(wav.shape, generator=gen, dtype=wav.dtype, device=wav.device)
    cur_noise_power = noise.pow(2).mean().clamp(min=1e-12)
    noise = noise * torch.sqrt(target_noise_power / cur_noise_power)
    return wav + noise


class EvalASRDataset(Dataset):
    """Test değerlendirmesi için önbellekteki 16 kHz WAV'ları okur; istenirse AWGN ekler."""

    def __init__(
        self,
        csv_path: str,
        extractor: ManualLogMelExtractor,
        snr_db: float | None = None,
    ):
        df = pd.read_csv(csv_path)
        self.extractor = extractor
        self.snr_db = snr_db
        self.samples: list[dict] = []

        for idx, row in enumerate(df.itertuples(index=False)):
            n_frames = int(row.duration * extractor.sample_rate) // extractor.hop_length + 1
            out_len = CNNBiLSTMCTC.calc_out_length(n_frames)
            if out_len > len(row.text) + 2:
                self.samples.append(
                    {
                        "idx": idx,
                        "wav_path": row.wav_path,
                        "text": row.text,
                        "duration": float(row.duration),
                        "age": str(row.age) if pd.notna(row.age) else "unknown",
                        "gender": str(row.gender) if pd.notna(row.gender) else "unknown",
                    }
                )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        item = self.samples[i]
        data, _ = sf.read(item["wav_path"], dtype="float32")
        wav = torch.from_numpy(data)
        if self.snr_db is not None:
            wav = add_awgn(wav, snr_db=self.snr_db, seed=100_000 + item["idx"])

        with torch.no_grad():
            spec = self.extractor(wav)
            spec = normalize_log_mel(spec)

        return spec, item


def eval_collate(batch):
    n_mels = batch[0][0].shape[0]
    spec_lengths = torch.tensor([item[0].shape[1] for item in batch], dtype=torch.long)
    max_t = int(spec_lengths.max().item())
    specs = torch.zeros(len(batch), 1, n_mels, max_t, dtype=torch.float32)
    metas = []
    for i, (spec, meta) in enumerate(batch):
        specs[i, 0, :, : spec.shape[1]] = spec
        metas.append(meta)
    return specs, spec_lengths, metas


@torch.no_grad()
def run_inference(
    model: CNNBiLSTMCTC,
    csv_path: str,
    extractor: ManualLogMelExtractor,
    device: torch.device,
    use_bf16: bool,
    snr_db: float | None = None,
    batch_size: int = 64,
    workers: int = 10,
) -> list[dict]:
    ds = EvalASRDataset(csv_path, extractor, snr_db=snr_db)
    loader = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        pin_memory=True,
        worker_init_fn=_worker_init,
        collate_fn=eval_collate,
    )
    model.eval()
    rows: list[dict] = []
    for specs, spec_lengths, metas in loader:
        specs = specs.to(device, non_blocking=True)
        spec_lengths = spec_lengths.to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
            log_probs, out_lengths = model(specs, spec_lengths)
        preds = model.greedy_decode(log_probs, out_lengths)
        for meta, pred in zip(metas, preds):
            rows.append(
                {
                    "wav_path": meta["wav_path"],
                    "ref": meta["text"],
                    "pred": pred,
                    "duration": meta["duration"],
                    "age": meta["age"],
                    "gender": meta["gender"],
                }
            )
    return rows


def align_chars(ref: str, hyp: str) -> tuple[int, int, int, list[tuple[str, str]], list[str], list[str]]:
    """
    Karakter düzeyinde dinamik programlama (Levenshtein) hizalaması.
    Döndürür: (substitutions, deletions, insertions, sub_pairs, del_chars, ins_chars)
    """
    n, m = len(ref), len(hyp)
    dp = np.zeros((n + 1, m + 1), dtype=np.int32)
    dp[:, 0] = np.arange(n + 1, dtype=np.int32)
    dp[0, :] = np.arange(m + 1, dtype=np.int32)

    for i in range(1, n + 1):
        rc = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            sub_v = dp[i - 1, j - 1] + cost
            del_v = dp[i - 1, j] + 1
            ins_v = dp[i, j - 1] + 1
            best = sub_v
            if del_v < best:
                best = del_v
            if ins_v < best:
                best = ins_v
            dp[i, j] = best

    # Geri izleme (backtrack)
    i, j = n, m
    subs = dels = inss = 0
    sub_pairs: list[tuple[str, str]] = []
    del_chars: list[str] = []
    ins_chars: list[str] = []

    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref[i - 1] == hyp[j - 1] and dp[i, j] == dp[i - 1, j - 1]:
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i, j] == dp[i - 1, j - 1] + 1:
            subs += 1
            sub_pairs.append((ref[i - 1], hyp[j - 1]))
            i -= 1
            j -= 1
        elif i > 0 and dp[i, j] == dp[i - 1, j] + 1:
            dels += 1
            del_chars.append(ref[i - 1])
            i -= 1
        else:
            inss += 1
            ins_chars.append(hyp[j - 1])
            j -= 1

    return subs, dels, inss, sub_pairs, del_chars, ins_chars


def analyze_errors(rows: list[dict]) -> dict:
    total_chars = 0
    total_s = total_d = total_i = 0
    sub_counter: Counter[tuple[str, str]] = Counter()
    undirected_counter: Counter[tuple[str, str]] = Counter()
    del_counter: Counter[str] = Counter()
    ins_counter: Counter[str] = Counter()

    per_clip = []
    for r in rows:
        ref, pred = r["ref"], r["pred"]
        s, d, ins, sp, dc, ic = align_chars(ref, pred)
        total_chars += len(ref)
        total_s += s
        total_d += d
        total_i += ins
        sub_counter.update(sp)
        for a, b in sp:
            pair = tuple(sorted((a, b)))
            undirected_counter[pair] += 1
        del_counter.update(dc)
        ins_counter.update(ic)
        clip_cer = (s + d + ins) / max(len(ref), 1)
        per_clip.append({**r, "clip_cer": round(clip_cer, 4), "S": s, "D": d, "I": ins})

    # Türkçe akustik olarak kritik harf çiftleri özeti
    phoneme_pairs = [
        ("p", "b"),
        ("t", "d"),
        ("k", "g"),
        ("c", "ç"),
        ("s", "ş"),
        ("f", "v"),
        ("ı", "i"),
        ("o", "ö"),
        ("u", "ü"),
        ("a", "e"),
        ("a", "o"),
        ("e", "i"),
        ("m", "n"),
        ("l", "r"),
        ("ğ", "y"),
    ]
    phoneme_summary = []
    for a, b in phoneme_pairs:
        a_to_b = sub_counter[(a, b)]
        b_to_a = sub_counter[(b, a)]
        phoneme_summary.append(
            {
                "pair": f"{a} ↔ {b}",
                "a_to_b": a_to_b,
                "b_to_a": b_to_a,
                "total": a_to_b + b_to_a,
            }
        )
    phoneme_summary.sort(key=lambda x: x["total"], reverse=True)

    return {
        "total_ref_chars": total_chars,
        "substitutions": total_s,
        "deletions": total_d,
        "insertions": total_i,
        "sdi_cer": (total_s + total_d + total_i) / max(total_chars, 1),
        "space_deletions": del_counter[" "],
        "space_insertions": ins_counter[" "],
        "top_directed_subs": [
            {"ref": a, "pred": b, "count": cnt}
            for (a, b), cnt in sub_counter.most_common(25)
        ],
        "top_undirected_subs": [
            {"pair": f"{a} ↔ {b}", "count": cnt}
            for (a, b), cnt in undirected_counter.most_common(20)
        ],
        "top_deletions": [{"char": repr(c), "count": cnt} for c, cnt in del_counter.most_common(12)],
        "top_insertions": [{"char": repr(c), "count": cnt} for c, cnt in ins_counter.most_common(12)],
        "phoneme_pairs": phoneme_summary,
        "per_clip": per_clip,
    }


def compute_demographics(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    def _group_stats(col: str, order: list[str] | None = None) -> pd.DataFrame:
        buckets: dict[str, list[dict]] = defaultdict(list)
        for r in rows:
            buckets[r[col]].append(r)
        out = []
        total_n = len(rows)
        keys = list(buckets.keys())
        if order:
            ordered = [k for k in order if k in buckets]
            extras = sorted(k for k in keys if k not in order)
            keys = ordered + extras
        else:
            keys = sorted(keys, key=lambda k: len(buckets[k]), reverse=True)
        for k in keys:
            grp = buckets[k]
            refs = [x["ref"] for x in grp]
            preds = [x["pred"] for x in grp]
            out.append(
                {
                    "group_type": col,
                    "group": k,
                    "clips": len(grp),
                    "share_pct": round(100.0 * len(grp) / total_n, 2),
                    "hours": round(sum(x["duration"] for x in grp) / 3600.0, 2),
                    "cer": round(cer(refs, preds), 5),
                    "wer": round(wer(refs, preds), 5),
                }
            )
        return pd.DataFrame(out)

    gender_order = ["male_masculine", "female_feminine", "unknown"]
    age_order = [
        "teens",
        "twenties",
        "thirties",
        "fourties",
        "fifties",
        "sixties",
        "seventies",
        "eighties",
        "nineties",
        "unknown",
    ]
    return _group_stats("gender", gender_order), _group_stats("age", age_order)


def plot_demographics(gender_df: pd.DataFrame, age_df: pd.DataFrame, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), constrained_layout=True)

    # Cinsiyet
    g_labels = {
        "male_masculine": "Erkek",
        "female_feminine": "Kadın",
        "unknown": "Belirtilmemiş",
    }
    x1 = np.arange(len(gender_df))
    w = 0.36
    b1 = ax1.bar(x1 - w / 2, gender_df["cer"] * 100, w, label="CER (%)", color="#2b6cb0")
    b2 = ax1.bar(x1 + w / 2, gender_df["wer"] * 100, w, label="WER (%)", color="#dd6b20")
    ax1.set_xticks(x1)
    ax1.set_xticklabels(
        [f"{g_labels.get(g, g)}\n(n={n})" for g, n in zip(gender_df["group"], gender_df["clips"])]
    )
    ax1.set_ylabel("Hata Oranı (%)")
    ax1.set_title("Cinsiyete Göre Test CER / WER")
    ax1.set_ylim(0, max(gender_df["wer"].max() * 100 + 14, 95))
    ax1.grid(axis="y", alpha=0.3)
    ax1.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8)

    # Yaş (en az 10 klibi olan gruplar)
    age_plot = age_df[age_df["clips"] >= 10].reset_index(drop=True)
    a_labels = {
        "teens": "10'lar",
        "twenties": "20'ler",
        "thirties": "30'lar",
        "fourties": "40'lar",
        "fifties": "50'ler",
        "sixties": "60'lar",
        "seventies": "70'ler",
        "eighties": "80'ler",
        "unknown": "Bilinmiyor",
    }
    x2 = np.arange(len(age_plot))
    b3 = ax2.bar(x2 - w / 2, age_plot["cer"] * 100, w, label="CER (%)", color="#2b6cb0")
    b4 = ax2.bar(x2 + w / 2, age_plot["wer"] * 100, w, label="WER (%)", color="#dd6b20")
    ax2.set_xticks(x2)
    ax2.set_xticklabels(
        [f"{a_labels.get(a, a)}\n(n={n})" for a, n in zip(age_plot["group"], age_plot["clips"])],
        fontsize=8.5,
    )
    ax2.set_ylabel("Hata Oranı (%)")
    ax2.set_title("Yaş Grubuna Göre Test CER / WER (n ≥ 10)")
    ax2.set_ylim(0, max(age_plot["wer"].max() * 100 + 14, 95))
    ax2.grid(axis="y", alpha=0.3)
    ax2.legend()
    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_snr_curve(snr_df: pd.DataFrame, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8), constrained_layout=True)
    x = np.arange(len(snr_df))
    ax.plot(x, snr_df["cer"] * 100, marker="o", linewidth=2.2, markersize=7, label="Test CER (%)", color="#2b6cb0")
    ax.plot(x, snr_df["wer"] * 100, marker="s", linewidth=2.2, markersize=7, label="Test WER (%)", color="#dd6b20")

    for xi, c_val, w_val in zip(x, snr_df["cer"] * 100, snr_df["wer"] * 100):
        cer_offset = -16 if (w_val - c_val) < 12 else 8
        ax.annotate(f"{c_val:.1f}%", (xi, c_val), textcoords="offset points", xytext=(0, cer_offset), ha="center", fontsize=9, color="#2b6cb0", fontweight="bold")
        ax.annotate(f"{w_val:.1f}%", (xi, w_val), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9, color="#dd6b20", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(snr_df["snr_label"])
    ax.set_xlabel("Sinyal-Gürültü Oranı (AWGN SNR)")
    ax.set_ylabel("Hata Oranı (%)")
    ax.set_title("AWGN Gürültü Şiddetine Göre Tanıma Performansı (test_clean.csv, n=11.842)")
    ax.set_ylim(0, max(snr_df["wer"].max() * 100 + 15, 110))
    ax.grid(alpha=0.3)
    ax.legend()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_awgn_spectrograms(
    model: CNNBiLSTMCTC,
    extractor: ManualLogMelExtractor,
    sample_clip: dict,
    device: torch.device,
    use_bf16: bool,
    out_path: Path,
) -> None:
    """Aynı test klibini Temiz (∞ dB), 10 dB ve 0 dB AWGN altında dalga formu + Log-Mel + model tahmini ile çizer."""
    data, _ = sf.read(sample_clip["wav_path"], dtype="float32")
    clean_wav = torch.from_numpy(data)
    snrs = [(None, "Temiz (SNR = ∞ dB)"), (10.0, "Orta Gürültü (SNR = 10 dB)"), (0.0, "Ağır Gürültü (SNR = 0 dB)")]

    fig, axes = plt.subplots(3, 2, figsize=(13, 8.5), constrained_layout=True)
    t_axis = np.arange(len(clean_wav)) / 16000.0

    for row_i, (snr_val, title) in enumerate(snrs):
        wav = clean_wav if snr_val is None else add_awgn(clean_wav, snr_val, seed=777)
        with torch.no_grad():
            raw_spec = extractor(wav)
            norm_spec = normalize_log_mel(raw_spec).unsqueeze(0).unsqueeze(0).to(device)
            slens = torch.tensor([raw_spec.shape[1]], dtype=torch.long, device=device)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                lp, ol = model(norm_spec, slens)
            pred = model.greedy_decode(lp, ol)[0]
        clip_cer = cer(sample_clip["ref"], pred) * 100

        ax_w = axes[row_i, 0]
        ax_w.plot(t_axis, wav.numpy(), linewidth=0.5, color="#1a365d")
        ax_w.set_title(f"{title} — Dalga Formu")
        ax_w.set_ylabel("Genlik")
        ax_w.set_ylim(-1.6, 1.6)
        ax_w.grid(alpha=0.25)
        if row_i == 2:
            ax_w.set_xlabel("Zaman (sn)")

        ax_s = axes[row_i, 1]
        im = ax_s.imshow(raw_spec.numpy(), origin="lower", aspect="auto", cmap="magma")
        ax_s.set_title(f"{title} — Log-Mel | CER: %{clip_cer:.1f}\nTahmin: \"{pred}\"", fontsize=9.5)
        ax_s.set_ylabel("Mel Bandı")
        fig.colorbar(im, ax=ax_s, label="dB")
        if row_i == 2:
            ax_s.set_xlabel("Zaman Karesi (1 kare = 10 ms)")

    fig.suptitle(f"AWGN Gürültü Etkisi — Gerçek Cümle: \"{sample_clip['ref']}\"", fontsize=11.5, fontweight="bold")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_confusion_pairs(err_stats: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.0), constrained_layout=True)

    # Sol: En sık 15 harf değişimi (yönsüz çiftler)
    top_pairs = err_stats["top_undirected_subs"][:15][::-1]
    labels = []
    for p in top_pairs:
        left, right = p["pair"].split(" ↔ ")
        left = "␣" if left == " " else left
        right = "␣" if right == " " else right
        labels.append(f"{left} ↔ {right}")
    counts = [p["count"] for p in top_pairs]
    ax1.barh(labels, counts, color="#2b6cb0")
    ax1.set_xlabel("Karışma Sayısı (test_clean.csv)")
    ax1.set_title("En Sık Karışan 15 Karakter Çifti")
    ax1.grid(axis="x", alpha=0.3)
    for idx, val in enumerate(counts):
        ax1.text(val + max(counts) * 0.01, idx, str(val), va="center", fontsize=8.5)

    # Sağ: Hata bileşenleri (S / D / I)
    comp_labels = ["Değiştirme\n(Substitution)", "Silme\n(Deletion)", "Ekleme\n(Insertion)"]
    comp_vals = [err_stats["substitutions"], err_stats["deletions"], err_stats["insertions"]]
    total_err = sum(comp_vals)
    colors = ["#2b6cb0", "#c53030", "#dd6b20"]
    bars = ax2.bar(comp_labels, comp_vals, color=colors, width=0.55)
    ax2.set_ylabel("Karakter Hata Sayısı")
    ax2.set_title(f"Karakter Hata Dağılımı (Toplam: {total_err:,} / {err_stats['total_ref_chars']:,} harf)")
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_ylim(0, max(comp_vals) * 1.18)
    for bar, v in zip(bars, comp_vals):
        pct = 100.0 * v / max(total_err, 1)
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            v + max(comp_vals) * 0.02,
            f"{v:,}\n(%{pct:.1f})",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Faz 4: Test, Demografi, AWGN Gürültü ve Hata Analizi")
    p.add_argument("--checkpoint", type=str, default="checkpoints/baseline/best.pt")
    p.add_argument("--csv", type=str, default="data/cache_16k/test_clean.csv")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--prefix", type=str, default="baseline")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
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
    model = CNNBiLSTMCTC(
        n_mels=cfg["n_mels"],
        lstm_hidden=cfg["lstm_hidden"],
        lstm_layers=cfg["lstm_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()

    Path("results").mkdir(exist_ok=True)
    Path("plots").mkdir(exist_ok=True)

    print(f"=== Faz 4 Değerlendirme: {args.checkpoint} (Epoch {ckpt['epoch']}) ===")
    print(f"DSP: win={cfg['win_length']}, hop={cfg['hop_length']}, n_fft={cfg['n_fft']}, n_mels={cfg['n_mels']}, preemph={cfg['preemph']}")

    # 1) Temiz test değerlendirmesi
    t0 = time.time()
    clean_rows = run_inference(model, args.csv, extractor, device, use_bf16, snr_db=None, batch_size=args.batch_size, workers=args.workers)
    clean_refs = [r["ref"] for r in clean_rows]
    clean_preds = [r["pred"] for r in clean_rows]
    test_cer = cer(clean_refs, clean_preds)
    test_wer = wer(clean_refs, clean_preds)
    exact_match = sum(1 for a, b in zip(clean_refs, clean_preds) if a == b) / len(clean_rows)
    total_hours = sum(r["duration"] for r in clean_rows) / 3600.0
    print(f"\n[1] Temiz Test ({len(clean_rows)} klip | {total_hours:.2f} saat | {time.time()-t0:.1f} sn):")
    print(f"    Test CER    : {test_cer*100:.2f}%")
    print(f"    Test WER    : {test_wer*100:.2f}%")
    print(f"    Tam Eşleşme : {exact_match*100:.2f}%")

    # 2) Demografik kırılım
    gender_df, age_df = compute_demographics(clean_rows)
    demo_df = pd.concat([gender_df, age_df], ignore_index=True)
    demo_df.to_csv(f"results/{args.prefix}_demographics.csv", index=False)
    plot_demographics(gender_df, age_df, Path("plots/demographic_cer_wer.png"))
    print("\n[2] Demografik Kırılım (Cinsiyet):")
    for r in gender_df.itertuples(index=False):
        print(f"    {r.group:18s}: n={r.clips:5d} (%{r.share_pct:5.2f}) | CER={r.cer*100:5.2f}% | WER={r.wer*100:5.2f}%")
    print("    Demografik Kırılım (Yaş):")
    for r in age_df.itertuples(index=False):
        print(f"    {r.group:18s}: n={r.clips:5d} (%{r.share_pct:5.2f}) | CER={r.cer*100:5.2f}% | WER={r.wer*100:5.2f}%")

    # 3) AWGN Gürültü Testi (SNR = ∞, 20, 10, 5, 0 dB)
    snr_records = [
        {
            "snr_db": math.inf,
            "snr_label": "Temiz (∞ dB)",
            "cer": round(test_cer, 5),
            "wer": round(test_wer, 5),
        }
    ]
    print("\n[3] AWGN Gürültü Testi (SNR vs CER / WER):")
    print(f"    Temiz (∞ dB) : CER={test_cer*100:5.2f}% | WER={test_wer*100:5.2f}%")
    for snr_db in [20.0, 10.0, 5.0, 0.0]:
        t1 = time.time()
        noisy_rows = run_inference(model, args.csv, extractor, device, use_bf16, snr_db=snr_db, batch_size=args.batch_size, workers=args.workers)
        n_cer = cer([r["ref"] for r in noisy_rows], [r["pred"] for r in noisy_rows])
        n_wer = wer([r["ref"] for r in noisy_rows], [r["pred"] for r in noisy_rows])
        snr_records.append(
            {
                "snr_db": snr_db,
                "snr_label": f"{int(snr_db)} dB",
                "cer": round(n_cer, 5),
                "wer": round(n_wer, 5),
            }
        )
        print(f"    SNR = {int(snr_db):2d} dB  : CER={n_cer*100:5.2f}% | WER={n_wer*100:5.2f}% ({time.time()-t1:.1f} sn)")

    snr_df = pd.DataFrame(snr_records)
    snr_df.to_csv(f"results/{args.prefix}_snr.csv", index=False)
    plot_snr_curve(snr_df, Path("plots/snr_vs_cer_wer.png"))

    # 4) Hata ve fonem karışıklık analizi
    print("\n[4] Karakter Düzeyi Hata ve Fonem Karışıklık Analizi hesaplanıyor...")
    err_stats = analyze_errors(clean_rows)
    pd.DataFrame(err_stats["phoneme_pairs"]).to_csv(f"results/{args.prefix}_phoneme_pairs.csv", index=False)
    pd.DataFrame(err_stats["top_directed_subs"]).to_csv(f"results/{args.prefix}_confusion_pairs.csv", index=False)
    plot_confusion_pairs(err_stats, Path("plots/confusion_pairs.png"))

    # Temsili örnekler (en iyi, medyan, zor)
    per_clip_df = pd.DataFrame(err_stats["per_clip"]).sort_values("clip_cer").reset_index(drop=True)
    # Spektrogram karşılaştırması için temizde iyi tanınan 3.5-5.5 sn uzunluğunda güzel bir Türkçe cümle seç
    cand = per_clip_df[
        (per_clip_df["duration"] >= 3.5)
        & (per_clip_df["duration"] <= 5.5)
        & (per_clip_df["clip_cer"] <= 0.08)
        & (per_clip_df["ref"].str.len() >= 30)
    ]
    sample_clip = cand.iloc[0].to_dict() if len(cand) > 0 else per_clip_df.iloc[len(per_clip_df) // 4].to_dict()
    plot_awgn_spectrograms(model, extractor, sample_clip, device, use_bf16, Path("plots/awgn_spectrogram_comparison.png"))

    # Rapor için 15 örnek seç (5 mükemmel, 5 tipik ~%15-25 CER, 5 zor ~%40-60 CER)
    ex_good = per_clip_df[(per_clip_df["clip_cer"] == 0.0) & (per_clip_df["ref"].str.len() >= 25)].head(5)
    ex_mid = per_clip_df[(per_clip_df["clip_cer"] >= 0.15) & (per_clip_df["clip_cer"] <= 0.25) & (per_clip_df["ref"].str.len() >= 25)].head(5)
    ex_hard = per_clip_df[(per_clip_df["clip_cer"] >= 0.40) & (per_clip_df["clip_cer"] <= 0.60) & (per_clip_df["ref"].str.len() >= 25)].head(5)
    examples_df = pd.concat([ex_good, ex_mid, ex_hard], ignore_index=True)
    examples_df[["wav_path", "ref", "pred", "clip_cer", "S", "D", "I", "age", "gender"]].to_csv(
        f"results/{args.prefix}_error_examples.csv", index=False
    )

    print(f"    Toplam Referans Karakter : {err_stats['total_ref_chars']:,}")
    print(
        f"    Değiştirme (S): {err_stats['substitutions']:,} | "
        f"Silme (D): {err_stats['deletions']:,} | "
        f"Ekleme (I): {err_stats['insertions']:,} | "
        f"Hizalama CER: {err_stats['sdi_cer']*100:.2f}%"
    )
    print(f"    Boşluk Silme: {err_stats['space_deletions']:,} | Boşluk Ekleme: {err_stats['space_insertions']:,}")
    print("    Türkçe Kritik Fonem Çiftleri (Top 10):")
    for pp in err_stats["phoneme_pairs"][:10]:
        print(f"      {pp['pair']}: toplam {pp['total']:4d}  ({pp['a_to_b']} / {pp['b_to_a']})")

    # Tüm özeti JSON olarak kaydet
    summary = {
        "checkpoint": args.checkpoint,
        "best_epoch": int(ckpt["epoch"]),
        "config": cfg,
        "test_clips": len(clean_rows),
        "test_hours": round(total_hours, 2),
        "test_cer": round(test_cer, 5),
        "test_wer": round(test_wer, 5),
        "exact_match_rate": round(exact_match, 5),
        "snr_curve": [
            {**rec, "snr_db": None if math.isinf(rec["snr_db"]) else rec["snr_db"]}
            for rec in snr_records
        ],
        "error_breakdown": {
            "total_ref_chars": err_stats["total_ref_chars"],
            "substitutions": err_stats["substitutions"],
            "deletions": err_stats["deletions"],
            "insertions": err_stats["insertions"],
            "space_deletions": err_stats["space_deletions"],
            "space_insertions": err_stats["space_insertions"],
            "phoneme_pairs": err_stats["phoneme_pairs"],
            "top_undirected_subs": err_stats["top_undirected_subs"][:15],
        },
        "awgn_sample_clip": {
            "wav_path": sample_clip["wav_path"],
            "ref": sample_clip["ref"],
            "clean_pred": sample_clip["pred"],
        },
    }
    with open(f"results/{args.prefix}_eval.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\nFaz 4 değerlendirmesi tamamlandı ✓")
    print("Üretilen grafikler: plots/demographic_cer_wer.png, plots/snr_vs_cer_wer.png, plots/awgn_spectrogram_comparison.png, plots/confusion_pairs.png")


if __name__ == "__main__":
    main()
