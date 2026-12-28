import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from jiwer import cer, wer

from src.dsp import (
    ManualLogMelExtractor,
    load_audio_raw,
    manual_resample,
    manual_to_mono_and_normalize,
)
from src.model import CNNBiLSTMCTC, normalize_log_mel
from src.text_utils import clean_text

AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}


def load_sentences(path: Path) -> dict[int, tuple[str, str]]:
    """
    sentences.txt dosyasını {cümle_no: (konuşmacı, temiz_metin)} sözlüğüne yükler.
    Desteklenen biçimler:
      01 | K1 | Cümle metni
      01 | Cümle metni
    """
    mapping: dict[int, tuple[str, str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) >= 3:
            idx = int(parts[0])
            speaker = parts[1]
            raw_text = parts[2]
        elif len(parts) == 2:
            idx = int(parts[0])
            speaker = "K1"
            raw_text = parts[1]
        else:
            idx = len(mapping) + 1
            speaker = "K1"
            raw_text = parts[0]

        cleaned = clean_text(raw_text)
        if cleaned is None:
            raise ValueError(f"sentences.txt satır {idx} temizlenemedi (rakam/yabancı harf var): {raw_text}")
        mapping[idx] = (speaker, cleaned)
    return mapping


def parse_condition_and_id(audio_path: Path, root: Path) -> tuple[str, str | None, int | None]:
    """
    Dosya konumundan ortam grubunu, varsa klasördeki konuşmacıyı ve cümle numarasını çıkarır.
    Örnekler:
      my_recordings/quiet/01.wav        -> ('quiet', None, 1)
      my_recordings/noisy/noisy_05.m4a  -> ('noisy', None, 5)
      my_recordings/k1_quiet/01.wav     -> ('quiet', 'K1', 1)
      my_recordings/k2_noisy/05.m4a     -> ('noisy', 'K2', 5)
    """
    rel = audio_path.relative_to(root)
    stem = audio_path.stem.lower()
    folder_spk: str | None = None

    if len(rel.parts) >= 2:
        raw_cond = rel.parts[0].lower()
    else:
        prefix = re.split(r"[_\-\d]+", stem)[0]
        raw_cond = prefix if prefix else "default"

    m_spk = re.match(r"^(k\d+|spk\d+|speaker\d+)[_\-](.+)$", raw_cond)
    if m_spk:
        folder_spk = m_spk.group(1).upper()
        cond = m_spk.group(2)
    else:
        cond = raw_cond

    m = re.search(r"(\d+)", stem)
    sent_id = int(m.group(1)) if m else None
    return cond, folder_spk, sent_id


def load_model_and_extractor(ckpt_path: str, device: torch.device):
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
    model = CNNBiLSTMCTC(
        n_mels=cfg["n_mels"],
        lstm_hidden=cfg["lstm_hidden"],
        lstm_layers=cfg["lstm_layers"],
        dropout=cfg["dropout"],
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, extractor, cfg


@torch.no_grad()
def transcribe_file(
    audio_path: Path,
    model: CNNBiLSTMCTC,
    extractor: ManualLogMelExtractor,
    device: torch.device,
) -> dict:
    """Tek ses dosyasını tamamen sıfırdan src/dsp.py hattıyla işler ve metne dönüştürür."""
    raw, orig_sr = load_audio_raw(str(audio_path))
    mono = manual_to_mono_and_normalize(raw)
    wav_16k = manual_resample(mono, orig_sr=orig_sr, target_sr=extractor.sample_rate)
    raw_spec = extractor(wav_16k)
    norm_spec = normalize_log_mel(raw_spec).unsqueeze(0).unsqueeze(0).to(device)
    slens = torch.tensor([raw_spec.shape[1]], dtype=torch.long, device=device)

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
        log_probs, out_lengths = model(norm_spec, slens)
    pred = model.greedy_decode(log_probs, out_lengths)[0]
    return {
        "orig_sr": orig_sr,
        "duration": len(wav_16k) / float(extractor.sample_rate),
        "pred": pred,
        "raw_spec": raw_spec.cpu().numpy(),
    }


def _summarize_group(items: list[dict], label: str) -> dict:
    refs = [x["ref"] for x in items]
    preds = [x["pred"] for x in items]
    return {
        "group": label,
        "clips": len(items),
        "cer": round(cer(refs, preds), 5),
        "wer": round(wer(refs, preds), 5),
    }


def plot_comparison(
    bar_rows: list[dict],
    matched_pair: tuple[dict, dict] | None,
    out_path: Path,
) -> None:
    """Ortam × Konuşmacı CER/WER çubuk grafiği + varsa aynı cümlenin sessiz vs gürültülü spektrogramı."""
    if matched_pair is not None:
        fig = plt.figure(figsize=(13.5, 8.4), constrained_layout=True)
        gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.1])
        ax_bar = fig.add_subplot(gs[0, :])
        ax_q = fig.add_subplot(gs[1, 0])
        ax_n = fig.add_subplot(gs[1, 1])
    else:
        fig, ax_bar = plt.subplots(figsize=(10, 4.6), constrained_layout=True)
        ax_q = ax_n = None

    x = np.arange(len(bar_rows))
    w = 0.34
    cers = [r["cer"] * 100 for r in bar_rows]
    wers = [r["wer"] * 100 for r in bar_rows]
    b1 = ax_bar.bar(x - w / 2, cers, w, label="CER (%)", color="#2b6cb0")
    b2 = ax_bar.bar(x + w / 2, wers, w, label="WER (%)", color="#dd6b20")
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([f"{r['group']}\n(n={r['clips']})" for r in bar_rows], fontsize=9)
    ax_bar.set_ylabel("Hata Oranı (%)")
    ax_bar.set_title("Kendi Ses Kayıtları (2 Kişilik Diyalog) — Ortam ve Konuşmacı Karşılaştırması")
    ax_bar.set_ylim(0, max(max(wers, default=50) + 15, 100))
    ax_bar.grid(axis="y", alpha=0.3)
    ax_bar.legend()
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    if matched_pair is not None and ax_q is not None and ax_n is not None:
        q_item, n_item = matched_pair
        im1 = ax_q.imshow(q_item["raw_spec"], origin="lower", aspect="auto", cmap="magma")
        ax_q.set_title(
            f"Sessiz Ortam ({q_item['speaker']}, Cümle #{q_item['sent_id']}) | CER: %{q_item['cer']*100:.1f}\n"
            f"Tahmin: \"{q_item['pred']}\"",
            fontsize=9,
        )
        ax_q.set_xlabel("Zaman Karesi (10 ms)")
        ax_q.set_ylabel("Mel Bandı")
        fig.colorbar(im1, ax=ax_q, label="dB")

        im2 = ax_n.imshow(n_item["raw_spec"], origin="lower", aspect="auto", cmap="magma")
        ax_n.set_title(
            f"Gürültülü Ortam ({n_item['speaker']}, Cümle #{n_item['sent_id']}) | CER: %{n_item['cer']*100:.1f}\n"
            f"Tahmin: \"{n_item['pred']}\"",
            fontsize=9,
        )
        ax_n.set_xlabel("Zaman Karesi (10 ms)")
        ax_n.set_ylabel("Mel Bandı")
        fig.colorbar(im2, ax=ax_n, label="dB")
        fig.suptitle(f"Gerçek Cümle: \"{q_item['ref']}\"", fontsize=10.5, fontweight="bold")

    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Faz 6: Kendi ses kayıtlarını sıfırdan DSP + CNN-BiLSTM-CTC ile değerlendir")
    p.add_argument("--recordings_dir", type=str, default="my_recordings")
    p.add_argument("--sentences", type=str, default="my_recordings/sentences.txt")
    p.add_argument("--checkpoint", type=str, default="checkpoints/baseline/best.pt")
    p.add_argument("--single", type=str, default=None, help="Tek bir ses dosyasını anlık çöz")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, extractor, _ = load_model_and_extractor(args.checkpoint, device)

    if args.single:
        res = transcribe_file(Path(args.single), model, extractor, device)
        print(f"Dosya   : {args.single} ({res['orig_sr']} Hz -> 16000 Hz, {res['duration']:.2f} sn)")
        print(f"TAHMİN  : {res['pred']}")
        return

    rec_root = Path(args.recordings_dir)
    sent_map = load_sentences(Path(args.sentences))
    audio_files = sorted(f for f in rec_root.rglob("*") if f.is_file() and f.suffix.lower() in AUDIO_EXTS)

    if not audio_files:
        print(f"'{rec_root}' altında henüz ses dosyası ({', '.join(sorted(AUDIO_EXTS))}) bulunamadı.")
        print(f"Önce {args.sentences} dosyasındaki cümleleri kaydedip quiet/ ve noisy/ alt klasörlerine koy.")
        return

    rows = []
    by_cond: dict[str, list[dict]] = defaultdict(list)
    by_spk: dict[str, list[dict]] = defaultdict(list)
    by_cond_spk: dict[tuple[str, str], list[dict]] = defaultdict(list)
    specs_by_key: dict[tuple[str, int], dict] = {}

    print(f"=== Kendi Ses Kayıtları Değerlendirmesi ({len(audio_files)} dosya) ===\n")
    for fpath in audio_files:
        cond, folder_spk, sent_id = parse_condition_and_id(fpath, rec_root)
        res = transcribe_file(fpath, model, extractor, device)
        sent_spk, ref = sent_map[sent_id] if sent_id in sent_map else ("?", None)
        spk = folder_spk if folder_spk is not None else sent_spk
        c_err = cer(ref, res["pred"]) if ref is not None else None
        w_err = wer(ref, res["pred"]) if ref is not None else None

        entry = {
            "file": str(fpath),
            "condition": cond,
            "speaker": spk,
            "sent_id": sent_id,
            "orig_sr": res["orig_sr"],
            "duration": round(res["duration"], 2),
            "ref": ref or "",
            "pred": res["pred"],
            "cer": round(c_err, 4) if c_err is not None else None,
            "wer": round(w_err, 4) if w_err is not None else None,
        }
        rows.append(entry)
        if ref is not None:
            by_cond[cond].append(entry)
            by_spk[spk].append(entry)
            by_cond_spk[(cond, spk)].append(entry)
            specs_by_key[(cond, spk, sent_id)] = {**entry, "raw_spec": res["raw_spec"]}

        print(f"[{cond} | {spk} | #{sent_id}] ({res['orig_sr']} Hz, {res['duration']:.2f} sn)")
        if ref is not None:
            print(f"  GERÇEK : {ref}")
            print(f"  TAHMİN : {res['pred']}  (CER: %{c_err*100:.1f} | WER: %{w_err*100:.1f})")
        else:
            print(f"  TAHMİN : {res['pred']}  (referans cümle eşleşmedi)")

    Path("results").mkdir(exist_ok=True)
    Path("plots").mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv("results/my_recordings_results.csv", index=False)

    cond_summary = [_summarize_group(items, c) for c, items in sorted(by_cond.items())]
    spk_summary = [_summarize_group(items, s) for s, items in sorted(by_spk.items())]
    matrix_summary = [
        _summarize_group(items, f"{c} / {s}") for (c, s), items in sorted(by_cond_spk.items())
    ]

    print("\n--- Ortam Özeti ---")
    for r in cond_summary:
        print(f"  {r['group']:16s} (n={r['clips']:2d}): CER = %{r['cer']*100:5.2f} | WER = %{r['wer']*100:5.2f}")

    print("\n--- Konuşmacı Özeti ---")
    for r in spk_summary:
        print(f"  {r['group']:16s} (n={r['clips']:2d}): CER = %{r['cer']*100:5.2f} | WER = %{r['wer']*100:5.2f}")

    print("\n--- 2x2 Ortam × Konuşmacı Kırılımı ---")
    for r in matrix_summary:
        print(f"  {r['group']:16s} (n={r['clips']:2d}): CER = %{r['cer']*100:5.2f} | WER = %{r['wer']*100:5.2f}")

    with open("results/my_recordings_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "by_condition": cond_summary,
                "by_speaker": spk_summary,
                "by_condition_speaker": matrix_summary,
                "files": rows,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    matched_pair = None
    for (c, sp, sid), q_item in sorted(specs_by_key.items()):
        if c == "quiet" and ("noisy", sp, sid) in specs_by_key:
            matched_pair = (q_item, specs_by_key[("noisy", sp, sid)])
            break

    plot_rows = matrix_summary if len(matrix_summary) > len(cond_summary) else cond_summary
    if plot_rows:
        plot_comparison(plot_rows, matched_pair, Path("plots/my_recordings_comparison.png"))
        print("\nGrafik kaydedildi: plots/my_recordings_comparison.png")
    print("Sonuçlar kaydedildi: results/my_recordings_results.csv")


if __name__ == "__main__":
    main()
