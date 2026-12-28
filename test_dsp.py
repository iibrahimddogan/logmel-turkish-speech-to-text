import pandas as pd
import torch
import torchaudio
import matplotlib.pyplot as plt
from pathlib import Path

from src.dsp import (
    ManualLogMelExtractor,
    find_cv_root,
    load_audio_raw,
    manual_resample,
    manual_to_mono_and_normalize,
)


def main():
    # 1) Common Voice'dan gerçek bir Türkçe ses klibi seç
    cv_root = find_cv_root("data/cv_tr")
    df = pd.read_csv(cv_root / "train.tsv", sep="\t", nrows=5)
    row = df.iloc[0]
    audio_path = cv_root / "clips" / row["path"]
    print(f"Veri seti klasörü : {cv_root}")
    print(f"Test klibi        : {audio_path.name}")
    print(f"Cümle             : {row['sentence']}")

    # 2) Ham sesi oku -> Mono + Normalize -> 16 kHz'e yeniden örnekle
    raw, orig_sr = load_audio_raw(str(audio_path))
    mono = manual_to_mono_and_normalize(raw)
    wav_16k = manual_resample(mono, orig_sr=orig_sr, target_sr=16000)
    print(f"Ham şekil         : {tuple(raw.shape)} @ {orig_sr} Hz")
    print(f"16 kHz mono şekil : {tuple(wav_16k.shape)} ({len(wav_16k)/16000:.2f} sn)")

    # 3) DOĞRULAMA TESTİ (preemph=0.0): torchaudio MelSpectrogram ile birebir karşılaştır
    # Not: torchaudio.transforms.MelSpectrogram içinde pre-emphasis olmadığı için
    # STFT + Hann + DFT + Mel + dB matematiğini doğrudan kıyaslamak adına preemph=0.0 kullanıyoruz.
    manual_no_pre = ManualLogMelExtractor(
        sample_rate=16000,
        win_length=400,
        hop_length=160,
        n_fft=512,
        n_mels=80,
        preemph=0.0,
        top_db=80.0,
    )
    ref_mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=16000,
        n_fft=512,
        win_length=400,
        hop_length=160,
        f_min=0.0,
        f_max=8000.0,
        n_mels=80,
        power=2.0,
        normalized=False,
        center=True,
        pad_mode="reflect",
        onesided=True,
        norm=None,
        mel_scale="htk",
    )
    ref_db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)

    with torch.no_grad():
        our_spec = manual_no_pre(wav_16k)
        ref_spec = ref_db(ref_mel(wav_16k))

    diff = (our_spec - ref_spec).abs()
    mae = diff.mean().item()
    max_err = diff.max().item()
    corr = torch.corrcoef(torch.stack([our_spec.flatten(), ref_spec.flatten()]))[0, 1].item()

    print("\n--- Matematiksel Doğrulama (Bizim Sıfırdan Kod vs torchaudio) ---")
    print(f"Bizim çıktı şekli : {tuple(our_spec.shape)}")
    print(f"Ref çıktı şekli   : {tuple(ref_spec.shape)}")
    print(f"Boş Mel filtresi  : {manual_no_pre.count_empty_mel_filters()}")
    print(f"Pearson r         : {corr:.8f}  (hedef > 0.9999)")
    print(f"MAE (dB)          : {mae:.6f}   (hedef < 0.01)")
    print(f"Maks. hata (dB)   : {max_err:.6f}")

    assert corr > 0.9999 and mae < 0.01, "Doğrulama eşiği geçilemedi!"
    print("SONUÇ: GEÇTİ ✓ — Sıfırdan DSP matematiğimiz referansla birebir uyumlu.")

    # 4) Gerçek eğitimde kullanacağımız preemph=0.97 çıktısını da üret
    manual_with_pre = ManualLogMelExtractor(
        sample_rate=16000,
        win_length=400,
        hop_length=160,
        n_fft=512,
        n_mels=80,
        preemph=0.97,
        top_db=80.0,
    )
    with torch.no_grad():
        our_spec_pre = manual_with_pre(wav_16k)

    # 5) 4 panelli görsel rapor grafiği kaydet
    Path("plots").mkdir(exist_ok=True)
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), constrained_layout=True)

    t_axis = torch.arange(len(wav_16k)) / 16000.0
    axes[0].plot(t_axis.numpy(), wav_16k.numpy(), linewidth=0.6)
    axes[0].set_title(f"1) 16 kHz Mono Ses Dalga Formu — \"{row['sentence']}\"")
    axes[0].set_xlabel("Zaman (sn)")
    axes[0].set_ylabel("Genlik")

    im1 = axes[1].imshow(our_spec.numpy(), origin="lower", aspect="auto", cmap="magma")
    axes[1].set_title("2) Bizim Sıfırdan Log-Mel (preemph=0.0)")
    axes[1].set_ylabel("Mel Bandı")
    fig.colorbar(im1, ax=axes[1], label="dB")

    im2 = axes[2].imshow(ref_spec.numpy(), origin="lower", aspect="auto", cmap="magma")
    axes[2].set_title(f"3) torchaudio Referans Log-Mel  |  r = {corr:.6f}, MAE = {mae:.5f} dB")
    axes[2].set_ylabel("Mel Bandı")
    fig.colorbar(im2, ax=axes[2], label="dB")

    im3 = axes[3].imshow(our_spec_pre.numpy(), origin="lower", aspect="auto", cmap="magma")
    axes[3].set_title("4) Bizim Sıfırdan Log-Mel (preemph=0.97 — Yüksek Frekanslar Vurgulu)")
    axes[3].set_xlabel("Zaman Karesi (1 kare = 10 ms)")
    axes[3].set_ylabel("Mel Bandı")
    fig.colorbar(im3, ax=axes[3], label="dB")

    out_path = Path("plots/step1_dogrulama.png")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"\nGrafik kaydedildi: {out_path}")


if __name__ == "__main__":
    main()
