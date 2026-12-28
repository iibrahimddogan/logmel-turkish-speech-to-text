import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd
import soundfile as sf
import torch

from src.dsp import (
    find_cv_root,
    load_audio_raw,
    manual_resample,
    manual_to_mono_and_normalize,
)
from src.text_utils import clean_text

CACHE_DIR = Path("data/cache_16k")
WAV_DIR = CACHE_DIR / "wavs"
MIN_DUR = 0.4   # Çok kısa/boş klipleri ele
MAX_DUR = 12.0  # Aşırı uzun/hatalı klipleri ele


def _worker_init() -> None:
    """Her işçi süreçte PyTorch CPU iş parçacığını 1'e sabitler (çekirdek çakışmasını önler)."""
    torch.set_num_threads(1)


def _process_one(args: tuple[str, str]) -> tuple[str, float] | None:
    """Tek bir MP3 klibini kendi DSP kodumuzla 16 kHz mono WAV'a çevirir."""
    mp3_path, out_wav = args
    out_p = Path(out_wav)
    tmp_p = out_p.with_name(out_p.stem + ".tmp.wav")

    try:
        # Daha önce işlendiyse bütünlüğünü doğrula; Ctrl+C ile yarım kalmış/bozuksa silip yeniden üret
        if out_p.exists():
            try:
                info = sf.info(out_wav)
                if info.frames > 0 and info.samplerate == 16000:
                    dur = info.frames / info.samplerate
                    return (out_wav, dur) if MIN_DUR <= dur <= MAX_DUR else None
                out_p.unlink(missing_ok=True)
            except (OSError, RuntimeError, ValueError, sf.LibsndfileError):
                out_p.unlink(missing_ok=True)

        raw, orig_sr = load_audio_raw(mp3_path)
        mono = manual_to_mono_and_normalize(raw)
        wav_16k = manual_resample(mono, orig_sr=orig_sr, target_sr=16000)
        dur = len(wav_16k) / 16000.0
        if not (MIN_DUR <= dur <= MAX_DUR):
            return None

        # Atomik yazım: önce geçici dosyaya yaz, sonra hedefe taşı (yarım WAV kalmasını önler)
        sf.write(str(tmp_p), wav_16k.numpy(), 16000, subtype="PCM_16", format="WAV")
        tmp_p.replace(out_p)
        return (out_wav, dur)
    except (OSError, RuntimeError, ValueError, sf.LibsndfileError):
        tmp_p.unlink(missing_ok=True)
        out_p.unlink(missing_ok=True)
        return None


def build_split(cv_root: Path, split: str, workers: int) -> None:
    tsv_path = cv_root / f"{split}.tsv"
    df = pd.read_csv(tsv_path, sep="\t", low_memory=False)
    df["text"] = df["sentence"].map(clean_text)
    df = df.dropna(subset=["text"]).reset_index(drop=True)

    tasks = []
    meta = []
    ages = df["age"].fillna("unknown").astype(str) if "age" in df.columns else ["unknown"] * len(df)
    genders = df["gender"].fillna("unknown").astype(str) if "gender" in df.columns else ["unknown"] * len(df)
    for clip_name, text, age, gender in zip(
        df["path"].astype(str),
        df["text"].astype(str),
        ages,
        genders,
    ):
        mp3_path = str(cv_root / "clips" / clip_name)
        wav_name = Path(clip_name).stem + ".wav"
        out_wav = str(WAV_DIR / wav_name)
        tasks.append((mp3_path, out_wav))
        meta.append({"text": text, "age": age, "gender": gender})

    print(f"\n[{split}] {len(tasks)} klip işleniyor ({workers} çekirdek)...")
    t0 = time.time()
    records = []
    done = 0

    with ProcessPoolExecutor(max_workers=workers, initializer=_worker_init) as ex:
        for res, m in zip(ex.map(_process_one, tasks, chunksize=32), meta):
            done += 1
            if res is not None:
                wav_path, dur = res
                records.append({
                    "wav_path": wav_path,
                    "text": m["text"],
                    "duration": round(dur, 3),
                    "age": m["age"],
                    "gender": m["gender"],
                })
            if done % 5000 == 0 or done == len(tasks):
                elapsed = time.time() - t0
                print(f"  {done:6d}/{len(tasks)} tamamlandı ({elapsed:.1f} sn)")

    out_df = pd.DataFrame(records)
    csv_path = CACHE_DIR / f"{split}_clean.csv"
    out_df.to_csv(csv_path, index=False)
    total_hours = out_df["duration"].sum() / 3600.0
    print(f"[{split}] Kaydedildi: {csv_path} | {len(out_df)} klip | {total_hours:.2f} saat")


def main():
    WAV_DIR.mkdir(parents=True, exist_ok=True)
    cv_root = find_cv_root("data/cv_tr")
    # 16 fiziksel çekirdek / 32 mantıksal iş parçacığı için bellek + I/O dengesi (en fazla 16 işçi)
    workers = max(1, min(16, (os.cpu_count() or 4) - 2))
    print(f"Kaynak: {cv_root}")
    print(f"Hedef : {CACHE_DIR} (worker={workers})")

    for split in ["train", "dev", "test"]:
        build_split(cv_root, split, workers)

    print("\nTüm 16 kHz önbellek hazır ✓")


if __name__ == "__main__":
    main()
