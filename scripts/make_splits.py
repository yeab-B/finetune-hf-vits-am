"""Build the reproducible single-speaker 90/5/5 train/validation/test dataset.

    python scripts/make_splits.py --speaker spk111

Reads the audit outputs in reports/dataset, writes parquet files to work/dataset and the
split manifest to reports/dataset/splits_<speaker>.csv. Source audio is never modified.
"""
import argparse
import collections
import csv
import io
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.text_metrics import normalize_for_scoring  # noqa: E402

RATE = 16000


def read_csv(path):
    with open(path, encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def prepare_audio(path, target_rms_db=-23.0, margin=0.1):
    """Mono 16 kHz, no DC offset, silence trimmed to a short margin, consistent level."""
    audio, _ = librosa.load(path, sr=RATE, mono=True)
    audio = audio - audio.mean()
    _, (start, end) = librosa.effects.trim(audio, top_db=40)
    pad = int(margin * RATE)
    audio = audio[max(0, start - pad): end + pad]
    gain = 10 ** (target_rms_db / 20) / (np.sqrt(np.mean(audio**2)) + 1e-9)
    gain = min(gain, 0.95 / (np.abs(audio).max() + 1e-9))
    return (audio * gain).astype(np.float32)


def median_f0(path):
    audio, _ = librosa.load(path, sr=RATE, mono=True)
    f0 = librosa.pyin(audio, fmin=60, fmax=400, sr=RATE, frame_length=1024, hop_length=320)[0]
    voiced = f0[np.isfinite(f0)]
    return float(np.median(voiced)) if voiced.size else 0.0


def assign_splits(rows, seed, val_ratio=0.05, test_ratio=0.05):
    """Split by sentence, so a repeated sentence can never cross subsets."""
    groups = collections.defaultdict(list)
    for row in rows:
        groups[normalize_for_scoring(row["text"])].append(row)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    targets = {"test": round(len(rows) * test_ratio), "validation": round(len(rows) * val_ratio)}
    splits = {"train": [], "validation": [], "test": []}
    for key in keys:
        name = next((n for n in ("test", "validation") if len(splits[n]) < targets[n]), "train")
        splits[name].extend(groups[key])
    return splits


def write_parquet(splits, out):
    """Prepare each clip and write <split>.parquet. Returns minutes of audio per split."""
    from datasets import Audio, Dataset

    out.mkdir(parents=True, exist_ok=True)
    minutes = {}
    for name, rows in splits.items():
        records, seconds = [], 0.0
        for row in rows:
            audio = prepare_audio(row["path"])
            seconds += len(audio) / RATE
            buffer = io.BytesIO()
            sf.write(buffer, audio, RATE, format="WAV", subtype="PCM_16")
            records.append({"audio": {"bytes": buffer.getvalue(), "path": f"{row['wav_id']}.wav"},
                            "text": row["text"], "wav_id": row["wav_id"]})
        Dataset.from_list(records).cast_column("audio", Audio(sampling_rate=RATE)).to_parquet(str(out / f"{name}.parquet"))
        minutes[name] = round(seconds / 60, 2)
    return minutes


def write_extended_text(all_rows, speaker, seed, count, out):
    """Unseen sentences (never read by the training speaker) for a larger text-only test.

    It measures whether general Amharic ability was retained. `all_rows` need "speaker" and "text".
    """
    seen = {normalize_for_scoring(r["text"]) for r in all_rows if r["speaker"] == speaker}
    texts = {}
    for row in all_rows:
        key = normalize_for_scoring(row["text"])
        if (row["speaker"] != speaker and key not in seen and 5 <= len(key.split()) <= 20
                and not any(c.isdigit() or c.isascii() and c.isalpha() for c in row["text"])):
            texts.setdefault(key, row["text"])
    chosen = random.Random(seed).sample(sorted(texts), min(count, len(texts)))
    (out / "extended_text_test.txt").write_text("\n".join(texts[k] for k in chosen) + "\n", encoding="utf-8")
    return len(chosen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--reports", default="reports/dataset")
    parser.add_argument("--out", default="work/dataset")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-cer", type=float, default=0.35, help="exclude if BOTH recognizers exceed this")
    parser.add_argument("--min-similarity", type=float, default=0.88)
    parser.add_argument("--max-f0", type=float, default=170.0)
    parser.add_argument("--extended-sentences", type=int, default=200)
    args = parser.parse_args()
    reports = Path(args.reports)

    all_clips = read_csv(reports / "clips.csv")
    clips = [r for r in all_clips if r["speaker"] == args.speaker]
    similarity = {r["wav_id"]: float(r["similarity"]) for r in read_csv(reports / f"voice_{args.speaker}.csv")}
    asr = {r["wav_id"]: r for r in read_csv(reports / f"asr_{args.speaker}.csv")}
    with Pool() as pool:
        pitches = pool.map(median_f0, [r["path"] for r in clips])

    kept, excluded = [], []
    for row, pitch in zip(clips, pitches):
        reasons = [f for f in row["flags"].split(";")
                   if f in {"duration", "clipping", "duplicate_audio", "speaking_rate_outlier", "no_ethiopic_text"}]
        if similarity.get(row["wav_id"], 0.0) < args.min_similarity:
            reasons.append("different_voice_similarity")
        if pitch > args.max_f0:
            reasons.append("different_voice_pitch")
        scores = [float(v) for k, v in asr[row["wav_id"]].items() if k.endswith("_cer")]
        if min(scores) > args.max_cer:
            reasons.append("transcript_mismatch")
        (excluded if reasons else kept).append(dict(row, reasons=";".join(reasons), f0=round(pitch, 1)))

    splits = assign_splits(kept, args.seed)
    if min(len(v) for v in splits.values()) < 1:
        raise ValueError("A split is empty; this speaker does not have enough usable clips.")

    out = Path(args.out)
    minutes = write_parquet(splits, out)

    with open(reports / f"splits_{args.speaker}.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["split", "wav_id", "f0", "reasons", "text"])
        for name, rows in {**splits, "excluded": excluded}.items():
            for row in sorted(rows, key=lambda r: r["wav_id"]):
                writer.writerow([name, row["wav_id"], row["f0"], row["reasons"], row["text"]])

    chosen = write_extended_text(all_clips, args.speaker, args.seed, args.extended_sentences, out)

    summary = {
        "speaker": args.speaker, "seed": args.seed, "clips_for_speaker": len(clips),
        "usable": len(kept), "excluded": len(excluded),
        "exclusion_reasons": dict(collections.Counter(x for r in excluded for x in r["reasons"].split(";"))),
        "split_clips": {k: len(v) for k, v in splits.items()}, "split_minutes": minutes,
        "extended_text_sentences": chosen,
    }
    for target in (reports / f"splits_{args.speaker}.json", out / "splits.json"):
        target.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
