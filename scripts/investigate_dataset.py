"""Read-only audit of a multi-speaker Amharic corpus (speaker,wav_id,transcription CSV).

Decodes every clip and writes clips.csv (one row per transcript), speakers.csv and summary.json.
The source dataset is never modified.

    python scripts/investigate_dataset.py --csv .../CAC_DA_TTS_am.csv \
        --wav-root .../wav --wav-root .../other/wav --out reports/dataset
"""
import argparse
import collections
import csv
import hashlib
import json
import os
import re
import unicodedata
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf


def index_wavs(roots):
    """(speaker, wav_id) -> path. The first root wins."""
    paths = {}
    for root in roots:
        for directory, _, files in os.walk(root):
            for name in files:
                if name.lower().endswith(".wav"):
                    paths.setdefault((os.path.basename(directory), name[:-4]), os.path.join(directory, name))
    return paths


def audio_metrics(path):
    try:
        audio, rate = sf.read(path, dtype="float32", always_2d=True)
    except Exception as error:  # reported as a corrupted file, never skipped silently
        return {"status": f"corrupted: {type(error).__name__}"}
    channels = audio.shape[1]
    audio = audio.mean(axis=1)
    if audio.size == 0:
        return {"status": "empty"}
    if not np.isfinite(audio).all():
        return {"status": "non-finite samples"}

    # A constant offset hides the true noise floor, so measure it and remove it first.
    dc_offset = float(audio.mean())
    peak, clipped = float(np.abs(audio).max()), float(np.mean(np.abs(audio) >= 0.999))
    digest = hashlib.md5(audio.tobytes()).hexdigest()
    audio = audio - dc_offset

    frame = int(0.025 * rate)
    hop = int(0.010 * rate)
    count = max(1, 1 + (len(audio) - frame) // hop)
    energies = np.array([np.mean(audio[i * hop:i * hop + frame] ** 2) for i in range(count)])
    db = 10 * np.log10(energies + 1e-10)
    noise_floor, speech_level = np.percentile(db, 5), np.percentile(db, 95)
    active = np.flatnonzero(db > speech_level - 40)

    spectrum = np.abs(np.fft.rfft(audio)) ** 2
    cumulative = np.cumsum(spectrum)
    rolloff = 0.0
    if cumulative[-1] > 0:
        rolloff = np.searchsorted(cumulative, 0.99 * cumulative[-1]) * rate / len(audio)

    return {
        "status": "ok",
        "rate": rate,
        "channels": channels,
        "duration": len(audio) / rate,
        "dc_offset": dc_offset,
        "peak": peak,
        "clipped_fraction": clipped,
        "rms_db": float(10 * np.log10(np.mean(audio**2) + 1e-10)),
        "snr_db": float(speech_level - noise_floor),
        "leading_silence": float(active[0] * hop / rate) if active.size else 0.0,
        "trailing_silence": float((count - 1 - active[-1]) * hop / rate) if active.size else 0.0,
        "rolloff_hz": float(rolloff),
        "md5": digest,
    }


def text_key(text):
    """Comparison key for duplicate sentences: letters and digits only."""
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFC", text))


def speaking_characters(text):
    return sum("\u1200" <= c <= "\u135a" for c in text)


def quality_flags(row):
    flags = []
    if row["status"] != "ok":
        return [row["status"]]
    if not 1.0 <= row["duration"] <= 20.0:
        flags.append("duration")
    if row["clipped_fraction"] > 0.001:
        flags.append("clipping")
    if row["snr_db"] < 20:
        flags.append("noisy")
    if abs(row["dc_offset"]) > 0.02:
        flags.append("dc_offset")
    if row["rms_db"] < -40:
        flags.append("too_quiet")
    if row["rolloff_hz"] < 3000:
        flags.append("narrowband")
    if not speaking_characters(row["text"]):
        flags.append("no_ethiopic_text")
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--wav-root", action="append", required=True)
    parser.add_argument("--out", default="reports/dataset")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()

    with open(args.csv, encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    paths = index_wavs(args.wav_root)
    found = [paths.get((r["speaker"], r["wav_id"])) for r in rows]
    with Pool(args.workers) as pool:
        metrics = pool.map(audio_metrics, [p for p in found if p], chunksize=16)
    metrics = iter(metrics)

    clips = []
    for source, path in zip(rows, found):
        row = {"speaker": source["speaker"], "wav_id": source["wav_id"], "path": path or "",
               "text": source["transcription"].strip()}
        row.update(next(metrics) if path else {"status": "missing audio"})
        clips.append(row)

    md5_count = collections.Counter(c["md5"] for c in clips if c.get("md5"))
    text_count = collections.Counter((c["speaker"], text_key(c["text"])) for c in clips)
    ok = [c for c in clips if c["status"] == "ok" and speaking_characters(c["text"])]
    rates = {c["wav_id"] + c["speaker"]: speaking_characters(c["text"]) / c["duration"] for c in ok}
    low, high = np.percentile(list(rates.values()), [0.5, 99.5])

    for c in clips:
        flags = quality_flags(c)
        if c.get("md5") and md5_count[c["md5"]] > 1:
            flags.append("duplicate_audio")
        if text_count[(c["speaker"], text_key(c["text"]))] > 1:
            flags.append("repeated_text")
        rate = rates.get(c["wav_id"] + c["speaker"])
        if rate is not None and not low <= rate <= high:
            flags.append("speaking_rate_outlier")  # often a wrong or truncated transcript
        c["chars_per_second"] = round(rate, 2) if rate is not None else ""
        c["flags"] = ";".join(flags)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = ["speaker", "wav_id", "status", "flags", "duration", "rate", "channels", "dc_offset", "peak", "clipped_fraction",
              "rms_db", "snr_db", "leading_silence", "trailing_silence", "rolloff_hz", "chars_per_second", "md5",
              "path", "text"]
    with open(out / "clips.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clips)

    speakers = collections.defaultdict(list)
    for c in clips:
        speakers[c["speaker"]].append(c)
    table = []
    for name, items in speakers.items():
        good = [c for c in items if c["status"] == "ok"]
        flag_count = collections.Counter(f for c in items for f in c["flags"].split(";") if f)
        table.append({
            "speaker": name,
            "clips": len(items),
            "readable": len(good),
            "minutes": round(sum(c["duration"] for c in good) / 60, 1),
            "median_snr_db": round(float(np.median([c["snr_db"] for c in good])), 1) if good else "",
            "median_dc_offset": round(float(np.median([c["dc_offset"] for c in good])), 3) if good else "",
            "median_rolloff_hz": round(float(np.median([c["rolloff_hz"] for c in good]))) if good else "",
            "unflagged": sum(not c["flags"] for c in items),
            "source": "common_voice" if items[0]["wav_id"].startswith("common_voice") else "other",
            "flags": " ".join(f"{k}={v}" for k, v in flag_count.most_common()),
        })
    table.sort(key=lambda r: -r["clips"])
    with open(out / "speakers.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)

    summary = {
        "csv": os.path.abspath(args.csv),
        "transcripts": len(clips),
        "speakers": len(speakers),
        "status": dict(collections.Counter(c["status"] for c in clips)),
        "flags": dict(collections.Counter(f for c in clips for f in c["flags"].split(";") if f)),
        "hours": round(sum(c.get("duration", 0) for c in clips) / 3600, 2),
        "sample_rates": dict(collections.Counter(c["rate"] for c in clips if "rate" in c)),
        "duplicate_audio_groups": sum(v > 1 for v in md5_count.values()),
        "speaking_rate_bounds_chars_per_second": [round(float(low), 2), round(float(high), 2)],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
