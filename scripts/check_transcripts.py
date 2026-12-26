"""Compare each transcript of one speaker with what two recognizers hear.

    python scripts/check_transcripts.py --speaker spk111

A clip is suspicious only when *both* recognizers disagree strongly with its
transcript. Recognizer errors are expected, so this finds wrong or truncated
transcripts, not small spelling slips. Writes reports/dataset/asr_<speaker>.csv.
"""
import argparse
import csv
import sys
from pathlib import Path

import librosa
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.asr import ASR_MODELS, load_asr  # noqa: E402
from utils.text_metrics import error_counts  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--clips", default="reports/dataset/clips.csv")
    parser.add_argument("--out", default="reports/dataset")
    args = parser.parse_args()

    with open(args.clips, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["speaker"] == args.speaker and r["status"] == "ok"]
    results = [{"speaker": r["speaker"], "wav_id": r["wav_id"], "text": r["text"]} for r in rows]

    out = Path(args.out) / f"asr_{args.speaker}.csv"
    for name in ASR_MODELS:
        transcribe = load_asr(name)
        total_errors = total_chars = 0
        for index, (row, result) in enumerate(zip(rows, results)):
            audio, _ = librosa.load(row["path"], sr=16000, mono=True)
            audio = audio - np.mean(audio)
            hypothesis = transcribe(audio, 16000)
            errors, chars, _, _ = error_counts(row["text"], hypothesis)
            total_errors += errors
            total_chars += chars
            result[f"{name}_hypothesis"] = hypothesis
            result[f"{name}_cer"] = round(errors / max(chars, 1), 4)
            if index % 50 == 0:
                print(f"{name}: {index}/{len(rows)} running CER {total_errors / max(total_chars, 1):.3f}", flush=True)
        print(f"{name}: CER on real recordings {total_errors / max(total_chars, 1):.4f}", flush=True)
        with open(out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


if __name__ == "__main__":
    main()
