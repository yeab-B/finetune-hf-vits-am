"""Create train/validation parquet splits from a wav directory and transcript table."""
import argparse
import csv
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import Audio, Dataset
from scipy.signal import resample_poly

from utils.amharic_text import normalize_amharic


def prepare_dataset(audio_dir, transcripts, output_dir, filename_column="filename", text_column="text",
                    delimiter=",", validation_ratio=0.05, seed=42, canonicalize_homophones=False):
    audio_dir = Path(audio_dir)
    rows = []
    with open(transcripts, encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle, delimiter=delimiter):
            path = audio_dir / row[filename_column]
            audio, rate = sf.read(path, dtype="float32", always_2d=True)
            audio = audio.mean(axis=1)
            duration = len(audio) / rate
            if duration < 1.0 or duration > 20.0:
                continue
            if rate != 16000:
                from math import gcd
                divisor = gcd(rate, 16000)
                audio = resample_poly(audio, 16000 // divisor, rate // divisor).astype(np.float32)
            rows.append({"audio": {"array": audio, "sampling_rate": 16000},
                         "text": normalize_amharic(row[text_column], canonicalize_homophones)})
    if len(rows) < 2:
        raise ValueError("At least two usable clips are required to create train and validation splits.")
    dataset = Dataset.from_list(rows).cast_column("audio", Audio(sampling_rate=16000))
    split = dataset.train_test_split(test_size=validation_ratio, seed=seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split["train"].to_parquet(str(output_dir / "train.parquet"))
    split["test"].to_parquet(str(output_dir / "validation.parquet"))
    return len(split["train"]), len(split["test"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio_dir")
    parser.add_argument("transcripts")
    parser.add_argument("output_dir")
    parser.add_argument("--filename-column", default="filename")
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--delimiter", choices=[",", "tab"], default=",")
    parser.add_argument("--validation-ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--canonicalize-homophones", action="store_true")
    args = parser.parse_args()
    delimiter = "\t" if args.delimiter == "tab" else args.delimiter
    train_count, val_count = prepare_dataset(args.audio_dir, args.transcripts, args.output_dir,
        args.filename_column, args.text_column, delimiter, args.validation_ratio, args.seed,
        args.canonicalize_homophones)
    print(f"Saved {train_count} train and {val_count} validation clips to {args.output_dir}")


if __name__ == "__main__":
    main()
