import csv

import numpy as np
import pytest


def test_builds_resampled_parquet_splits(tmp_path):
    sf = pytest.importorskip("soundfile")
    datasets = pytest.importorskip("datasets")
    from prepare_dataset import prepare_dataset

    wav_dir = tmp_path / "wavs"
    wav_dir.mkdir()
    t = np.arange(22050, dtype=np.float32) / 22050
    for index in range(4):
        sf.write(wav_dir / f"{index}.wav", 0.1 * np.sin(2 * np.pi * 220 * t), 22050)
    transcripts = tmp_path / "transcripts.csv"
    with transcripts.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["filename", "text"])
        writer.writeheader()
        for index in range(4):
            writer.writerow({"filename": f"{index}.wav", "text": "ሰላም"})
    train_count, validation_count = prepare_dataset(wav_dir, transcripts, tmp_path / "parquet", validation_ratio=0.25)
    assert train_count == 3
    assert validation_count == 1
    assert (tmp_path / "parquet" / "train.parquet").is_file()
    assert (tmp_path / "parquet" / "validation.parquet").is_file()
    loaded = datasets.load_dataset(
        "parquet",
        data_files={"train": str(tmp_path / "parquet" / "train.parquet"),
                    "validation": str(tmp_path / "parquet" / "validation.parquet")},
        split="train",
        cache_dir=str(tmp_path / "cache"),
    )
    assert loaded.features["audio"].sampling_rate == 16000
