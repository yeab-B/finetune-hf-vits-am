"""Create a tiny ~1M-parameter VITS fixture and synthetic parquet dataset for smoke testing."""

import argparse
import json
from pathlib import Path
import sys

import datasets
import numpy as np
import soundfile as sf
from transformers import VitsTokenizer

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from utils import VitsConfig, VitsFeatureExtractor, VitsModelForPreTraining  # noqa: E402


# 28-symbol vocabulary: a-z without 'v', space, apostrophe, underscore
TINY_VOCAB_SYMBOLS = ["_"] + [c for c in "abcdefghijklmnopqrstuvwxyz" if c != "v"] + [" ", "'"]

SAMPLE_TEXTS = [
    "hello world",
    "good morning",
    "how are you today",
    "the quick brown fox",
    "jumps oer the lazy dog",
    "testing speech synthesis",
    "tiny model smoke test",
    "amharic tts finetuning",
    "audio clip number nine",
    "short phrase here",
    "another test sentence",
    "final synthetic clip",
]


def build_tiny_fixture(out_dir: Path, seed: int = 42) -> dict:
    """Generate tiny model, tokenizer, feature extractor, parquet dataset, and config JSON."""
    out_dir = Path(out_dir)
    model_dir = out_dir / "model"
    data_dir = out_dir / "data"
    audio_dir = out_dir / "wavs"
    train_out_dir = out_dir / "train_output"

    model_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizer (28 symbols)
    vocab = {sym: idx for idx, sym in enumerate(TINY_VOCAB_SYMBOLS)}
    vocab_path = model_dir / "vocab.json"
    vocab_path.write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    tokenizer = VitsTokenizer(vocab_file=str(vocab_path), is_uroman=False, phonemize=False, pad_token="_")
    tokenizer.save_pretrained(str(model_dir))

    # 2. Feature extractor (16 kHz)
    feature_extractor = VitsFeatureExtractor(
        sampling_rate=16000,
        feature_size=80,
        hop_length=256,
        win_length=1024,
        fft_bin_size=1024,
    )
    feature_extractor.save_pretrained(str(model_dir))

    # 3. Tiny ~1M-parameter VitsModelForPreTraining
    config = VitsConfig(
        vocab_size=len(tokenizer),  # includes the added <unk> token
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        ffn_dim=128,
        flow_size=64,
        upsample_initial_channel=96,
        upsample_rates=[8, 8, 2, 2],
        upsample_kernel_sizes=[16, 16, 4, 4],
        resblock_kernel_sizes=[3, 7],
        resblock_dilation_sizes=[[1, 3], [1, 3]],
        duration_predictor_filter_channels=64,
        duration_predictor_num_flows=2,
        prior_encoder_num_flows=2,
        prior_encoder_num_wavenet_layers=2,
        posterior_encoder_num_wavenet_layers=4,
        discriminator_periods=[2, 3],
        discriminator_period_channels=[1, 8, 16, 32],
        discriminator_scale_channels=[1, 16, 32, 64],
        segment_size=4096,
        hop_length=256,
        sampling_rate=16000,
    )
    model = VitsModelForPreTraining(config)
    n_params = sum(p.numel() for p in model.parameters())
    model.save_pretrained(str(model_dir))

    # 4. 12 synthetic 1.5-2.5 s clips stored as parquet with audio and text columns
    rng = np.random.default_rng(seed)
    sr = 16000
    audio_paths = []
    texts = []
    for i, text in enumerate(SAMPLE_TEXTS):
        dur = float(rng.uniform(1.5, 2.5))
        t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
        freq = 180.0 + 25.0 * i
        wav = 0.2 * np.sin(2.0 * np.pi * freq * t) + 0.01 * rng.standard_normal(len(t)).astype(np.float32)
        wav = np.clip(wav, -0.95, 0.95).astype(np.float32)
        wav_path = audio_dir / f"clip_{i:02d}.wav"
        sf.write(str(wav_path), wav, sr)
        audio_paths.append(str(wav_path))
        texts.append(text)

    ds = datasets.Dataset.from_dict({"audio": audio_paths, "text": texts})
    ds = ds.cast_column("audio", datasets.Audio(sampling_rate=sr))
    parquet_path = data_dir / "train.parquet"
    ds.to_parquet(str(parquet_path))

    # 5. Config JSON that trains 2 epochs on CPU (12 clips / batch 4 = 3 steps/epoch -> 6 steps)
    train_config = {
        "project_name": "vits_smoke_test",
        "push_to_hub": False,
        "report_to": "none",
        "overwrite_output_dir": True,
        "output_dir": str(train_out_dir),
        "dataset_name": str(data_dir),
        "audio_column_name": "audio",
        "text_column_name": "text",
        "train_split_name": "train",
        "eval_split_name": "train",
        "full_generation_sample_text": "hello world",
        "max_duration_in_seconds": 5.0,
        "min_duration_in_seconds": 1.0,
        "max_tokens_length": 200,
        "model_name_or_path": str(model_dir),
        "preprocessing_num_workers": 1,
        "do_train": True,
        "max_steps": 2,
        "num_train_epochs": 2,
        "gradient_accumulation_steps": 1,
        "per_device_train_batch_size": 4,
        "learning_rate": 2e-4,
        "adam_beta1": 0.8,
        "adam_beta2": 0.99,
        "warmup_ratio": 0.0,
        "do_eval": True,
        "eval_steps": 3,
        "save_steps": 3,
        "per_device_eval_batch_size": 4,
        "max_eval_samples": 4,
        "do_step_schedule_per_epoch": False,
        "weight_disc": 3,
        "weight_fmaps": 1,
        "weight_gen": 1,
        "weight_kl": 1.5,
        "weight_duration": 1,
        "weight_mel": 35,
        "fp16": False,
        "seed": seed,
    }
    config_path = out_dir / "smoke_config.json"
    config_path.write_text(json.dumps(train_config, indent=2), encoding="utf-8")

    return {
        "out_dir": str(out_dir),
        "model_dir": str(model_dir),
        "data_dir": str(data_dir),
        "parquet_path": str(parquet_path),
        "config_path": str(config_path),
        "train_out_dir": str(train_out_dir),
        "num_params": n_params,
        "vocab_size": len(TINY_VOCAB_SYMBOLS),
        "num_clips": len(SAMPLE_TEXTS),
    }


def main():
    parser = argparse.ArgumentParser(description="Create tiny VITS smoke test fixture.")
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=ROOT_DIR / "tmp" / "tiny_fixture",
        help="Output directory for the fixture.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    info = build_tiny_fixture(args.out_dir, seed=args.seed)
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
