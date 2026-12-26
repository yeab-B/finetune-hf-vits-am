"""Checkpoint selection (validation only) and original-vs-fine-tuned comparison (test).

    python scripts/evaluate.py select  --run RUN_DIR --data work/dataset
    python scripts/evaluate.py compare --run RUN_DIR --data work/dataset --out RUN_DIR/evaluation

`select` must run first: it writes RUN_DIR/selected using only validation data.
`compare` then measures the original and the selected model on the held-out test clips
and on unseen text-only sentences, with the same normalization and random seeds.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import librosa
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.amharic_text import normalize_amharic  # noqa: E402
from utils.asr import ASR_MODELS, load_asr  # noqa: E402
from utils.text_metrics import error_counts  # noqa: E402

ORIGINAL = "facebook/mms-tts-amh"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def read_split(data_dir, name):
    from datasets import Audio, Dataset

    dataset = Dataset.from_parquet(str(Path(data_dir) / f"{name}.parquet")).cast_column("audio", Audio(sampling_rate=16000))
    return [{"text": row["text"], "audio": np.asarray(row["audio"]["array"], dtype=np.float32)} for row in dataset]


def synthesize_all(model_path, texts, seeds):
    """Return waveforms[seed_index][sentence_index]."""
    from transformers import AutoTokenizer, VitsModel

    from utils.training_utils import synthesize

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = VitsModel.from_pretrained(model_path).to(DEVICE).eval()
    normalized = [normalize_amharic(t) for t in texts]
    return [synthesize(model, tokenizer, normalized, seed) for seed in seeds]


def recognition_scores(transcribe, waveforms_by_seed, texts):
    """Per-sentence error counts summed over seeds, for raw and homophone-folded scoring."""
    counts = np.zeros((2, len(texts), 4))
    hypotheses = []
    for waveforms in waveforms_by_seed:
        heard = [transcribe(audio, 16000) for audio in waveforms]
        hypotheses.append(heard)
        for index, (reference, hypothesis) in enumerate(zip(texts, heard)):
            reference = normalize_amharic(reference)
            counts[0, index] += error_counts(reference, hypothesis, fold_homophones=True)
            counts[1, index] += error_counts(reference, hypothesis, fold_homophones=False)
    return counts, hypotheses


def rate(counts, kind):
    column = 0 if kind == "cer" else 2
    return float(counts[:, column].sum() / max(counts[:, column + 1].sum(), 1))


def bootstrap(statistic, size, seed=42, repeats=5000):
    """95% confidence interval by resampling sentences."""
    rng = np.random.default_rng(seed)
    values = [statistic(rng.integers(0, size, size)) for _ in range(repeats)]
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def mfcc_distance(reference, generated):
    """MFCC distance along a DTW path (MCD-like, not comparable with published MCD values)."""
    def features(audio):
        audio, _ = librosa.effects.trim(audio, top_db=40)
        return librosa.feature.mfcc(y=audio, sr=16000, n_mfcc=14, n_fft=1024, hop_length=256, n_mels=80)[1:]

    a, b = features(reference), features(generated)
    _, path = librosa.sequence.dtw(a, b, metric="euclidean")
    return float(np.mean(np.linalg.norm(a[:, path[:, 0]] - b[:, path[:, 1]], axis=0)))


def median_f0(audio):
    f0 = librosa.pyin(audio, fmin=60, fmax=400, sr=16000, frame_length=1024, hop_length=320)[0]
    voiced = f0[np.isfinite(f0)]
    return float(np.median(voiced)) if voiced.size else np.nan


def speech_seconds(audio):
    trimmed, _ = librosa.effects.trim(audio, top_db=40)
    return len(trimmed) / 16000


def speaker_embedder():
    from transformers import AutoFeatureExtractor, WavLMForXVector

    name = "microsoft/wavlm-base-plus-sv"
    extractor = AutoFeatureExtractor.from_pretrained(name)
    model = WavLMForXVector.from_pretrained(name).to(DEVICE).eval()

    def embed(audio):
        inputs = extractor(audio - audio.mean(), sampling_rate=16000, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            return torch.nn.functional.normalize(model(**inputs).embeddings[0], dim=0).cpu().numpy()

    return embed


def acoustic_scores(references, waveforms, embed, target_voice):
    """Per-sentence acoustic measures against the real recording of the same sentence."""
    rows = []
    for reference, audio in zip(references, waveforms):
        rows.append({
            "mfcc_dtw": mfcc_distance(reference, audio),
            "f0_abs_error_hz": abs(median_f0(audio) - median_f0(reference)),
            "duration_ratio": speech_seconds(audio) / max(speech_seconds(reference), 1e-3),
            "speaker_similarity": float(embed(audio) @ target_voice),
            "clipped_fraction": float(np.mean(np.abs(audio) >= 0.99)),
        })
    return {key: [r[key] for r in rows] for key in rows[0]}


def model_losses(model_path, data_dir, split, seed=42):
    """Mel / KL / duration loss through the training forward pass (no discriminator needed)."""
    from datasets import Audio, Dataset
    from transformers import AutoTokenizer

    from monotonic_align import maximum_path
    from run_vits_finetuning import DataCollatorTTSWithPadding
    from utils import VitsConfig, VitsFeatureExtractor, VitsModelForPreTraining
    from utils.training_utils import validation_losses

    model, info = VitsModelForPreTraining.from_pretrained(
        model_path, config=VitsConfig.from_pretrained(model_path), output_loading_info=True)
    missing = [k for k in info["missing_keys"] if not k.startswith("discriminator.")]
    if missing or info["mismatched_keys"]:
        raise ValueError(f"Generator weights missing from {model_path}: {missing[:5]}")
    model.to(DEVICE).eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    extractor = VitsFeatureExtractor(sampling_rate=16000, feature_size=80)
    dataset = Dataset.from_parquet(str(Path(data_dir) / f"{split}.parquet")).cast_column("audio", Audio(sampling_rate=16000))
    features = []
    for row in dataset:
        audio = np.asarray(row["audio"]["array"], dtype=np.float32)
        spectra = extractor(audio, sampling_rate=16000, return_attention_mask=False)
        features.append({
            "input_ids": tokenizer(normalize_amharic(row["text"]))["input_ids"],
            "waveform": audio,
            "labels": spectra["input_features"][0],
            "mel_scaled_input_features": spectra["mel_scaled_input_features"][0],
        })
    loader = torch.utils.data.DataLoader(
        features, batch_size=4, collate_fn=DataCollatorTTSWithPadding(tokenizer, extractor, True))
    weights = {"mel": 35.0, "kl": 1.5, "duration": 1.0}
    return validation_losses(model, loader, extractor, maximum_path, seed, weights)


def select(args):
    """Choose the checkpoint with the lowest validation CER (ties: lower validation loss)."""
    run = Path(args.run)
    history = {r["epoch"]: r for r in map(json.loads, (run / "history.jsonl").read_text().splitlines())}
    candidates = {"original": ORIGINAL}
    for directory in sorted((run / "exports").glob("epoch-*"), key=lambda p: int(p.name.split("-")[1])):
        candidates[directory.name] = str(directory)
    rows = read_split(args.data, "validation")
    texts = [r["text"] for r in rows]
    transcribe = load_asr(args.asr[0])
    results = {}
    for name, path in candidates.items():
        counts, _ = recognition_scores(transcribe, synthesize_all(path, texts, args.seeds), texts)
        epoch = 0 if name == "original" else int(name.split("-")[1])
        results[name] = {"val_cer": rate(counts[0], "cer"), "val_loss_total": history[epoch]["val_loss_total"]}
        print(name, results[name], flush=True)
    finetuned = [n for n in candidates if n != "original"]
    best = min(finetuned, key=lambda n: (results[n]["val_cer"], results[n]["val_loss_total"]))
    target = run / "selected"
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(candidates[best], target)
    report = {"criterion": f"lowest validation CER ({args.asr[0]}), then validation loss",
              "selected": best, "beats_original_on_validation_cer": results[best]["val_cer"] < results["original"]["val_cer"],
              "candidates": results}
    (run / "selection.json").write_text(json.dumps(report, indent=2))
    print(f"Selected {best} -> {target}")


def compare(args):
    run, out = Path(args.run), Path(args.out or Path(args.run) / "evaluation")
    out.mkdir(parents=True, exist_ok=True)
    selected = run / "selected"
    if not selected.is_dir():
        raise FileNotFoundError("Run `evaluate.py select` first: the test set must not choose the checkpoint.")
    models = {"original": args.original, "finetuned": str(selected)}
    test = read_split(args.data, "test")
    texts = [r["text"] for r in test]
    references = [r["audio"] for r in test]
    extended = [t for t in (Path(args.data) / "extended_text_test.txt").read_text(encoding="utf-8").splitlines() if t]
    extended = extended[: args.extended_limit]
    target_rows = read_split(args.data, "train")[:50]

    audio = {}
    for name, path in models.items():
        audio[name] = {"test": synthesize_all(path, texts, args.seeds),
                       "extended": synthesize_all(path, extended, args.seeds[:1])}

    results = {"models": models, "test_sentences": len(texts), "extended_sentences": len(extended),
               "seeds": args.seeds, "metrics": {}, "transcripts": {}}
    for asr_name in args.asr:
        transcribe = load_asr(asr_name)
        ceiling, _ = recognition_scores(transcribe, [references], texts)
        for subset, subset_texts in (("test", texts), ("extended", extended)):
            counts = {}
            for name in models:
                counts[name], heard = recognition_scores(transcribe, audio[name][subset], subset_texts)
                results["transcripts"][f"{asr_name}/{subset}/{name}"] = heard[0]
            for folding, label in ((0, ""), (1, " (strict spelling)")):
                for kind in ("cer", "wer"):
                    a, b = counts["original"][folding], counts["finetuned"][folding]
                    entry = {
                        "original": rate(a, kind), "finetuned": rate(b, kind),
                        "difference_95ci": bootstrap(
                            lambda i: rate(b[i], kind) - rate(a[i], kind), len(subset_texts)),
                        "lower_is_better": True,
                    }
                    if subset == "test":
                        entry["real_recordings"] = rate(ceiling[folding], kind)
                    results["metrics"][f"{kind.upper()} {subset} [{asr_name}]{label}"] = entry

    embed = speaker_embedder()
    voice = np.mean([embed(r["audio"]) for r in target_rows], axis=0)
    voice /= np.linalg.norm(voice)
    acoustic = {}
    for name in models:
        per_seed = [acoustic_scores(references, waveforms, embed, voice) for waveforms in audio[name]["test"]]
        acoustic[name] = {key: np.nanmean([s[key] for s in per_seed], axis=0) for key in per_seed[0]}
    lower_is_better = {"mfcc_dtw": True, "f0_abs_error_hz": True, "duration_ratio": None,
                       "speaker_similarity": False, "clipped_fraction": True}
    for key, direction in lower_is_better.items():
        a, b = acoustic["original"][key], acoustic["finetuned"][key]
        results["metrics"][key] = {
            "original": float(np.nanmean(a)), "finetuned": float(np.nanmean(b)),
            "difference_95ci": bootstrap(lambda i: float(np.nanmean(b[i] - a[i])), len(texts)),
            "lower_is_better": direction,
        }

    if not args.skip_losses:
        for split in ("validation", "test"):
            losses = {name: model_losses(path, args.data, split) for name, path in models.items()}
            for key in losses["original"]:
                results["metrics"][f"{key.replace('val_', split + '_')}"] = {
                    "original": losses["original"][key], "finetuned": losses["finetuned"][key],
                    "lower_is_better": True}

    for name in models:
        from utils.training_utils import write_wavs

        write_wavs(str(out / "audio" / name / "test"), audio[name]["test"][0], 16000)
        write_wavs(str(out / "audio" / name / "extended"), audio[name]["extended"][0], 16000)
    write_wavs(str(out / "audio" / "real" / "test"), references, 16000)
    (out / "sentences.json").write_text(
        json.dumps({"test": texts, "extended": extended}, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_report(results, out / "comparison.md")
    print((out / "comparison.md").read_text(encoding="utf-8"))


def verdict(entry, sentences=None):
    """Only call a difference real when its confidence interval excludes zero."""
    interval = entry.get("difference_95ci")
    if sentences is not None and sentences < MIN_SENTENCES:
        return "too few sentences"
    if interval is None:
        return "no interval"
    if interval[0] <= 0 <= interval[1]:
        return "no clear difference"
    if entry["lower_is_better"] is None:
        return "changed"
    improved = (interval[1] < 0) == entry["lower_is_better"]
    return "better" if improved else "worse"


MIN_SENTENCES = 10


def write_report(results, path):
    lines = [
        f"Test: {results['test_sentences']} held-out recordings; extended: {results['extended_sentences']} unseen sentences.",
        "",
        "| Metric | Original MMS | Fine-tuned | Difference | 95% CI of difference | Verdict |",
        "|---|---|---|---|---|---|",
    ]
    for name, entry in results["metrics"].items():
        interval = entry.get("difference_95ci")
        interval = f"{interval[0]:+.4f} to {interval[1]:+.4f}" if interval else "-"
        sentences = results["extended_sentences" if " extended " in name else "test_sentences"]
        lines.append(f"| {name} | {entry['original']:.4f} | {entry['finetuned']:.4f} | "
                     f"{entry['finetuned'] - entry['original']:+.4f} | {interval} | {verdict(entry, sentences)} |")
    lines += [
        "",
        "- MOS, naturalness and pronunciation are not measured here: use scripts/listening_test.py with human listeners.",
        "- CER/WER come from speech recognizers and include their own errors; `real_recordings` in results.json is the floor.",
        "- Speaker similarity, pitch and MFCC distance compare with the training speaker, so they favour a model adapted "
        "to that voice. They measure voice match, not general quality.",
        "- A small test set gives wide intervals. 'no clear difference' is not evidence of equality.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["select", "compare"])
    parser.add_argument("--run", required=True)
    parser.add_argument("--data", default="work/dataset")
    parser.add_argument("--out")
    parser.add_argument("--original", default=ORIGINAL)
    parser.add_argument("--asr", nargs="+", default=list(ASR_MODELS), choices=list(ASR_MODELS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1000, 2000, 3000])
    parser.add_argument("--extended-limit", type=int, default=200)
    parser.add_argument("--skip-losses", action="store_true")
    args = parser.parse_args()
    (select if args.command == "select" else compare)(args)


if __name__ == "__main__":
    main()
