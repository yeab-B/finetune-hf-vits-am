"""Pre-training gate: is the converted starting checkpoint exactly Meta's Amharic model?

    python scripts/verify_checkpoint.py --train-checkpoint work/mms-tts-amh-train

Exits non-zero on any failure. Also writes speech from the starting point and reports how
well an Amharic recognizer understands it.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import VitsModelForPreTraining  # noqa: E402
from utils.amharic_text import normalize_amharic  # noqa: E402
from utils.asr import load_asr  # noqa: E402
from utils.text_metrics import error_counts  # noqa: E402
from utils.training_utils import synthesize, write_wavs  # noqa: E402

SENTENCES = ["ሰላም ለዓለም።", "ዛሬ ጥሩ ቀን ነው።", "ኢትዮጵያ በምስራቅ አፍሪካ የምትገኝ አገር ናት።"]


def check(condition, message):
    print(("PASS " if condition else "FAIL ") + message)
    if not condition:
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-checkpoint", default="work/mms-tts-amh-train")
    parser.add_argument("--original", default="facebook/mms-tts-amh")
    parser.add_argument("--out", default="work/verify")
    args = parser.parse_args()

    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer, VitsModel

    original = VitsModel.from_pretrained(args.original).eval()
    model, info = VitsModelForPreTraining.from_pretrained(args.train_checkpoint, output_loading_info=True)
    model.eval()
    check(not info["missing_keys"] and not info["mismatched_keys"] and not info["unexpected_keys"],
          "training checkpoint loads with no missing, mismatched or unexpected weights")

    reference, restored = original.state_dict(), model.state_dict()
    absent = [k for k in reference if k not in restored]
    different = [k for k in reference if k in restored and not torch.equal(reference[k], restored[k])]
    check(not absent and not different, f"all {len(reference)} generator tensors are identical to {args.original}")

    d_path = hf_hub_download("facebook/mms-tts", "D_100000.pth", subfolder="full_models/amh")
    source = torch.load(d_path, map_location="cpu", weights_only=False)["model"]
    d_state = model.discriminator.state_dict()
    unmatched = 0
    for key, value in source.items():
        key = key.replace("conv_post", "final_conv")
        if key.endswith(".weight_g"):
            prefix = key[: -len(".weight_g")]
            direction = source[prefix.replace("final_conv", "conv_post") + ".weight_v"]
            expected, key = torch._weight_norm(direction, value, 0), prefix + ".weight"
        elif key.endswith(".weight_v"):
            continue
        else:
            expected = value
        unmatched += key not in d_state or not torch.allclose(d_state[key], expected, atol=1e-6)
    check(unmatched == 0, "discriminator weights equal Meta's D_100000.pth")

    tokenizer = AutoTokenizer.from_pretrained(args.train_checkpoint)
    reference_tokenizer = AutoTokenizer.from_pretrained(args.original)
    texts = [normalize_amharic(t) for t in SENTENCES]
    check(all(tokenizer(t)["input_ids"] == reference_tokenizer(t)["input_ids"] and tokenizer(t)["input_ids"]
              for t in texts), "tokenizer matches the original and produces tokens")

    from_original = synthesize(original, reference_tokenizer, texts, seed=1000)
    from_training = synthesize(model, tokenizer, texts, seed=1000)
    check(all(a.shape == b.shape and np.allclose(a, b, atol=1e-4) for a, b in zip(from_original, from_training)),
          "starting checkpoint generates the same audio as the original")
    write_wavs(args.out, from_original, 16000)

    transcribe = load_asr("mms-1b-amh")
    errors = total = 0
    for text, audio in zip(texts, from_original):
        heard = transcribe(audio, 16000)
        e, n, _, _ = error_counts(text, heard)
        errors, total = errors + e, total + n
        print(f"     said : {text}\n     heard: {heard}")
    check(errors / total < 0.3, f"speech is intelligible Amharic (recognizer CER {errors / total:.3f})")

    import librosa

    pitches = []
    for audio in from_original:
        f0 = librosa.pyin(audio, fmin=60, fmax=400, sr=16000)[0]
        pitches.append(np.nanmedian(f0))
    print(f"INFO original model voice: median pitch {np.median(pitches):.0f} Hz; samples in {args.out}")


if __name__ == "__main__":
    main()
