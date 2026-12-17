"""Synthesize Amharic speech from a local VITS/MMS checkpoint."""
import argparse

import numpy as np
import soundfile as sf
import torch
from transformers import AutoTokenizer, VitsModel

from utils.amharic_text import normalize_amharic


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir")
    parser.add_argument("text")
    parser.add_argument("output_wav")
    parser.add_argument("--canonicalize-homophones", action="store_true")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = VitsModel.from_pretrained(args.model_dir)
    text = normalize_amharic(args.text, args.canonicalize_homophones)
    inputs = tokenizer(text, return_tensors="pt")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    with torch.no_grad():
        audio = model(**{key: value.to(device) for key, value in inputs.items()}).waveform.squeeze().cpu().numpy()
    sf.write(args.output_wav, np.asarray(audio), 16000, subtype="PCM_16")


if __name__ == "__main__":
    main()
