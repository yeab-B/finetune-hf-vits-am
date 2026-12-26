"""Check that a corpus speaker label is really one voice, using speaker-verification embeddings.

    python scripts/check_speaker.py --speaker spk111

Clusters the speaker's clips by cosine similarity and compares them with clips of
other speakers. Writes reports/dataset/voice_<speaker>.csv (cluster per clip).
"""
import argparse
import collections
import csv
import random

import librosa
import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from transformers import AutoFeatureExtractor, WavLMForXVector

MODEL = "microsoft/wavlm-base-plus-sv"


def embed(paths, extractor, model):
    vectors = []
    for index, path in enumerate(paths):
        audio, _ = librosa.load(path, sr=16000, mono=True)
        audio = audio[: 16000 * 10] - audio.mean()
        inputs = extractor(audio, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            vector = model(**inputs).embeddings[0]
        vectors.append(torch.nn.functional.normalize(vector, dim=0).numpy())
        if index % 100 == 0:
            print(f"embedded {index}/{len(paths)}", flush=True)
    return np.stack(vectors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--speaker", required=True)
    parser.add_argument("--clips", default="reports/dataset/clips.csv")
    parser.add_argument("--out", default="reports/dataset")
    parser.add_argument("--threshold", type=float, default=0.75, help="cosine similarity joining two clusters")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    with open(args.clips, encoding="utf-8") as handle:
        rows = [r for r in csv.DictReader(handle) if r["status"] == "ok"]
    target = [r for r in rows if r["speaker"] == args.speaker]
    others = collections.defaultdict(list)
    for r in rows:
        if r["speaker"] != args.speaker:
            others[r["speaker"]].append(r)
    rng = random.Random(args.seed)
    controls = [r for s in rng.sample(sorted(others), 30) for r in rng.sample(others[s], 4)]

    extractor = AutoFeatureExtractor.from_pretrained(MODEL)
    model = WavLMForXVector.from_pretrained(MODEL).eval()
    target_vectors = embed([r["path"] for r in target], extractor, model)
    control_vectors = embed([r["path"] for r in controls], extractor, model)

    tree = linkage(target_vectors, method="average", metric="cosine")
    labels = fcluster(tree, t=1 - args.threshold, criterion="distance")
    sizes = collections.Counter(labels)
    main_label = sizes.most_common(1)[0][0]
    centroid = target_vectors[labels == main_label].mean(axis=0)
    centroid /= np.linalg.norm(centroid)
    similarity = target_vectors @ centroid
    control_similarity = control_vectors @ centroid

    order = {label: rank for rank, (label, _) in enumerate(sizes.most_common())}
    with open(f"{args.out}/voice_{args.speaker}.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["speaker", "wav_id", "cluster", "similarity"])
        for r, label, score in zip(target, labels, similarity):
            writer.writerow([r["speaker"], r["wav_id"], order[label], f"{score:.4f}"])

    print(f"{args.speaker}: {len(target)} clips, clusters (largest first): {[n for _, n in sizes.most_common()][:10]}")
    print("main-voice similarity percentiles 1/5/50:", np.percentile(similarity, [1, 5, 50]).round(3).tolist())
    print("other speakers similarity percentiles 50/95/99:",
          np.percentile(control_similarity, [50, 95, 99]).round(3).tolist())


if __name__ == "__main__":
    main()
