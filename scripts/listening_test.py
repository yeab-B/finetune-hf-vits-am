"""Blind human listening test (MOS) for the original and fine-tuned models.

    python scripts/listening_test.py build --evaluation RUN/evaluation --out RUN/listening
    python scripts/listening_test.py score --key RUN/listening_key.json ratings_1.csv ratings_2.csv ...

Send listeners only the RUN/listening folder. The key file stays outside it.
No score is produced without real ratings.
"""
import argparse
import csv
import html
import json
import random
import shutil
from pathlib import Path

import numpy as np

DIMENSIONS = ["naturalness", "pronunciation", "intelligibility"]


def build(args):
    evaluation, out = Path(args.evaluation), Path(args.out)
    sentences = json.loads((evaluation / "sentences.json").read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    pool = [(subset, i) for subset in ("test", "extended") for i in range(len(sentences[subset]))]
    chosen = rng.sample(pool, min(args.sentences, len(pool)))
    clips = []
    for subset, index in chosen:
        for system in ("original", "finetuned", "real"):
            source = evaluation / "audio" / system / subset / f"sample_{index}.wav"
            if source.is_file():
                clips.append((source, system, sentences[subset][index], f"{subset}-{index}"))
    rng.shuffle(clips)
    (out / "audio").mkdir(parents=True, exist_ok=True)
    key, blocks = {}, []
    for number, (source, system, text, sentence_id) in enumerate(clips, 1):
        item = f"item_{number:03d}"
        shutil.copyfile(source, out / "audio" / f"{item}.wav")
        key[item] = {"system": system, "sentence": sentence_id}
        choices = "".join(
            f'<label>{d} <select data-item="{item}" data-dim="{d}"><option></option>'
            + "".join(f"<option>{v}</option>" for v in range(1, 6)) + "</select></label> "
            for d in DIMENSIONS)
        blocks.append(f'<section><p>{number}. {html.escape(text)}</p>'
                      f'<audio controls preload="none" src="audio/{item}.wav"></audio><br>{choices}</section>')
    page = f"""<!DOCTYPE html>
<meta charset="utf-8"><title>Amharic speech rating</title>
<style>body{{font:16px sans-serif;max-width:46rem;margin:auto;padding:1rem}}section{{border-top:1px solid #ccc}}</style>
<h1>Amharic speech rating</h1>
<p>Use headphones. Rate each clip from 1 (bad) to 5 (excellent).</p>
{''.join(blocks)}
<p><button onclick="save()">Download my ratings</button></p>
<script>
function save() {{
  const rows = {{}};
  for (const s of document.querySelectorAll('select')) (rows[s.dataset.item] ??= {{}})[s.dataset.dim] = s.value;
  const dims = {json.dumps(DIMENSIONS)};
  const text = ['item,' + dims.join(',')].concat(Object.entries(rows).map(([k, v]) => k + ',' + dims.map(d => v[d]).join(','))).join('\\n');
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([text], {{type: 'text/csv'}}));
  a.download = 'ratings.csv';
  a.click();
}}
</script>
"""
    (out / "index.html").write_text(page, encoding="utf-8")
    key_path = out.parent / f"{out.name}_key.json"
    key_path.write_text(json.dumps(key, indent=2), encoding="utf-8")
    print(f"{len(clips)} clips -> {out / 'index.html'}; keep {key_path} private.")


def score(args):
    key = json.loads(Path(args.key).read_text(encoding="utf-8"))
    ratings = {}  # (system, dimension) -> sentence -> [scores]
    for path in args.ratings:
        with open(path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                info = key[row["item"]]
                for dimension in DIMENSIONS:
                    if row.get(dimension):
                        value = int(row[dimension])
                        if not 1 <= value <= 5:
                            raise ValueError(f"{path}: rating out of range for {row['item']}")
                        ratings.setdefault((info["system"], dimension), {}).setdefault(info["sentence"], []).append(value)
    if not ratings:
        raise ValueError("No ratings found.")
    rng = np.random.default_rng(42)

    def interval(values):
        means = [rng.choice(values, len(values)).mean() for _ in range(5000)]
        return f"{np.mean(values):.2f} [{np.percentile(means, 2.5):.2f}, {np.percentile(means, 97.5):.2f}]"

    print(f"Listener files: {len(args.ratings)}. Mean opinion score [95% CI over sentences].")
    for dimension in DIMENSIONS:
        per_system = {s: {k: np.mean(v) for k, v in ratings.get((s, dimension), {}).items()}
                      for s in ("original", "finetuned", "real")}
        for system, values in per_system.items():
            if values:
                print(f"  {dimension:15s} {system:10s} {interval(np.array(list(values.values())))}")
        shared = sorted(set(per_system["original"]) & set(per_system["finetuned"]))
        if shared:
            difference = np.array([per_system["finetuned"][k] - per_system["original"][k] for k in shared])
            print(f"  {dimension:15s} {'ft - orig':10s} {interval(difference)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    b = sub.add_parser("build")
    b.add_argument("--evaluation", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--sentences", type=int, default=20)
    b.add_argument("--seed", type=int, default=42)
    s = sub.add_parser("score")
    s.add_argument("--key", required=True)
    s.add_argument("ratings", nargs="+")
    args = parser.parse_args()
    (build if args.command == "build" else score)(args)


if __name__ == "__main__":
    main()
