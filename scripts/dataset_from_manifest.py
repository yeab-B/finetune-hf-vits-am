"""Rebuild the prepared dataset from the raw corpus and the committed split manifest.

    python scripts/dataset_from_manifest.py --raw /path/to/amharic_dataset --out work/dataset

No audit or speech recognition is repeated: which clips are used, and in which split,
comes from reports/dataset/splits_<speaker>.csv, so the split is the same everywhere.
"""
import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_splits import read_csv, write_extended_text, write_parquet  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, help="folder with CAC_DA_TTS_am.csv and wav/<speaker>/")
    parser.add_argument("--out", required=True)
    parser.add_argument("--speaker", default="spk111")
    args = parser.parse_args()
    raw, out = Path(args.raw), Path(args.out)

    reports = ROOT / "reports" / "dataset"
    manifest = [r for r in read_csv(reports / f"splits_{args.speaker}.csv") if r["split"] != "excluded"]
    paths = {p.stem: p for p in raw.glob(f"**/{args.speaker}/*.wav")}
    missing = [r["wav_id"] for r in manifest if r["wav_id"] not in paths]
    if missing:
        raise SystemExit(
            f"{len(missing)} of {len(manifest)} {args.speaker} recordings are not in {raw} (e.g. {missing[:3]}). "
            "This copy of the corpus is incomplete: attach the prepared mms_amh_data.zip instead.")

    splits = {name: [dict(r, path=str(paths[r["wav_id"]])) for r in manifest if r["split"] == name]
              for name in ("train", "validation", "test")}
    minutes = write_parquet(splits, out)

    with open(next(raw.glob("**/CAC_DA_TTS_am.csv")), encoding="utf-8-sig", newline="") as handle:
        everything = [{"speaker": r["speaker"], "text": r["transcription"].strip()} for r in csv.DictReader(handle)]
    summary = json.loads((reports / f"splits_{args.speaker}.json").read_text(encoding="utf-8"))
    count = write_extended_text(everything, args.speaker, summary["seed"], summary["extended_text_sentences"], out)
    if {k: len(v) for k, v in splits.items()} != summary["split_clips"] or count != summary["extended_text_sentences"]:
        raise SystemExit("The rebuilt dataset does not match the recorded split counts.")
    print("minutes per split:", minutes)
    shutil.copyfile(reports / f"splits_{args.speaker}.json", out / "splits.json")  # written last: marks completion
    print(f"Dataset ready in {out}: {summary['split_clips']}")


if __name__ == "__main__":
    main()
