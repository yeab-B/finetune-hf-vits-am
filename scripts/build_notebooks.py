"""Generate notebooks/kaggle_mms_amh.ipynb and notebooks/colab_mms_amh.ipynb.

Edit this file, not the notebooks: only the platform setup cell differs between them.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

COMMON_SETUP = '''
import json, os, shutil, subprocess, sys, zipfile
from pathlib import Path

GIT_URL = "https://github.com/yeab-B/finetune-hf-vits-am.git"

def run(*args, cwd=None):
    """Run a command, stream its output and stop the notebook if it fails."""
    print("$", *args, flush=True)
    process = subprocess.Popen([str(a) for a in args], cwd=cwd, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in process.stdout:
        print(line, end="")
    if process.wait():
        raise RuntimeError(f"command failed with exit code {process.returncode}: {args[:3]}")

def py(*args):
    run(sys.executable, *args, cwd=PROJECT)

def has_code(folder):
    return (folder / "scripts" / "evaluate.py").is_file()
'''

KAGGLE_SETUP = COMMON_SETUP + '''
INPUT, STORE = Path("/kaggle/input"), Path("/kaggle/working")
PROJECT = STORE / "project"
if not has_code(PROJECT):
    attached = [p.parent.parent for p in INPUT.glob("**/scripts/evaluate.py")]
    if attached:
        shutil.copytree(attached[0], PROJECT, dirs_exist_ok=True)
    else:
        run("git", "clone", GIT_URL, PROJECT)
assert has_code(PROJECT), "Project code with scripts/evaluate.py not found (attach the code bundle or push to GitHub)."
if (PROJECT / ".git").is_dir():
    run("git", "-C", PROJECT, "pull", "--ff-only")

found = [p.parent for p in INPUT.glob("**/splits.json")]
if found:
    DATA = found[0]
else:
    # Only the raw corpus is attached: rebuild the same split from the manifest in the repository.
    raw = [p.parent for p in INPUT.glob("**/CAC_DA_TTS_am.csv")]
    assert raw, "Attach either the prepared dataset (mms_amh_data.zip) or the raw amharic_dataset folder."
    DATA = STORE / "dataset"
    if not (DATA / "splits.json").is_file():
        py("-m", "pip", "install", "-q", "-r", "requirements.txt")
        py("scripts/dataset_from_manifest.py", "--raw", raw[0], "--out", DATA)
RUN = STORE / "runs" / "spk111_5ep"

# Continue a previous session: attach that session's output as input; it is copied here once.
previous = [p.parent for p in INPUT.glob("**/runs/spk111_5ep/history.jsonl")]
if previous and not RUN.exists():
    shutil.copytree(previous[0], RUN)
    print("Restored previous run from", previous[0])
'''

COLAB_SETUP = COMMON_SETUP + '''
from google.colab import drive
drive.mount("/content/drive")

# Put mms_amh_code.zip and mms_amh_data.zip (or the unzipped folders) in this Drive folder.
STORE = Path("/content/drive/MyDrive/mms_amh")
STORE.mkdir(parents=True, exist_ok=True)
PROJECT = Path("/content/project")
if not has_code(PROJECT):
    if (STORE / "mms_amh_code.zip").is_file():
        zipfile.ZipFile(STORE / "mms_amh_code.zip").extractall(PROJECT)
    else:
        run("git", "clone", GIT_URL, PROJECT)
assert has_code(PROJECT), "Project code with scripts/evaluate.py not found."

DATA = Path("/content/dataset")
if not (DATA / "splits.json").is_file():
    if (STORE / "mms_amh_data.zip").is_file():
        zipfile.ZipFile(STORE / "mms_amh_data.zip").extractall(DATA)
    else:
        shutil.copytree(STORE / "dataset", DATA, dirs_exist_ok=True)
RUN = STORE / "runs" / "spk111_5ep"   # on Drive, so a disconnect loses at most one epoch
'''

SHARED = [
    ("md", "## 2. Install dependencies\nTorch from the runtime is kept. Training runs in subprocesses, so no kernel restart is needed."),
    ("code", '''
os.environ.update(HF_HUB_DISABLE_TELEMETRY="1", CUDA_VISIBLE_DEVICES="0", TOKENIZERS_PARALLELISM="false",
                  USE_TF="0", USE_FLAX="0",
                  PYTHONUNBUFFERED="1")
py("-m", "pip", "install", "-q", "-r", "requirements.txt", "pytest")
'''),
    ("md", "## 3. GPU, versions, imports and the alignment extension"),
    ("code", '''
py("-c", "import torch, numpy, scipy, transformers, datasets, accelerate, librosa, uroman;"
         "print('torch', torch.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__,"
         " 'transformers', transformers.__version__);"
         "assert torch.cuda.is_available(), 'Enable a GPU runtime';"
         "print(torch.cuda.get_device_name(0), round(torch.cuda.get_device_properties(0).total_memory/1e9,1), 'GB')")
run(sys.executable, "setup.py", "build_ext", "--inplace", cwd=PROJECT / "monotonic_align")
py("-c", "from monotonic_align import maximum_path; import utils; print('imports OK')")
'''),
    ("md", "## 4. Data check"),
    ("code", '''
summary = json.loads((DATA / "splits.json").read_text())
print(json.dumps(summary, indent=2))
for name in ("train.parquet", "validation.parquet", "test.parquet", "extended_text_test.txt"):
    assert (DATA / name).is_file(), f"missing {name}"
'''),
    ("md", "## 5. Build and verify the starting checkpoint\nDownloads Meta's `facebook/mms-tts-amh` and `D_100000.pth`. The original is only read."),
    ("code", '''
START = PROJECT / "work" / "mms-tts-amh-train"
if not (START / "model.safetensors").is_file():
    py("convert_original_discriminator_checkpoint.py", "--language_code", "amh", "--pytorch_dump_folder_path", START)
py("scripts/verify_checkpoint.py", "--train-checkpoint", START)
'''),
    ("md", "## 6. Tests and a two-step training gate\nFull training must not start unless these pass."),
    ("code", '''
py("-m", "pytest", "-q", "-p", "no:cacheprovider", "tests")

config = json.loads((PROJECT / "training_config_examples" / "finetune_mms_amh.json").read_text())
config.update(model_name_or_path=str(START), dataset_name=str(DATA), output_dir=str(RUN), fp16=False)

gate = dict(config, output_dir="/tmp/mms_gate", overwrite_output_dir=True, report_to="none",
            max_steps=2, max_train_samples=16, max_eval_samples=4)
gate_path = PROJECT / "work" / "gate.json"
gate_path.write_text(json.dumps(gate, indent=2))
py("run_vits_finetuning.py", gate_path)
'''),
    ("md", "## 7. Train (5 epochs)\nRe-running this cell after an interruption resumes from the last saved epoch.\n"
           "To train longer, raise `EPOCHS` and run it again."),
    ("code", '''
EPOCHS = 5
BATCH_SIZE = 8   # use 4 if CUDA runs out of memory
config.update(num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH_SIZE)
config_path = RUN.parent / f"{RUN.name}.json"
config_path.parent.mkdir(parents=True, exist_ok=True)
config_path.write_text(json.dumps(config, indent=2, ensure_ascii=False))
py("run_vits_finetuning.py", config_path)
py("-c", f"import json;[print(json.loads(l)) for l in open('{RUN}/history.jsonl')]")
'''),
    ("md", "## 8. Listen: same sentences before (epoch 0) and after each epoch"),
    ("code", '''
from IPython.display import Audio, display
for folder in sorted((RUN / "samples").iterdir(), key=lambda p: int(p.name.split("-")[1])):
    print(folder.name)
    for wav in sorted(folder.glob("*.wav")):
        display(Audio(filename=str(wav)))
'''),
    ("md", "## 9. Select the checkpoint (validation only), then compare on the test set"),
    ("code", '''
py("scripts/evaluate.py", "select", "--run", RUN, "--data", DATA)
py("scripts/evaluate.py", "compare", "--run", RUN, "--data", DATA)
'''),
    ("md", "## 10. Blind listening test and download\nSend `listening/` to Amharic speakers; keep `listening_key.json`. "
           "Score their CSV files with `scripts/listening_test.py score`."),
    ("code", '''
py("scripts/listening_test.py", "build", "--evaluation", RUN / "evaluation", "--out", RUN / "listening")
results = STORE / "mms_amh_results"
archive = shutil.make_archive(str(results), "zip", RUN, "evaluation")
shutil.make_archive(str(STORE / "mms_amh_listening"), "zip", RUN, "listening")
print("Saved", archive, "and the listening kit; model:", RUN / "selected")
'''),
]


def cell(kind, source):
    source = source.strip("\n")
    base = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {},
            "source": source.splitlines(keepends=True)}
    if kind == "code":
        base.update(execution_count=None, outputs=[])
    return base


def main():
    intro = {
        "kaggle": "# Fine-tune Meta MMS Amharic TTS (Kaggle)\nSettings: GPU T4, Internet on. Attach the prepared "
                  "dataset (and the code bundle unless the code is on GitHub).",
        "colab": "# Fine-tune Meta MMS Amharic TTS (Google Colab)\nRuntime: GPU. Everything persistent lives in "
                 "`MyDrive/mms_amh` (keep about 5 GB free).",
    }
    for name, setup in (("kaggle", KAGGLE_SETUP), ("colab", COLAB_SETUP)):
        cells = [cell("md", intro[name]), cell("md", "## 1. Platform setup"), cell("code", setup)]
        cells += [cell(*c) for c in SHARED]
        notebook = {"cells": cells, "nbformat": 4, "nbformat_minor": 5, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "accelerator": "GPU"}}
        for index, item in enumerate(notebook["cells"]):
            item["id"] = f"cell-{index}"
            if item["cell_type"] == "code":
                compile("".join(item["source"]), f"{name}:{index}", "exec")
        path = ROOT / "notebooks" / f"{name}_mms_amh.ipynb"
        path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()
