"""Integration tests requiring the pinned ML dependencies; no pretrained weights are downloaded."""
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


def test_collator_without_speaker_id():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    from run_vits_finetuning import DataCollatorTTSWithPadding

    class Tokenizer:
        def pad(self, items, return_tensors, return_attention_mask):
            return {"input_ids": torch.tensor([item["input_ids"] for item in items]),
                    "attention_mask": torch.ones(len(items), len(items[0]["input_ids"]), dtype=torch.long)}

    class FeatureExtractor:
        def pad(self, batch, return_tensors, **kwargs):
            items = batch["input_features"]
            max_len = max(item.shape[0] for item in items)
            values = torch.zeros(len(items), max_len, items[0].shape[-1])
            mask = torch.zeros(len(items), max_len, dtype=torch.long)
            for index, item in enumerate(items):
                values[index, :item.shape[0]] = torch.as_tensor(item)
                mask[index, :item.shape[0]] = 1
            return {"input_features": values, "attention_mask": mask}

    collator = DataCollatorTTSWithPadding(Tokenizer(), FeatureExtractor(), True)
    batch = collator([{"input_ids": [1, 2], "waveform": [0.1, 0.2],
                       "labels": [[0.0, 0.1], [0.2, 0.3]],
                       "mel_scaled_input_features": [[0.0, 0.1], [0.2, 0.3]]}])
    assert "speaker_id" not in batch
    assert batch["input_ids"].shape == (1, 2)


def test_two_step_cpu_smoke(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    pytest.importorskip("datasets")
    pytest.importorskip("accelerate")
    pytest.importorskip("soundfile")
    root = Path(__file__).resolve().parents[1]
    fixture_dir = tmp_path / "fixture"
    subprocess.run([sys.executable, str(root / "tests" / "make_tiny_fixture.py"), "--out_dir", str(fixture_dir)], check=True)
    config_path = fixture_dir / "smoke_config.json"
    config = json.loads(config_path.read_text())
    config["output_dir"] = str(tmp_path / "run")
    config["do_eval"] = False
    config_path.write_text(json.dumps(config))
    cache_dir = tmp_path / "hf-cache"
    env = dict(os.environ, HF_HUB_DISABLE_TELEMETRY="1", HF_HOME=str(cache_dir),
               HF_DATASETS_CACHE=str(cache_dir / "datasets"), TRANSFORMERS_CACHE=str(cache_dir / "transformers"),
               MPLCONFIGDIR=str(tmp_path / "mpl"))
    subprocess.run([sys.executable, str(root / "run_vits_finetuning.py"), str(config_path)],
                   cwd=root, env=env, check=True, timeout=600)
    assert (tmp_path / "run" / "config.json").exists()
