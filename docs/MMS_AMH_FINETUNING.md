# Fine-tuning Meta MMS Amharic TTS: method, dataset and run guide

Status on 2026-12-26: the pipeline passes its checks on CPU. **The 5-epoch GPU experiment has not been run**, so there is
no result yet on whether fine-tuning improves the model.

## 1. Starting checkpoint

| Item | Value |
|---|---|
| Baseline | `facebook/mms-tts-amh` (VITS, `VitsModel`, 16 kHz, one voice, 28 romanized symbols, CC BY-NC 4.0: non-commercial) |
| Starting point | `work/mms-tts-amh-train`: the baseline generator plus Meta's `D_100000.pth` discriminator, built by `convert_original_discriminator_checkpoint.py` |
| Verified by `scripts/verify_checkpoint.py` | no missing weights; 762 generator tensors identical to the baseline; discriminator equals `D_100000.pth`; same audio as the baseline; recognizer CER 0.077 on three sentences |
| Optimizer state | new. This is *transfer learning from pretrained weights*, not resuming Meta's training run |

*Resuming* (your own interrupted run) restores model, discriminator, both optimizers, schedulers, RNG and step count from
`checkpoint-N`. *Starting from pretrained weights* restores only the weights.

## 2. Dataset

Source: `CAC_DA_TTS_am.csv`, 12,813 transcripts, 198 speaker labels, 23.8 hours. Full decode audit: no corrupted, empty or
duplicate audio. Many non-Common-Voice speakers have a constant DC offset near -0.125. See `reports/dataset/`.

Selected speaker: **spk111** (523 clips, the most of any label; clean, full-band).

- One voice? Speaker-verification clustering gives one cluster and pitch has one peak (about 124 Hz). The verifier has
  about 8.5% equal error rate on this corpus, so this is strong but not certain evidence.
- Transcripts: character error of two recognizers on the real audio is 11.2% (MMS) and 10.3% (XLSR). No clip exceeded 35%
  on both. This is not a human proof-read.
- Excluded 13 clips: 10 pitch outliers, 2 low voice similarity, 2 speaking-rate outliers (reasons can overlap).
- Split (seed 42, repeated sentences kept together): **458 train (40.2 min), 26 validation, 26 test**.
- Manifest: `reports/dataset/splits_spk111.csv`.
- Extended test: 200 sentences from other speakers that spk111 never reads (text only). It checks that general Amharic is retained.

Audio preparation: mono, DC removal, 16 kHz, silence trimmed to 0.1 s, RMS -23 dBFS (peak at most 0.95). Source files are
not modified.

The test set is small (26 clips). Expect wide confidence intervals.

## 3. Method and why

| Choice | Reason |
|---|---|
| Adversarial VITS fine-tuning (generator and discriminator) | the architecture Meta trained; the Hugging Face MMS recipe does the same |
| Text encoder frozen | it carries the text-to-pronunciation knowledge; 40 minutes of one voice is little data to retrain it. Low-resource VITS studies report this works about as well as or better than full fine-tuning |
| Learning rate 2e-5, betas 0.8/0.99, decay 0.999875 per epoch | Meta pretrained at 2e-4; ten times lower limits forgetting |
| Weight decay 0.01, gradient norm clipped to 1.0 | explicit and recorded |
| FP32, batch 8 | VITS alignment and KL terms can overflow in FP16; the data is small enough not to need FP16 |
| Loss weights mel 35, KL 1.5, duration 1, feature 1, adversarial 1, discriminator 3 | the recipe defaults |
| No LoRA/adapters | no tested adapter support for this convolutional GAN, and memory is not a constraint |
| 5 epochs, about 290 steps | a first experiment, not convergence |

Gradual unfreezing: after this run, start a **new** run with `model_name_or_path` set to a training checkpoint and
`freeze_modules` changed. Do not change `freeze_modules` while resuming: the optimizer state would no longer match.

## 4. Validation, selection and testing

- Every epoch, and before training (epoch 0 = baseline): seeded mel, KL and duration loss on validation, and three fixed
  sentences synthesized to `samples/epoch-N/`.
- `evaluate.py select`: lowest **validation** recognizer CER (tie: validation loss). The test set is never used here.
- `evaluate.py compare`: baseline and selected model on the same test and extended sentences, same normalization and seeds.
  CER/WER from two recognizers (MMS-1B Amharic and an XLSR-53 Amharic model, no language model), MFCC-DTW distance, pitch
  error, duration ratio, speaker similarity, clipping and losses, with 95% bootstrap intervals.
- `listening_test.py`: blind 1-5 ratings of naturalness, pronunciation and intelligibility. **MOS exists only after people rate.**

How to read it:

- Speaker similarity, pitch and MFCC distance compare with spk111. They will favour the fine-tuned model simply because it
  learns that voice (Meta's voice is about 95 Hz, spk111 about 124 Hz). This is voice match, not better Amharic.
- For general quality, rely on CER/WER (especially the extended set) and listeners.
- Meta's recognizer was trained partly on Common Voice, so its error on real spk111 audio may be optimistic.
- "no clear difference" does not mean "equal".

## 5. Run it

### Upload bundles

`work/bundle/mms_amh_code.zip` and `work/bundle/mms_amh_data.zip`. Rebuild the code bundle after code changes.

**Kaggle:** create a Dataset from the data zip (and one from the code zip, unless the code is pushed to GitHub). Open
`notebooks/kaggle_mms_amh.ipynb`, attach them, choose GPU T4, turn Internet on, run all. Use "Save & Run All" so outputs
persist. To continue later, attach the previous notebook output as input.

**Colab:** put both zips in `MyDrive/mms_amh/`, open `notebooks/colab_mms_amh.ipynb`, choose a GPU runtime, run all.
After a disconnect run all again; training resumes from the last finished epoch. Keep about 5 GB free on Drive.

### Longer training

Raise `EPOCHS` in notebook section 7 and rerun; it continues in the same run folder. Set `export_every_n_epochs` to 5 and
`early_stopping_patience` to about 10 in the config for long runs. Then rerun `select` and `compare`. Do not tune settings
on the test results.

### Locally (commands)

```bash
python scripts/investigate_dataset.py --csv CSV --wav-root WAV1 --wav-root WAV2
python scripts/check_speaker.py --speaker spk111
python scripts/check_transcripts.py --speaker spk111
python scripts/make_splits.py --speaker spk111
python convert_original_discriminator_checkpoint.py --language_code amh --pytorch_dump_folder_path work/mms-tts-amh-train
python scripts/verify_checkpoint.py
python run_vits_finetuning.py training_config_examples/finetune_mms_amh.json
python scripts/evaluate.py select  --run work/runs/spk111_5ep
python scripts/evaluate.py compare --run work/runs/spk111_5ep
python scripts/listening_test.py build --evaluation work/runs/spk111_5ep/evaluation --out work/runs/spk111_5ep/listening
```

### Outputs in the run folder

`checkpoint-N/` (latest two, resumable), `exports/epoch-N/`, `exports/best_val_loss/`, `selected/` (final choice),
`model.safetensors` (latest, with discriminator), `history.jsonl`, `samples/`, `selection.json`, `evaluation/`.
The baseline is never written to.

## 6. Changes to the code

| File | Change |
|---|---|
| `run_vits_finetuning.py` | fixed the preprocessing crash, false resume and dropout-off training; refuses checkpoints with missing weights; freezing; weight decay; NaN stop; per-epoch validation, history, exports and state; removed duplicated validation code, unused plot logging and the usage-telemetry call |
| `utils/training_utils.py` (new) | resume, pruning, seeded validation, inference export |
| `utils/romanizer_cache.py` (new) | tokenization no longer reloads `uroman` per sentence (about 4 s each); identical token IDs |
| `utils/amharic_text.py` | numbers attached to prefixes, decimals, `ዓ.ም`, `ዶ/ር` and similar |
| `utils/asr.py`, `utils/text_metrics.py` (new) | Amharic recognition and CER/WER |
| `scripts/` (new) | dataset audit, speaker and transcript checks, splits, checkpoint verification, evaluation, listening test, notebook builder |
| `infer.py` | fails on empty tokens; fixed seed |
| `tests/` | repaired the tiny model; resume, export, number and split tests |
| `requirements.txt` | pinned `librosa` and `uroman` |
| `notebooks/` | new Kaggle and Colab notebooks; three crash fixes in the old one |

`reports/PROJECT_INSPECTION.md` predates these changes and any end-to-end run.

## 7. Sources

- [MMS paper](https://arxiv.org/abs/2305.13516) and [MMS repository](https://github.com/facebookresearch/fairseq/tree/main/examples/mms)
- [facebook/mms-tts-amh](https://huggingface.co/facebook/mms-tts-amh), [training config](https://huggingface.co/facebook/mms-tts/raw/main/full_models/amh/config.json)
- [Hugging Face VITS/MMS fine-tuning recipe](https://github.com/ylacombe/finetune-hf-vits)
- [Amharic XLSR-53 recognizer](https://huggingface.co/agkphysics/wav2vec2-large-xlsr-53-amharic)
- Freezing in low-resource VITS: [AdaptVITS](https://www.ubishops.ca/wp-content/uploads/chowdhury20260715.pdf), [arXiv 2312.01107](https://arxiv.org/pdf/2312.01107)
- A case where MMS fine-tuning made CER worse: [moore-tts-mms-v04](https://huggingface.co/anyantudre/moore-tts-mms-v04)
