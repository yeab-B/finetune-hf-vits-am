# VITS/MMS project inspection and repair report

**Scope.** Reviewed every repository Python file, all three JSON training examples, `requirements.txt`, the README, Cython source/build script, custom VITS configuration/model/feature extractor, GAN losses, preprocessing, optimizer/scheduler setup, checkpoint/resume code, evaluation, and inference-related paths. Static compilation succeeded both before and after edits. The available environment is CPython 3.14 with PyTorch installed but without Transformers, Datasets, Accelerate, Cython, or CUDA, so end-to-end and extension execution cannot be established here.

## Dependency map

| File | Role and connections |
|---|---|
| `run_vits_finetuning.py` | Entry point. Parses model/data/training arguments; loads Hugging Face datasets, tokenizer, config and feature extractor; preprocesses audio/text; builds the collator and loaders; calls `VitsModelForPreTraining`, `maximum_path`, losses and the discriminator; runs Accelerate optimization, evaluation, logging, checkpointing and optional Hub publishing. |
| `utils/configuration_vits.py` | Extends Transformers `PretrainedConfig`; defines generator, audio, speaker, and discriminator dimensions consumed by model and feature extractor. |
| `utils/modeling_vits_training.py` | Custom training architecture. Contains generator modules, posterior encoder, duration predictors, flow, HiFi-GAN decoder, discriminator, alignment fallback, output dataclasses, and inference/training forward paths. Uses `VitsConfig`, Transformers model base classes, PyTorch, NumPy, and optionally supplied monotonic alignment. |
| `utils/feature_extraction_vits.py` | VITS waveform padding and FFT/mel feature extraction. Used in preprocessing, the collator, and training/evaluation losses. |
| `utils/romanize.py` | Calls the external Perl `uroman.pl` program for checkpoints that require romanization. Used by training preprocessing and full-generation text setup. |
| `utils/plot.py` | Renders alignment and spectrogram images for TensorBoard/W&B evaluation logging. |
| `utils/__init__.py` | Public re-exports for config, feature extractor, model/discriminator, segment slicing, plotting, and romanization. |
| `monotonic_align/core.pyx` | Cython dynamic-programming maximum monotonic path implementation. |
| `monotonic_align/setup.py` | Compiles the Cython source into `monotonic_align.core`; imported by `monotonic_align/__init__.py` and passed to the model in training. |
| `convert_original_discriminator_checkpoint.py` | Loads a base VITS/MMS generator and original discriminator checkpoint, maps discriminator parameter names, creates a combined training checkpoint, and optionally publishes it. |
| `training_config_examples/*.json` | Sample configurations for English, Gujarati, and Korean. Select dataset/model/tokenizer behavior and training, evaluation, logging, precision, and publishing options. |
| `requirements.txt` | Declares the supported Python dependency set; the active Kaggle/Colab image provides the CUDA-specific PyTorch build. |
| `notebooks/vits_kaggle_workflow.ipynb` | Guided 40-code-cell Kaggle workflow: setup, static/import checks, Cython build, model/data inspection, batch/forward/loss/backward/update checks, short training, evaluation, checkpoint reload, and WAV inference. |
| `README.md` | Project use, model/checkpoint selection, environment setup, training, inference, and licensing context. |

No circular imports were found in the repository source. The local `utils` package imports the custom model, while the custom model imports only the local configuration, avoiding a cycle. The training entry point imports `utils` and `monotonic_align`.

## Confirmed findings and changes

| File / function | Problem | Severity | Fix | Verification |
|---|---|---:|---|---|
| `utils/modeling_vits_training.py`, `VitsModel.forward` and `VitsModelForPreTraining.forward` | Speaker batch check used `len(speaker_id == len(input_ids))`. For tensor/list IDs this attempts `len(bool)` or compares element values to the batch length, so valid multi-speaker batches fail or validate incorrectly. | High | Compare `len(speaker_id)` directly with `len(input_ids)`. | Static source check and compileall. Runtime multi-speaker test requires Transformers/model checkpoint and remains NOT TESTED here. |
| `run_vits_finetuning.py`, `main` / `Accelerator` setup | `TrainingArguments.fp16`/`bf16` never reached Accelerate, and model forwards lacked `accelerator.autocast()`. Configurations that requested FP16 therefore did not activate mixed precision. | High | Select `mixed_precision` from fp16/bf16, reject both enabled together, and wrap model/discriminator forwards in Accelerator autocast. | Static source check and compileall. CUDA scaler/autocast training remains NOT TESTED without CUDA/dependencies. |
| `run_vits_finetuning.py`, generator update | Generator loss traversed discriminator weights, creating discriminator gradients during the generator pass. Those gradients could mix with the next discriminator update and gradient accumulation. | High | Preserve existing discriminator-loss gradient tensors, compute target maps without gradients, preserve candidate-audio gradients through D, then restore only the saved discriminator gradients after generator backward. | Static source check and compileall; numerical GAN update remains NOT TESTED. |
| `utils/plot.py`, plotting functions | `FigureCanvas.tostring_rgb()` is removed in current Matplotlib releases. Evaluation logging would fail at image conversion. | Medium | Convert `buffer_rgba()` to an RGB NumPy array. | PASS: both plotting helpers rendered expected RGB `uint8` arrays with Matplotlib 3.11.2. |
| `monotonic_align/setup.py` | Used `distutils` directly and relied on implicit extension naming plus README manual directory creation. This is brittle on modern Python/setuptools. | Medium | Use setuptools `Extension`, declare the expected module name `monotonic_align.core`, create its output directory, and set Cython language level. | Static inspection only. Actual Cython build is NOT TESTED because Cython is absent. |
| `utils/feature_extraction_vits.py`, `_torch_extract_fbank_features` | A non-empty waveform shorter than the reflect-padding width fails inside `torch.nn.functional.pad`; very short input may also remain shorter than `n_fft` after symmetric padding. | Medium | Use replication padding sized to produce at least one STFT window for short non-empty inputs, retain reflection for ordinary clips, and raise a clear error for empty audio. Convert inputs to float32 for stable STFT/mel math under mixed precision. | Static inspection/compileall; numerical feature comparison NOT TESTED because Transformers is absent. |
| `run_vits_finetuning.py`, preprocessing/token truncation | `max_tokens_length` was declared `float` but used as a list slice index. Config parsing therefore produced a float boundary and preprocessing failed. | High | Type the existing limit as `int`. | Static source check and compileall; Datasets unavailable. |
| `utils/feature_extraction_vits.py`, attention mask | Striding a sample-level mask by hop length can leave one more position than the actual STFT frame count for non-hop-aligned lengths. | Medium | Crop the strided mask to the measured spectral frame count. | Static source check and compileall; Transformers unavailable. |
| `run_vits_finetuning.py`, `compute_val_metrics_and_losses` | Gather repeated scalar losses using configured train batch size, not the actual current output batch size. This can misweight a smaller final evaluation batch. | Medium | Repeat by the actual model output batch dimension. | Static source check and compileall; distributed eval remains NOT TESTED. |
| `run_vits_finetuning.py`, `main` | `do_train=false` left `train_dataloader=None`, then unconditionally computed its length and built training optimizers/schedulers. The advertised argument combination crashed later with an indirect error. | Medium | Fail early with an explicit message that this script performs evaluation during training and requires `do_train`. | Static source check and compileall. |
| `run_vits_finetuning.py`, max sample selection | A requested max sample count greater than dataset size passed an out-of-range `range()` to `Dataset.select`. | Low | Cap selections at the current split length. | Static source check and compileall; Datasets unavailable. |
| `run_vits_finetuning.py`, periodic evaluation | Model remained in training mode during validation, so dropout could perturb validation and generated samples. | Medium | Switch to eval mode during periodic/final validation and restore training mode afterward. | Static source check and compileall; actual deterministic eval is NOT TESTED. |
| `requirements.txt` | Dependencies were unpinned and the final Cython entry had no trailing newline. Installation could resolve incompatible APIs and binary packages over time. | Medium | Pin project-facing libraries for CPython 3.12, leave runtime-managed PyTorch CUDA wheel intact, and document this policy. | Not installed in this environment; see compatibility status below. |

### Original and corrected snippets for the principal fixes

**Speaker ID validation**

Original: `len(speaker_id) == 1 or len(speaker_id == len(input_ids))`

Corrected: `len(speaker_id) == 1 or len(speaker_id) == len(input_ids)`

The corrected expression compares lengths and does not apply `len()` to a boolean result.

**Mixed precision setup**

Original: `Accelerator(gradient_accumulation_steps=..., log_with=..., ...)`, with ordinary model calls.

Corrected: select `fp16`, `bf16`, or `no` from training arguments, pass it as `mixed_precision`, and place model/discriminator forwards under `accelerator.autocast()`. Accelerate owns the scaler behavior for FP16. GPU precision stability and memory behavior must still be tested on Kaggle.

**Discriminator update isolation**

Original: discriminator parameters remained trainable while `loss_gen` and `loss_fmaps` were backpropagated.

Corrected: save the discriminator-loss gradient references and clear `.grad` fields before generator backward, compute target feature maps without gradients, preserve candidate-audio gradients through the discriminator, then restore only the saved gradients afterward. This keeps gradient accumulation without allocating a second full discriminator-gradient copy.

## Debugging report

| File | Function/area | Problem | Severity | Fix | Verification |
|---|---|---|---|---|---|
| `run_vits_finetuning.py` | arguments / device setup | GPU availability is governed by Accelerate and the runtime; fp16 config had been inert. | Confirmed | Accelerator mixed precision now follows fp16/bf16 arguments. | Source check; no CUDA available. |
| `run_vits_finetuning.py` | preprocessing | Float-valued token truncation caused an invalid slice index; sample rates are resampled by `cast_column`. Uroman requires external Perl executable and a valid path. | Confirmed | Token limit is now integer; sample-rate behavior retained. | Static only; data unavailable. |
| `run_vits_finetuning.py` | loss/training | Discriminator gradients were generated during generator backward. | Confirmed | Freeze discriminator for generator backward. | Static only. |
| `run_vits_finetuning.py` | eval | Eval ran with dropout active; eval loss gather assumed configured batch size. | Confirmed | Eval mode and actual batch count used. | Static only. |
| `run_vits_finetuning.py` | checkpointing | Accelerate state and final pretrained save paths exist. Multi-process save/eval collectives are main-process guarded in places and should be exercised before multi-GPU use. | WARNING | Single-GPU Kaggle is the target. Multi-GPU collective behavior remains for integration testing. | NOT TESTED. |
| `utils/modeling_vits_training.py` | forward / tensor shapes | Training returns sliced waveform, alignment, latents, masks, and KL terms; multi-speaker validation typo confirmed. | Confirmed | Speaker validation fixed. Shape execution unavailable. | Static only. |
| `utils/feature_extraction_vits.py` | audio STFT | Very short inputs can violate reflect-padding constraints; low-precision decoder waveforms and strided masks can mismatch STFT frames. | Confirmed | Replicate-pad short signals, calculate features in float32, and crop mask to frame count. | Static only. |
| `monotonic_align/core.pyx` and wrapper | maximum path | Wrapper transfers score/mask to CPU NumPy float32 and returns path on the original device/dtype; this is an intentional CPU alignment operation and adds synchronization overhead. | WARNING | Preserved for compatibility and speed versus Python fallback. | Cython unavailable. |
| `convert_original_discriminator_checkpoint.py` | checkpoint conversion | `torch.load` of arbitrary checkpoint files can deserialize pickle payloads; only trusted source checkpoints should be used. Weight-key mismatch errors are explicit. | WARNING | No behavior change. | No checkpoint available. |
| `utils/romanize.py` | uroman | `stdout.decode()[:-1]` dropped the final character if the Perl script emitted no newline. | Confirmed | Strip only CR/LF line endings. | Static source check; Perl/uroman unavailable. |
| `utils/plot.py` | image conversion | Removed Matplotlib RGB API. | Confirmed | Use RGBA buffer. | PASS: both helpers rendered RGB `uint8` arrays. |

Other potential concerns—audio datasets with non-mono channels, checkpoint variants without discriminator weights, mixed precision numerical stability, validation collectives in multi-GPU mode, and Kaggle VRAM limits—are risks that need data/runtime-specific confirmation, not confirmed project failures.

## Configuration and dependency status

- **Selected Python target: 3.12.** Kaggle’s maintained notebook images track the latest image and the current image release line is Python 3.12; the runtime itself can change. Python 3.12 has binary-wheel support for the pinned NumPy/SciPy/Cython and PyTorch ecosystem. The local interpreter is Python 3.14, so target compatibility was not executed here.
- `requirements.txt` pins Transformers 4.46.3, Datasets 3.1.0, Accelerate 1.1.1, Hugging Face Hub 0.26.2, NumPy 1.26.4, SciPy 1.14.1, Cython 3.0.11, Matplotlib 3.9.2, TensorBoard 2.18.0, W&B 0.18.7, and SoundFile 0.12.1. PyTorch is constrained to `>=2.5,<3` rather than fixed because Kaggle/Colab provide CUDA-specific wheels. These versions are a compatibility target, **not claimed as tested**.
- Current local environment: Python 3.14.10; torch 2.15.0; CUDA unavailable; Transformers, Datasets, Accelerate, Cython, TensorBoard, W&B, and pytest unavailable. Project Python sources compiled successfully after edits. Dependencies were not installed, and no model/dataset/checkpoint was downloaded.

## Test and execution status

| Area | Status | Evidence/limitation |
|---|---|---|
| Python syntax | PASS | `compileall` succeeded on all project Python sources after edits. |
| JSON syntax | PASS pending final check | All three configs and notebook are machine-parseable; final validation will run. |
| Import checks | NOT TESTED | Required Transformers/Datasets/Accelerate dependencies are absent. |
| Unit tests | WARNING | Plot helper render and gradient-isolation logic checks passed; full pytest/unit coverage is NOT TESTED because runtime dependencies and pytest are absent. Notebook includes alignment, preprocessing, shapes, losses, gradients, and optimizer checks. |
| Cython extension | NOT TESTED | Cython/compiler is absent. |
| Integration and checkpoint round-trip | NOT TESTED | No pretrained checkpoint or dataset was downloaded. |
| CUDA/GPU mixed precision | NOT TESTED | `torch.cuda.is_available()` is false. |
| End-to-end training/inference | NOT TESTED | Requires Kaggle/Colab GPU, network or cached model/data, and a successful extension build. |

## Kaggle execution

1. Upload this full project as a Kaggle Dataset, or set `PROJECT_GIT_URL` to a fork that contains these fixes. The notebook does not silently clone the unchanged upstream project.
2. In Notebook options, select a GPU accelerator. Restart the session and run cells from the top.
3. Check cells 4–5 before installing. Use Kaggle Secrets named `HF_TOKEN` only for gated/private Hugging Face assets; public assets need no token. The notebook does not print the token and training config disables Hub publishing.
4. Cell 10 builds Cython. Run model/data inspection, then forward/backward and optimizer checks. Cell 33 runs a one-step script smoke test; it can be disabled with `RUN_SHORT_TRAINING=False`.
5. Download `/kaggle/working/vits_generated.wav` or the output directory from the notebook’s Output panel. Use the configured license correctly: MMS-derived checkpoints are CC BY-NC 4.0 and non-commercial.

## Remaining limitations

- This host cannot confirm modern Transformers imports, Cython compilation, real data decoding, pretrained checkpoint loading, CUDA allocation, mixed precision, GAN convergence, checkpoint resume, or audible quality.
- W&B and TensorBoard integrations remain optional and need credentials/configuration when enabled.
- The script currently requires `do_train=true`; evaluation occurs during training and at the end. Standalone evaluation is not implemented.
- Multi-GPU evaluation/checkpoint collectives need a dedicated distributed run before claiming support for that mode.
