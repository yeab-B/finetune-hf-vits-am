"""Checkpoint bookkeeping, deterministic validation and inference export for fine-tuning."""
import json
import os
import shutil

import numpy as np
import soundfile as sf
import torch

from .modeling_vits_training import slice_segments


def list_checkpoints(output_dir):
    names = [d for d in os.listdir(output_dir) if d.startswith("checkpoint-") and d.split("-")[1].isdigit()]
    return sorted(names, key=lambda name: int(name.split("-")[1]))


def resolve_resume_path(requested, output_dir):
    """Accept "latest", a full path (e.g. on Google Drive) or a folder name inside output_dir."""
    if requested in ("latest", "True", True):
        names = list_checkpoints(output_dir) if os.path.isdir(output_dir) else []
        return os.path.join(output_dir, names[-1]) if names else None
    for candidate in (str(requested), os.path.join(output_dir, str(requested))):
        if os.path.isdir(candidate):
            return candidate
    raise FileNotFoundError(f"Checkpoint to resume from does not exist: {requested}")


def save_training_state(accelerator, output_dir, global_step, total_limit, extra_state):
    """Full resumable state (model, discriminator, optimizers, schedulers, RNG)."""
    path = os.path.join(output_dir, f"checkpoint-{global_step}")
    accelerator.save_state(path)
    with open(os.path.join(path, "trainer_state.json"), "w", encoding="utf-8") as handle:
        json.dump(extra_state, handle)
    # Prune only after the new state is safely on disk.
    if total_limit:
        for name in list_checkpoints(output_dir)[:-total_limit]:
            shutil.rmtree(os.path.join(output_dir, name))
    return path


def inference_state_dict(model):
    """State dict with legacy weight norm folded in, without touching the live training model."""
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()
             if not key.startswith("discriminator.")}
    for key in [k for k in state if k.endswith(".weight_g")]:
        prefix = key[: -len(".weight_g")]
        magnitude, direction = state.pop(key), state.pop(prefix + ".weight_v")
        state[prefix + ".weight"] = torch._weight_norm(direction, magnitude, 0)
    return state


def export_inference_model(model, tokenizer, feature_extractor, directory):
    """Generator-only checkpoint that loads with transformers.VitsModel."""
    model.save_pretrained(directory, state_dict=inference_state_dict(model), safe_serialization=True)
    tokenizer.save_pretrained(directory)
    feature_extractor.save_pretrained(directory)


def _devices(model):
    return [model.device.index or 0] if model.device.type == "cuda" else []


def validation_losses(model, dataloader, feature_extractor, maximum_path, seed, weights):
    """Full validation pass with a fixed seed, so epochs and checkpoints are comparable.

    Returns per-clip-averaged mel L1, KL, duration loss and their training-weighted sum.
    """
    was_training = model.training
    model.eval()
    totals = {"val_loss_mel": 0.0, "val_loss_kl": 0.0, "val_loss_duration": 0.0}
    clips = 0
    with torch.random.fork_rng(devices=_devices(model)):
        torch.manual_seed(seed)
        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(model.device) for k, v in batch.items()}
                outputs = model(
                    input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], labels=batch["labels"],
                    labels_attention_mask=batch["labels_attention_mask"], speaker_id=batch.get("speaker_id"),
                    return_dict=True, monotonic_alignment_function=maximum_path,
                )
                target = slice_segments(batch["mel_scaled_input_features"], outputs.ids_slice, model.segment_size)
                generated = feature_extractor._torch_extract_fbank_features(outputs.waveform.float().squeeze(1))[1]
                size = batch["input_ids"].shape[0]
                kl = (outputs.prior_log_variances - outputs.posterior_log_variances - 0.5
                      + 0.5 * (outputs.prior_latents - outputs.prior_means) ** 2
                      * torch.exp(-2.0 * outputs.prior_log_variances))
                totals["val_loss_mel"] += torch.nn.functional.l1_loss(target, generated).item() * size
                totals["val_loss_kl"] += (torch.sum(kl * outputs.labels_padding_mask)
                                          / torch.sum(outputs.labels_padding_mask)).item() * size
                totals["val_loss_duration"] += outputs.log_duration.sum().item()
                clips += size
    model.train(was_training)
    losses = {key: value / clips for key, value in totals.items()}
    losses["val_loss_total"] = sum(losses[f"val_loss_{name}"] * weight for name, weight in weights.items())
    return losses


def synthesize(model, tokenizer, texts, seed, speaker_id=None):
    """Synthesize already-normalized texts one at a time with a fixed seed per sentence."""
    was_training = model.training
    model.eval()
    waveforms = []
    with torch.random.fork_rng(devices=_devices(model)):
        for index, text in enumerate(texts):
            inputs = tokenizer(text, return_tensors="pt").to(model.device)
            if inputs["input_ids"].shape[1] == 0:
                raise ValueError(f"Text produced no tokens (is `uroman` installed?): {text!r}")
            torch.manual_seed(seed + index)
            with torch.no_grad():
                kwargs = {} if speaker_id is None else {"speaker_id": speaker_id}
                audio = model(**inputs, **kwargs).waveform[0]
            audio = audio.float().cpu().numpy()
            if not np.isfinite(audio).all():
                raise FloatingPointError(f"Generated audio contains NaN/Inf for: {text!r}")
            waveforms.append(audio)
    model.train(was_training)
    return waveforms


def write_wavs(directory, waveforms, sampling_rate):
    os.makedirs(directory, exist_ok=True)
    for index, audio in enumerate(waveforms):
        sf.write(os.path.join(directory, f"sample_{index}.wav"), np.clip(audio, -1, 1), sampling_rate, subtype="PCM_16")


def read_history(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_history(path, records):
    with open(path, "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
