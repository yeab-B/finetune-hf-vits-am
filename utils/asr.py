"""Amharic speech recognition used to check transcripts and to score synthetic speech.

Greedy CTC decoding with no language model: a language model would "repair"
mispronunciations and hide exactly the errors being measured.
"""
import numpy as np
import torch

ASR_MODELS = {
    # Meta MMS 1B multilingual recognizer with its Amharic adapter (Ethiopic output).
    "mms-1b-amh": ("facebook/mms-1b-all", "amh"),
    # Independent cross-check, XLSR-53 fine-tuned on Amharic.
    "xlsr-amh": ("agkphysics/wav2vec2-large-xlsr-53-amharic", None),
}


def load_asr(name, device=None):
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    model_id, language = ASR_MODELS[name]
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if language:
        processor = AutoProcessor.from_pretrained(model_id, target_lang=language)
        model = Wav2Vec2ForCTC.from_pretrained(model_id, target_lang=language, ignore_mismatched_sizes=True)
        model.load_adapter(language)
    else:
        processor = AutoProcessor.from_pretrained(model_id)
        model = Wav2Vec2ForCTC.from_pretrained(model_id)
    model.to(device).eval()

    def transcribe(waveform, sampling_rate):
        if sampling_rate != 16000:
            import librosa

            waveform = librosa.resample(np.asarray(waveform, dtype=np.float32), orig_sr=sampling_rate, target_sr=16000)
        inputs = processor(waveform, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad():
            logits = model(inputs.input_values.to(device)).logits
        return processor.batch_decode(logits.argmax(-1))[0]

    return transcribe
