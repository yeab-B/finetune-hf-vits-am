# Finetune VITS and MMS using HuggingFace's tools

> **Amharic (MMS) fine-tuning:** see [docs/MMS_AMH_FINETUNING.md](docs/MMS_AMH_FINETUNING.md).

## Introduction

[VITS](https://huggingface.co/docs/transformers/model_doc/vits) is a light weight, low-latency model for English text-to-speech (TTS). Massively Multilingual Speech ([MMS](https://huggingface.co/docs/transformers/model_doc/mms#speech-synthesis-tts)) is an extension of VITS for multilingual TTS, that supports over [1100 languages](https://huggingface.co/facebook/mms-tts#supported-languages). 

Both use the same underlying VITS architecture, consisting of a discriminator and a generator for GAN-based training. They differ in their tokenizers: the VITS tokenizer transforms English input text into phonemes, while the MMS tokenizer transforms input text into character-based tokens.

You should fine-tune VITS-based checkpoints if you want to use a permissive English TTS model and fine-tune MMS-based checkpoints for every other cases.

Coupled with the right data and the following training recipe, you can get an excellent finetuned version of every VITS/MMS checkpoints in **20 minutes** with as little as **80 to 150 samples**.

Finetuning VITS or MMS requires multiples stages to be completed in successive order:

1. [Install requirements](#1-requirements)
2. [Choose or create the initial model](#2-model-selection)
3. [Finetune the model](#3-finetuning)
4. [Optional - how to use the finetuned model](#4-inference)

## Samples and demo

Try out these spaces:
- [Explore English and Spanish finetuning on accents](https://huggingface.co/spaces/hf-audio/explore-vits)
- [Explore finetuning on Spanish, English, Tamil, Gujarati, Marathi](https://huggingface.co/spaces/hf-audio/compare-vits-finetuned)


<details>
  <summary>Open to listen to snippets of before and after finetuning </summary>
    
https://github.com/ylacombe/finetune-hf-vits/assets/52246514/5f1fb903-59b8-4c0d-9bee-6a50c63c2bfa

</details>





## License
The VITS checkpoints are released under the permissive [MIT License](https://opensource.org/license/mit/). The MMS checkpoints, on the other hand, are licensed under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), a non-commercial license. 

**Note:** Any finetuned models derived from these checkpoints will inherit the same licenses as their respective base models. **Please ensure that you comply with the terms of the applicable license when using or distributing these models.**
    

## 1. Requirements


0. Clone this repository and install common requirements.

```sh
git clone git@github.com:ylacombe/finetune-hf-vits.git
cd finetune-hf-vits
pip install -r requirements.txt
```

Set `HF_HUB_DISABLE_TELEMETRY=1` to disable Hugging Face Hub telemetry if desired.
With `do_step_schedule_per_epoch: true`, `ExponentialLR` decays once at the end
of each epoch; `warmup_ratio` applies only to the step based scheduler.

1. Link your Hugging Face account so that you can pull/push model repositories on the Hub. This will allow you to save the finetuned weights on the Hub so that you can share them with the community and reuse them easily. Run the command:

```bash
git config --global credential.helper store
huggingface-cli login
```
And then enter an authentication token from https://huggingface.co/settings/tokens. Create a new token if you do not have one already. You should make sure that this token has "write" privileges.


2. Build the monotonic alignment search function using cython. This is absolutely necessary since the Python-native-version is awfully slow.
```sh
# Cython-version Monotonoic Alignment Search
cd monotonic_align
mkdir monotonic_align
python setup.py build_ext --inplace
cd ..
```


3. (**Optional**) If you're using an **original VITS checkpoint**, as opposed to MMS checkpoints, install **phonemizer**.

Follow steps indicated [here](https://bootphon.github.io/phonemizer/install.html).

<details>
  <summary>Open for an example on Debian/Unbuntu </summary>

E.g, if you're on Debian/Unbuntu:
```sh
# Install dependencies
sudo apt-get install festival espeak-ng mbrola
# Install phonemizer
pip install phonemizer
```
</details>

4. (**Optional**) With MMS checkpoints, **some languages** require to install **uroman**.

<details>
  <summary>Open for details </summary>
    
For languages with `is_uroman: true`, install the Python `uroman` package. The
Hugging Face VITS tokenizer applies romanization automatically. The training
script also accepts the old Perl checkout through `uroman_path` as a fallback.

</details>

## 2. Model selection

There are two options:

**Option 1: a training checkpoint is already available**

Some checkpoints are already available, and chances are that the language that you want to train your model on already has a checkpoint. 

Here is a non-exhaustive list of available checkpoint:

<details>
  <summary>Open for a checkpoints list </summary>

  * English
    - `ylacombe/vits-ljs-with-discriminator` (make sure [the phonemizer package is installed](https://bootphon.github.io/phonemizer/install.html)) - ideal for monolingual finetuning
    - `ylacombe/vits-vctk-with-discriminator` (make sure [the phonemizer package is installed](https://bootphon.github.io/phonemizer/install.html)) - ideal for multispeaker English finetuning.
    - `ylacombe/mms-tts-eng-train` - if you want to avoid the use of the `phonemizer` package.
  * Spanish - `ylacombe/mms-tts-spa-train`
  * Korean - `ylacombe/mms-tts-kor-train`
  * Marathi - `ylacombe/mms-tts-mar-train`
  * Tamil - `ylacombe/mms-tts-tam-train`
  * Gujarati - `ylacombe/mms-tts-guj-train`
</details>

In that case you found the right checkpoints, note the repository name and pass directly to the next step 🤗.

**Option 2: no training checkpoint is available for your language**

Let's say that you want have a text-to-speech dataset in Ghari, a Malayo-Polynesian language.

First, find if your language is covered by identifying if there is a MMS checkpoint trained on this language by searching for the language in the [MMS Language Coverage Overview](https://dl.fbaipublicfiles.com/mms/misc/language_coverage_mms.html).

If it is, identify the ISO 693-3 language code, here `gri`.

Contrary to inference, finetuning requires the use of a discriminator that needs to be converted. 
So you want to first creates a new checkpoint with this converted discriminator.

In the following steps, replace `gri` with the language code you identified and <local-folder> with where you want to save the model locally. 
The model will also be pushed to your hub repository `<your HF handle>/<repo-id-you-want>`. Simply remove `--push_to_hub <repo-id-you-want>` if you don't want to push to the hub:

```sh
cd <path-to-finetune-hf-vits-repo>
python convert_original_discriminator_checkpoint.py --language_code gri --pytorch_dump_folder_path <local-folder> --push_to_hub <repo-id-you-want>
```

You can now use `<repo-id-you-want>` or `<local-folder>` as a starting point to finetune your model!

> [!NOTE]
> You only need to do this step once per language.



## 3. Finetuning

There are two ways to run the finetuning scrip, both using command lines. Note that you only need one GPU to finetune VITS/MMS as the models are really lightweight (83M parameters).

**Preferred way: use a json config file**

 > [!NOTE]
> Using a config file is the prefered way to use the finetuning script as it includes the most important parameters to consider. For a full list of parameters, run `python run_vits_finetuning.py --help`. Note that some parameters are not ignored by the training script.


The [training_config_examples](./training_config_examples) folder hosts examples of config files. Once satisfied with your config file, you can then finetune the model.

For example, [finetune_english.json](./training_config_examples/finetune_english.json) is a working example of finetuning on a Welsh female accent.

```sh
accelerate launch run_vits_finetuning.py ./training_config_examples/finetune_english.json
```

**Other option: pass parameters directly to the command line.**

For example:

```sh
accelerate launch run_vits_finetuning.py --model_name_or_path MODEL_NAME_OR_PATH --output_dir OUTPUT_DIR ...
```

**Important parameters to consider:**
* Everything related to artefacts: the `project_name` and the output directories (`hub_model_id`, `output_dir`) to keep track of the model.
* The model to finetune: `model_name_or_path`.
  - Here it should point to the training checkpoint of the previous [section](#2-model-selection).
  - For example, if you choose an already existing checkpoint: `ylacombe/vits-ljs-with-discriminator`, or if you converted your own checkpoint: `<repo-id-you-want>` or `<local-folder>`. 
* The dataset used `dataset_name` and its details: `dataset_config_name`, column names, etc. 
  - If there are multiple speakers and you want to only keep one, be careful to `speaker_id_column_name`, `override_speaker_embeddings` and `filter_on_speaker_id`. The latter allows to keep only one speaker but you can also train on multiple speakers.
  - For example the dataset used by default in [`finetune_english.json`](training_config_examples/finetune_english.json) is a subset of [British Isles accents dataset](https://huggingface.co/datasets/ylacombe/english_dialects), using a single Welsh female voice of the `welsh_female` configuration, identified by `speaker_id=5223`.
* The most important hyperparameters
   - `learning_rate`
   - `batch_size`
   - the different losses weights: weight_duration, weight_kl, weight_mel, weight_disc, weight_gen, weight_fmaps


 > [!NOTE]
> The [training_config_examples](./training_config_examples) also contains two other examples, one to finetune a Gujarati checkpoint and another to finetune a Korean checkpoint. Those examples also shows how to track experiments using [wandb](https://github.com/wandb/wandb).


## Fine-tune Amharic

The `facebook/mms-tts-amh` tokenizer expects uromanized Latin input. Install the
Python `uroman` package from requirements; the Hugging Face tokenizer performs
romanization itself. Amharic text normalization must be enabled with
`amharic_normalize: true`. The optional homophone folding table is provisional;
enable `amharic_canonicalize_homophones` only after a native speaker confirms it.

Convert the MMS generator and discriminator into the training checkpoint:

```sh
python convert_original_discriminator_checkpoint.py --language_code amh --pytorch_dump_folder_path ./mms-tts-amh-train
```

Prepare audio and tabular transcripts (`filename,text`; CSV or TSV). The builder
resamples to mono 16 kHz, drops clips outside 1–20 seconds, and writes
`train.parquet` and `validation.parquet` with an Audio column:

```sh
python prepare_dataset.py ./wavs ./transcripts.csv ./amharic_dataset
```

Use [`training_config_examples/finetune_mms_amh.json`](training_config_examples/finetune_mms_amh.json)
as a starting point (batch 8, learning rate 2e-5, no fp16, held-out validation):

```sh
accelerate launch run_vits_finetuning.py ./training_config_examples/finetune_mms_amh.json
```

The config can resume with `"resume_from_checkpoint": "latest"` to restore the
most recent `checkpoint-*` in `output_dir`. To start from a saved model without
optimizer state, set `model_name_or_path` to a previous `output_dir` and choose
a fresh output directory. For standalone synthesis:

```sh
python infer.py ./mms-tts-amh-finetuned "ሰላም ለዓለም" output.wav
```

## 4. Inference

You can use a finetuned model via the Text-to-Speech (TTS) [pipeline](https://huggingface.co/docs/transformers/main_classes/pipelines#transformers.pipeline) in just a few lines of code!
Just replace `ylacombe/vits_ljs_welsh_female_monospeaker_2` with your own model id (`hub_model_id`) or path to the model (`output_dir`).

```python
from transformers import pipeline
import scipy
from utils.amharic_text import normalize_amharic

model_id = "ylacombe/vits_ljs_welsh_female_monospeaker_2"
synthesiser = pipeline("text-to-speech", model_id) # add device=0 if you want to use a GPU

speech = synthesiser("Hello, my dog is cooler than you!")

scipy.io.wavfile.write("finetuned_output.wav", rate=speech["sampling_rate"], data=speech["audio"][0])
```

## Kaggle / Colab GPU workflow

The project includes a step-by-step notebook at [`notebooks/vits_kaggle_workflow.ipynb`](notebooks/vits_kaggle_workflow.ipynb). It inspects the runtime, compiles the Cython alignment extension, checks the model and dataset, exercises a batch and optimizer update, and can run a one-step training smoke test. Select a GPU accelerator in notebook settings before running the training checks.

The dependency target is CPython 3.13. The requirements pin the Python-side libraries while leaving PyTorch to the Kaggle/Colab image so its CUDA-specific wheel is preserved. The versions are compatibility targets and have not been tested on this project in every hosted runtime. A CPU-only local environment can run syntax and basic diagnostics, but it does not replace GPU verification.

For datasets requiring authentication, add a Kaggle Secret named `HF_TOKEN`; the notebook reads it without displaying its value. Hub publishing is disabled in the notebook smoke configuration. MMS-derived models use the CC BY-NC 4.0 license; follow the model license for use and distribution.

The inspection and debugging record, including verified fixes and untested items, is in [`reports/PROJECT_INSPECTION.md`](reports/PROJECT_INSPECTION.md).

For MMS tokenizers with `is_uroman: true`, install `uroman`; the tokenizer
romanizes pipeline input automatically. Amharic inference should also normalize
the Ge'ez text first, which [`infer.py`](infer.py) does:

```python
from transformers import pipeline
import scipy

model_id = "facebook/mms-tts-amh"
synthesiser = pipeline("text-to-speech", model_id) # add device=0 if you want to use a GPU
speech = synthesiser(normalize_amharic("ሰላም ለዓለም"))

scipy.io.wavfile.write("finetuned_output.wav", rate=speech["sampling_rate"], data=speech["audio"][0])
```

-----------------------------



## Acknowledgements


* [VITS](https://huggingface.co/docs/transformers/model_doc/vits) was proposed in 2021, in [Conditional Variational Autoencoder with Adversarial Learning for End-to-End Text-to-Speech](https://arxiv.org/abs/2106.06103) by Jaehyeon Kim, Jungil Kong, Juhee Son. You can find the original codebase [here](https://github.com/jaywalnut310/vits).
* [MMS](https://huggingface.co/facebook/mms-tts) was proposed in [Scaling Speech Technology to 1,000+ Languages](https://arxiv.org/abs/2305.13516) by Vineel Pratap, Andros Tjandra, Bowen Shi and co. You can find more details about the supported languages and their ISO 639-3 codes in the [MMS Language Coverage Overview](https://dl.fbaipublicfiles.com/mms/misc/language_coverage_mms.html),
and see all MMS-TTS checkpoints on the Hugging Face Hub: [facebook/mms-tts](https://huggingface.co/models?sort=trending&search=facebook%2Fmms-tts).
* [Hugging Face 🤗 Transformers](https://huggingface.co/docs/transformers/index) for the model integration, [Hugging Face 🤗 Accelerate](https://huggingface.co/docs/accelerate/index) for the distributed code and [Hugging Face 🤗 datasets](https://huggingface.co/docs/datasets/index) for facilitating datasets access.
* @nivibilla's [adapation](https://github.com/nivibilla/efficient-vits-finetuning) of HifiGan's discriminator, used for English VITS training.
