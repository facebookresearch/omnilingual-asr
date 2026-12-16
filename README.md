# Zomi Speech

![Illustration of the Zogam highlands and a hillside settlement at sunrise](docs/assets/zogam.webp)

**Zomi speech-to-text · Zomi Research Institute**

[Open the live guide](https://huggingface.co/spaces/ZomiLanguage/zomi-speech) · [Start here](#start-here) · [Contribute a recording](#contribute) · [Measure accuracy](#benchmark) · [Fine-tune a model](#train) · [Hugging Face](https://huggingface.co/ZomiLanguage)

Zomi Speech uses Meta’s [Omnilingual ASR](https://github.com/facebookresearch/omnilingual-asr) to transcribe the Zomi language. Community members can record and review clips. Evaluators and trainers can run the same local workflow with those reviewed recordings.

## Start here

| I want to… | Start with… |
| --- | --- |
| 🗣️ **Contribute Zomi speech** | [Recording and review guide](#contribute) |
| 🎧 **Transcribe a recording** | [Quick start](#quick-start) |
| 📊 **Compare models** | [Benchmark guide](#benchmark) |
| 🛠️ **Fine-tune a model** | [Training guide](#train) |

Use the [live guide](https://huggingface.co/spaces/ZomiLanguage/zomi-speech) for the visual walkthrough and browser-based review CSV builder. The [homepage source](docs/index.html) is in this repository. To run the website locally from the repository root, use `python -m http.server 8000 --directory docs` and open [localhost:8000](http://localhost:8000).

## Record in your browser

Open the **Record & contribute** tab in the [Zomi Speech guide](https://huggingface.co/spaces/ZomiLanguage/zomi-speech).
On an HTTPS page, tap **Record**, allow microphone access, and speak for up to
20 seconds. Tap **Stop** to listen back, then choose **Save recording**, **Record again**, or **Send recording for review** after granting permission. If an embedded page cannot open the microphone, open the
recording studio directly in a new tab.

Browser recordings use the format your device supports, such as M4A or WebM.
For the training or evaluation workflow, convert a copy to mono 16 kHz WAV
and have a Zomi speaker review the transcript. Keep any consent records and
personal recordings in your private collection.

The hosted recorder sends contributions to a private review queue and returns a receipt.
See the [recording and submission notes](docs/recording.md) for permission, data handling, and verification steps.

The [private review procedure and pilot checklist](docs/review.md) cover listening,
recording a reviewer decision, and preparing a private training manifest.

## Contribute

1. Record 5–20 seconds of natural Zomi speech in a quiet space.
2. Enter the audio filename and a verbatim Zomi transcript in the [review template](docs/assets/review-template.csv).
3. Use an anonymous, consistent speaker ID. Assign all clips from each speaker to a single split.
4. Confirm permission for the intended use and have a second speaker check the transcript. Set `review_status` to `approved` only after both checks.

Share recordings through your contributor group’s private channel. The [pilot guide](docs/pilot.md) includes 60 draft prompts and a prefilled review queue for 12 speaker slots. Each slot includes read-aloud and spontaneous speech in quiet and everyday conditions.

## Quick start

Clone this repository, activate a Python virtual environment, and follow the CPU setup below. The first transcription downloads model assets. Recognition runs locally. For long recordings, select `omniASR_LLM_Unlimited_300M_v2`.

```sh
git clone https://github.com/disciplesian/zomi-speech.git
cd zomi-speech
python -m venv .venv
source .venv/bin/activate
```

### Practise with sample files

[Download the practice packet](docs/assets/zomi-speech-quickstart.zip) for two
one-second WAV test tones and a blank review CSV. With the CLI installed, you
can generate the same files locally and practise preparing a manifest:

```sh
zomi-speech sample-data zomi-practice
cd zomi-practice
zomi-speech prepare recordings/sample-01.wav recordings/sample-02.wav > practice.csv
```

These commands run without downloading a model. The tones contain no speech.
For transcription or evaluation, use your own consented Zomi recordings and
have a Zomi speaker verify each reference transcript.

### Install

For the tested x86-64 Linux CPU setup, install matching CPU builds. Install `libsndfile1` through your system package manager if needed. KenLM may require a C++ compiler and CMake.

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  torch==2.8.0+cpu torchaudio==2.8.0+cpu
python -m pip install --extra-index-url https://fair.pkg.atmeta.com/fairseq2/whl/pt2.8.0/cpu \
  'fairseq2n==0.6+cpu' -e .
zomi-speech transcribe recording.wav --device cpu
```

For GPU training, use the matching [PyTorch and fairseq2 CUDA builds](https://github.com/facebookresearch/fairseq2/tree/v0.6.0#variants), then install this repository with `python -m pip install -e .`.

## Benchmark

Use `test` in the review CSV for held-out recordings and keep every test speaker out of development and training. Normalize audio to mono 16 kHz WAV or FLAC for export. Clips should be 1–30 seconds. An example CSV row is shown below.

```csv
audio,reference,speaker_id,split,review_status
clips/example.wav,Lungdam ing.,speaker-001,test,approved
```

```sh
zomi-speech export-data reviewed.csv benchmark
zomi-speech validate benchmark/heldout.csv
zomi-speech compare benchmark/heldout.csv --device cpu > comparison.json
```

The comparison runs the 300M and 1B checkpoints against the same set by default. Change models with `--models`. It records a fingerprint, corpus WER and CER, runtime, and errors by clip. WER and CER are fractions. Runtime includes model loading, audio decoding, and inference. Warm the checkpoint cache before timing. Keep reports private if they include private paths or transcripts.

The compact `audio,reference` format still works with `prepare`, `validate`, and `evaluate`.

## Train

![Six steps for Zomi speech training, from consented audio to held-out evaluation](docs/assets/training-steps.svg)

Use `train`, `dev`, and `test` rows, with a separate set of speakers per split. Export creates ready-to-use manifest files, a CTC training recipe, and an evaluation recipe.

If your phone records M4A or stereo audio, convert a copy with [FFmpeg](https://ffmpeg.org/):

```sh
ffmpeg -i phone-recording.m4a -ac 1 -ar 16000 clip.wav
```

Use `clip.wav` in the review CSV. Keep the original recording in your private collection.

```sh
zomi-speech export-data reviewed.csv prepared
export FAIRSEQ2_USER_ASSET_DIR="$PWD/prepared/assets"
python -m workflows.recipes.wav2vec2.asr runs/zomi-first \
  --config-file prepared/ctc-finetune.yaml
```

Run the original CTC model and your fine-tuned checkpoint with the same test recipe. Replace `checkpoint_step_1000` with a step from your training run.

```sh
python -m workflows.recipes.wav2vec2.asr.eval runs/zomi-base \
  --config-file prepared/ctc-evaluate.yaml
python -m workflows.recipes.wav2vec2.asr.eval runs/zomi-test \
  --config-file prepared/ctc-evaluate.yaml \
  --config model.name=checkpoint_step_1000 \
  common.assets.prev_checkpoint_dir="$PWD/runs/zomi-first/checkpoints"
```

### Project status

The CLI and validation tools are available. The project’s first community benchmark still needs approved recordings and transcripts. A trained Zomi Speech checkpoint will need its own evaluation and release record.

### Credits

- [Zomi Research Institute](https://zomiresearch.org) · Preserving the Past, Empowering the Future
- [Omnilingual ASR paper and project](https://ai.meta.com/research/publications/omnilingual-asr-open-source-multilingual-speech-recognition-for-1600-languages/)
- Code license and upstream terms in [LICENSE](LICENSE). The landscape artwork is an illustration of Zogam.

## Publish the Zomi Speech guide

GitHub Pages publishes the files in `docs/`. The
[Hugging Face release workflow](.github/workflows/sync-hugging-face.yml) packages
the same committed guide and a matching source ZIP. Pull requests build an
artifact for review. Changes to the guide on `main` also publish to
`ZomiLanguage/zomi-speech` when `HF_TOKEN` is available. Use a fine-grained
Hugging Face write token scoped to that Space and store it as the Actions
secret `HF_TOKEN` in the `HF_TOKEN` deployment environment. Only the publishing
job on `main` uses that environment. Use the workflow artifact for a manual
release if the secret is unavailable.

To build a local release without credentials, run:

```sh
python scripts/sync_space.py --stage ./zomi-speech-space-release
```

The output directory must be new. Local staging reads the Git commit at
`HEAD`, so commit any intended changes first. Install `huggingface_hub` and
sign in before using `--upload-stage` to publish an existing build.
