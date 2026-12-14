# Zomi Speech pilot benchmark

The pilot plans **60 clips from 12 speakers**. Each speaker gets five different prompts. Three are draft Zomi read-aloud lines and two are cues for spontaneous Zomi speech. A Zomi speaker should check the read-aloud lines before they are assigned. All slots are for evaluation.

| File | What it contains |
| --- | --- |
| [Recording prompts](assets/pilot-prompts.csv) | Clip IDs, speaker slots, prompts, and target recording conditions |
| [Review queue](assets/pilot-review.csv) | Expected audio paths, speaker IDs, the test split, and pending reviews |
| [Recording and review log](assets/pilot-recording-log.csv) | The clip IDs plus fields for observed conditions, device category, consent, and human review |

## Start with two speakers

Use the [10-clip trial packet](assets/zomi-speech-trial.zip) to test slots `pilot-s01` and `pilot-s02`. The packet has its own review queue, local readiness check, and a one-command comparison and report. [Read the trial instructions](trial/START-HERE.md).

## Collect and review

1. Assign each slot to one consenting speaker. Ask for a mix of speakers and devices. Keep the roster and consent records in a private location. Check that each pilot speaker is excluded from training and development data.
2. Record each clip separately. Read the Zomi text once for a **Read** card. Answer in natural Zomi for a **Speak** card. Aim for 5–20 seconds. Use a quiet room for **Quiet** cards and ordinary, safe background sound for **Everyday** cards. Pause if another person can be heard. Avoid names, addresses, and other personal details.
3. Save the audio under the path in the queue, in mono 16 kHz WAV. Keep the queue alongside the `recordings` folder. Retranscribe what was actually said, even when speech differs from the written prompt.
4. Have a second speaker listen and check the transcript. Record the observed conditions and consent, and mark the row `approved` only after both checks are complete. Keep pending and rejected rows with the private collection records. Export an approved subset if reporting results before the pilot is complete.

For evaluation, obtain consent specifically for using the recording and transcript to measure Zomi speech recognition. Permission to publish or train with a recording must be recorded separately. The blank project templates may be shared publicly. Keep the filled files and recordings private unless release was authorized.

## Measure the pilot

```sh
zomi-speech export-data pilot-reviewed.csv benchmark
zomi-speech validate benchmark/heldout.csv > preflight.json
zomi-speech compare benchmark/heldout.csv --device cpu > comparison.json
```

Record the completed clip count, speaker count, missing slots, benchmark fingerprint, checkpoint names, and WER/CER. Report read and spontaneous speech and recording conditions separately when there are enough clips. Treat this as a pilot across its sampled speakers and conditions.
