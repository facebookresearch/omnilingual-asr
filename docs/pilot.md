# Zomi Speech pilot benchmark

The pilot plans **60 clips from 12 speakers**. Each speaker gets five different prompts. Three are draft Zomi read-aloud lines and two are cues for spontaneous Zomi speech. A Zomi speaker should check the read-aloud lines before they are assigned. All slots are for evaluation.

| File | What it contains |
| --- | --- |
| [Recording prompts](assets/pilot-prompts.csv) | Clip IDs, speaker slots, prompts, and target recording conditions |
| [Review queue](assets/pilot-review.csv) | Expected audio paths, speaker IDs, the test split, and pending reviews |
| [Recording and review log](assets/pilot-recording-log.csv) | The clip IDs plus fields for observed conditions, device category, consent, and human review |

## Start with two speakers

Use the [10-clip trial packet](assets/zomi-speech-trial.zip) to test slots `pilot-s01` and `pilot-s02`. The packet has its own review queue, local readiness check, and a one-command comparison and report. [Read the trial instructions](trial/START-HERE.md).

Use the [practice audio page](practice.html) to check playback and file saving
with synthetic test tones before collecting speech.

### Speaker links for the first trial

Share one assigned link privately with each of two adult Zomi speakers. A slot is
a prompt assignment, and the link is public. Keep the speaker’s name and contact
details in your private roster. Review the draft read-aloud lines with your Zomi
reviewer before sending the links.

- [First speaker · slot 01](index.html?slot=pilot-s01#pilot)
- [Second speaker · slot 02](index.html?slot=pilot-s02#pilot)

**Speaker instructions.** Open a prompt in the recorder, tap Record, stop and
listen, then select the evaluation permission and send the clip. Share the
receipt privately with your coordinator and repeat for the other prompts.
You can also save the clip locally. The file name contains the assigned clip ID.
If you use another private delivery method, confirm your evaluation permission
with the coordinator before sharing the audio.

**Coordinator instructions.** Use the [device checklist](review.md#pilot-device-checks)
to note the device and browser for each speaker. Before processing the audio,
confirm the private consent record covers evaluation and the two speakers
are excluded from all training and development splits. Match the submitted
receipt and clip code with your private roster. A public slot link alone
does not establish who recorded a clip. The general studio’s direct submission
permission covers training.

**Invitation to share privately**

> Would you help test how well speech recognition understands Zomi? You’ll use
> your phone, tablet, or computer to record five short clips. I’ll share your
> assigned link and explain the evaluation permission and private delivery
> before we start. You can listen again, re-record a clip, or choose to stop.

### Record the evaluation permission

Before the speaker delivers a clip, explain that project reviewers will listen
to the recording, check the transcript, and use it to measure recognition
accuracy. Record the speaker’s answer in the private roster. Keep the decision
with the slot, date, and coordinator identifier so the review team can trace
the permission without putting the speaker’s identity in the dataset.

> I’m 18 or older. I agree that Zomi Research Institute may store and review
> the recordings I give for this pilot and use them privately to evaluate
> Zomi speech recognition. I can ask the coordinator to remove my recordings
> using my assigned slot. Training, public sharing, and voice synthesis each
> require separate permission.

Confirm that speakers know where to find their saved file and how to reach
the coordinator. On iPhone or iPad, check Downloads in the Files app if the
browser does not show the saved file. Before sending back all five clips,
open the first saved file and confirm playback.

## Collect and review

1. Assign each slot to one consenting speaker. Ask for a mix of speakers and devices. Keep the roster and consent records in a private location. Check that each pilot speaker is excluded from training and development data.
2. Record each clip separately. Read the Zomi text once for a **Read** card. Answer in natural Zomi for a **Speak** card. Aim for 5–20 seconds. Use a quiet room for **Quiet** cards and ordinary, safe background sound for **Everyday** cards. Pause if another person can be heard. Avoid names, addresses, and other personal details.
3. Keep the browser originals. Convert copies to mono 16 kHz WAV, and save them under the paths in the queue. Keep the queue alongside the `recordings` folder. Retranscribe what was actually said, even when speech differs from the written prompt.
4. Have a second speaker listen and check the transcript. Record the observed conditions and consent, and mark the row `approved` only after both checks are complete. Keep pending and rejected rows with the private collection records. Export an approved subset if reporting results before the pilot is complete.

For evaluation, obtain consent specifically for using the recording and transcript to measure Zomi speech recognition. Permission to publish or train with a recording must be recorded separately. The blank project templates may be shared publicly. Keep the filled files and recordings private unless release was authorized.

## Measure the pilot

```sh
zomi-speech export-data pilot-reviewed.csv benchmark
zomi-speech validate benchmark/heldout.csv > preflight.json
zomi-speech compare benchmark/heldout.csv --device cpu > comparison.json
```

Record the completed clip count, speaker count, missing slots, benchmark fingerprint, checkpoint names, and WER/CER. Report read and spontaneous speech and recording conditions separately when there are enough clips. Treat this as a pilot across its sampled speakers and conditions.
