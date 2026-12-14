# Zomi Speech recording trial

This trial covers **10 recordings from two Zomi speakers**. Start with slots
`pilot-s01` and `pilot-s02` in the [live guide](https://huggingface.co/spaces/ZomiLanguage/zomi-speech).

| File | How to use it |
| --- | --- |
| [prompts.csv](prompts.csv) | Give each speaker the five prompts for their assigned slot. Have a Zomi speaker check the draft read-aloud lines before recording. |
| [review.csv](review.csv) | Enter the exact reviewed transcript in each row. File paths, speaker slots, and the test split are already filled in. |
| [recording-log.csv](recording-log.csv) | Record actual conditions, the device category, consent confirmation, and transcript review. Use reviewer aliases. |
| [check-trial.py](check-trial.py) | Check the packet locally before downloading or running a model. |

## Record and review

1. Assign one person to each slot and confirm that they consent to this
   evaluation use. Keep both speakers out of development and training sets.
2. Read the provided line for **Read** prompts and answer in Zomi for **Speak**
   prompts. Aim for 5–20 seconds. For an **Everyday** clip, use a safe setting
   with ordinary background sound and avoid recording bystanders.
3. Save each recording at its listed path. Keep the `recordings` folder next to
   the spreadsheets. Use mono 16 kHz WAV. If needed, convert a copy with
   `ffmpeg -i phone-recording.m4a -ac 1 -ar 16000 recordings/pilot-s01-01.wav`.
4. A second speaker checks what was actually said and fills the transcript.
   In the log, use `confirmed` for checked evaluation consent and `approved` for
   the checked transcript. Update `review_status` to `approved` in the review
   queue only after both checks. Keep recordings and completed files private.

## Check and measure

Run from this packet's folder:

```sh
python check-trial.py
```

Once all ten rows pass, use the installed Zomi Speech command:

```sh
zomi-speech export-data review.csv trial-benchmark
zomi-speech validate trial-benchmark/heldout.csv > preflight.json
zomi-speech compare trial-benchmark/heldout.csv --device cpu > trial-comparison.json
```

Review errors with both speakers and note problems with instructions,
recording quality, or filenames before assigning the other ten speaker slots.
Use the trial to validate the collection process and reserve broader accuracy
claims for a larger, reviewed set.
