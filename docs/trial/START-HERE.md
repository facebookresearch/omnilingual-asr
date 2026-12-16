# Zomi Speech recording trial

This trial covers **10 recordings from two Zomi speakers**. Start with slots
`pilot-s01` and `pilot-s02` in the [live guide](https://huggingface.co/spaces/ZomiLanguage/zomi-speech).

| File | How to use it |
| --- | --- |
| [prompts.csv](prompts.csv) | Give each speaker the five prompts for their assigned slot. Have a Zomi speaker check the draft read-aloud lines before recording. |
| [review.csv](review.csv) | Enter the exact reviewed transcript in each row. File paths, speaker slots, and the test split are already filled in. |
| [recording-log.csv](recording-log.csv) | Record actual conditions, the device category, consent confirmation, and transcript review. Use reviewer aliases. |
| [check-trial.py](check-trial.py) | Check the packet locally before downloading or running a model. |
| [run-trial.py](run-trial.py) | Check the completed packet, compare both models, and write the results. |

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

Extract the packet to a private working folder outside the Git repository.
Run from the extracted folder:

```sh
python check-trial.py
```

Once all ten rows pass, install the [Zomi Speech CLI](https://github.com/disciplesian/zomi-speech#install)
in the same Python environment. Then run:

```sh
python run-trial.py
```

The runner checks the packet, exports the held-out references, and compares the
300M and 1B models on CPU. It writes a transcript-free `trial-results/SUMMARY.md`
with overall scores and read-aloud versus spontaneous results. Keep
`preflight.json` and `comparison.json` private. They contain local paths, and
the comparison also includes transcripts. The first run may download model
checkpoints. Use `--device cuda:0` on a compatible GPU or `--output` for a
separate results directory.

Review errors with both speakers and note problems with instructions,
recording quality, or filenames before assigning the other ten speaker slots.
Use the trial to validate the collection process and reserve broader accuracy
claims for a larger, reviewed set.
