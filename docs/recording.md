# Zomi Speech recording studio

The studio uses the device microphone through the browser. A speaker can record
up to 20 seconds, replay the original clip, discard it, or save it locally.
Recordings may be M4A, WebM, or Ogg depending on the browser. Before preparing
a training manifest, convert a copy and keep the original:

```sh
ffmpeg -i recording.webm -ac 1 -ar 16000 recording.wav
```

## Direct contributions

The guide offers local recording and saving even if intake is unavailable. The recorder
never accesses the microphone until the visitor chooses Record. It keeps the
recording in memory until the visitor saves it, sends it after reviewing the
permission, or leaves the page. The app never queues an upload in the background.

The guide sends contributions to the private Zomi Speech intake. It uses a
public anonymous API key for the Edge Function gateway and sends a multipart HTTPS POST with
`audio` (the clip), `id` (a client-generated UUID), and `consent`
(the acknowledged permission version). Submissions from a pilot prompt also
carry its public `pilot_clip_id` and use the evaluation permission version. A successful response is a 2xx status
and a JSON object with `receipt` equal to the submitted UUID. A retry uses the
same UUID. The receipt can be copied after a confirmed submission. The browser never marks a clip as received without that receipt.

A browser recording can last up to 20 seconds. The server checks the request
size and audio container header, limits intake volume, and stores audio in a
private bucket. The review queue stores the receipt, consent version, audio
hash, and a pending status. Reviewers must listen to the recording and check
its transcript and actual duration before training. Administrative credentials
stay on the server. To request removal, keep your receipt and contact the
[Zomi Research Institute](https://zomiresearch.org).

The general recorder asks for training permission. The assigned pilot asks
for evaluation permission and sends its separate consent version. Seek
additional permission before publishing audio or using it for voice synthesis.

## Review and prepare contributed clips

Use the [private review procedure](review.md) to inspect received clips, record
review decisions, and prepare a private training manifest. The procedure
includes a device test matrix for a small speaker pilot.

## Verify a deployment

Run `node --test tests/web/test_recorder.js` and serve `docs` over HTTPS or
localhost. On each supported browser and device, verify microphone permission,
a complete recording, playback, saving, permission denial, and a retry.
If testing on Hugging Face, also check the embedded page and its direct
recording link. Run private intake checks with a test recording before enabling
submission for contributors.

## Technical whitepaper

### Goals and boundaries

Zomi Speech builds a community-led path from natural speech to reliable
transcription and searchable Zomi text. Speakers can contribute by recording,
transcribing, or reviewing, with a workflow that preserves wording and
acknowledges legitimate differences in speech. The browser studio records
and plays back audio. It does not assign a transcript or start training.

### From recording to data ready for review

| Step | Responsibility | Evidence |
| --- | --- | --- |
| Record | Speaker checks their audio and chooses whether to give permission | Original clip and permission version |
| Intake | Private service validates the clip and assigns a receipt | Receipt, content hash, permitted uses, and pending review status |
| Review | Zomi reviewer listens and enters the verbatim transcript | Transcript, reviewer record, and any quality flags |
| Prepare | Dataset maintainer normalizes a copy to mono 16 kHz WAV and splits by speaker | Source link, transformation record, and a manifest for each split |
| Evaluate | Evaluator compares checkpoints on the same held-out recordings | Corpus word and character error rates, runtime, and reviewed errors |

The original audio and the normalized derivative should remain traceable to
each other. Audio and transcripts stay private unless separate permission
allows publication. Reviewers should keep personal details out of publicly
shared examples. Use a stable pseudonymous speaker ID to keep the same
speaker out of multiple splits. Review possible repeated recordings and
document speaker, device, and recording-condition coverage before reporting
an accuracy result.

### Recognition and synthesis

Start speech recognition evaluation with an existing Omnilingual ASR
checkpoint. Compare models using the same reviewed benchmark, report word and
character error rates, and inspect substitutions, omissions, names, and
common spelling alternatives with Zomi speakers. Separate reporting for
read and spontaneous speech where the set is large enough to support it.
Use the existing command-line guide to prepare and validate the manifest.

A future voice-synthesis track needs its own speaker permission and reviewed
script, with evaluation for intelligibility, rhythm, pronunciation, and
naturalness. Use independent Zomi listeners and document the voice and
material covered by permission before releasing a synthesizer.

### Delivery and compatibility

GitHub Pages and Hugging Face host the same static browser experience. The
recorder checks for a secure context and a supported microphone API at the
point of use. Its media format is selected at runtime. The web manifest
provides home-screen metadata on browsers that support it. Open the direct
studio online once and let it finish loading before relying on offline use.
A supported browser can then reopen the recorder offline and save a clip to
the device. Sending requires a connection. Reloading or closing the page can
discard unsaved audio, so save a copy before leaving. The app caches public
interface files only. Browser storage eviction can clear the offline cache.

The automatic checks exercise the recorder with a simulated microphone and
intake response. Real-device acceptance should include iPhone and iPad Safari,
Android Chrome, and desktop Chrome, Safari, Firefox, and Edge where available.
Use a consented or test recording for each check and log the browser version,
the actual audio format, playback, save, and rejection behavior.
