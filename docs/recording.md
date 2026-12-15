# Zomi Speech recording studio

The studio uses the device microphone through the browser. A speaker can record
up to 20 seconds, replay the original clip, discard it, or save it locally.
Recordings may be M4A, WebM, or Ogg depending on the browser. Before preparing
a training manifest, convert a copy and keep the original:

```sh
ffmpeg -i recording.webm -ac 1 -ar 16000 recording.wav
```

## Direct contributions

With no intake URL, the guide offers local recording and saving. The recorder
never accesses the microphone until the visitor chooses Record. It keeps the
recording in memory until the visitor saves it, sends it after reviewing the
permission, or leaves the page.

Set the recording studio’s `data-submission-url` only when a private intake
service is available. The guide then sends a multipart HTTPS POST with
`audio` (the clip), `id` (a client-generated UUID), and `consent`
(the acknowledged permission version). A successful response is a 2xx status
and a JSON object with `receipt` equal to the submitted UUID. A retry uses the
same UUID. The browser never marks a clip as received without that receipt.

The intake service needs private storage and a review queue, HTTPS,
limits on total request size and recording length, rate limits, server-side
validation of the audio, and duplicate protection by receipt ID. Keep consent
version and receipt with the recording, give the speaker a clear way to
request removal, and require human review before use. Restrict browser access
to the guide’s deployed origins. Keep administrative credentials on the server.
The recording permission in this interface covers speech recognition training.
Collect separate permission for public release, evaluation, or voice synthesis.

## Verify a deployment

Run `node --test tests/web/test_recorder.js` and serve `docs` over HTTPS or
localhost. On each supported browser and device, verify microphone permission,
a complete recording, playback, saving, permission denial, and a retry.
If testing on Hugging Face, also check the embedded page and its direct
recording link. Run private intake checks with a test recording before enabling
submission for contributors.
