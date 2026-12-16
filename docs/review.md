# Review Zomi Speech contributions

This guide is for the project owner or an existing authorized Supabase
administrator. Public visitors use the recording studio. Reviewers work in the
existing Zomi project with the private intake bucket and queue. Keep the audio,
transcripts, and speaker code register in approved private storage.

## See what is waiting

In the Supabase SQL Editor, run:

```sql
select id, object_path, mime_type, consent_version, pilot_clip_id, received_at
from public.zomi_speech_submissions
where review_status = 'pending' and received_at is not null
order by received_at, id
limit 50;
```

Find the matching path under Storage → Files → `zomi-speech-intake`.
Download it into a private review workspace. Play the whole clip, confirm
the audio is intelligible Zomi, and transcribe what was actually spoken,
including legitimate speech and spelling variations. Verify the decoded
duration in an audio tool, such as Audacity. Use the same pseudonymous
speaker code for each clip from a known participant. Keep the mapping
outside the public repository. If you cannot assign a stable speaker code,
leave the clip pending while you establish it.

Reject practice audio, incidental third-party voices, clips with private
details, and clips without the required consent. Use the duration and
quality criteria below consistently.

## Record the decision

Run one of these examples after replacing the sample receipt and values.
These examples use placeholder data. The function changes only a received,
pending clip with a matching private storage object. A result of `false`
means that no clip was changed. An invalid decision fails without altering
the queue entry. Each decision records a reviewer code and time.

```sql
select public.review_zomi_speech_submission(
  '00000000-0000-0000-0000-000000000001',
  'reviewer-01', 'accepted', 'Ka lawm hi.', 'speaker-01', 3200
);

select public.review_zomi_speech_submission(
  '00000000-0000-0000-0000-000000000001',
  'reviewer-01', 'rejected', p_reason => 'test'
);
```

Accept clips from 1 to 20 seconds with a verified transcript and stable speaker
code. Rejection reasons are `test`, `quality`, `wrong_language`, `privacy`,
`consent`, `speaker_unknown`, and `duration`. A second reviewer should spot-check
the transcript and speaker assignments before a dataset is frozen.

## Assemble the private evaluation pilot

Open only submissions with `consent_version = 'zomi-speech-evaluation-v1'`
for the pilot. Ask each participant to share their receipt privately.
Match the receipt and `pilot_clip_id` with the assigned participant in
your private roster before approving a transcript. Use the assigned slot
(e.g. `pilot-s01`) as the reviewed speaker code. If a prompt has multiple
takes, select one with the participant. Keep every pilot speaker out of all
training and development data.

```sql
select s.id, s.pilot_clip_id, s.object_path, s.audio_sha256, s.transcript, s.speaker_code,
       s.consent_version, s.review_status, s.reviewed_at
from public.zomi_speech_submissions s
join storage.objects o on o.bucket_id = 'zomi-speech-intake' and o.name = s.object_path
where s.consent_version = 'zomi-speech-evaluation-v1'
  and s.review_status = 'accepted' and s.reviewed_at is not null
  and s.speaker_code = left(s.pilot_clip_id, 9)
order by s.pilot_clip_id, s.received_at;
```

Save the query result as `selected.csv` in your private workspace. Keep exactly
one confirmed take per prompt for slots 01 and 02. Download the selected originals
from the private bucket without renaming them. Install Python 3.11 or newer and
FFmpeg, then run the [packet builder](trial/prepare-trial.py) from the repository:

```sh
python docs/trial/prepare-trial.py /path/to/private/selected.csv \
  /path/to/private/originals /path/to/private/evaluation-packet
```

The builder verifies the ten receipts, checksums, consent scopes, transcripts,
and speaker slots. It converts copies to WAV, checks duration and duplicates,
and runs the existing packet checker. Enter any device or room details you
collected in the private recording log. Run `python run-trial.py` from the
completed packet to compare the checkpoints.

## Prepare a private training export

```sql
select s.id, s.object_path, s.audio_sha256, s.transcript as reference,
       s.speaker_code as speaker_id, 'train' as split, 'approved' as review_status
from public.zomi_speech_submissions s
join storage.objects o on o.bucket_id = 'zomi-speech-intake' and o.name = s.object_path
where s.review_status = 'accepted' and s.reviewed_at is not null
  and s.consent_version = 'zomi-speech-training-v1'
order by s.id;
```

Treat the result as private. Use a text or CSV editor that treats transcript
cells as text. Download approved originals, verify their hashes, and convert
copies to mono 16 kHz WAV. Set the manifest’s `audio` field to the converted
file path relative to the CSV. Use the existing repository exporter to validate
the finished `audio,reference,speaker_id,split,review_status` manifest.
This export uses training consent. Collect separate permission before building a
benchmark, publishing clips or transcripts, or preparing voice-synthesis data.

## Pilot device checks

The [browser checks](https://github.com/disciplesian/zomi-speech/actions/workflows/browser-checks.yml)
run on guide changes. Chromium, Firefox, and WebKit check prompt selection,
responsive layouts, and practice WAV downloads. Chromium also exercises
offline recording with a simulated microphone and submits it to a local
test endpoint. The device checklist below covers physical microphones and
browser behavior on actual phones, tablets, and computers.

Use the same short prompt on each device. Confirm permission, Record, Stop,
playback, save, send, and receipt. Deny permission once and check recovery.
After the app loads online, disconnect, reopen it, and verify that Record and
Save work. Reconnect, return to the tab, and send only after giving permission.
On Hugging Face, try both the embedded page and the direct studio link.

| Device | Browser | Version | Format | Result and notes |
|---|---|---|---|---|
| iPhone | Safari | | | |
| iPad | Safari | | | |
| Android | Chrome | | | |
| Windows or macOS | Chrome or Edge | | | |
| Desktop | Firefox | | | |
| macOS | Safari | | | |

For a removal request, locate the recording by receipt, verify the request
privately, and remove the original and any retained derivatives as appropriate.
Reconcile private manifests and documented releases with the request.
