"""Check the two-speaker recording trial without loading an ASR model."""

import csv
import sys
import wave
from pathlib import Path

SLOTS = ("pilot-s01", "pilot-s02")
CLIPS = {f"{slot}-{index:02d}": slot for slot in SLOTS for index in range(1, 6)}


def read_rows(path: Path, key: str) -> dict[str, dict[str, str]]:
    """Read a queue by its unique identifier."""
    rows = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if key not in (reader.fieldnames or []):
            raise ValueError(f"{path.name}: missing {key} column")
        for row in reader:
            identifier = row[key]
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"{path.name} row {reader.line_num}: malformed row")
            if not identifier or identifier in rows:
                raise ValueError(
                    f"{path.name} row {reader.line_num}: blank or repeated ID"
                )
            rows[identifier] = row
    return rows


def check_trial(root: Path) -> int:
    """Return nonzero until all ten recordings and reviews pass."""
    reviews = read_rows(root / "review.csv", "audio")
    log = read_rows(root / "recording-log.csv", "clip_id")
    expected_audio = {f"recordings/{clip}.wav" for clip in CLIPS}
    if set(reviews) - expected_audio or set(log) - set(CLIPS):
        raise ValueError(
            "The packet contains a row with an unexpected clip ID or path."
        )

    ready = 0
    for clip, slot in CLIPS.items():
        relative = f"recordings/{clip}.wav"
        row = reviews.get(relative, {})
        entry = log.get(clip, {})
        missing = []
        if row.get("speaker_id") != slot or row.get("split") != "test":
            missing.append("missing or incorrect speaker/test row")
        if not row.get("reference", "").strip():
            missing.append("transcript")
        if row.get("review_status") != "approved":
            missing.append("review approval")
        if entry.get("consent_status") != "confirmed":
            missing.append("consent confirmation")
        if entry.get("transcript_review_status") != "approved":
            missing.append("transcript review in log")

        file = root / relative
        try:
            with wave.open(str(file), "rb") as audio:
                frames = audio.getnframes()
                if (
                    audio.getnchannels() != 1
                    or audio.getframerate() != 16000
                    or not 16000 <= frames <= 480000
                ):
                    missing.append("expected 1–30 seconds of mono 16 kHz WAV")
                elif len(audio.readframes(frames)) != frames * audio.getsampwidth():
                    missing.append("incomplete audio")
        except FileNotFoundError:
            missing.append("recording")
        except (EOFError, OSError, wave.Error):
            missing.append("invalid WAV")
        if missing:
            print(f"{clip}: {', '.join(missing)}")
        else:
            ready += 1

    print(f"{ready}/{len(CLIPS)} clips ready for comparison")
    return int(ready != len(CLIPS))


if __name__ == "__main__":
    try:
        raise SystemExit(check_trial(Path(__file__).resolve().parent))
    except (csv.Error, OSError, ValueError) as error:
        print(f"Trial check: {error}", file=sys.stderr)
        raise SystemExit(1)
