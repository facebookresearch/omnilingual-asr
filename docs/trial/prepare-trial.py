"""Build a checked evaluation packet from reviewed Zomi Speech clips."""

import argparse
import csv
import hashlib
import re
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID

CONSENT = "zomi-speech-evaluation-v1"
SLOTS = ("pilot-s01", "pilot-s02")
CLIPS = {f"{slot}-{number:02}": slot for slot in SLOTS for number in range(1, 6)}
FORMATS = {".aac", ".m4a", ".ogg", ".wav", ".webm"}
TEMPLATE_FILES = (
    "START-HERE.md",
    "check-trial.py",
    "prepare-trial.py",
    "prompts.csv",
    "run-trial.py",
)


def load_selection(path: Path) -> dict[str, dict[str, str]]:
    """Accept one reviewed evaluation take per prompt, with distinct receipts."""
    fields = {
        "id",
        "pilot_clip_id",
        "object_path",
        "audio_sha256",
        "transcript",
        "speaker_code",
        "consent_version",
        "review_status",
        "reviewed_at",
    }
    selected: dict[str, dict[str, str]] = {}
    receipts = set()
    digests = set()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source, strict=True)
        if not fields.issubset(reader.fieldnames or ()) or len(
            set(reader.fieldnames or ())
        ) != len(reader.fieldnames or ()):
            raise ValueError(
                "Select a CSV exported from the evaluation query in the reviewer guide."
            )
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"Malformed CSV row {reader.line_num}.")
            clip = row["pilot_clip_id"]
            if clip not in CLIPS or row["speaker_code"] != CLIPS[clip]:
                raise ValueError(
                    f"Incorrect pilot clip or speaker assignment on row {reader.line_num}."
                )
            if clip in selected:
                raise ValueError(f"Choose one reviewed take for {clip}.")
            if (
                row["consent_version"] != CONSENT
                or row["review_status"] != "accepted"
                or not row["reviewed_at"].strip()
            ):
                raise ValueError(
                    f"{clip}: evaluation permission or completed review is missing."
                )
            if not row["transcript"].strip():
                raise ValueError(f"{clip}: the reviewed transcript is empty.")
            receipt = row["id"]
            try:
                clean_receipt = str(UUID(receipt))
            except ValueError:
                raise ValueError(f"{clip}: invalid receipt.") from None
            extension = Path(row["object_path"]).suffix
            if (
                receipt != clean_receipt
                or extension not in FORMATS
                or row["object_path"] != f"{receipt}{extension}"
            ):
                raise ValueError(f"{clip}: recording path does not match its receipt.")
            digest = row["audio_sha256"]
            if not re.fullmatch(r"[a-f0-9]{64}", digest):
                raise ValueError(f"{clip}: invalid audio checksum.")
            if receipt in receipts or digest in digests:
                raise ValueError(f"{clip}: duplicate original recording.")
            receipts.add(receipt)
            digests.add(digest)
            selected[clip] = row
    missing = sorted(CLIPS.keys() - selected.keys())
    if missing:
        raise ValueError("Missing reviewed evaluation clips: " + ", ".join(missing))
    return selected


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def convert(source: Path, target: Path, clip: str) -> str:
    """Convert one local original to 16 kHz mono PCM and check its duration."""
    try:
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-protocol_whitelist",
                "file",
                "-i",
                str(source),
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                "-t",
                "21",
                str(target),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=60,
        )
        with wave.open(str(target), "rb") as audio:
            frames = audio.getnframes()
            if (audio.getnchannels(), audio.getsampwidth(), audio.getframerate()) != (
                1,
                2,
                16000,
            ):
                raise ValueError(
                    f"{clip}: conversion produced an unexpected WAV format."
                )
            if not 16000 <= frames <= 320000:
                raise ValueError(f"{clip}: expected 1–20 seconds of decoded audio.")
            return hashlib.sha256(audio.readframes(frames)).hexdigest()
    except (subprocess.SubprocessError, wave.Error, EOFError):
        raise ValueError(f"{clip}: audio conversion failed.") from None


def write_csv(
    path: Path, headers: tuple[str, ...], rows: list[tuple[str, ...]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(headers)
        writer.writerows(rows)


def prepare(selection: Path, originals: Path, output: Path) -> None:
    template = Path(__file__).resolve().parent
    if output.exists():
        raise ValueError("Choose a new output folder.")
    selected = load_selection(selection)
    if not originals.is_dir():
        raise ValueError("The private originals folder was not found.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".zomi-evaluation-", dir=output.parent) as temporary:
        packet = Path(temporary) / "packet"
        packet.mkdir(mode=0o700)
        (packet / "recordings").mkdir()
        for name in TEMPLATE_FILES:
            shutil.copyfile(template / name, packet / name)
        manifest: list[tuple[str, ...]] = []
        log: list[tuple[str, ...]] = []
        converted = set()
        for clip, slot in CLIPS.items():
            row = selected[clip]
            source = originals / row["object_path"]
            if source.is_symlink() or not source.is_file():
                raise ValueError(
                    f"{clip}: the private original is missing or is a shortcut."
                )
            if sha256(source) != row["audio_sha256"]:
                raise ValueError(
                    f"{clip}: the original does not match the review checksum."
                )
            relative = f"recordings/{clip}.wav"
            digest = convert(source, packet / relative, clip)
            if digest in converted:
                raise ValueError(
                    f"{clip}: the normalized recording duplicates another clip."
                )
            converted.add(digest)
            manifest.append(
                (relative, row["transcript"].strip(), slot, "test", "approved")
            )
            log.append(
                (clip, "", "", "confirmed", "approved", "", row["reviewed_at"], "")
            )
        write_csv(
            packet / "review.csv",
            ("audio", "reference", "speaker_id", "split", "review_status"),
            manifest,
        )
        write_csv(
            packet / "recording-log.csv",
            (
                "clip_id",
                "actual_condition",
                "device_class",
                "consent_status",
                "transcript_review_status",
                "reviewer_alias",
                "review_date",
                "notes",
            ),
            log,
        )
        subprocess.run([sys.executable, str(packet / "check-trial.py")], check=True)
        if output.exists():
            raise ValueError("Choose a new output folder.")
        packet.rename(output)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "selection", type=Path, help="CSV of ten selected reviewed evaluation clips"
    )
    parser.add_argument(
        "originals", type=Path, help="Private folder containing downloaded originals"
    )
    parser.add_argument("output", type=Path, help="New private packet folder")
    args = parser.parse_args()
    try:
        prepare(args.selection, args.originals.resolve(), args.output.absolute())
    except FileNotFoundError:
        print(
            "Preparation needs the selected CSV, downloaded originals, and ffmpeg.",
            file=sys.stderr,
        )
        return 1
    except (OSError, ValueError, csv.Error, subprocess.CalledProcessError) as error:
        print(f"Preparation: {error}", file=sys.stderr)
        return 1
    print("Private evaluation packet ready. From that folder, run python run-trial.py.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
