"""Create a small practice packet for the Zomi Speech data workflow."""

import csv
import math
import struct
import wave
from pathlib import Path
from tempfile import TemporaryDirectory

SAMPLE_RATE = 16000
CLIPS = (("sample-01.wav", 440), ("sample-02.wav", 550))
PACKET_NOTE = """# Zomi Speech practice packet

The WAV files contain synthetic test tones. Use them to practise opening WAV
files and preparing a CSV. Use your own consented Zomi recordings to transcribe,
train, or measure accuracy.

After installing the Zomi Speech CLI, run from this folder:

    zomi-speech prepare recordings/sample-01.wav recordings/sample-02.wav

To begin a real review, copy review-template.csv into your private recording
folder. Replace the audio paths and speaker IDs. Enter a transcript checked by
a Zomi speaker and approve the row only after checking consent for the intended
use. Assign each real speaker to a single split.
"""


def write_sample_packet(output: Path) -> None:
    """Write the practice packet to a new folder without downloading a model."""
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    with TemporaryDirectory(prefix=".zomi-speech-sample-", dir=output.parent) as temp:
        packet = Path(temp) / "packet"
        recordings = packet / "recordings"
        recordings.mkdir(parents=True)
        for name, frequency in CLIPS:
            samples = [
                int(1000 * math.sin(math.tau * frequency * frame / SAMPLE_RATE))
                for frame in range(SAMPLE_RATE)
            ]
            with wave.open(str(recordings / name), "wb") as audio:
                audio.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                audio.writeframes(struct.pack(f"<{len(samples)}h", *samples))

        with (packet / "review-template.csv").open(
            "w", encoding="utf-8", newline=""
        ) as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(
                ("audio", "reference", "speaker_id", "split", "review_status")
            )
            writer.writerow(("", "", "", "", "pending"))
        (packet / "README.md").write_text(PACKET_NOTE, encoding="utf-8")
        if output.exists():
            raise FileExistsError(f"Choose a new output directory: {output}")
        packet.rename(output)
