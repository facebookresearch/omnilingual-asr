import csv
import wave
from pathlib import Path

import pytest

from zomi_speech.cli import main


def test_sample_data_prepares_wavs_and_refuses_overwrite(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "practice"
    assert main(["sample-data", str(output)]) == 0
    capsys.readouterr()
    clips = sorted((output / "recordings").glob("*.wav"))
    assert len(clips) == 2 and clips[0].read_bytes() != clips[1].read_bytes()
    for clip in clips:
        with wave.open(str(clip), "rb") as audio:
            assert (audio.getnchannels(), audio.getframerate(), audio.getnframes()) == (
                1,
                16000,
                16000,
            )
    with (output / "review-template.csv").open(newline="") as handle:
        assert list(csv.DictReader(handle)) == [
            dict(
                audio="", reference="", speaker_id="", split="", review_status="pending"
            )
        ]

    assert main(["prepare", *(str(clip) for clip in clips)]) == 0
    prepared = list(csv.DictReader(capsys.readouterr().out.splitlines()))
    assert prepared == [dict(audio=str(clip.resolve()), reference="") for clip in clips]
    assert main(["sample-data", str(output)]) == 1
    assert "Choose a new output directory" in capsys.readouterr().err
