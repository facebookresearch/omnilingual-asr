import csv
import json
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from zomi_speech.cli import main
from zomi_speech.training import FIELDS, export_training


@pytest.fixture
def reviewed(tmp_path: Path) -> Path:
    manifest = tmp_path / "reviewed.csv"
    with manifest.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for index, split in enumerate(("train", "dev", "test"), 1):
            audio = tmp_path / f"{split}.wav"
            with wave.open(str(audio), "wb") as recording:
                recording.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
                recording.writeframes(bytes([index, 0]) * 16000)
            writer.writerow(
                (audio.name, "Lungdam ing.", f"voice-{index}", split, "approved")
            )
    return manifest


def test_export_builds_recipe_and_heldout_split(reviewed: Path, tmp_path: Path) -> None:
    output = tmp_path / "prepared"
    report = export_training(reviewed, output)
    assert report["counts"] == {"train": 1, "dev": 1, "test": 1}
    train = json.loads((output / "ctc-finetune.yaml").read_text(encoding="utf-8"))
    assert train["dataset"]["valid_split"] == "dev"
    assert train["dataset"]["train_split"] == "train"
    assert "test.wav" in (output / "heldout.csv").read_text(encoding="utf-8")
    assert "test.wav" not in (output / "manifests/train.tsv").read_text(
        encoding="utf-8"
    )
    with pytest.raises(ValueError, match="new output directory"):
        export_training(reviewed, output)


def test_export_rejects_speaker_leakage(reviewed: Path, tmp_path: Path) -> None:
    text = reviewed.read_text(encoding="utf-8").replace("voice-3", "voice-1")
    reviewed.write_text(text, encoding="utf-8")
    output = tmp_path / "prepared"
    with pytest.raises(ValueError, match="speaker appears in multiple splits"):
        export_training(reviewed, output)
    assert not output.exists()


def test_compare_uses_same_audio_for_both_models(
    reviewed: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "prepared"
    export_training(reviewed, output)
    with patch(
        "zomi_speech.cli._transcribe", side_effect=[["Lungdam ing."], ["Ing."]]
    ) as run:
        assert main(["compare", str(output / "heldout.csv")]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["language"] == "Zomi"
    assert report["fingerprint"].startswith("sha256:")
    assert report["runs"][0]["metrics"]["wer"] == 0
    assert report["runs"][1]["metrics"]["wer"] == 0.5
    assert run.call_args_list[0].args[0] == run.call_args_list[1].args[0]
