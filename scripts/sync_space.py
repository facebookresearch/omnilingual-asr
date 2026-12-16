"""Stage the committed Zomi Speech guide or upload it to the existing Space."""

import argparse
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

SPACE = "ZomiLanguage/zomi-speech"
REPOSITORY = Path(__file__).resolve().parents[1]
CARD = """---
title: Zomi Speech
emoji: 🎙️
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
---

# Zomi Speech

Record and review Zomi speech with the Zomi Research Institute.

[Source repository](https://github.com/disciplesian/zomi-speech) ·
[Download the synced project source](zomi-speech-source.zip)

Source revision: `{revision}`
"""


def stage_guide(destination: Path) -> None:
    """Build a Space release and source ZIP from the same committed revision."""
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=REPOSITORY, text=True
    ).strip()
    destination.mkdir()
    source = destination / "zomi-speech-source.zip"
    subprocess.run(
        ["git", "archive", "--format=zip", f"--output={source}", revision],
        cwd=REPOSITORY,
        check=True,
    )
    with ZipFile(source) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.startswith("docs/"):
                continue
            relative = Path(member.filename).relative_to("docs")
            output = destination / relative
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(archive.read(member))
    if not (destination / "index.html").is_file():
        raise ValueError("The committed guide has no index.html.")
    (destination / "README.md").write_text(
        CARD.format(revision=revision), encoding="utf-8"
    )
    print(f"Staged {revision} for {SPACE}.")


def upload_guide(staging: Path) -> None:
    """Upload the staged build without replacing files outside the release."""
    from huggingface_hub import HfApi, get_token

    card = (staging / "README.md").read_text(encoding="utf-8")
    match = re.search(r"^Source revision: `([0-9a-f]{40})`$", card, re.MULTILINE)
    if match is None or not (staging / "zomi-speech-source.zip").is_file():
        raise ValueError("Expected a staged release and its source ZIP.")
    token = get_token()
    if not token:
        raise ValueError("Set HF_TOKEN or sign in with the Hugging Face CLI.")
    HfApi(token=token).upload_folder(
        repo_id=SPACE,
        repo_type="space",
        folder_path=staging,
        commit_message=f"Sync Zomi Speech guide from {match[1][:12]}",
    )
    print(f"https://huggingface.co/spaces/{SPACE}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--stage", type=Path, help="Write a local release without credentials"
    )
    mode.add_argument(
        "--upload-stage", type=Path, help="Upload an existing staged release"
    )
    args = parser.parse_args()
    try:
        if args.stage:
            stage_guide(args.stage.resolve())
        elif args.upload_stage:
            upload_guide(args.upload_stage.resolve())
        else:
            with TemporaryDirectory() as folder:
                staging = Path(folder) / "guide"
                stage_guide(staging)
                upload_guide(staging)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Space release: {error}") from None


if __name__ == "__main__":
    main()
