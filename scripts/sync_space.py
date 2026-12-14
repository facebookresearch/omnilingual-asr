"""Publish the public static guide under the ZomiLanguage account."""

from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, get_token

SPACE = "ZomiLanguage/zomi-speech"
CARD = """---
title: Zomi Speech
emoji: 🎙️
colorFrom: green
colorTo: yellow
sdk: static
app_file: index.html
---

# Zomi Speech

A Zomi Research Institute guide to contributing, evaluating, and training Zomi
speech recognition.

[Source code and local training tools](https://github.com/disciplesian/zomi-speech)
"""


def main() -> None:
    token = get_token()
    if not token:
        raise SystemExit(
            "Sign in with the Hugging Face CLI or set the HF_TOKEN secret."
        )
    repository = Path(__file__).resolve().parents[1]
    api = HfApi(token=token)
    api.create_repo(SPACE, repo_type="space", space_sdk="static", exist_ok=True)
    with TemporaryDirectory() as folder:
        staging = Path(folder) / "guide"
        copytree(repository / "docs", staging)
        (staging / "README.md").write_text(CARD, encoding="utf-8")
        api.upload_folder(
            repo_id=SPACE,
            repo_type="space",
            folder_path=staging,
            commit_message="Sync Zomi Speech guide from GitHub",
        )
    print(f"https://huggingface.co/spaces/{SPACE}")


if __name__ == "__main__":
    main()
