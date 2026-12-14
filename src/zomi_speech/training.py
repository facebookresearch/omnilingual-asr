"""Export reviewed recordings for local evaluation and fine-tuning."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import TypedDict

from zomi_speech.benchmark import Reference, audio_file
from zomi_speech.preflight import audit_manifest

FIELDS = ("audio", "reference", "speaker_id", "split", "review_status")
SPLITS = {"train", "dev", "test"}


class TrainingExport(TypedDict):
    counts: dict[str, int]
    speakers: dict[str, int]
    fingerprint: str


def export_training(manifest: Path, output: Path) -> TrainingExport:
    """Create speaker-disjoint split files from an explicitly reviewed CSV."""
    output = output.resolve()
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")

    rows: list[tuple[Reference, str]] = []
    speaker_splits: dict[str, str] = {}
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if sorted(reader.fieldnames or []) != sorted(FIELDS):
            raise ValueError(f"Expected CSV columns: {', '.join(FIELDS)}")
        for row in reader:
            if None in row or any(not row[field] for field in FIELDS):
                raise ValueError(f"Row {reader.line_num}: required field is missing")
            audio, text, speaker, split, status = (row[f].strip() for f in FIELDS)
            if not audio or not text or not speaker:
                raise ValueError(
                    f"Row {reader.line_num}: blank audio, text, or speaker"
                )
            if split not in SPLITS or status != "approved":
                raise ValueError(
                    f"Row {reader.line_num}: use train/dev/test and approved"
                )
            if speaker_splits.setdefault(speaker, split) != split:
                raise ValueError(
                    f"Row {reader.line_num}: speaker appears in multiple splits"
                )
            path = audio_file(manifest.parent / audio).resolve()
            if any(character in str(path) for character in "\t\r\n"):
                raise ValueError(
                    f"Row {reader.line_num}: unsupported characters in path"
                )
            rows.append((Reference(path, text), split))

    counts = Counter(split for _, split in rows)
    if set(counts) not in ({"test"}, SPLITS):
        raise ValueError(
            "Provide test alone, or all three splits: train, dev, and test"
        )
    audit = audit_manifest([reference for reference, _ in rows], max_seconds=30)
    split_rows = defaultdict(list)
    for (reference, split), clip in zip(rows, audit["clips"]):
        if clip["sample_rate"] != 16000 or clip["channels"] != 1:
            raise ValueError(f"{reference.audio}: export expects mono 16 kHz audio")
        if clip["seconds"] < 1:
            raise ValueError(f"{reference.audio}: clips must be at least 1 second")
        split_rows[split].append((reference, round(clip["seconds"] * 16000)))

    output.mkdir(parents=True, exist_ok=False)
    with (output / "heldout.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("audio", "reference"))
        writer.writerows(
            (reference.audio, reference.text) for reference, _ in split_rows["test"]
        )
    if "train" in counts:
        _write_recipe(output, split_rows)
    result: TrainingExport = {
        "counts": dict(counts),
        "speakers": dict(Counter(speaker_splits.values())),
        "fingerprint": audit["fingerprint"],
    }
    (output / "summary.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )
    return result


def _write_recipe(
    output: Path, split_rows: dict[str, list[tuple[Reference, int]]]
) -> None:
    data = output / "manifests"
    data.mkdir()
    for split in ("train", "dev", "test"):
        records = split_rows[split]
        tsv = "/\n" + "".join(
            f"{reference.audio.relative_to('/')}\t{frames}\n"
            for reference, frames in records
        )
        wrd = "".join(
            " ".join(reference.text.split()) + "\n" for reference, _ in records
        )
        (data / f"{split}.tsv").write_text(tsv, encoding="utf-8")
        (data / f"{split}.wrd").write_text(wrd, encoding="utf-8")

    assets = output / "assets"
    assets.mkdir()
    card = {
        "name": "zomi_reviewed",
        "dataset_family": "manifest_asr_dataset",
        "dataset_config": {"data": str(data)},
    }
    model = {"name": "omniASR_CTC_300M_v2"}
    tokenizer = {"name": "omniASR_tokenizer_written_v2"}
    dataset = {
        "name": "zomi_reviewed",
        "storage_mode": "MANIFEST",
        "task_mode": "ASR",
        "manifest_storage_config": {"read_text": True},
        "asr_task_config": {
            "min_audio_len": 16000,
            "max_audio_len": 480000,
            "max_num_elements": 480000,
            "example_shuffle_window": 1,
            "batch_shuffle_window": 1,
            "normalize_audio": True,
        },
    }
    config = {
        "model": model,
        "tokenizer": tokenizer,
        "dataset": {**dataset, "train_split": "train", "valid_split": "dev"},
        "optimizer": {"config": {"lr": 5e-05}},
        "trainer": {
            "freeze_encoder_for_n_steps": 0,
            "mixed_precision": {"dtype": "torch.bfloat16"},
            "grad_accumulation": {"num_batches": 1},
        },
        "regime": {
            "num_steps": 1000,
            "validate_every_n_steps": 100,
            "checkpoint_every_n_steps": 100,
            "publish_metrics_every_n_steps": 20,
        },
    }
    (assets / "zomi-reviewed.yaml").write_text(
        json.dumps(card, indent=2), encoding="utf-8"
    )
    (output / "ctc-finetune.yaml").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    evaluation = {
        "model": model,
        "tokenizer": tokenizer,
        "dataset": {**dataset, "valid_split": "test"},
    }
    (output / "ctc-evaluate.yaml").write_text(
        json.dumps(evaluation, indent=2), encoding="utf-8"
    )
