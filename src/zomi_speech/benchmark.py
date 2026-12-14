"""Read held-out references and compute corpus error rates."""

import csv
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class Reference:
    audio: Path
    text: str


def audio_file(path: Path) -> Path:
    """Check that a recording exists and is a supported input type."""
    if path.suffix.lower() not in {".wav", ".flac"}:
        raise ValueError(f"Expected a WAV or FLAC recording: {path}")
    if not path.is_file():
        raise ValueError(f"Recording not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Recording is empty: {path}")
    return path


def read_manifest(path: Path) -> list[Reference]:
    """Read a UTF-8 CSV with audio paths relative to the manifest."""
    references = []
    seen = set()
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        if reader.fieldnames is None or sorted(reader.fieldnames) != [
            "audio",
            "reference",
        ]:
            raise ValueError(f"{path}: expected the CSV columns audio and reference")
        for row in reader:
            audio = row["audio"]
            reference = row["reference"]
            if None in row or not audio or not audio.strip() or not reference:
                raise ValueError(
                    f"{path}:{reader.line_num}: incomplete or extra fields"
                )
            if not reference.strip():
                raise ValueError(f"{path}:{reader.line_num}: reference is blank")
            recording = audio_file(path.parent / audio.strip()).resolve()
            if recording in seen:
                raise ValueError(f"{path}:{reader.line_num}: duplicate recording")
            seen.add(recording)
            references.append(Reference(recording, reference))
    if not references:
        raise ValueError(f"{path}: provide at least one recording and reference")
    return references


def _distance(left: Sequence[str], right: Sequence[str]) -> int:
    """Compute Levenshtein distance using a single row of working memory."""
    if len(right) > len(left):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for index, item in enumerate(left, 1):
        current = [index]
        for column, other in enumerate(right, 1):
            current.append(
                min(
                    previous[column] + 1,
                    current[column - 1] + 1,
                    previous[column - 1] + (item != other),
                )
            )
        previous = current
    return previous[-1]


def score(
    references: Sequence[str], hypotheses: Sequence[str]
) -> dict[str, int | float]:
    """Return micro-averaged WER and CER, expressed as fractions."""
    if not references or len(references) != len(hypotheses):
        raise ValueError("Provide equal, nonempty sets of references and hypotheses")

    word_errors = reference_words = character_errors = reference_characters = 0
    for reference, hypothesis in zip(references, hypotheses):
        expected = unicodedata.normalize("NFC", reference.casefold()).split()
        observed = unicodedata.normalize("NFC", hypothesis.casefold()).split()
        if not expected:
            raise ValueError("References must contain text")
        word_errors += _distance(expected, observed)
        reference_words += len(expected)
        expected_characters = "".join(expected)
        character_errors += _distance(expected_characters, "".join(observed))
        reference_characters += len(expected_characters)

    return {
        "word_errors": word_errors,
        "reference_words": reference_words,
        "wer": word_errors / reference_words,
        "character_errors": character_errors,
        "reference_characters": reference_characters,
        "cer": character_errors / reference_characters,
    }
