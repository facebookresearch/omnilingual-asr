"""Check a speech benchmark before loading a model checkpoint."""

import hashlib
from pathlib import Path
from typing import TypedDict

from zomi_speech.benchmark import Reference


class Recording(TypedDict):
    audio: str
    seconds: float
    sample_rate: int
    channels: int


class ManifestAudit(TypedDict):
    recordings: int
    total_seconds: float
    fingerprint: str
    clips: list[Recording]


def audit_manifest(
    references: list[Reference], *, max_seconds: int | None
) -> ManifestAudit:
    """Decode recordings and fingerprint their ordered audio and reference pairs."""
    from fairseq2.data.audio import AudioDecoder
    from fairseq2.data.data_pipeline import FileMapper

    decode = AudioDecoder()
    map_file = FileMapper()
    fingerprint = hashlib.sha256()
    seen: dict[bytes, Path] = {}
    clips: list[Recording] = []
    total_seconds = 0.0
    for reference in references:
        path = reference.audio
        with path.open("rb") as stream:
            digest = hashlib.sha256()
            while data := stream.read(1024 * 1024):
                digest.update(data)
            audio_digest = digest.digest()
        if audio_digest in seen:
            raise ValueError(f"{path}: audio is identical to {seen[audio_digest]}")
        seen[audio_digest] = path

        try:
            decoded = decode(map_file(str(path))["data"])
        except (OSError, RuntimeError, ValueError) as error:
            raise ValueError(f"{path}: could not decode audio ({error})") from error
        sample_rate = int(decoded["sample_rate"])
        frames = len(decoded["waveform"])
        if frames == 0 or sample_rate <= 0:
            raise ValueError(f"{path}: recording has no audio frames")
        duration = frames / sample_rate
        if max_seconds is not None and duration > max_seconds:
            raise ValueError(
                f"{path}: {duration:.2f}s exceeds the {max_seconds}s model limit"
            )
        fingerprint.update(audio_digest)
        fingerprint.update(hashlib.sha256(reference.text.encode("utf-8")).digest())
        total_seconds += duration
        clips.append(
            {
                "audio": str(path),
                "seconds": round(duration, 6),
                "sample_rate": sample_rate,
                "channels": (
                    decoded["waveform"].size(1) if decoded["waveform"].ndim == 2 else 1
                ),
            }
        )
    return {
        "recordings": len(clips),
        "total_seconds": round(total_seconds, 6),
        "fingerprint": "sha256:" + fingerprint.hexdigest(),
        "clips": clips,
    }
