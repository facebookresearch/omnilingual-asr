"""Run Tedim Zomi speech recognition and evaluate its output."""

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Sequence

from zomi_speech.benchmark import audio_file, read_manifest, score
from zomi_speech.preflight import audit_manifest

LANGUAGE = "ctd_Latn"
DEFAULT_MODEL = "omniASR_LLM_300M_v2"
MODEL_CARDS = tuple(
    f"omniASR_LLM_{variant}{size}_v2"
    for variant in ("", "Unlimited_")
    for size in ("300M", "1B", "3B", "7B")
)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tedim Zomi speech recognition")
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument("--model", choices=MODEL_CARDS, default=DEFAULT_MODEL)
    options.add_argument("--device", help="PyTorch device, for example cpu or cuda:0")
    options.add_argument("--batch-size", type=_positive_int, default=1, metavar="N")

    commands = parser.add_subparsers(dest="command", required=True)
    transcribe = commands.add_parser(
        "transcribe", parents=[options], help="transcribe WAV or FLAC recordings"
    )
    transcribe.add_argument("audio", type=Path, nargs="+")
    evaluate = commands.add_parser(
        "evaluate", parents=[options], help="score recordings against a reference CSV"
    )
    evaluate.add_argument("manifest", type=Path)
    prepare = commands.add_parser(
        "prepare", help="write a CSV with blank references for human transcription"
    )
    prepare.add_argument("audio", type=Path, nargs="+")
    validate = commands.add_parser(
        "validate", help="check a reference CSV and audio before running a checkpoint"
    )
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--model", choices=MODEL_CARDS, default=DEFAULT_MODEL)
    return parser


def _transcribe(paths: list[Path], args: argparse.Namespace) -> list[str]:
    # Loading the backend lazily keeps help and input validation available offline.
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    pipeline = ASRInferencePipeline(
        model_card=args.model, device=args.device, mmap=True
    )
    return pipeline.transcribe(
        paths, lang=[LANGUAGE] * len(paths), batch_size=args.batch_size
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its process exit code."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "prepare":
            paths = [audio_file(path).resolve() for path in args.audio]
            if len(paths) != len(set(paths)):
                raise ValueError(
                    "Remove repeated recording paths before preparing a CSV"
                )
            writer = csv.writer(sys.stdout, lineterminator="\n")
            writer.writerow(("audio", "reference"))
            writer.writerows((str(path), "") for path in paths)
            return 0
        if args.command == "validate":
            from omnilingual_asr.models.inference.pipeline import MAX_ALLOWED_AUDIO_SEC

            max_seconds = None if "_Unlimited_" in args.model else MAX_ALLOWED_AUDIO_SEC
            audit = audit_manifest(
                read_manifest(args.manifest), max_seconds=max_seconds
            )
            print(
                json.dumps({"model": args.model, **audit}, ensure_ascii=False, indent=2)
            )
            return 0
        references = (
            read_manifest(args.manifest) if args.command == "evaluate" else None
        )
        paths = (
            [reference.audio for reference in references]
            if references is not None
            else [audio_file(path) for path in args.audio]
        )
        hypotheses = _transcribe(paths, args)
        if len(hypotheses) != len(paths):
            raise RuntimeError("The model returned an unexpected number of transcripts")

        clips = [
            {"audio": str(path), "transcript": hypothesis}
            for path, hypothesis in zip(paths, hypotheses)
        ]
        metadata = {"language": LANGUAGE, "model": args.model}
        if references is None:
            for clip in clips:
                print(json.dumps({**metadata, **clip}, ensure_ascii=False))
        else:
            expected = [reference.text for reference in references]
            for clip, text in zip(clips, expected):
                clip["reference"] = text
            result = {
                **metadata,
                "recordings": len(paths),
                "metrics": score(expected, hypotheses),
                "clips": clips,
            }
            print(json.dumps(result, ensure_ascii=False, indent=2))
    except (csv.Error, ImportError, OSError, RuntimeError, ValueError) as error:
        print(f"zomi-speech: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
