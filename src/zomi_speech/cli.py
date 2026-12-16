"""Run Zomi speech recognition and evaluate its output."""

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Sequence

from zomi_speech.benchmark import audio_file, read_manifest, score
from zomi_speech.preflight import audit_manifest
from zomi_speech.sample_data import write_sample_packet
from zomi_speech.training import export_training

LANGUAGE = "Zomi"
MODEL_LANGUAGE_ID = "ctd_Latn"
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
    parser = argparse.ArgumentParser(description="Zomi speech recognition")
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
    samples = commands.add_parser(
        "sample-data", help="create practice WAV files and a blank review template"
    )
    samples.add_argument("output", type=Path, help="new output directory")
    validate = commands.add_parser(
        "validate", help="check a reference CSV and audio before running a checkpoint"
    )
    validate.add_argument("manifest", type=Path)
    validate.add_argument("--model", choices=MODEL_CARDS, default=DEFAULT_MODEL)
    export = commands.add_parser(
        "export-data", help="export reviewed data with speaker-disjoint splits"
    )
    export.add_argument("manifest", type=Path)
    export.add_argument("output", type=Path)
    compare = commands.add_parser(
        "compare", help="compare checkpoints on the same reviewed recordings"
    )
    compare.add_argument("manifest", type=Path)
    compare.add_argument(
        "--models",
        choices=MODEL_CARDS,
        nargs="+",
        default=[DEFAULT_MODEL, "omniASR_LLM_1B_v2"],
    )
    compare.add_argument("--device")
    compare.add_argument("--batch-size", type=_positive_int, default=1)
    return parser


def _transcribe(paths: list[Path], args: argparse.Namespace) -> list[str]:
    # Loading the backend lazily keeps help and input validation available offline.
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

    pipeline = ASRInferencePipeline(
        model_card=args.model, device=args.device, mmap=True
    )
    return pipeline.transcribe(
        paths, lang=[MODEL_LANGUAGE_ID] * len(paths), batch_size=args.batch_size
    )


def _compare(args: argparse.Namespace) -> dict[str, object]:
    from omnilingual_asr.models.inference.pipeline import MAX_ALLOWED_AUDIO_SEC

    if len(set(args.models)) != len(args.models) or len(args.models) < 2:
        raise ValueError("Select at least two distinct checkpoints")
    references = read_manifest(args.manifest)
    duration_limit = (
        None
        if all("_Unlimited_" in model for model in args.models)
        else MAX_ALLOWED_AUDIO_SEC
    )
    audit = audit_manifest(references, max_seconds=duration_limit)
    paths = [reference.audio for reference in references]
    expected = [reference.text for reference in references]
    runs = []
    for model in args.models:
        start = time.perf_counter()
        transcripts = _transcribe(
            paths, argparse.Namespace(**{**vars(args), "model": model})
        )
        elapsed = time.perf_counter() - start
        metrics = score(expected, transcripts)
        clips = [
            {
                "audio": str(path),
                "reference": reference,
                "transcript": transcript,
                **score([reference], [transcript]),
            }
            for path, reference, transcript in zip(paths, expected, transcripts)
        ]
        runs.append(
            {
                "model": model,
                "elapsed_seconds": round(elapsed, 3),
                "metrics": metrics,
                "clips": clips,
            }
        )
    return {
        "language": LANGUAGE,
        "fingerprint": audit["fingerprint"],
        "audio_seconds": audit["total_seconds"],
        "recordings": len(paths),
        "runs": runs,
    }


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command and return its process exit code."""
    args = _parser().parse_args(argv)
    try:
        if args.command == "sample-data":
            write_sample_packet(args.output)
            print(args.output)
            return 0
        if args.command == "export-data":
            export_report = export_training(args.manifest, args.output)
            print(json.dumps(export_report, indent=2))
            return 0
        if args.command == "compare":
            print(json.dumps(_compare(args), ensure_ascii=False, indent=2))
            return 0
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
