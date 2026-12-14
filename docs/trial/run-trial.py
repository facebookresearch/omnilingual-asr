"""Run and summarize the reviewed two-speaker Zomi Speech benchmark."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any


def run_cli(root: Path, *args: str) -> dict[str, Any]:
    """Run an installed Zomi Speech command and parse its JSON result."""
    result = subprocess.run(
        [sys.executable, "-m", "zomi_speech.cli", *args],
        cwd=root,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )
    data = json.loads(result.stdout)
    if not isinstance(data, dict):
        raise ValueError(f"{args[0]} did not return a JSON object.")
    return data


def rate(clips: list[dict[str, Any]], errors: str, units: str) -> str:
    denominator = sum(clip[units] for clip in clips)
    if denominator == 0:
        return "—"
    return f"{sum(clip[errors] for clip in clips) / denominator:.1%}"


def summary(result: dict[str, Any], modes: dict[str, str], device: str) -> str:
    """Format counts and rates without copying audio paths or transcript text."""
    lines = [
        "# Zomi Speech trial results",
        "",
        f"- Reviewed recordings: {result['recordings']}",
        f"- Audio duration: {result['audio_seconds']:.2f} seconds",
        f"- Benchmark fingerprint: `{result['fingerprint']}`",
        f"- Inference device: `{device}`",
        "",
        "| Checkpoint | Clips | Word error rate | Character error rate | Run time |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for run in result["runs"]:
        metrics = run["metrics"]
        lines.append(
            f"| {run['model']} | {len(run['clips'])} | {metrics['wer']:.1%} | "
            f"{metrics['cer']:.1%} | {run['elapsed_seconds']:.2f} s |"
        )
    lines += [
        "",
        "## Breakdown by prompt type",
        "",
        "| Checkpoint | Prompt type | Clips | Word error rate | Character error rate |",
        "| --- | --- | ---: | ---: | ---: |",
    ]
    for run in result["runs"]:
        for mode, title in (("read", "Read aloud"), ("speak", "Spontaneous")):
            clips = [
                clip
                for clip in run["clips"]
                if modes[Path(clip["audio"]).stem] == mode
            ]
            wer = rate(clips, "word_errors", "reference_words")
            cer = rate(clips, "character_errors", "reference_characters")
            lines.append(f"| {run['model']} | {title} | {len(clips)} | {wer} | {cer} |")
    lines += [
        "",
        "Lower error rates indicate fewer transcription errors. Run time includes "
        "model loading and may include a first-run checkpoint download.",
        "",
        "This comparison describes the reviewed two-speaker trial. Review "
        "transcript-level results privately before expanding the benchmark.",
        "",
    ]
    return "\n".join(lines)


def run_trial(root: Path, output: Path, device: str) -> None:
    """Check the reviewed packet and publish results only after a complete run."""
    if output.exists():
        raise ValueError(f"Choose a new output directory: {output}")
    subprocess.run([sys.executable, str(root / "check-trial.py")], check=True)
    with (root / "prompts.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream, strict=True))
    modes = {row["clip_id"]: row["mode"] for row in rows}
    if len(rows) != 10 or len(modes) != 10 or set(modes.values()) != {"read", "speak"}:
        raise ValueError("prompts.csv must contain ten distinct read/speak clip IDs.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".zomi-trial-", dir=output.parent) as directory:
        temp = Path(directory)
        print("Preparing the reviewed benchmark…", flush=True)
        exported_path = temp / "benchmark"
        run_cli(root, "export-data", "review.csv", str(exported_path))
        heldout = str(exported_path / "heldout.csv")
        preflight = run_cli(root, "validate", heldout)
        for item in preflight["clips"]:
            if Path(item["audio"]).stem not in modes:
                raise ValueError("A reviewed clip has no matching prompt.")
        print("Comparing the 300M and 1B checkpoints…", flush=True)
        result = run_cli(root, "compare", heldout, "--device", device)
        if result["fingerprint"] != preflight["fingerprint"]:
            raise ValueError(
                "The reviewed recordings or transcripts changed during the run."
            )
        report = temp / "results"
        report.mkdir()
        for name, data in (("preflight", preflight), ("comparison", result)):
            (report / f"{name}.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        (report / "SUMMARY.md").write_text(
            summary(result, modes, device), encoding="utf-8"
        )
        if output.exists():
            raise ValueError(f"Choose a new output directory: {output}")
        report.rename(output)
    print(f"Finished. Open {output / 'SUMMARY.md'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="Inference device")
    parser.add_argument("--output", type=Path, default=Path("trial-results"))
    args = parser.parse_args()
    try:
        root = Path(__file__).resolve().parent
        output = (root / args.output).resolve()
        run_trial(root, output, args.device)
    except subprocess.CalledProcessError as error:
        if error.stderr:
            print(error.stderr.strip(), file=sys.stderr)
        print("The trial did not complete. Review the messages above.", file=sys.stderr)
        return 1
    except (OSError, ValueError, KeyError, csv.Error) as error:
        print(f"Trial: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
