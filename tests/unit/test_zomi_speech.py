import csv
import io
import json
import sys
import tempfile
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, patch

from zomi_speech.benchmark import score
from zomi_speech.cli import DEFAULT_MODEL, main


class TestZomiSpeech(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.recording = self.root / "a.wav"
        with wave.open(str(self.recording), "wb") as wav_file:
            wav_file.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav_file.writeframes(b"\0\0" * 160)
        self.stdout = io.StringIO()
        self.stderr = io.StringIO()

    def run_cli(self, *args: str) -> int:
        with redirect_stdout(self.stdout), redirect_stderr(self.stderr):
            return main(args)

    def test_transcribe_passes_zomi_language_and_device(self) -> None:
        fake_backend = ModuleType("pipeline")
        pipeline_factory = Mock(return_value=Mock())
        pipeline_factory.return_value.transcribe.return_value = ["Lungdam ing."]
        setattr(fake_backend, "ASRInferencePipeline", pipeline_factory)
        with patch.dict(
            sys.modules, {"omnilingual_asr.models.inference.pipeline": fake_backend}
        ):
            result = self.run_cli("transcribe", str(self.recording), "--device", "cpu")
        self.assertEqual(result, 0)
        pipeline_factory.assert_called_once_with(
            model_card=DEFAULT_MODEL, device="cpu", mmap=True
        )
        pipeline_factory.return_value.transcribe.assert_called_once_with(
            [self.recording], lang=["ctd_Latn"], batch_size=1
        )
        self.assertEqual(
            json.loads(self.stdout.getvalue())["transcript"], "Lungdam ing."
        )

    def test_evaluate_uses_manifest_relative_paths(self) -> None:
        manifest = self.root / "heldout.csv"
        with manifest.open("w", encoding="utf-8-sig", newline="") as handle:
            csv.writer(handle).writerows(
                [("audio", "reference"), ("a.wav", "Lungdam, Topa.")]
            )
        with patch(
            "zomi_speech.cli._transcribe", return_value=["Lungdam Topa."]
        ) as run:
            result = self.run_cli("evaluate", str(manifest))
        self.assertEqual(result, 0)
        self.assertEqual(run.call_args.args[0], [self.recording.resolve()])
        report = json.loads(self.stdout.getvalue())
        self.assertEqual(report["recordings"], 1)
        self.assertEqual(report["metrics"]["wer"], 0.5)
        self.assertEqual(report["metrics"]["character_errors"], 1)
        self.assertEqual(report["clips"][0]["reference"], "Lungdam, Topa.")

    def test_rejects_bad_input_before_loading_backend(self) -> None:
        with patch("zomi_speech.cli._transcribe") as run:
            result = self.run_cli("transcribe", str(self.root / "missing.wav"))
        self.assertEqual(result, 1)
        run.assert_not_called()
        self.assertIn("Recording not found", self.stderr.getvalue())
        self.assertEqual(self.stdout.getvalue(), "")

    def test_rejects_duplicate_manifest_audio(self) -> None:
        manifest = self.root / "heldout.csv"
        manifest.write_text("audio,reference\na.wav,A\n./a.wav,B\n", encoding="utf-8")
        with patch("zomi_speech.cli._transcribe") as run:
            result = self.run_cli("evaluate", str(manifest))
        self.assertEqual(result, 1)
        self.assertIn("duplicate recording", self.stderr.getvalue())
        run.assert_not_called()

    def test_rejects_missing_model_output_without_emitting_partial_results(
        self,
    ) -> None:
        with patch("zomi_speech.cli._transcribe", return_value=[]):
            result = self.run_cli("transcribe", str(self.recording))
        self.assertEqual(result, 1)
        self.assertIn("unexpected number", self.stderr.getvalue())
        self.assertEqual(self.stdout.getvalue(), "")

    def test_score_aggregates_errors_and_normalizes_unicode(self) -> None:
        metrics = score(["A b c", "é   d"], ["a x c", "e\u0301\nd extra"])
        self.assertEqual(metrics["word_errors"], 2)
        self.assertEqual(metrics["reference_words"], 5)
        self.assertEqual(metrics["wer"], 0.4)
        self.assertEqual(metrics["character_errors"], 6)
        self.assertEqual(metrics["cer"], 1.2)
