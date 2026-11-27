"""Remaining ASR experiment backends, without loading recognition models."""

from __future__ import annotations

import contextlib
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from transcribe import main


class TestTranscribe(unittest.TestCase):
    def test_mock_still_writes_prediction(self):
        with tempfile.TemporaryDirectory() as directory:
            golden = Path(directory) / "golden.jsonl"
            out = Path(directory) / "pred.json"
            golden.write_text(json.dumps({
                "audio": "sample.wav", "startMs": 100, "endMs": 900, "text": "test"
            }) + "\n", encoding="utf-8")
            argv = ["transcribe.py", "--backend", "mock", "--golden", str(golden),
                    "--out", str(out), "--mock-cer", "0", "--mock-jitter-ms", "0",
                    "--mock-drop-rate", "0", "--mock-false-positives", "0"]
            with patch.object(sys, "argv", argv):
                self.assertEqual(main(), 0)
            prediction = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(prediction["backend"], "mock")
            self.assertEqual(prediction["segments"][0]["text"], "test")
            self.assertEqual(prediction["segments"][0]["startMs"], 100)

    def test_openai_requires_explicit_model_before_network_access(self):
        argv = ["transcribe.py", "--backend", "openai", "--audio", "sample.wav",
                "--out", "unused.json"]
        with patch.object(sys, "argv", argv), self.assertRaisesRegex(SystemExit, "--model"):
            main()

    def test_unknown_backend_is_rejected(self):
        argv = ["transcribe.py", "--backend", "unknown", "--out", "unused.json"]
        with patch.object(sys, "argv", argv), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                main()
        self.assertEqual(error.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
