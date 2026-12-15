"""Regression checks for the local and deployment test gates."""
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class LocalStartupTests(unittest.TestCase):
    def test_local_commands_are_checked_and_tests_precede_uvicorn(self):
        script = (ROOT / "start_local_service_template.ps1").read_text(encoding="utf-8")
        self.assertIn("$ErrorActionPreference = 'Stop'", script)
        self.assertIn("if ($LASTEXITCODE -ne 0)", script)
        self.assertIn("finally { Pop-Location }", script)
        commands = [
            "Invoke-Checked git.exe @('pull', '--ff-only')",
            "Invoke-Checked $Py @('-m', 'pip', 'install', '-r', $VenvRequirements)",
            "Invoke-Checked node.exe @('--test', 'tests/test_processing_overlay.js')",
            "Invoke-Checked $Py @('-m', 'unittest', 'discover', '-s', 'tests', '-t', '.')",
            "Invoke-Checked $Py @('-m', 'uvicorn',",
        ]
        positions = [script.index(command) for command in commands]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("Get-Command git.exe, node.exe -ErrorAction Stop", script)
