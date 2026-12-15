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


class DeploymentTestGateTests(unittest.TestCase):
    def test_both_workflows_require_tests_before_packaging_and_deploy(self):
        for environment in ("dev", "prod"):
            with self.subTest(environment=environment):
                path = ROOT / ".github" / "workflows" / f"azure-deploy-transcript-app_{environment}.yml"
                workflow = path.read_text(encoding="utf-8")
                commands = [
                    "uses: actions/checkout@v5",
                    "uses: actions/setup-python@v6",
                    "python-version: '3.13'",
                    "uses: actions/setup-node@v5",
                    "node-version: '22'",
                    "package-manager-cache: false",
                    "run: python -m venv venv",
                    "run: venv/bin/python -m pip install -r requirements.txt",
                    "run: node --test tests/test_processing_overlay.js",
                    "run: venv/bin/python -m unittest discover -s tests -t .",
                    f"run: venv/bin/python scripts/write_build_info.py {environment}",
                    "git archive --format=zip --output=release.zip HEAD",
                    "zip release.zip build_info.json",
                    "uses: actions/upload-artifact@v6",
                    "needs: build",
                    "uses: actions/download-artifact@v7",
                    "uses: azure/login@v3",
                    "uses: azure/webapps-deploy@v3",
                ]
                positions = [workflow.index(command) for command in commands]
                self.assertEqual(positions, sorted(positions))
                self.assertNotIn("continue-on-error:", workflow)
                self.assertNotIn("always()", workflow)
                self.assertIn(f"slot-name: '{environment}'", workflow)
