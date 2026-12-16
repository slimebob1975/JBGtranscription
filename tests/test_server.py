import base64
import os
import time
import tempfile
from pathlib import Path
import unittest
from unittest import mock

import tests  # noqa: F401
import main
from fastapi.testclient import TestClient
import httpx
import openai


RECEIVED = []
REAL_TRANSCRIBER = main.JBGtranscriber.JBGtranscriber


class FakeTranscriber(REAL_TRANSCRIBER):
    """The real class with no models: only what main.py asks of it is recorded."""

    def __init__(self, *args, **kwargs):
        pass

    def perform_transcription_steps(self, **kwargs):
        RECEIVED.append(kwargs)


class IsolatedServerTest(unittest.TestCase):
    """Use disposable folders and job state, not the developer's audio files."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        folders = {name: root / name.lower() for name in
                   ("UPLOAD_FOLDER", "RESULTS_FOLDER", "TRANSCRIPTION_CACHE_DIR")}
        for folder in folders.values():
            folder.mkdir()
        patcher = mock.patch.multiple(main, **folders, jobs={})
        patcher.start()
        self.addCleanup(patcher.stop)


class ServerTest(IsolatedServerTest):
    def setUp(self):
        super().setUp()
        RECEIVED.clear()
        patcher = mock.patch.object(main.JBGtranscriber, "JBGtranscriber", FakeTranscriber)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client = TestClient(main.app)
        self.addCleanup(self.client.close)
        # All API preflights are mocked; no key, network or real inference is needed.
        openai_patcher = mock.patch("src.JBGOpenAIPreflight.openai.OpenAI")
        self.openai_factory = openai_patcher.start()
        self.addCleanup(openai_patcher.stop)
        self.openai_client = self.openai_factory.return_value.__enter__.return_value

    def upload(self, name="a.mp3", **data):
        RECEIVED.clear()
        response = self.client.post("/upload/", files={"file": (name, b"x")}, data={"api_key": "sk", **data})
        return response, (RECEIVED[0] if RECEIVED else None)

    def test_config_and_prompts(self):
        config = self.client.get("/config").json()
        self.assertIn(config["default_model"], config["models"])
        self.assertIn(".m4a", config["audio_extensions"])
        prompts = self.client.get("/analysis_prompts").json()
        self.assertEqual(set(prompts), {"follow_up_questions", "speaker_diarization",
                                        "custom_analysis_preamble", "max_length"})
        options = self.client.get("/summary_prompts").json()["options"]
        self.assertEqual(len(options), 6)

    def test_formats_and_models(self):
        self.assertEqual(self.upload("video.mp4")[0].status_code, 400)
        self.assertEqual(self.upload(model="gpt-9")[0].status_code, 400)
        response, steps = self.upload("Möte.WAV")
        self.assertEqual(response.status_code, 200)

    def test_presentations_and_instructions(self):
        _, steps = self.upload(transcription_format="speakers", speakers_prompt="Ett möte.")
        self.assertTrue(steps["analyze_speakers"])
        self.assertEqual(steps["speaker_prompt"], "Ett möte.")
        _, steps = self.upload(transcription_format="raw", speakers="true")      # an old cached page
        self.assertEqual(steps["transcription_format"], "speakers")
        _, steps = self.upload(transcription_format="marked", speakers="true", speakers_prompt="X")
        self.assertFalse(steps["analyze_speakers"])
        self.assertEqual(steps["speaker_prompt"], "")
        response, _ = self.upload(custom_analysis="true", custom_prompt="   ")
        self.assertEqual(response.status_code, 400)
        _, steps = self.upload(custom_analysis="true", custom_prompt="Lista beslut.",
                               questions="true", questions_prompt="Egna frågor.")
        self.assertEqual((steps["custom_analysis_prompt"], steps["follow_up_prompt"]),
                         ("Lista beslut.", "Egna frågor."))

    def test_omit_requires_an_analysis_before_preflight_or_job(self):
        response, steps = self.upload(transcription_format="omit", speakers="true", suspicious="true")
        self.assertEqual(response.status_code, 400)
        self.assertIn("Välj minst en textanalys", response.json()["detail"])
        self.assertIsNone(steps)
        self.openai_factory.assert_not_called()
        self.assertEqual(main.jobs, {})
        self.assertEqual(list(main.UPLOAD_FOLDER.iterdir()), [])
        response, steps = self.upload(transcription_format="omit", custom_analysis="true", custom_prompt=" ")
        self.assertEqual(response.status_code, 400)
        self.assertIsNone(steps)
        self.openai_factory.assert_not_called()

    def test_omit_accepts_each_analysis_and_requires_key(self):
        for data in ({"summarize": "true"}, {"questions": "true"},
                     {"custom_analysis": "true", "custom_prompt": "Beslut"}):
            with self.subTest(data=data):
                self.openai_factory.reset_mock()
                response, steps = self.upload(transcription_format="omit", **data)
                self.assertEqual(response.status_code, 200)
                self.assertEqual(steps["transcription_format"], "omit")
                self.assertFalse(steps["analyze_speakers"])
                self.openai_factory.assert_called_once()
        response, steps = self.upload(transcription_format="omit", questions="true", api_key="")
        self.assertEqual(response.status_code, 400)
        self.assertIsNone(steps)
        self.assertEqual(response.json()["detail"]["code"], "openai_key_missing")

    def test_preflight_is_skipped_for_non_ai_formats_even_with_a_key(self):
        for presentation in ("raw", "timestamps"):
            for key in ("", "not-a-real-key"):
                with self.subTest(presentation=presentation, key=bool(key)):
                    response, steps = self.upload(transcription_format=presentation, api_key=key)
                    self.assertEqual(response.status_code, 200)
                    self.assertIsNotNone(steps)
        self.openai_factory.assert_not_called()

    def test_preflight_runs_for_every_ai_choice_including_legacy_flags(self):
        for data in (
            {"summarize": "true"}, {"questions": "true"},
            {"custom_analysis": "true", "custom_prompt": "Beslut"},
            {"transcription_format": "marked"}, {"transcription_format": "speakers"},
            {"suspicious": "true"}, {"speakers": "true"},
        ):
            with self.subTest(data=data):
                self.openai_factory.reset_mock()
                model = main.get_price_table()["menu"][-1]
                response, steps = self.upload(api_key=" test-key ", model=model, **data)
                self.assertEqual(response.status_code, 200)
                self.assertIsNotNone(steps)
                self.openai_factory.assert_called_once_with(
                    api_key="test-key", timeout=10.0, max_retries=0)
                self.openai_client.models.retrieve.assert_called_once_with(model)
                self.openai_factory.return_value.__exit__.assert_called_once()

    def test_missing_api_key_rejected_before_any_job_or_saved_file(self):
        response, steps = self.upload(api_key="", summarize="true")
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.json()["detail"]["code"], "openai_key_missing")
        self.openai_factory.assert_not_called()
        self.assertIsNone(steps)
        self.assertEqual(main.jobs, {})
        self.assertEqual(list(main.UPLOAD_FOLDER.iterdir()), [])
        self.assertEqual(list(main.RESULTS_FOLDER.iterdir()), [])

    def test_preflight_failures_are_safe_and_leave_no_job_or_file(self):
        request = httpx.Request("GET", "https://api.openai.com/v1/models/test")
        secret = "sensitive-upstream-content"

        def status_error(status, code=None):
            return openai.APIStatusError(secret,
                response=httpx.Response(status, request=request),
                body={"code": code, "message": secret})

        cases = [
            (status_error(401), 400, "openai_key_rejected"),
            (status_error(403), 400, "openai_model_unavailable"),
            (status_error(404), 400, "openai_model_unavailable"),
            (status_error(429, "insufficient_quota"), 429, "openai_quota"),
            (status_error(429), 429, "openai_rate_limit"),
            (status_error(503), 503, "openai_unavailable"),
            (status_error(408), 503, "openai_connection"),
            (openai.APITimeoutError(request=request), 503, "openai_connection"),
            (openai.APIConnectionError(request=request), 503, "openai_connection"),
            (RuntimeError(secret), 503, "openai_check_failed"),
        ]
        for error, status, code in cases:
            with self.subTest(code=code):
                self.openai_client.models.retrieve.side_effect = error
                response, steps = self.upload(api_key=secret, summarize="true")
                self.assertEqual(response.status_code, status)
                self.assertEqual(response.json()["detail"]["code"], code)
                self.assertNotIn(secret, response.text)
                self.assertIsNone(steps)
                self.assertEqual(main.jobs, {})
                self.assertEqual(list(main.UPLOAD_FOLDER.iterdir()), [])
                self.assertEqual(list(main.RESULTS_FOLDER.iterdir()), [])

    def test_invalid_upload_is_rejected_without_openai_check(self):
        self.assertEqual(self.upload("video.mp4", summarize="true")[0].status_code, 400)
        self.assertEqual(self.upload(model="gpt-9", summarize="true")[0].status_code, 400)
        self.assertEqual(self.upload(custom_analysis="true")[0].status_code, 400)
        with mock.patch.dict(os.environ, {"JBG_MAX_UPLOAD_MB": "1"}):
            response = self.client.post("/upload/",
                files={"file": ("big.wav", b"x" * (1024 * 1024 + 100))},
                data={"api_key": "sk", "summarize": "true"})
            self.assertEqual(response.status_code, 413)
        self.openai_factory.assert_not_called()

    def test_completed_job_reports_analysis_failures_without_failing_download_status(self):
        failures = [{"task": "Sammanfattning", "code": "openai_quota", "skipped": False}]
        def complete_with_warning(transcriber, **kwargs):
            transcriber.analysis_failures = failures
        with mock.patch.object(FakeTranscriber, "perform_transcription_steps", complete_with_warning):
            response, _ = self.upload(summarize="true")
        file_id = response.json()["file_id"]
        status = self.client.get(f"/transcription/{file_id}")
        self.assertEqual(status.status_code, 200)
        self.assertEqual(status.json()["analysis_failures"], failures)
        self.assertTrue(status.json()["done"])
        self.assertTrue(status.json()["download_filename"].endswith(".docx"))

    def test_failed_result_write_returns_only_safe_stage_reason(self):
        def failed_write(transcriber, **kwargs):
            kwargs["progress_callback"]("Transkriberar ljudfilen...")
            kwargs["progress_callback"]("Spara resultatet till fil...")
            raise OSError("sensitive-file-path")
        with mock.patch.object(FakeTranscriber, "perform_transcription_steps", failed_write):
            response, _ = self.upload()
        status = self.client.get(f"/transcription/{response.json()['file_id']}")
        self.assertEqual(status.status_code, 500)
        self.assertEqual(status.json()["error"], "job_result")
        self.assertIn("Resultatdokumentet", status.json()["status"])
        self.assertNotIn("sensitive-file-path", status.text)
        self.assertFalse(list(main.UPLOAD_FOLDER.iterdir()))

    def test_size_limit(self):
        with mock.patch.dict(os.environ, {"JBG_MAX_UPLOAD_MB": "1"}):
            response = self.client.post("/upload/", files={"file": ("big.wav", b"x" * (1024 * 1024 + 100))},
                                        data={"api_key": "sk"})
        self.assertEqual(response.status_code, 413)


class RetentionTest(IsolatedServerTest):
    def test_old_files_are_removed_new_ones_kept(self):
        now = time.time()
        old = main.UPLOAD_FOLDER / "retention-test-old.mp3"
        new = main.UPLOAD_FOLDER / "retention-test-new.mp3"
        main.UPLOAD_FOLDER.mkdir(exist_ok=True)
        for path in (old, new):
            path.write_bytes(b"x")
        os.utime(old, (now - 25 * 3600, now - 25 * 3600))
        try:
            main.remove_stale_files(24 * 3600)
            self.assertFalse(old.exists())
            self.assertTrue(new.exists())
        finally:
            old.unlink(missing_ok=True)
            new.unlink(missing_ok=True)

    def test_retention_settings(self):
        for name, reader, cases in (
            ("JBG_RETENTION_HOURS", main.read_retention_hours, (("", 24), ("1", 3), ("abc", 24))),
            ("JBG_CACHE_RETENTION_HOURS", main.read_cache_retention_hours, (("", 24), ("0", 1), ("48", 48))),
        ):
            for raw, expected in cases:
                with mock.patch.dict(os.environ, {name: raw}):
                    self.assertEqual(reader(), expected, f"{name}={raw!r}")
