"""Timestamp grouping, cache compatibility and Word paragraph formatting."""

import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from docx import Document

from src.JBGSpeechToText import SpeechToTextMixin
from src.JBGTimestampFormatting import format_timestamped_chunks, upgrade_cached_timestamps


def chunk(start, text, end=None):
    return {"timestamp": (start, end), "text": text}


class TimestampFormattingTest(unittest.TestCase):
    def test_grouping_uses_real_segment_starts_and_sentence_boundaries(self):
        chunks = [
            chunk(1.9, "Hej och välkomna.", 8),
            chunk(8, "Vi ska", 32),
            chunk(32, "prata om frågan", 39),
            chunk(39, "i dag.”", 45),
            chunk(45.75, "Nästa punkt.", 60),
            chunk(60, "Och det var allt.", None),
        ]
        self.assertEqual(
            format_timestamped_chunks(chunks),
            "[00:00:01] Hej och välkomna. Vi ska prata om frågan i dag.”\n\n"
            "[00:00:45] Nästa punkt. Och det var allt.",
        )

    def test_exact_interval_hours_and_unknown_end(self):
        self.assertEqual(format_timestamped_chunks([
            chunk(3590, "Första.", None),
            chunk(3619, "Andra.", None),
            chunk(3620, "Tredje.", None),
        ]), "[00:59:50] Första. Andra.\n\n[01:00:20] Tredje.")

    def test_missing_and_invalid_starts_do_not_invent_times_or_drop_words(self):
        self.assertEqual(format_timestamped_chunks([
            chunk(None, "Inledning."),
            chunk(12, "Hej."),
            chunk(float("nan"), "Utan tid."),
            chunk(-1, "Felaktig tid."),
            chunk(5, "Omvänd tid."),
            chunk(43, "Slut."),
            chunk(None, "Avslutning."),
        ]), "Inledning.\n\n[00:00:12] Hej. Utan tid. Felaktig tid. Omvänd tid.\n\n"
            "[00:00:43] Slut. Avslutning.")
        for chunks in ([], None, [chunk(None, "Text.")], [chunk(0, "   ")]):
            self.assertEqual(format_timestamped_chunks(chunks), "")

    def test_no_forced_linebreak_even_in_long_sentence(self):
        long = " ".join(["ord"] * 90)
        result = format_timestamped_chunks([
            chunk(0, long), chunk(40, "fortsättning."), chunk(60, "Slut.")
        ])
        self.assertEqual(result, f"[00:00:00] {long} fortsättning.\n\n[00:01:00] Slut.")

    def test_convert_legacy_cache_including_wrapped_tuples(self):
        legacy = "(0.0, 15.0): Hej och välkomna.\n(15.0,\n 32.0): Mer text. (32.0, None): Nästa punkt."
        expected = "[00:00:00] Hej och välkomna. Mer text.\n\n[00:00:32] Nästa punkt."
        self.assertEqual(upgrade_cached_timestamps(legacy), expected)
        self.assertEqual(upgrade_cached_timestamps(expected), expected)
        self.assertEqual(upgrade_cached_timestamps("(None, None): Ingen tid."), "")

    def test_postprocess_keeps_raw_text_setting_and_uses_same_chunks(self):
        transcriber = SpeechToTextMixin()
        transcriber.insert_linebreaks = True
        words = " ".join(["ord"] * 45) + "."
        raw, timestamps = transcriber._postprocess_result({
            "text": words, "chunks": [chunk(0, words)]
        })
        self.assertIn("\n", raw)
        self.assertEqual(timestamps, "[00:00:00] " + words)
        transcriber.insert_linebreaks = False
        self.assertEqual(transcriber._postprocess_result({"text": words}), (words, ""))

    def test_read_existing_cache_and_preserve_raw_text(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.txt"
            path.write_text(
                "===MODEL===\nkb-whisper-small\ncpu/int8\n===TRANSCRIPTION===\nRå text.\n"
                "===TIMESTAMPED===\n(0.5, 15.0): Hej.\n(31.5, None): Slut.",
                encoding="utf-8",
            )
            transcriber = SpeechToTextMixin()
            self.assertTrue(transcriber._read_transcription_cache(path))
            self.assertTrue(transcriber.transcription_from_cache)
            self.assertEqual(transcriber.transcription, "Rå text.")
            self.assertEqual(transcriber.transcriber_model_used, "kb-whisper-small")
            self.assertEqual(transcriber.transcription_w_timestamps,
                             "[00:00:00] Hej.\n\n[00:00:31] Slut.")

    def test_word_paragraphs_and_bold_time_labels(self):
        from src.JBGDocument import DocumentMixin

        document = Document()
        DocumentMixin._add_timestamped_word_content(
            document, "Inledning.\n\n[00:00:12] Hej. **Rå text.**\n\n[00:00:43] Slut."
        )
        buffer = io.BytesIO()
        document.save(buffer)
        buffer.seek(0)
        paragraphs = Document(buffer).paragraphs
        self.assertEqual([p.text for p in paragraphs], [
            "Inledning.", "[00:00:12] Hej. **Rå text.**", "[00:00:43] Slut."
        ])
        self.assertEqual([[r.text for r in p.runs if r.bold] for p in paragraphs],
                         [[], ["[00:00:12]"], ["[00:00:43]"]])
        self.assertIsNone(paragraphs[1].runs[1].bold)


if __name__ == "__main__":
    unittest.main()
