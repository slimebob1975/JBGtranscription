"""Model lookup and tokenization fallback paths (no tokenizer download)."""

import unittest
from unittest import mock

from src.JBGSegmentation import SegmentationMixin, ApproximateEncoder


class EncoderSelectionTest(unittest.TestCase):
    def setUp(self):
        self.transcriber = SegmentationMixin()
        self.transcriber.openai_model = "gpt-5.2"

    @mock.patch("src.JBGSegmentation.logger")
    @mock.patch("src.JBGSegmentation.tiktoken")
    def test_known_model_uses_registered_encoding(self, tokenizer, logger):
        self.assertIs(self.transcriber._get_encoder_for_segmentation(),
                      tokenizer.encoding_for_model.return_value)
        tokenizer.encoding_for_model.assert_called_once_with("gpt-5.2")
        tokenizer.get_encoding.assert_not_called()
        logger.warning.assert_not_called()

    @mock.patch("src.JBGSegmentation.logger")
    @mock.patch("src.JBGSegmentation.tiktoken")
    def test_unknown_model_uses_default_without_a_warning(self, tokenizer, logger):
        tokenizer.encoding_for_model.side_effect = KeyError("unknown model")
        self.assertIs(self.transcriber._get_encoder_for_segmentation(),
                      tokenizer.get_encoding.return_value)
        tokenizer.get_encoding.assert_called_once_with("o200k_base")
        logger.info.assert_called_once()
        logger.warning.assert_not_called()

    @mock.patch("src.JBGSegmentation.logger")
    @mock.patch("src.JBGSegmentation.tiktoken")
    def test_loading_error_still_warns(self, tokenizer, logger):
        tokenizer.encoding_for_model.side_effect = OSError("download failed")
        self.assertIs(self.transcriber._get_encoder_for_segmentation(),
                      tokenizer.get_encoding.return_value)
        logger.warning.assert_called_once()

    @mock.patch("src.JBGSegmentation.logger")
    @mock.patch("src.JBGSegmentation.tiktoken")
    def test_unavailable_default_still_warns_and_uses_approximation(self, tokenizer, logger):
        tokenizer.encoding_for_model.side_effect = KeyError("unknown model")
        tokenizer.get_encoding.side_effect = OSError("download failed")
        self.assertIsInstance(self.transcriber._get_encoder_for_segmentation(), ApproximateEncoder)
        logger.warning.assert_called_once()
