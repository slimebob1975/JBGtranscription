"""Static GUI checks and optional executable browser-lifecycle simulation."""
import shutil
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class ProcessingOverlayTests(unittest.TestCase):
    def test_overlay_markup_and_layout(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        css = (ROOT / 'static/styles/styles.css').read_text(encoding='utf-8')
        self.assertIn('id="spinner-container" hidden', html)
        self.assertIn('id="processingDetail" role="status"', html)
        self.assertIn('id="processingElapsed">00:00', html)
        self.assertRegex(css, r'#spinner-container\s*\{\s*position: absolute;\s*inset: 0;')
        self.assertIn('#spinner-container[hidden]', css)
        self.assertIn('prefers-reduced-motion: reduce', css)

    def test_retry_download_markup(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        css = (ROOT / 'static/styles/styles.css').read_text(encoding='utf-8')
        self.assertIn('id="retryDownload" onclick="retryDownloadResult()" hidden', html)
        self.assertRegex(css, r'#wrapper > button\[hidden\]\s*\{\s*display: none;')
        self.assertLess(html.index('id="button"'), html.index('id="retryDownload"'))
        self.assertLess(html.index('id="retryDownload"'), html.index('id="status"'))

    def test_api_key_initial_markup(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        for field in ('optSummary', 'optQuestions', 'optCustom', 'modelSelect'):
            self.assertIn(f'id="{field}" disabled', html)
        for presentation in ('marked', 'speakers'):
            self.assertIn(f'value="{presentation}" disabled', html)
        self.assertIn('aria-describedby="apiKeyHint"', html)
        self.assertIn('id="apiKeyHint"', html)

    def test_custom_editor_markup(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        self.assertIn('id="customOptions" class="summary-options" hidden', html)
        self.assertIn('id="openCustomEditor" class="link-button" disabled', html)
        self.assertLess(html.index('id="optCustom"'), html.index('id="customOptions"'))
        self.assertIn('id="customAnalysisLabel">Anpassad: Ingen instruktion vald', html)
        self.assertIn('id="customPromptWarning" class="summary-prompt-state" role="status" hidden', html)

    def test_file_information_and_status_markup(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        css = (ROOT / 'static/styles/styles.css').read_text(encoding='utf-8')
        self.assertIn('aria-describedby="fileSizeDisplay fileRequirements fileFeedback"', html)
        self.assertIn('id="fileFeedback" class="file-info" role="status" hidden', html)
        self.assertIn('type="file" id="audioFile"', html)
        self.assertIn('for="audioFile" class="file-picker-label"', html)
        self.assertIn('id="fileNameDisplay" class="file-picker-name"', html)
        self.assertIn('id="fileSizeDisplay" class="file-picker-size" hidden', html)
        self.assertLess(html.index('id="fileNameDisplay"'), html.index('id="fileSizeDisplay"'))
        self.assertLess(html.index('id="fileSizeDisplay"'), html.index('id="fileRequirements"'))
        self.assertIn('.file-picker-input:focus-visible', css)
        self.assertIn('.file-picker-size[hidden]', css)
        self.assertRegex(css, r'\.upload-row\s*\{[^}]*flex-wrap: wrap;[^}]*gap: 0\.75rem 1rem;')
        self.assertRegex(css, r'\.file-picker\s*\{[^}]*flex: 0 1 18rem;[^}]*min-width: 0;[^}]*max-width: 100%;')
        self.assertIn('id="status" role="status" hidden', html)
        for kind in ('success', 'warning', 'error'):
            self.assertIn(f'#status[data-kind="{kind}"]', css)

    def test_analysis_section_toggles(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        for key in ('Summary', 'Questions', 'Custom', 'Speakers'):
            panel = key.lower() + 'Options'
            self.assertIn(f'id="toggle{key}Options" aria-controls="{panel}" aria-expanded="false" disabled', html)
            self.assertIn(f'aria-labelledby="toggle{key}Options"', html)
        self.assertNotIn('Visa inställningar', html)
        self.assertNotIn('Dölj inställningar', html)
        self.assertIn('id="formatSpeakers"', html)
        self.assertGreater(html.index('id="customPromptWarning"'), html.index('id="customOptions"'))

    def test_omit_presentation_markup(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        self.assertIn('value="omit" id="formatOmit"', html)
        self.assertIn('aria-describedby="omittedTranscriptionWarning"', html)
        self.assertIn('id="omittedTranscriptionWarning" class="summary-prompt-state" role="status" hidden', html)
        self.assertLess(html.index('id="speakersOptions"'), html.index('id="formatOmit"'))

    def test_analysis_panel_transitions(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        css = (ROOT / 'static/styles/styles.css').read_text(encoding='utf-8')
        for panel in ('summaryOptions', 'questionsOptions', 'customOptions', 'speakersOptions'):
            self.assertRegex(html, rf'id="{panel}" class="summary-options" hidden inert>\s*'
                                   r'<div class="summary-options-clip">\s*'
                                   r'<div class="summary-options-content">')
        self.assertRegex(css, r'\.summary-options\s*\{[^}]*display: grid;[^}]*grid-template-rows: 1fr;[^}]*transition:')
        self.assertRegex(css, r'\.summary-options\[hidden\]\s*\{[^}]*grid-template-rows: 0fr;[^}]*pointer-events: none;')
        for panel in ('summaryOptions', 'questionsOptions', 'customOptions', 'speakersOptions'):
            self.assertNotRegex(css, rf'#{panel}\s*\{{[^}}]*\bmargin')
        self.assertNotRegex(css, r'\.summary-options(?:\[hidden\])?\s*\{[^}]*\bmargin')
        self.assertRegex(css, r'@media \(prefers-reduced-motion: reduce\)\s*\{\s*'
                              r'\.summary-options,\s*\.summary-options\[hidden\],[^{]*\{\s*transition: none;')

    def test_prompt_transfer_markup(self):
        html = (ROOT / 'static/index.html').read_text(encoding='utf-8')
        css = (ROOT / 'static/styles/styles.css').read_text(encoding='utf-8')
        self.assertIn('id="exportSavedPrompts" class="link-button" disabled', html)
        self.assertIn('id="importSavedPrompts" class="link-button"', html)
        self.assertIn('id="importSavedPromptsFile" accept=".json,application/json" hidden', html)
        self.assertIn('id="promptTransferStatus" role="status" hidden', html)
        self.assertIn('#promptTransferStatus[hidden]', css)
        self.assertIn('#promptTransferStatus[data-kind="error"]', css)

    @unittest.skipUnless(shutil.which('node'), 'Node.js is optional for GUI lifecycle tests')
    def test_javascript_lifecycle(self):
        subprocess.run(['node', '--test', str(ROOT / 'tests/test_processing_overlay.js')],
                       cwd=ROOT, check=True, timeout=30)
