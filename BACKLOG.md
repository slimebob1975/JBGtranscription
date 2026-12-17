# Backlog - JBGtranscription

The version number is kept only in `VERSION`, and each release is tagged
`v<version>` on GitHub.

## Known issues

- Speaker identification is still labelled beta: speaker assignments are
  inferred from text and can be incorrect.
- The model price table has no recorded verification date
  (`_kontrollerad` is null). Check the prices against the provider before
  setting that date; do not treat the displayed cost estimate as an invoice.

## Planned improvements (proposed priority)

- [ ] Decide whether to remove speaker identification completely. The "Fråga–svar"
  summary type now covers most of what it was for, and it remains a beta
  whose labels can be wrong. Removing it means the "Med talarangivelser"
  presentation and its editor target, `speaker_diarization` in the policy,
  `SPEAKER_FORMAT_SUFFIX`, the register handling and its constants,
  `JBG_DIARIZATION_SEGMENT_TOKENS`, the README section, and the server's
  mapping of an old `speakers=true` request. Saved speaker instructions in
  users' browsers would simply no longer be used.

- [ ] Investigate a combined presentation of marked suspected errors and
  readable timestamps. Preserve the correspondence to the original audio:
  a rewritten text must not receive timestamps that can no longer be traced
  to its source segments. Define the fallback if the AI marking fails.
  Keep the existing separate presentations available.

- [ ] Support recordings in languages other than Swedish, for a limited set
  of languages. Today everything assumes Swedish: the KB-Whisper models from
  KBLab are trained for Swedish, the transcription is run with Swedish as
  its language, and the analysis instructions and the document's headings
  and texts are in Swedish. This has to go together with:
  - Choosing a suitable speech model for each supported language, for
    example a multilingual Whisper model or a model fine-tuned for that
    language, and testing its accuracy on real recordings before the
    language is offered. The accuracy levels would need a mapping per
    language.
  - A choice of the recording's language in the GUI, or automatic detection
    (faster-whisper can detect the language), shown in "Om transkriberingen".
  - A choice of output language, separate from the recording's language:
    the analyses could be written in, for example, Swedish for a recording
    in English, and the transcription itself could be translated. Whisper
    only translates into English, so translation into other languages would
    be done by the language model, at an extra cost shown in the statistics.
  - What a translated transcription means for traceability: the document
    should state that the text is a translation and keep the original
    available, since a translation cannot be checked against the audio.

- [ ] Investigate whether batching and a moving window can improve
  transcription execution time without significant loss of accuracy. Compare
  representative recordings with the current fast and slow engines.

- [ ] Revisit automatic configuration of the local start script if needed.
  The checked-in CONFIG-based template is the supported shared starting
  point and runs the test gate. The user-specific script may differ and
  remains local; automatic configuration is not required for release.

- [ ] Investigate acoustic speaker diarization as a future development project
  to improve speaker attribution and, above all, the quality of summaries.
  Start with a standalone proof of concept rather than changing the current
  service.

  - Evaluate pyannote.audio (Community-1) for local speaker diarization.
    Combine its speaker segments with the existing KB-Whisper/faster-whisper
    word-level timestamps internally; keep the current timestamp presentation
    in Word unchanged. Consider KBLab's EasyAligner only if alignment proves
    insufficient.
  - Use stable speaker labels as evidence for the existing text-based analysis
    and role assignment, rather than asking the language model to infer all
    speaker changes from vocabulary and context. Preserve the transcript and
    treat conflicting or ambiguous assignments as uncertain.
  - Compare the current approach and the hybrid approach on representative
    Swedish interviews, including short replies and overlapping speech.
    Measure speaker attribution, correct attribution of statements in summaries,
    CPU execution time, peak memory and dependency compatibility in Azure.
  - Preserve encrypted-at-rest operation: run the acoustic analysis locally
    using audio in memory, disable telemetry, write no plaintext intermediate
    files, and retain no speaker embeddings across interviews. Send only the
    speaker-labelled text, not audio or voice profiles, to the optional
    language-model analysis. The aim is to distinguish speakers within one
    recording, not identify people across recordings.

## Solved

- [X] Allow the user to omit the transcription from the result document.
  Require at least one of summary, follow-up questions or custom analysis;
  show a visible note and block invalid uploads in both browser and server.
  Preserve the user's omission choice when the API key is removed and
  when analyses fail; record the omission in the provenance section.
  Transcription, caching, encryption and statistics otherwise work as before.

- [X] Update tiktoken to 0.14.0 for GPT-5 model mappings; an unknown model
  uses the default encoding with an informational log, while actual loading
  errors still warn and the approximate fallback is retained. Clarify the
  success status so it refers to downloading the result again.

- [X] Present timestamps as bold `[hh:mm:ss]` start times in readable Word
  paragraphs, grouping consecutive Whisper segments at sentence-ending
  boundaries after at least 30 seconds. Do not invent missing times or wrap
  at 80 characters. Convert legacy cached tuple timestamps on read; keep
  the raw text, both transcription engines, cache key and encryption unchanged.

- [X] Classify OpenAI failures during analysis, skip remaining AI analyses
  after authentication, model-access or quota failures, preserve successful
  analyses and raw transcription, and report the safe reasons in the page
  and Word document (including Om transkriberingen). Disable SDK automatic
  retries so quota errors are not repeated. Keep temporary failures local
  to the affected analysis; report fatal job failures with safe stage
  information and never expose raw exception text to the page.

- [X] Check OpenAI key and selected model metadata at upload before saving
  audio or creating a job, only when an AI analysis or presentation is
  selected. Use one bounded SDK call, return safe Swedish error messages
  and unlock the browser form for correction and retry. A successful
  metadata check does not guarantee later inference or quota; the subsequent
  analysis-failure handling above addresses errors during processing.

- [X] Upgrade GitHub Actions in both deployment workflows to Node.js
  24-compatible releases and document the self-hosted runner requirement.
  Keep Python 3.13 and Node.js 22 for the test suites, and keep the Azure
  authentication inputs and deployment targets unchanged.

- [X] Run JavaScript and Python tests in both GitHub build workflows before
  packaging or deploying to Azure. Use Python 3.13 from the build venv and
  Node.js 22. Package only tracked files plus build metadata, excluding
  runtime files and tests' generated outputs. No tests in `startup.sh`.

- [X] Run JavaScript and Python tests before starting the local service,
  using the configured virtual environment. Stop on dependency, pull or
  test failures and restore the working directory. Isolate server tests
  from local recordings, results and job state.

- [X] Compact the file-picker row so the encryption checkbox sits closer
  to the file picker, and clarify the successful download status message.

- [X] Export all four types of named saved instructions to a versioned JSON
  file and import them locally from any prompt editor. Validate imported
  data and the existing per-type limits before saving, keep identical
  entries, and ask before replacing same-name entries with different text.
  Do not export keys, preferences or unnamed/unsaved text, and never apply
  an imported instruction automatically.

- [X] Remember the selected OpenAI model, fast/slow engine and transcription
  presentation in browser localStorage, alongside the existing accuracy
  preference. Restore only models supplied by the current server menu and
  formats available with the current API key, without opening settings
  panels. Preserve a deliberate omission choice and require an analysis
  before upload, even after key removal. Do not persist the encryption or optional analysis selections.

- [X] Keep at most one analysis or speaker-presentation settings panel
  expanded at a time, independently of the selected analysis checkboxes
  and prompts. Click a selected analysis name to reopen or collapse its
  panel without toggling its checkbox, and collapse them all once a job starts. Keep the missing custom instruction
  warning visible independently of panel expansion. Animate the panel height,
  opacity and chevron when switching settings; keep closing panels inactive
  and respect reduced-motion preferences. Keep collapsed panels free of
  external margins so the option rows are evenly spaced.

- [X] Show the allowed audio formats and upload limit, selected file name and
  size on the same row. Validate the selected file immediately and again at upload; use inline
  Swedish messages instead of validation popups and prevent invalid selections
  from starting a job. Combine file validity with the existing custom-analysis
  guard and one-job-per-page lock. Distinguish successful, warning, error and
  informational result statuses visually without changing backend behaviour.

- [X] Give the custom analysis the same selection and editing interaction as
  the other analyses. Checking the box reveals its editing link without
  opening the dialog. Show the applied saved instruction's name, or whether
  it is unnamed or missing; disable upload if the selected instruction is
  empty. Cancelling an edit keeps the applied text and selection. Hide the
  link when deselected or when the API key is removed.

- [X] Apply the same API key presence check on page load and when the key
  changes. Disable the model menu, all optional analyses and model-dependent
  presentations without a key, clear selected AI options and return to raw
  text for the marked or speaker presentation if needed, hide their editors,
  but keep saved instructions and the deliberate omission choice. Explain
  why the choices are unavailable; this does not validate the key with OpenAI.
- [X] Place the manual download button in the upload button's position above
  the status text once the job is complete; reloading the page restores the
  initial upload view.

- [X] Offer a manual repeat download of the completed DOCX after the
  automatic attempt, whether it succeeds or fails. Keep the job id and
  filename in page memory and reuse the existing in-memory encryption key
  and download endpoint; do not upload, poll or transcribe again. Prevent
  simultaneous download attempts and explain that reloading the page loses
  the information required to retry. The existing age-based result retention
  allows this without backend changes; the README now reflects that rule.

- [X] Split `src/JBGtranscriber.py` (2 800 lines, one class with 85 methods)
  into seven mixin modules: prompt policy, language model, segmentation,
  speech to text, analyses, speakers and document. `JBGtranscriber.py` keeps
  the constructor, the step runner and the command-line tool, and re-exports
  the old module-level names, so `main.py` is unchanged. A test suite of 24
  tests was added first and passes before and after. The split was made by a
  script that copied code and comments verbatim; all 85 methods were
  verified identical apart from `JBGtranscriber.` becoming `self.`, `cls.`
  or the owning mixin, and every constant keeps its value
- [X] Remove unused dependencies: pydub and audioop-lts (no longer used since
  decoding moved to PyAV), resampy (imported but never called), ffmpeg-python
  (never imported - ffmpeg is called as a program and installed by
  startup.sh), and whisper 1.1.10, which is Graphite's time-series storage
  library and not OpenAI's Whisper. numpy stays pinned, as torch,
  transformers and faster-whisper depend on it
- [X] Make speaker identification the fourth presentation of the
  transcription ("Med talarangivelser (beta)") instead of a separate
  checkbox and section. The dialogue now replaces the transcription section,
  a failed identification falls back to the raw text with a note, and the
  speaker instruction's Redigera link sits under the presentation choice. The
  per-speaker analysis that was planned on top of it was dropped, as was the
  estimate before upload; the faster-whisper investigation was settled by
  the fast engine
- [X] Base the summary, follow-up questions and custom analysis on the marked
  text when "Med markering av misstänkta fel" is chosen. The marked text holds
  both the original wording and the suggested correction, so the analysis can
  weigh them rather than inherit a transcription error. The code adds an
  instruction about the markers only when they are present, telling the model
  that the suggestions are unreviewed and not to present an uncertain detail
  as certain. Speaker identification keeps the original text, since markers
  do not survive its rewrite reliably. The tooltip and "Om transkriberingen"
  say which analyses were affected
- [X] Let the user save their own edited instructions under a name, for all
  four editable instructions, each with its own list. Kept in the browser
  only, by choice: nothing is stored on the server, and options for the
  whole team still belong in the policy file. The editor dialog now has a
  fixed height, so the text field shrinks rather than pushing the buttons
  out when more rows are shown
- [X] Let the user edit the instructions for follow-up questions and speaker
  identification, and add a custom analysis ("Anpassad") for recordings that
  are not interviews, such as meetings. One editor dialog now serves the
  summary, both analyses and the custom analysis. The custom analysis starts
  with a fixed opening from `custom_analysis_preamble` that cannot be edited;
  the initial editor interaction has since been superseded by the unified
  collapsible settings panels above, and the text is kept in the browser
  between visits. The speaker
  answer format moved from the editable instruction into the code, so an
  edited instruction cannot break the layout. Suspected errors stay
  non-editable: their instruction defines the marker format the document
  depends on
- [X] Show the cost of the OpenAI calls in the result document. Prices per
  model are kept in `policy/model_prices.json`, with input, cached input and
  output priced separately, since most input in a long run is cached. The
  cost is computed from the token counts OpenAI reports for each call, shown
  per row in "Statistik" and as a total in "Om transkriberingen". The same
  file now defines the model menu (`_i_menyn`, `_standardmodell`), the server
  rejects models outside it, and the startup log warns about missing prices
  and a check date (`_kontrollerad`) that is missing or older than 90 days
- [X] Give cached transcriptions a lifetime. With encryption off,
  transcriptions were cached in `cache/` but never deleted, so every
  unencrypted transcription stayed on the server in clear text. They are now
  deleted after `JBG_CACHE_RETENTION_HOURS` (24 by default, at least 1) by the
  hourly cleanup. The cache key now includes the accuracy level and engine,
  so a request for higher accuracy is no longer answered from an earlier,
  less accurate run, and the cache file records the model used, so "Om
  transkriberingen" is no longer left out on a cache hit and notes the reuse
- [X] Accept other audio formats than mp3: mp3, m4a, wav, aac, flac and ogg,
  listed in `SUPPORTED_AUDIO_EXTENSIONS`. Video containers are left out on
  purpose. The page and the server check the extension, the upload keeps its
  own suffix, and `JBG_MAX_UPLOAD_MB` (1024 by default) caps the size in both
  places. In encrypted mode the decrypted audio is now decoded in memory with
  PyAV (`faster_whisper.decode_audio`) instead of pydub. pydub passed it to
  ffmpeg and ffprobe through their `cache:` protocol, which buffers the input
  in a temporary file, so the decrypted audio reached the disk in every
  encrypted run, mp3 included. `av` is pinned to 18.1.0, since faster-whisper
  1.1.1 calls `av.open(metadata_errors=...)`, which PyAV 19 removed; unpinned,
  a fresh install broke the fast engine for unencrypted files
- [X] Show the version number and GitHub commit under the application title,
  e.g. "Version 1.1.0 · a1b2c3d (prod)", with the commit linking to GitHub,
  as in Klarspråkshjälpen. The version is in `VERSION`; commit, branch, run
  number and build time are written to `build_info.json` by
  `scripts/write_build_info.py` in the build step of both workflows, because
  the deployed package does not contain `.git`, and locally the commit is
  read from git. `/config` returns the information, and the "Om
  transkriberingen" section of the result document gives it as
  "Programversion"
- [X] Stop uploads and results from staying on the server indefinitely. A
  failure while setting up a job now deletes the upload and ends the job like
  any other error, and files in `uploads/` and `results/` older than
  `JBG_RETENTION_HOURS` (24 by default, at least 3) are deleted at startup
  and once an hour. The rule is age alone rather than emptying `uploads/` at
  startup, since the folders can be shared by several instances. Old entries
  in the in-memory `jobs` dict are pruned by the same sweep, and an error
  without a message is stored as its type name instead of reading as success
- [X] Improve the consistency of speaker identification (still labelled beta).
  Two runs of a seven-segment
  recording, with six register hand-offs each, produced the same five
  speakers and no verbatim repetition at any seam; the single-call runs it
  replaced had given 7, 6 and 6. `_deduplicate_blocks` is removed with it,
  since it had nothing left to clean up
- [X] Make marking of suspected errors return the whole text. The prompt asked
  the model to mark the text but never to return all of it, and on an 8,700
  word interview it answered with 23% of it. Rewriting work now also has a
  practical segment cap, and a short answer makes the step retry with
  smaller segments instead of being discarded
- [X] Remove the participant labels from the Fråga–svar summary, so that saying
  who spoke belongs to speaker identification and saying what was said
  belongs to the summary
- [X] Remove `call_openai_simple`, which nothing had called since the analyses
  were given token budgets
- [X] Give the card one centred content column, so the grey panels have the same
  gap on both sides and the headings line up with their left edge
- [X] Correct the GUI tooltips: several described behaviour that had since
  changed, most of all the marked-errors option, which promised `[FEL?]`
  tags that the document renderer turns into highlighting
- [X] Check that a rewriting step gave the whole text back, by comparing word
  counts, instead of trusting the model to follow the instruction
- [X] Move "Om transkriberingen" to the end of the document and add a "Statistik"
  table of execution time and tokens sent and received per model
- [X] Configure logging once per process, so a run no longer leaves empty log
  files behind, and keep third-party request logging out of the log file
  since it contained the whole transcription in clear text
- [X] Let the user set a ceiling for the Whisper model with a "Välj noggrannhet:"
  dropdown, in a new "Inställningar för transkriberingen" panel, and record
  in the document which model actually ran
- [X] Carry speaker identity across segments with a register passed from one
  segment to the next, pass the previous segment's last sentences as
  context so boundaries are attributed correctly, and use one input shape
  for both the single-call and segmented paths
- [X] Move the prompt editor into a floating panel opened from a link, so the
  form height no longer changes when the instruction is shown, and centre it
  on the visible window rather than on the iframe's own viewport
- [X] Trim the summary panel: the option description is carried by the tooltip
  alone, and no label is shown while an unedited default is in place
- [X] Present the transcribed text in one of three mutually exclusive forms,
  chosen with a radio group instead of a separate "mark suspected errors"
  checkbox
- [X] Add a "Fråga-Svar" option to the summary types
- [X] Give every OpenAI call an output limit, negotiating `max_completion_tokens`
  against `max_tokens` per model, and detect answers cut off by that limit
- [X] Segment `find_suspicious_phrases` and `suggest_follow_up_questions`
  instead of sending the whole transcription in one unbudgeted call
- [X] Size text-rewriting work by how much the model can answer rather than by
  the context window, so long interviews are not silently truncated
- [X] Steer if encryption is optional from environmental variable
- [X] Make the summary instruction editable in the GUI, with Enkel and Utförlig
  as starting points
- [X] Make the set of summary types configurable from the policy file, with a
  dropdown and per-option tooltips instead of two fixed radio buttons
- [X] Stop segmenting transcriptions that fit in a single call. The old fixed
  budget of 3500 tokens was sized for 4k-context models and split a one-hour
  interview into several pieces unnecessarily.
- [X] Split between sentences instead of at raw token offsets, and merge partial
  summaries into one coherent text instead of concatenating them.
- [X] Fix `"\n".join(...)` applied to `short_summary`, which is a string in the
  policy file and was therefore joined character by character.
- [X] Fix `logger.debug("...", instructions)`, which passed a second argument as
  a `%`-format argument to a string with no placeholders.
- [X] Load `policy/prompt_policy.json` relative to the package instead of the
  current working directory, so the policy is not silently missed when the
  app is started from another directory.
- [X] Fall back to an approximate token estimate when tiktoken cannot download
  its BPE data, instead of failing the whole summary step.
