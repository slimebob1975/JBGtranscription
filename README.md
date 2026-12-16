# 📄 JBG Transkribering

**JBG Transkribering** is a browser-based audio transcription service built with **FastAPI**. It transcribes audio files (mp3, m4a, wav, aac, flac and ogg) locally with KB-Whisper and can optionally use OpenAI models for summaries and other text analysis.

The completed transcription and selected analyses are assembled as a **Microsoft Word (`.docx`) document**. The result is no longer displayed in the GUI. When processing is complete, the browser automatically downloads the DOCX. With encryption enabled, the DOCX package is created in memory and only AES-GCM-encrypted bytes are written to the server-side `results/` folder.

---

## 🚀 Features

- 🎙️ Upload audio files for transcription: mp3, m4a, wav, aac, flac or ogg
- 🧠 Optional OpenAI-powered analysis:
  - Generate a **summary** from an editable instruction, chosen from a configurable set of summary types
  - Flag **suspected transcription errors**
  - Suggest **follow-up questions**, from an editable instruction
  - Show the transcription **with speaker labels** (beta), from an editable instruction
  - Run a **custom analysis** ("Anpassad") from your own instruction, for example of a meeting recording
- 📝 Generate the result as a structured `.docx` document, with readable timestamps or an analyses-only option
- 🧰 Validate uploads and OpenAI access, with recoverable analysis errors and clear status messages
- 💾 Remember ordinary choices and import/export saved named prompt instructions
- 🧩 Separate Word headings for each available output section
- 🧱 Convert AI Markdown-style structure to native Word headings, lists and text formatting
- 🟨 Show suspected transcription errors with Word highlighting instead of `[FEL?]` control tags
- ⬇️ Automatically download the DOCX when transcription and selected analyses are complete, with a manual download/retry button
- 🔑 Enter an OpenAI API key in the browser; it is not persisted server-side
- 🔒 Optional client-side encryption of the uploaded audio file
- 🔐 AES-256-GCM encryption of the server-side DOCX result when encryption is enabled
- 🌐 FastAPI-based frontend/backend suitable for local or Azure deployment

---

## 📝 DOCX Output

After transcription and all selected analysis steps have completed, the service creates a structured Word document containing:

1. **The transcription** (optional), in the chosen presentation: raw text, with timestamps, with suspected errors marked, or with speaker labels (beta)
2. **Sammanfattning** (optional)
3. **Uppföljningsfrågor** (optional)
4. **Anpassad analys** (optional)
5. **Om transkriberingen** and **Statistik**

Each top-level output section uses a real Word heading style. AI-generated
Markdown-like formatting is converted when the DOCX is built, so formatting
markers are not left as visible text in the result. In particular:

- `##` / `###` headings become nested Word heading levels.
- Standalone bold topic lines become Word subheadings.
- Labels such as `*Introduktion:*` become lower-level Word subheadings.
- `-` bullet lines and numbered items become native Word lists, including nested bullets.
- Inline `**bold**`, `*italic*` and backtick markup becomes Word run formatting.
- Markdown separator lines such as `---` become Word paragraph borders.
- `[FEL?]...[/FEL?]` markers are removed and the suspected phrase is highlighted in Word.
- In the speaker presentation, each reply is its own paragraph with its label in bold, whatever the label is - `Intervjuare 1:`, `Intervjuobjekt 1:`, or `Ordförande:` and `Deltagare 2:` from an edited instruction. The labels in the list of identified speakers decide what counts as a label, so a colon inside a reply is not mistaken for a new speaker.

When encryption is enabled, the complete DOCX package is first generated in a `BytesIO` memory stream and then encrypted with AES-256-GCM before it is written to disk. The server-side file therefore has a name such as:

```plaintext
results/intervju_a1b2c3d4-e5f6-47a8-9012-3456789abcde.docx.encrypted
```

That file is **not** a readable Word document while it is on disk. When the job is complete, the browser automatically requests the result. The server decrypts the encrypted bytes only in memory and returns them with the normal client filename:

```plaintext
intervju_a1b2c3d4-e5f6-47a8-9012-3456789abcde.docx
```

The server-side result is kept for repeated downloads until the age-based cleanup (`JBG_RETENTION_HOURS`, 24 hours by default). If encryption is disabled, the temporary server-side result is a normal `.docx` file and follows the same retention rule.

> **Strict encrypted-at-rest operation:** set `ENCRYPTION_IS_OPTIONAL=0`. The GUI then forces encryption and the backend rejects upload requests that omit the encryption key. With this configuration, neither the uploaded audio nor the generated DOCX is stored as plaintext on server disk. Plaintext necessarily exists transiently in process memory while transcription, analysis, DOCX generation and download are performed.

---

## 🗂️ Project Structure

```plaintext
.
├── main.py                         # FastAPI backend entry point
├── requirements.txt                # Python dependencies
├── requirements_legacy.txt         # Unpinned dependency list
├── startup.sh                      # Startup script for Azure App Service
├── src/
│   ├── JBGtranscriber.py           # The transcriber: constructor, step runner, command-line tool
│   ├── JBGPromptPolicy.py          #   prompt policy, summary options, standard texts
│   ├── JBGLanguageModel.py         #   calls to the language model and their statistics
│   ├── JBGSegmentation.py          #   tokens, segments, input and output budgets
│   ├── JBGSpeechToText.py          #   Whisper, devices, decoding, transcription cache
│   ├── JBGAnalyses.py              #   summary, marking, follow-up questions, custom analysis
│   ├── JBGSpeakers.py              #   speaker identification
│   ├── JBGDocument.py              #   the Word document, statistics and cost
│   ├── JBGSecureFileHandler.py     # AES-GCM handling for audio and DOCX results
│   ├── JBGModelPrices.py           # Model menu, prices and cost calculation
│   └── JBGLogger.py                # Logging
├── policy/
│   ├── prompt_policy.json          # OpenAI prompt configuration
│   └── model_prices.json           # Models in the menu and their prices
├── static/
│   ├── index.html                  # Web frontend
│   ├── styles/styles.css           # Frontend styling
│   └── javascript/script.js        # Upload and status polling
├── tests/                          # Test suite (unittest)
├── uploads/                        # Temporary uploaded audio files
└── results/                        # Temporary encrypted/plain DOCX result files awaiting download
```

---

## 🛠️ Prerequisites

- Python 3.9+
- An OpenAI API key if any OpenAI-based analysis is selected
- Git and pip

---

## ⚙️ Installation

1. **Clone the repository**

   ```bash
   git clone https://github.com/your-org/jbg-transkribering.git
   cd jbg-transkribering
   ```

2. **Create a virtual environment (recommended)**

   ```bash
   python -m venv venv
   ```

   Linux/macOS:

   ```bash
   source venv/bin/activate
   ```

   Windows PowerShell:

   ```powershell
   .\venv\Scripts\Activate.ps1
   ```

3. **Install dependencies**

   ```bash
   pip install -r requirements.txt
   ```

`python-docx` is used to generate the Word result documents.

---

## ▶️ Running Locally

```bash
uvicorn main:app --reload
```

Then open:

[http://127.0.0.1:8000](http://127.0.0.1:8000)

---

## 🌐 Web Interface

### How to use

1. Select an audio file (mp3, m4a, wav, aac, flac or ogg). The page shows the current allowed formats and upload limit, the selected filename and size together on the compact file-picker row next to the encryption option, and an inline message if the file is empty, oversized or has an unsupported extension. An invalid selected file disables upload until it is replaced or cleared. These checks do not replace server-side validation or verify the actual audio contents.
2. Enter an OpenAI API key if you want to use the optional analysis functions or the marked/speaker presentations. Without a key, these choices and the model menu are disabled. Removing the key clears the AI selections (returning a marked/speaker presentation to raw text) but keeps saved prompt instructions. The omission choice is not switched to raw text; it blocks upload until an analysis is selected. Raw text and timestamps remain available. A non-empty key enables the controls; its validity is not checked at this point.
3. Select an OpenAI model.
4. Select the desired analysis options. Only one selected analysis or speaker-presentation settings panel is expanded at a time. Click the name of a selected analysis to open or close its settings, independently of the checkbox; clicking an unselected name selects it and opens its settings. Collapsing a panel does not change any selection or instruction. Panels slide and fade smoothly when opening or closing (including the speaker settings), unless reduced motion is enabled in the browser or operating system. Collapsed panels occupy no space between option rows.
5. Click **Ladda upp**. All analysis settings panels collapse while the job runs; the checked analyses and chosen instructions remain in effect. If any selected operation uses OpenAI, the server first checks the API key and selected model via a model metadata request, before saving the audio to its upload directory or creating a transcription job. A rejected check shows a Swedish reason and unlocks the form so the user can correct the settings and retry without reloading. Raw text and timestamps without AI analysis skip this check.
6. Follow the processing status in the GUI. Status messages below the action button distinguish completed downloads, warnings (for example a failed download or uncertain job status), errors and informational messages using both wording and colour.
7. When the result is ready, the browser starts downloading the `.docx` file automatically. If some analyses failed, the available output is downloaded with a warning.
8. When the job is complete, the download button replaces **Ladda upp** above the status text. The success message explains that downloading is automatic and manual downloads are available until the page is reloaded. If you cannot find the document, choose **Ladda ner igen**. If the automatic download fails, choose **Försök ladda ner igen**. Neither action uploads the audio or runs the transcription or analyses again. The same result and filename are requested, and with encryption enabled the same in-memory encryption key is sent. Keep the page open: reloading or closing it loses the completed job's information and the key. A repeat download is possible only while the result is still available on the server. Reload the page when you are ready to start another job.

The transcription text itself is never inserted into the GUI.

### OpenAI preflight check

For model-dependent presentations and analyses, the server makes one
`GET /models/{model}` metadata request using the supplied key during upload.
It runs outside the event loop, with a 10-second SDK timeout and no retries.
The request does not generate text or send recordings or prompt text to OpenAI.
The upload itself still reaches the server before this check; no application
job or stored upload is created if the check fails. Authentication failures,
inaccessible model metadata, quota/rate-limit responses, network failures and
temporary service errors are reported as fixed application messages, never
raw upstream exception text. A restricted API key may need permission to
read model metadata. A successful check is not a guarantee of inference
permissions, remaining quota or successful later analysis calls.

### Failures during transcription or analysis

A successful preflight is not a guarantee of later inference success. If an
analysis fails, the result still contains the original transcription (or an
already successful selected presentation) and any analyses that finished,
unless the user deliberately omitted the transcription. In that case the
transcription stays omitted, even if every analysis fails.
A failed marking or speaker presentation falls back to raw transcription.
The relevant section explains the reason, and **Om transkriberingen** lists
failed and skipped analyses. The page shows a warning instead of a green
success message, but automatically downloads the available result; the
warning remains when downloading again. These status details are kept with
the in-memory job; after a server restart, the document itself remains the
source of the analysis outcome.

Authentication, model-access and exhausted-quota errors skip remaining AI
analyses; temporary connection, rate-limit and service errors do not skip
independent later analyses. The OpenAI SDK's automatic retries are disabled
for inference so quota failures are not repeatedly attempted. Existing
context-length/parameter and incomplete-rewrite handling remains in place.
A failed transcription or result write is a failed job rather than a partial
success; the UI reports a safe description of the stage or known cause, not
raw exception text. Statistics cover calls with reported usage only.

### Remembered preferences

The browser remembers the last explicitly chosen accuracy, fast/slow engine,
transcription presentation and OpenAI model using `localStorage`. They are
restored on page load in the same browser. A model removed from the server
menu falls back to the server's default; the marked or speaker presentation
falls back to raw text if the key is absent. Entering a key later does not
automatically select one of those presentations. The omission preference
is restored even without a key, but upload is blocked until at least one
analysis is selected. Restoring a speaker presentation does not expand its
settings panel.

Encryption continues to default to enabled, and the optional summary,
follow-up questions and custom analysis checkboxes are not restored. The
existing instruction text and summary style storage works as before.


---

## 🔐 Encryption

The web interface can encrypt the uploaded audio and the generated DOCX result with the same browser-generated AES-256-GCM key:

1. An **AES-256-GCM** key is generated locally in the browser.
2. The audio file is encrypted in the browser before upload.
3. The encrypted audio and base64-encoded key are sent to the server over the application connection.
4. The server decrypts the audio **in memory** and decodes it there with PyAV, so the decrypted audio is never written to disk. It is deliberately not handed to ffmpeg, whose `cache:` input protocol would buffer it in a temporary file.
5. After transcription and all requested analyses, `python-docx` builds the Word package in an in-memory `BytesIO` stream.
6. The in-memory DOCX bytes are encrypted with AES-256-GCM before being written to the `results/` directory. No plaintext DOCX temporary file is created in encrypted mode.
7. When processing is complete, the frontend automatically calls the download endpoint. The encryption key is sent in POST form data rather than in the URL.
8. The server decrypts the result **in memory** and returns a normal `.docx` response to the browser.
9. The stored result remains encrypted and can be requested again until the age-based cleanup deletes it.
10. The temporary uploaded audio file is also deleted after processing.

### What the result document contains

In order: the transcribed text in the chosen form, then the analyses that were
asked for, then two closing sections. **Om transkriberingen** names the Whisper
model that actually ran, the estimated cost of the OpenAI calls and the program
version, and **Statistik** is a table of what the run cost:

| Moment | Modell | Anrop | Tokens in | Tokens ut | Tid | Kostnad (USD) |
| --- | --- | --- | --- | --- | --- | --- |

One row per moment, plus a total. Only counts, timings and costs are recorded,
never any part of the text. The section is left out when no model ran. How the
cost is calculated is described under *Models and prices*.

### Logging

Logging is configured once per process. A log file is created under `log/` when
the first logger is built, and every later logger writes to that same file.

The transcription itself is never logged; its size in words is noted instead.
Third-party request logging is kept at WARNING. The OpenAI client logs whole
request bodies at DEBUG, which would put the entire transcription into the log
file in clear text - plainly at odds with encrypting the result at rest. Set
`JBG_LOG_HTTP=1` to allow it back while debugging the API itself; the log then
says so on the first line.

### Starting the service locally

Copy `start_local_service_template.ps1` to your ignored local
`start_local_service.ps1` and fill in the CONFIG block with your code
directory, base Python interpreter, virtual environment directory and port.
Install Git and Node.js (22.x is recommended) and put both on PATH.

Each start pulls the current branch using fast-forward only, creates the
configured virtual environment if necessary, installs the dependencies from
`requirements.txt`, and runs both the JavaScript and Python test suites.
Every Python command uses the configured environment's own executable; there
is no need to activate it in the parent shell. Uvicorn is started only if
all commands and tests succeed. The script restores the original working
directory even if a command fails. The pinned Uvicorn version in
`requirements.txt` is used instead of performing a separate upgrade.

If you already have a local `start_local_service.ps1`, merge the updated
template into it while retaining your own configuration. That file is not
tracked or overwritten by Git.

### Deployment test gate

Both the Dev and Prod GitHub Actions workflows set up Python 3.13 and
Node.js 22, install requirements into the build virtual environment and
run the JavaScript and Python test suites. A failing command or test stops
the build before the deployment artifact is made. Only Git-tracked files
from the tested commit plus its generated `build_info.json` are packaged;
the virtual environment, test output and runtime files are not included.
The Azure deployment job depends on the successful build, so tests are not
run during the Azure service startup.

The workflows use Node.js 24-compatible action versions (checkout v5,
setup-python v6, setup-node v5, upload-artifact v6, download-artifact v7
and Azure Login v3); keep the self-hosted GitHub Actions runner updated
(at least v2.327.1 on a supported operating system). This internal action
runtime is independent of Node.js 22 installed for the JavaScript tests.
Automatic npm caching is disabled because the project does not use npm
dependencies.

### Transcription accuracy

The Whisper model used to be the largest that fits in the available RAM. The
**Välj noggrannhet:** dropdown now sets a ceiling on that:

| Option | Model |
| --- | --- |
| mycket hög | `KBLab/kb-whisper-large` |
| hög | `KBLab/kb-whisper-medium` |
| medel | `KBLab/kb-whisper-small` (default) |
| bas | `KBLab/kb-whisper-base` |
| liten | `KBLab/kb-whisper-tiny` |

The chosen model is used exactly, or the first one below it in the list that
fits the available RAM. The choice only decides where the search starts, so it
is never upgraded past what was asked for: choosing `liten` deliberately for a
quick run gives `liten`, however much memory the machine has.

Because that fallback is otherwise invisible, the document records which model
actually ran under the heading **Om transkriberingen**, and says so explicitly
when a smaller model had to be used.

The upload posts this as `transcription_accuracy`. An empty value means the
default; an unknown one is rejected.

### How the transcribed text is presented

The result document contains at most one form of the transcribed text, chosen
with the radio group **Ange hur du vill ha den transkriberade texten**:

| Option | Form | Needs an API key |
| --- | --- | --- |
| Rå text | The transcription as it is | No |
| Med tidsstämplar | Readable paragraphs with bold start times, e.g. `[00:12:34]` | No |
| Med markerade misstänkt fel | Suspected mistranscriptions marked between `[FEL?]` and `[/FEL?]` | Yes |
| Med talarangivelser (beta) | Dialogue with speaker labels | Yes |
| Utelämna transkriberingen i resultatdokumentet | Only the selected analyses, provenance and statistics | Yes (for the required analysis) |

The upload posts this as `transcription_format`, with the values `raw`,
`timestamps`, `marked`, `speakers` and `omit`. The retired `suspicious` form field is still
accepted: `suspicious=true` is read as `marked`, so an older client keeps
working.

If the chosen form turns out to be unavailable - marking failed, or the model
returned no timestamps - the document falls back to the raw text and says so,
rather than leaving an error message where the transcription should be.

With **Utelämna transkriberingen i resultatdokumentet**, the audio is still
transcribed and the chosen analyses use that text, but the transcription
section is omitted from the DOCX. At least one of the summary, follow-up
questions or custom analysis must be selected. The page shows a note and
blocks upload otherwise; the server rejects the same invalid combination
before preflight or job creation. The omission preference can be selected
even without a key and remains selected when a key is removed, so the page
cannot silently switch this choice to raw text. A saved omission preference
is restored without auto-selecting analyses. The provenance section records
the deliberate omission, including when all selected analyses fail; no raw
transcript is included as a fallback. This setting does not change caching,
token costs or statistics, and it does not prevent an analysis itself from
quoting parts of the input or unencrypted transcription caching.

With **Med tidsstämplar**, consecutive Whisper segments are grouped into
paragraphs. A new paragraph starts at the next known segment start after at
least 30 seconds, when the preceding segment ends a sentence. Long sentences
can therefore extend the interval. Each label is the actual segment start
truncated to whole seconds (`[hh:mm:ss]`); no end time or estimated timestamp
is shown. Word wraps lines naturally, even if raw-text line wrapping is enabled.
Both engines use the same formatting; the AI analyses still receive the same
raw or marked text as before. Cached tuple-format timestamps are converted
on read without re-transcribing the audio. The cache format, lifetime and
encryption behaviour are otherwise unchanged.

### Running behind gunicorn

`startup.sh` runs **one** worker, deliberately. Job status is held in the
worker's own memory while the result file goes to shared disk, so with several
workers the upload, the status polling and the download can each land in a
different process. Each worker also loads its own Whisper model, and the work
is CPU-bound in any case, so a second worker costs memory without adding
throughput.

The gunicorn timeout must exceed the longest transcription. A worker that has
not reported in within `--timeout` is restarted, and a request arriving at a
worker that is being recycled is answered by Azure's gateway with a 502. The
previous value of 601 seconds was shorter than many real jobs: a one hour
interview takes about 19 minutes on `medel` and 74 on `mycket hög`.

The application logs to stdout as well as to `log/`, so in Azure App Service
the log can be read live under **Log stream**, or through Kudu at
`https://<sitename>.scm.azurewebsites.net`, without any change to the code.

### Which device the transcription runs on

The two engines are asked separately, because they cannot agree. Transformers
asks torch, and `requirements.txt` pins `torch==2.8.0+cpu`, so it reports no
GPU whatever the machine has. faster-whisper does not use torch at all:
CTranslate2 has its own CUDA runtime and can use a card torch cannot see.

On a development machine with a GPU and the pinned CPU torch build, the result
is therefore that faster-whisper runs on the GPU and Transformers does not.
That is correct rather than inconsistent: the CPU-only wheel genuinely cannot
use the card.

`JBG_DEVICE` overrides the choice:

| Value | Effect |
| --- | --- |
| `auto` (default) | Use a GPU if the engine can see one |
| `cpu` | Never use a GPU. Worth setting explicitly in production |
| `gpu` | Prefer a GPU; warns and uses the CPU if none is visible |

If the model cannot be started on the GPU - `float16` needs a matching cuDNN -
the run falls back to the CPU and logs an error rather than failing. The device
that was actually used is recorded in the log and under **Om transkriberingen**
in the document.

Note that the RAM check that picks a model measures *system* memory. On a GPU
the binding constraint is VRAM instead, so the ceiling may be wrong there.

### Transcription engine

The same KBLab models can be run two ways. **Snabb variant**, the checkbox
beside the accuracy dropdown, runs them through faster-whisper (CTranslate2)
with int8 weights; unchecked, they go through Transformers as before.

Measured on a ten minute recording, both engines on CPU:

| Model | Transformers | faster-whisper | Gain |
| --- | --- | --- | --- |
| `kb-whisper-small` | 3.57x realtime | 7.26x | 2.03x |
| `kb-whisper-large` | 0.81x realtime | 1.62x | 1.99x |

The transcriptions differed by 4-6% at word level, and the differences were
sentence boundaries, commas and dropped filler words rather than content
words. The fast engine is therefore the default. The checkbox exists so the
two can be compared on real recordings before the slower engine is retired;
it is expected to disappear once there is enough evidence.

`condition_on_previous_text` is off, as KBLab recommend when no prompt is
used, which reduces hallucination at the cost of context between windows.

int8 weights are roughly a third the size of the float32 ones, so the RAM
estimate used to pick a model is scaled down for this engine. A model that
would be skipped under Transformers may well run under faster-whisper, which
means the accuracy ceiling reaches further on the same machine.

### Measuring transcription speed

Transcription uses the sequential long-form algorithm, which is the more
accurate of the two available but is serial and cannot be batched. Two
environment variables switch to the chunked algorithm so the trade-off can be
measured; neither is set by default, so behaviour is unchanged until they are.

| Variable | Effect |
| --- | --- |
| `JBG_CHUNK_LENGTH_S` | Window length in seconds, e.g. `30`. Enables chunked long-form |
| `JBG_BATCH_SIZE` | How many windows to process at a time, e.g. `8`. Needs the above |

The settings used are written to the log beside the duration and word count, so
runs can be compared:

```
Transcription successful with model: KBLab/kb-whisper-small (8 711 ord, 19 min 35 s, sekventiell, utan batchning)
```

Chunked long-form is slightly less accurate at the window boundaries, since each
window is decoded without the preceding context. Compare against a recording
with a known transcription rather than assuming the text is unchanged.

### Completeness of rewritten text

Marking suspected errors and identifying speakers both ask the model to give
the whole transcription back, changed. Nothing in the API enforces that: the
model may answer with only the passages it marked, which would quietly replace
the transcription in the document with an excerpt of it.

Segment size matters here, and the output limit alone is not a good guide to
it: a model will echo back a transcription of around 5,000 tokens but give up
on 12,000 and answer with an excerpt. Rewriting work therefore has a second,
smaller cap of 6,000 tokens per segment, which `JBG_REWRITE_SEGMENT_TOKENS`
overrides.

The result is therefore compared with its input by word count. A rewrite
normally comes back slightly longer, since labels and markers add words. Below
90% it is reported in the log; below 70% it is not used at all, and the
document falls back to the raw text with a line saying why.

### Speaker identification

Speaker identification is one of the transcription presentation options,
**Med talarangivelser (beta)**, rather than a separate analysis. The section
then shows the whole text as a dialogue, with the identified speakers listed
at the end, and like the marked presentation it cannot be combined with
another one. If identification fails, the raw text is shown with a note. An
old client that still posts `speakers=true` with the raw presentation is read
as choosing this one.

A long recording is labelled segment by segment, which raises a problem the
model cannot solve on its own: each segment is processed in a separate call, so
"Intervjuobjekt 1" in one segment need not be the same person as in the next.

Each answer therefore ends with a speaker register - one line per label with a
short factual note on how to recognise that person. The register is parsed off
before the dialogue is kept, merged with what is already known, and given to
the next segment, which is told to reuse those labels and introduce a new one
only for a voice that is not in the list. The last few sentences of the
previous segment are passed as context as well, marked as already handled, so
a reply split across a boundary is attributed correctly without appearing
twice.

The format of the dialogue - one reply per line, label, colon - is not part
of the editable instruction. The code adds it after whatever instruction is
used, standard or edited, so that the layout of the section cannot be broken by
editing the text.

The dialogue itself contains nothing but replies: the instruction says so
explicitly, since a description of each speaker repeated after every segment is
not what the section is for. The speakers are instead listed once, under
**Identifierade talare:** at the end of the section.

The heading the model writes is matched loosely - with or without hashes,
bold, colon or a different case - because a block that went unrecognised would
otherwise be left sitting in the middle of the dialogue. If several blocks turn
up in one answer, all of them are removed and the last is used.

The raw register is never part of the result document. It is available afterwards
as `speaker_register` on the transcriber.

Segment size matters more here than for other rewriting work. The same
recording processed in a single call reported 7, 6 and 6 speakers across three
runs; split into seven segments of about 2,100 tokens it reported the same five
speakers twice, with no turn repeated verbatim at any of the twelve seams.
Carrying the register appears to steady the result, which it can only do if the
text is actually split, so speaker identification is capped at 2,500 tokens per
segment rather than at whatever the output limit allows.
`JBG_DIARIZATION_SEGMENT_TOKENS` overrides that.

If the model ignores the instruction and returns no register, the labels are
recovered from the dialogue itself, so identification degrades rather than
fails.

### Editable summary instruction

When **Generera sammanfattning** is ticked, the GUI reveals a dropdown of summary
types and the instruction that will be sent to the language model together with
the transcription. Selecting a type loads its default text, which may then be
edited freely before uploading.

- The options are served by `GET /summary_prompts` and read from the
  `summary_options` list in `policy/prompt_policy.json`, so that file remains the
  single source of truth. Adding an option there is all that is needed: no code
  change, and the server validates the posted id against the same list.
- Each option carries a `description`, shown both under the dropdown and as a
  hover tooltip.
- Exactly one option should have `"default": true`. It is preselected, and is
  used when a request arrives with no style or an unrecognised one.
- Option ids retired in an earlier version (`short`, `extensive`) are still
  accepted by the API and migrated in the browser, so a returning user keeps
  their selection.
- An edited instruction is remembered in the browser's `localStorage` and
  restored on the next visit. **Återgå till standardtexten** discards it.
- The edited text is sent as the `summary_prompt` form field on upload. An empty
  field means "use the server-side default for the selected style", so the field
  is optional and older clients keep working.
- The instruction is capped at 20 000 characters. Because it may contain
  case-specific context, only its length is written to the log, never its
  content.

The selected type only decides which default text is loaded; every option runs
through the same summarisation pipeline described below.

#### Adding or changing an option

Edit the `summary_options` list in `policy/prompt_policy.json`. Each entry needs:

| Field | Meaning |
| --- | --- |
| `id` | Stable technical key, lowercase `a-z0-9_`. Never change an existing one: it is what the browser has stored. |
| `label` | Shown in the dropdown. |
| `description` | Tooltip and help text under the dropdown. |
| `default` | `true` on exactly one option. |
| `prompt` | The instruction, as a list of lines. |

The order of the list is the order of the dropdown.

### Analyses on the marked text

When **Med markering av misstänkta fel** is chosen, the summary, the follow-up questions and the custom analysis work from the marked text rather than the original. Each marking holds both the original wording and the suggested correction, as in `[FEL?]lufflarlagen (Kanske: LAS-lagen)[/FEL?]`, so the analysis can use whichever is more plausible instead of building on a transcription error.

- Only then does the code add an instruction about the markers (`MARKED_TEXT_NOTE`), so analyses of unmarked text carry no rule about markers that are not there. It tells the model that the suggestions are unreviewed guesses, to use the reading that fits the context best, not to present an uncertain name or number as certain, and not to reproduce the markers.
- Speaker identification is a presentation of its own, so it cannot be combined with marking.
- If marking fails, the analyses fall back to the original text.
- **Om transkriberingen** in the document states which analyses were based on the marked text.

### Editable instructions for follow-up questions and speakers

The instructions for **Föreslå följdfrågor** and for the **Med talarangivelser** presentation can be edited the same way as the summary instruction, which is what makes the service usable for more than interviews: the standard texts assume an interviewer and an interviewee, while a meeting needs other questions and other speaker labels. Ticking the follow-up box, or choosing the speaker presentation, reveals a **Redigera promptinstruktioner** link that opens the same editor.

- The standard texts are served by `GET /analysis_prompts` from the `follow_up_questions` and `speaker_diarization` keys in `policy/prompt_policy.json`.
- An edited text is remembered in the browser's `localStorage`; **Återgå till standardtexten** discards it. A text equal to the standard text counts as unedited.
- Only an edited text is sent, as `questions_prompt` or `speakers_prompt`. An empty field means the standard text from the policy file, so a change there reaches every user who has not edited the text.
- For speaker identification, the editable text only describes the recording and which labels to use. The form of the answer - one reply per line, starting with the speaker's label and a colon - is added by the code (`SPEAKER_FORMAT_SUFFIX`), together with the speaker register instruction, because the document is laid out by reading that format. An edited instruction therefore cannot break the layout.

### Custom analysis (Anpassad)

The last checkbox, **Anpassad**, runs an analysis the user describes. The instruction always starts with a fixed opening, `custom_analysis_preamble` in `policy/prompt_policy.json`:

> Du analyserar och sammanställer transkriberad text från en ljudinspelning. Gör följande analys:

The opening is shown above the text field but cannot be edited. The user writes only what follows it, and only that is sent, as `custom_prompt`; the server puts its own copy of the opening first. The result appears as **Anpassad analys** in the document, after the other analyses, and as its own row in the statistics and cost table. Long recordings are split and merged the same way as a summary.

The checkbox and editor work independently, like the other analyses:

- Checking **Anpassad** selects the analysis and expands its settings with **Redigera promptinstruktioner** without opening the editor. Clicking the link opens the current instruction.
- The checkbox label shows the applied saved instruction's name (up to 30 characters including an ellipsis, with the full name on hover), **Egen instruktion** for unnamed text, or **Ingen instruktion vald** if empty. An old applied text is matched against saved instructions if possible.
- **Klar** applies the text without changing the checkbox. **Avbryt**, Esc or clicking the backdrop keeps the applied text and selection.
- If the box is checked but the instruction is empty, the page asks the user to choose or write one and disables **Ladda upp** until the instruction is supplied or the box is unchecked.
- Unchecking hides the editor link but retains the text and its name. The text and name are remembered in the browser's `localStorage`; the checkbox always starts unchecked.

The server rejects a request with the custom analysis checked but nothing written after the opening.

All three instructions are capped at 20 000 characters, like the summary instruction, and only their length is written to the log, never their content. Since they are kept in the browser, on a shared computer the next user of the same browser can see them.

### Saved instructions

In the editor, any edited instruction can be saved under a name with **Spara som…** and picked again later from the **Sparade instruktioner** menu at the top of the editor; **Ta bort** deletes the one selected. This works for all four instructions - summary, follow-up questions, speakers and the custom analysis - and each has its own list, so a saved custom analysis such as "Beslutslista" does not appear among the speaker instructions.

- Picking a saved instruction only fills in the field. **Klar** applies it as usual; for **Anpassad**, it also updates the checkbox label with the applied saved name.
- Saving an existing name asks before replacing it. A text that is empty or equal to the standard text cannot be saved.
- Up to 20 instructions per kind, with names of up to 60 characters.
- The lists are kept in the browser's `localStorage` (`jbg_saved_prompts_summary`, `_questions`, `_speakers`, `_custom`), so they belong to one browser on one computer and are never sent to the server. Instructions the whole team should have belong in `policy/prompt_policy.json` instead.

### Import and export of saved instructions

In any prompt editor, **Exportera sparade instruktioner** downloads one
versioned JSON file with all four types of named saved instructions.
The export excludes the current unsaved/unnamed instruction, API keys,
user preferences and transcription data. The file contains the instruction
texts in plain text, so check them for sensitive content before sharing.

**Importera instruktioner** reads this file in the browser, validates the
format, instruction types, unique names within each type, and name/text
lengths, and merges it with the local lists. The 20-instructions-per-type
limit still applies; an import that exceeds it is rejected before storing
anything. Identical instructions are unchanged. Where the same name has
different text, the user can approve replacing the conflicting entries or
keep the existing ones; new names are imported either way. No imported
instruction is applied automatically: it appears in the appropriate saved
instruction menu and can be selected and applied with **Klar**. Imports
and exports do not contact the server.

### How long transcriptions are handled

A summary is best when the model sees the whole transcription at once, so the
service sends it in a single call whenever it fits inside the model's input
budget. With current context windows that covers most recordings, including
interviews well over an hour.

When a transcription genuinely does not fit, it is processed in two stages:

1. **Per segment.** The transcription is split between sentences, never at an
   arbitrary token offset, with a small sentence overlap so that a thought
   spanning a boundary is not lost. Each segment is processed with the same
   instruction.
2. **Merge.** The partial results are woven into one coherent text rather than
   concatenated, so recurring themes are merged instead of repeated and the
   result does not refer to "del 1", "del 2" and so on. If the partial results
   are themselves too large, the merge is repeated until one text remains.

Speaker identification uses the same budget, which keeps speaker numbering
consistent across a whole interview.

Two kinds of work are sent to the model, and they are budgeted differently.
**Condensing** work (the summary, follow-up questions) produces an answer far
smaller than its input, so it may use the full context window. **Rewriting**
work (marking suspected errors, speaker identification) has to give the whole
text back, so its segment size is capped by how much the model can *answer*.
Sized by the context window alone, a long interview would be sent in one piece
and the reply cut off part way through, losing the rest of the text.

Every call carries an output limit. Models disagree about the parameter name,
so `max_completion_tokens` is tried first and `max_tokens` second, with the
working name remembered per model; if neither is accepted the call is made
without a limit. An answer that stops because it hit the limit is logged as an
error rather than passing silently.

`JBG_MAX_OUTPUT_TOKENS` overrides the answer limit, and
`JBG_MAX_INPUT_TOKENS` overrides the input token budget:

```env
JBG_MAX_INPUT_TOKENS=60000
JBG_MAX_OUTPUT_TOKENS=16000
```

If it is unset, the budget is resolved from the selected model, falling back to a
conservative default for models that are not listed in
`MODEL_INPUT_TOKEN_BUDGETS`. If the API reports that the context window was
exceeded, the budget is halved and the request retried, so a newly released model
degrades to smaller segments instead of failing outright.

### Enforcing encryption

`ENCRYPTION_IS_OPTIONAL` controls whether the user may disable encryption:

```env
ENCRYPTION_IS_OPTIONAL=0
```

With the value `0`, encryption is mandatory in the GUI and the backend rejects unencrypted upload requests. Use this setting when encrypted-at-rest handling is a hard requirement.

With the value `1`, the user may turn encryption off. In that mode the result is temporarily stored as a normal DOCX until it has been streamed to the browser and deleted.

### Audio formats and upload size

The accepted formats are mp3, m4a, wav, aac, flac and ogg, defined in `SUPPORTED_AUDIO_EXTENSIONS` in `src/JBGSpeechToText.py`. The page and the server both check the extension, and the decoder identifies the actual format from the content, so a file whose content is not audio fails with an error in the GUI. Video containers such as mp4 are not accepted, even though the decoder could extract their audio track.

`JBG_MAX_UPLOAD_MB` sets the largest file that can be uploaded:

```env
JBG_MAX_UPLOAD_MB=1024
```

The default is 1024 MB. The page refuses a larger file before uploading it, and the server rejects one with status 413. For scale, a one-hour interview is about 55 MB as mp3 at 128 kbit/s, but about 600 MB as stereo 16-bit wav at 44.1 kHz. With encryption on, the browser holds the file twice in memory while encrypting it, which is the main reason not to raise the limit much further.

### Retention of files left on the server

`JBG_RETENTION_HOURS` sets how long a file may stay in `uploads/` or `results/` before it is deleted, counted from when it was last written:

```env
JBG_RETENTION_HOURS=24
```

The default is 24 hours. The cleanup runs when the application starts and then once an hour. It applies to uploads left behind by interrupted jobs and all stored results, including results that have already been downloaded.

The value must be a whole number of hours. A value below 3 is raised to 3, since a job may run for up to two hours (`--timeout 7200` in `startup.sh`) and its upload must not be deleted while it is still being transcribed. If a result should remain downloadable longer, for example over a weekend, raise the value.

Files are selected by age only. The folders are never emptied wholesale, because several instances can share the same disk, and one that restarts must not delete an upload that another is still working on.

### Cached transcriptions

With encryption off, every transcription is saved in `cache/`, so that uploading the same audio file again skips the transcription and goes straight to the analysis steps. The cache file is named after the content of the audio file, the accuracy level and the engine. A renamed copy of the same recording therefore still hits the cache, while a request for higher accuracy or the other engine is transcribed again rather than answered with an earlier, less accurate result. The audio file itself is never kept. On a cache hit, "Om transkriberingen" in the result document notes that the transcription was reused.

`JBG_CACHE_RETENTION_HOURS` sets how long a cached transcription is kept, counted from when it was made:

```env
JBG_CACHE_RETENTION_HOURS=24
```

The default is 24 hours and the minimum is 1. The files are deleted by the same cleanup as above, at startup and then once an hour. They hold the transcription in clear text, so keep the value no longer than needed.

With encryption on, the cache is neither read nor written.

### Models and prices

`policy/model_prices.json` lists the OpenAI models and their prices per million tokens, in three parts: `in` for input, `cachad` for input read from OpenAI's prompt cache, and `ut` for output. The cached part matters: most input in a long run is usually cached, and charging it at the full price would overstate the cost several times over. Reasoning tokens are part of the output and are charged as such.

Three keys control the application:

- `_i_menyn`: the models offered in the menu, in order. The page builds the menu from this list, and the server rejects any other model, so a model cannot be chosen without a price. The menu shows the model names only; the prices are used for the cost in the result document.
- `_standardmodell`: the model selected by default.
- `_kontrollerad`: the date (YYYY-MM-DD) the prices were last checked against OpenAI's price list.

OpenAI has no API for prices, so they are entered by hand. The file is read when the application starts, and the log then warns about a model in the menu without a price, an incomplete price, and a check date that is missing or older than 90 days. After changing the file, restart the application.

The cost of each call is calculated from the token counts OpenAI reports for it, and is shown per row in **Statistik** and as a total in **Om transkriberingen**, together with the check date. It is an estimate from list prices: it does not include charges that are not reported per call, and the invoice can differ. If any call used a model without a price, no total is given rather than a partial one.

### Version

The page shows the version under the title, e.g. "Version 1.1.0 · a1b2c3d (prod)", with the commit linking to GitHub. The same information appears as "Programversion" in the "Om transkriberingen" section of every result document, so a result can be traced to the code that produced it.

- The version number is kept only in the file `VERSION`; other places, such as `BACKLOG.md`, refer to it. Update it by hand for each release and tag the commit with the same number, e.g. `v1.1.0`.
- Commit, branch and environment come from `build_info.json`, written by `scripts/write_build_info.py` in the build step of both workflows, since the deployed package does not contain `.git`. Locally, the commit is read from git; without git the line shows only the version and "(lokal)".

#### Release workflow

1. On a clean, synchronized `dev` branch, update `VERSION` and documentation.
   Run the JavaScript and Python test suites and push the release commit.
2. Wait for the Dev GitHub Actions build and Azure deployment to succeed.
   Verify the version/commit displayed by Azure Dev and smoke-test transcription,
   an AI analysis, automatic/manual download, and the analyses-only option.
   Record the exact verified Dev commit.
3. On a clean, synchronized `prod` branch, merge that verified commit.
   Check that the resulting Git tree is identical to the tested Dev tree
   and run the test suites again. Do not force-push or silently resolve a
   divergent production tree.
4. Create an annotated tag `v<version>` on the production release commit, and
   push the production branch and tag together. Wait for the Prod build and
   deployment, then smoke-test Azure Prod and verify its version/commit.
   A tag or successful push alone does not establish a successful deployment.

Recent release highlights: test gates for local startup and both Azure
workflows; Node.js 24-compatible actions; OpenAI model preflight and
recoverable analysis errors; smoothly animated analysis panels with consistent
spacing; readable Word timestamps; analyses-only documents; and updated
GPT-5 tokenization support. The version itself remains in `VERSION`.

### What "encrypted on the server" means

With encryption enabled, audio and DOCX result files are encrypted **at rest on server disk**. The application must still hold plaintext transiently in RAM while it transcribes the audio, performs text analysis, constructs the DOCX and streams the downloaded document. This is the same basic security model as the previous encrypted TXT workflow.

The OpenAI API key is kept in the browser's `localStorage` for convenience by the current frontend. It is sent with the transcription request but is not intentionally persisted by the server application.

---

## 🧩 Code Structure and Tests

`JBGtranscriber` is one class assembled from mixins, one module per responsibility, listed under *Project Structure*. `src/JBGtranscriber.py` combines them and keeps only the constructor, the step runner (`perform_transcription_steps`) and the command-line tool. It also re-exports every constant that used to be defined there, so `from src.JBGtranscriber import ...` works as before; new code should import from the module that owns the name.

Methods call each other through `self`, so a method finds its helpers in whichever module they live. Static methods name the mixin that owns a helper. A module may only import from the modules above it in this order: prompt policy, language model, segmentation, speech to text, analyses, speakers, document. Speaker identification has a module of its own so that it can be removed as a unit.

The tests run with Python's built-in `unittest`, from the repository root:

```bash
python -m unittest discover -s tests -t .
```

The runtime pins tiktoken 0.14.0 for GPT-5-series model mappings.
An unregistered model uses `o200k_base` with an informational log; tokenizer
loading errors and the approximate fallback still generate warnings.

torch, transformers and tiktoken are replaced by stand-ins and OpenAI by a fake client, so the tests need no GPU, model download, network or API key. The decoding test is skipped where faster-whisper is not installed. Run them before and after every change to `src/`.

## 🧠 Optional AI Analysis

Each checkbox triggers a separate analysis step:

- **Summary**: produces a short or extensive summary.
- **Suspected transcription errors**: identifies phrases that may have been transcribed incorrectly.
- **Follow-up questions**: generates questions based on the transcription.
- **Anpassad**: runs an analysis described by the user, after a fixed opening.

Only selected/available analyses are included in the DOCX output.

---

## 🧠 Prompt Customization via `prompt_policy.json`

OpenAI-related prompts are stored in:

```plaintext
policy/prompt_policy.json
```

Supported keys include:

| Key | Used for |
|---|---|
| `summary_options` | The summary types and their instructions |
| `suspicious_phrases` | Suspected transcription-error detection |
| `follow_up_questions` | Standard text for follow-up questions (editable in the GUI) |
| `speaker_diarization` | Standard text for speaker identification (editable in the GUI); the answer format is added by the code |
| `custom_analysis_preamble` | Fixed opening of the custom analysis (not editable in the GUI) |

The prompt policy is loaded dynamically for each transcriber instance.

> This implementation is currently optimized for Swedish transcriptions.

---

## 🧪 Command-Line Transcription Tool

`src/JBGtranscriber.py` can also be run independently.

### Usage

```bash
python src/JBGtranscriber.py [input_path] [output_folder] [cpu|gpu] [openai_api_key] [model] [summary_style]
```

### Example

```bash
python src/JBGtranscriber.py ./audio ./results cpu sk-xxxxxx gpt-5.2 extensive
```

The command accepts either a single audio file or a directory, in which every file with a supported extension (mp3, m4a, wav, aac, flac, ogg) is processed. Each input file produces a corresponding `.docx` file in the selected output directory.

---

## ☁️ Deployment to Azure App Service

This project can be deployed to Azure App Service.

```bash
az login
az group create --name jbg-rg --location westeurope
az webapp up --name jbg-transkribering --resource-group jbg-rg --sku B1 --runtime "PYTHON:3.9"
az webapp config set --name jbg-transkribering --resource-group jbg-rg --startup-file startup.sh
```

The application uses its local `results/` directory as temporary result storage while a completed DOCX is waiting to be downloaded. In encrypted mode those files contain AES-GCM ciphertext rather than a readable Word package. Results remain available for repeat downloads and are deleted by the age-based cleanup once they are older than `JBG_RETENTION_HOURS` (24 hours by default).

---

## 🔐 Security and Retention Notes

- Uploaded audio is temporary and is deleted after processing.
- With encryption enabled, uploaded audio is encrypted at rest.
- With encryption enabled, the DOCX is generated in memory and only AES-GCM ciphertext is stored in `results/`.
- The result is decrypted only to an in-memory stream for download.
- The encryption key is not included in status URLs; the download request sends it as POST form data.
- The AES key and completed job information exist only in the current browser page session. Reloading or closing the page loses them, even after the first download, so another download through the GUI is no longer possible.
- The stored result file is retained for retries until the age-based cleanup deletes it.
- A server cannot reliably know that the browser ultimately saved a file to the user's filesystem; it can only know that the full HTTP response was delivered.
- With encryption off, transcriptions are kept in clear text in `cache/` for `JBG_CACHE_RETENTION_HOURS` (24 hours by default), so that the same file can be analysed again without a new transcription. With encryption on, nothing is cached.
- Interrupted processing can leave files in `uploads/`, and completed results remain in `results/` even after a successful download. The application deletes them once they are older than `JBG_RETENTION_HOURS` (24 hours by default), so such a file can stay on disk for up to that long plus one hour.
- Set `ENCRYPTION_IS_OPTIONAL=0` when plaintext server-side result files must never be permitted by application configuration.
- The OpenAI API key is not intentionally stored server-side.

---

## 🧼 Cleanup

Normal successful web runs delete the temporary uploaded audio. A failed job also deletes its upload. All stored results, whether downloaded or not, and uploads left behind by a restart mid-job are removed by the built-in cleanup once they are older than `JBG_RETENTION_HOURS`; see *Retention of files left on the server*.

To empty the folders by hand, for example on a development machine, stop the application first so that no active job is affected. In PowerShell:

```powershell
Remove-Item .\uploads\* -Force
Remove-Item .\results\*.docx.encrypted -Force
Remove-Item .\results\*.docx -Force
Remove-Item .\results\*.tmp -Force
```

---

## 📜 License

MIT License — see `LICENSE` if included in the repository.

---

## 🤝 Contributions

Pull requests are welcome. Please open an issue first to discuss substantial changes.

---

## 📧 Contact

For questions, contact:  
📨 robert.granat@iaf.se  
🌍 [www.iaf.se](https://www.iaf.se)
