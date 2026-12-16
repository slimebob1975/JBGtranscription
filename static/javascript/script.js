// ✅ On page load: enable/disable fields based on API key presence
let globalEncryptionKeyBase64 = "";

// Accepted audio formats and the largest upload, replaced by the values from
// /config when it answers. The server checks both again.
let supportedAudioExtensions = [".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg"];
let maxUploadMb = 1024;

// --- Editable instructions ---------------------------------------------------
// The standard texts are fetched from the backend so that
// policy/prompt_policy.json stays the single source of truth. An edited text
// is remembered between visits, in this browser only.

const SUMMARY_PROMPT_STORAGE_KEY = "jbg_summary_prompt";
const SUMMARY_STYLE_STORAGE_KEY = "jbg_summary_style";
const QUESTIONS_PROMPT_STORAGE_KEY = "jbg_questions_prompt";
const SPEAKERS_PROMPT_STORAGE_KEY = "jbg_speakers_prompt";
const CUSTOM_PROMPT_STORAGE_KEY = "jbg_custom_prompt";
const CUSTOM_PROMPT_NAME_STORAGE_KEY = "jbg_custom_prompt_name";

// Used only if /analysis_prompts cannot be reached; the server always puts its
// own copy of the opening first.
const FALLBACK_CUSTOM_PREAMBLE =
    "Du analyserar och sammanställer transkriberad text från en ljudinspelning. Gör följande analys:";

// Option ids retired in an earlier version. Browsers still hold these, so a
// stored value is mapped rather than silently falling back to the default.
const LEGACY_SUMMARY_STYLE_IDS = { short: "enkel", extensive: "utforlig" };

let summaryOptions = [];              // [{id, label, description, default, prompt}]
let summaryPromptMaxLength = 20000;
let summaryOptionsLoaded = false;
let summaryPromptText = "";           // the summary instruction in use

// Standard texts for follow-up questions and speakers, and the fixed opening
// of the custom analysis. Null until /analysis_prompts has answered.
let analysisDefaults = null;
// What the user has written. Empty means the standard text; for the custom
// analysis it means that nothing has been written.
let questionsPromptText = "";
let speakersPromptText = "";
let customPromptText = "";
let customPromptName = "";

function readStored(key) {
    try {
        return localStorage.getItem(key) || "";
    } catch (err) {
        return "";
    }
}

function writeStored(key, value) {
    try {
        if (value) {
            localStorage.setItem(key, value);
        } else {
            localStorage.removeItem(key);
        }
    } catch (err) {
        console.warn("Kunde inte spara i webbläsaren:", err);
    }
}

function currentSummaryStyle() {
    return document.getElementById("summaryStyle").value || "";
}

function summaryOptionById(id) {
    return summaryOptions.find(o => o.id === id) || null;
}

function defaultSummaryPromptFor(id) {
    const option = summaryOptionById(id);
    return option ? option.prompt : "";
}

function summaryStyleLabel(id) {
    const option = summaryOptionById(id);
    return option ? option.label : id;
}

function isSummaryPromptEdited() {
    return summaryPromptText.trim() !== defaultSummaryPromptFor(currentSummaryStyle()).trim();
}

function matchesAnySummaryDefault(text) {
    const trimmed = (text || "").trim();
    return summaryOptions.some(o => o.prompt.trim() === trimmed);
}

function refreshSummaryStyleDescription() {
    // The description is carried by the tooltip on the select and on each
    // option; there is no separate visible line.
    const option = summaryOptionById(currentSummaryStyle());
    const select = document.getElementById("summaryStyle");
    const description = option ? option.description : "";
    if (description) {
        select.title = description;
    } else {
        select.removeAttribute("title");
    }
}

function showPromptState(id, edited) {
    // Nothing is shown while the standard text is in place - that is the
    // normal case. An edited instruction is called out, since it is the
    // state the user could otherwise forget they are in.
    const state = document.getElementById(id);
    if (!state) return;
    state.textContent = edited ? "Egen text används." : "";
    state.hidden = !edited;
}

function refreshSummaryPromptState() {
    if (!summaryOptionsLoaded) {
        const state = document.getElementById("summaryPromptState");
        state.textContent = "Standardtexterna kunde inte hämtas. Skriv en egen instruktion, annars används serverns standardtext.";
        state.hidden = false;
        return;
    }
    showPromptState("summaryPromptState", isSummaryPromptEdited());
}

function refreshAnalysisPromptStates() {
    showPromptState("questionsPromptState", questionsPromptText !== "");
    showPromptState("speakersPromptState", speakersPromptText !== "");
}

function applySummaryDefault(id) {
    summaryPromptText = defaultSummaryPromptFor(id);
    storeSummaryPrompt();
    refreshSummaryStyleDescription();
    refreshSummaryPromptState();
}

function storeSummaryPrompt() {
    try {
        localStorage.setItem(SUMMARY_PROMPT_STORAGE_KEY, summaryPromptText);
        localStorage.setItem(SUMMARY_STYLE_STORAGE_KEY, currentSummaryStyle());
    } catch (err) {
        console.warn("Kunde inte spara sammanfattningsinstruktionen lokalt:", err);
    }
}

function populateSummaryStyleSelect() {
    const select = document.getElementById("summaryStyle");
    select.innerHTML = "";
    summaryOptions.forEach(option => {
        const el = document.createElement("option");
        el.value = option.id;
        el.textContent = option.label;
        if (option.description) el.title = option.description;
        if (option.default) el.selected = true;
        select.appendChild(el);
    });
}

// An edited text equal to the standard text is no edit at all.
function editedOrEmpty(text, standard) {
    const trimmed = (text || "").trim();
    return trimmed === (standard || "").trim() ? "" : trimmed;
}

// --- What the editor can edit -------------------------------------------------
// One dialog serves every instruction. Each target says what to show, what
// its standard text is, and what to do on Klar and on Avbryt.

const editorTargets = {
    summary: {
        title: "Redigera promptinstruktioner",
        subtitle: () => `Utgår från: ${summaryStyleLabel(currentSummaryStyle())}`,
        prefix: () => "",
        text: () => summaryPromptText,
        standard: () => defaultSummaryPromptFor(currentSummaryStyle()),
        resetLabel: "Återgå till standardtexten",
        trigger: () => document.getElementById("openSummaryEditor"),
        apply: text => {
            summaryPromptText = text;
            storeSummaryPrompt();
            refreshSummaryPromptState();
        },
    },
    questions: {
        title: "Redigera instruktionen för följdfrågor",
        subtitle: () => "",
        prefix: () => "",
        text: () => questionsPromptText || (analysisDefaults ? analysisDefaults.follow_up_questions : ""),
        standard: () => (analysisDefaults ? analysisDefaults.follow_up_questions : ""),
        resetLabel: "Återgå till standardtexten",
        trigger: () => document.getElementById("openQuestionsEditor"),
        apply: text => {
            questionsPromptText = editedOrEmpty(text, editorTargets.questions.standard());
            writeStored(QUESTIONS_PROMPT_STORAGE_KEY, questionsPromptText);
            refreshAnalysisPromptStates();
        },
    },
    speakers: {
        title: "Redigera instruktionen för talaridentifiering",
        subtitle: () => "Beskriv inspelningen och vilka beteckningar talarna ska få. Formen på svaret, en replik per rad med talarens beteckning, läggs till automatiskt.",
        prefix: () => "",
        text: () => speakersPromptText || (analysisDefaults ? analysisDefaults.speaker_diarization : ""),
        standard: () => (analysisDefaults ? analysisDefaults.speaker_diarization : ""),
        resetLabel: "Återgå till standardtexten",
        trigger: () => document.getElementById("openSpeakersEditor"),
        apply: text => {
            speakersPromptText = editedOrEmpty(text, editorTargets.speakers.standard());
            writeStored(SPEAKERS_PROMPT_STORAGE_KEY, speakersPromptText);
            refreshAnalysisPromptStates();
        },
    },
    custom: {
        title: "Anpassad analys",
        subtitle: () => "Skriv vilken analys som ska göras. Den inledande meningen är fast och skickas alltid först.",
        prefix: () => (analysisDefaults && analysisDefaults.custom_analysis_preamble) || FALLBACK_CUSTOM_PREAMBLE,
        text: () => customPromptText,
        standard: () => "",
        resetLabel: "Rensa texten",
        trigger: () => document.getElementById("openCustomEditor"),
        // Applying text never changes the user's selection.
        apply: text => {
            customPromptText = (text || "").trim();
            writeStored(CUSTOM_PROMPT_STORAGE_KEY, customPromptText);
            customPromptName = matchingCustomPromptName(
                document.getElementById("savedPromptSelect").value
            );
            writeStored(CUSTOM_PROMPT_NAME_STORAGE_KEY, customPromptName);
            refreshCustomOptions();
        },
    },
};

// --- Saved instructions -------------------------------------------------------
// A user can save an edited text under a name and pick it again later. Each
// kind of instruction has its own list, kept in this browser only, so nothing
// is stored on the server. Picking a saved text only fills in the field; Klar
// applies it as usual.

const SAVED_PROMPTS_KEY_PREFIX = "jbg_saved_prompts_";

// Name of the saved text last picked, offered as the name when saving again.
// Kept apart from the menu, which goes back to its placeholder as soon as the
// field no longer holds that text.
let lastPickedSavedName = "";
const MAX_SAVED_PROMPTS = 20;
const MAX_SAVED_PROMPT_NAME = 60;
const SAVED_PROMPT_TYPES = {
    summary: "Sammanfattning",
    questions: "Följdfrågor",
    speakers: "Talarangivelser",
    custom: "Anpassad analys",
};
const PROMPT_EXPORT_FORMAT = "jbg-saved-prompts";
const PROMPT_EXPORT_VERSION = 1;
// Enough for all 80 instructions at the normal 20,000-character limit,
// including JSON escaping, but prevents arbitrarily large imports.
const MAX_PROMPT_IMPORT_BYTES = 12 * 1024 * 1024;
let promptEditorGeneration = 0;

function savedPromptsFor(key) {
    try {
        const list = JSON.parse(localStorage.getItem(SAVED_PROMPTS_KEY_PREFIX + key) || "[]");
        return Array.isArray(list)
            ? list.filter(e => e && typeof e.name === "string" && typeof e.text === "string")
            : [];
    } catch (err) {
        return [];
    }
}

function storeSavedPrompts(key, list) {
    try {
        if (list.length) {
            localStorage.setItem(SAVED_PROMPTS_KEY_PREFIX + key, JSON.stringify(list));
        } else {
            localStorage.removeItem(SAVED_PROMPTS_KEY_PREFIX + key);
        }
        return true;
    } catch (err) {
        console.warn("Kunde inte spara instruktionen lokalt:", err);
        return false;
    }
}

function refreshSavedPrompts(selectedName = "") {
    const key = activeEditorKey;
    const area = document.getElementById("promptEditorSaved");
    const select = document.getElementById("savedPromptSelect");
    const list = key ? savedPromptsFor(key) : [];

    area.hidden = list.length === 0;
    const placeholder = document.createElement("option");
    placeholder.value = "";
    placeholder.textContent = `Sparade instruktioner (${list.length})`;
    select.replaceChildren(placeholder, ...list.map(entry => {
        const option = document.createElement("option");
        option.value = entry.name;
        option.textContent = entry.name;
        return option;
    }));
    select.value = list.some(e => e.name === selectedName) ? selectedName : "";
    document.getElementById("deleteSavedPrompt").hidden = select.value === "";
    refreshPromptTransferControls();
}

function saveCurrentPromptAs() {
    const key = activeEditorKey;
    const target = activeEditorTarget;
    if (!key || !target) return;
    const text = document.getElementById("promptEditorText").value.trim();

    if (!text || text === target.standard().trim()) {
        alert("Det finns ingen egen text att spara. Skriv eller ändra texten först.");
        return;
    }

    const answer = prompt("Ge instruktionen ett namn:", lastPickedSavedName);
    const name = (answer || "").trim().slice(0, MAX_SAVED_PROMPT_NAME);
    if (!name) return;

    const list = savedPromptsFor(key);
    const existing = list.find(e => e.name === name);
    if (existing) {
        if (!confirm(`Det finns redan en sparad instruktion som heter ”${name}”. Vill du ersätta den?`)) return;
        existing.text = text;
    } else {
        if (list.length >= MAX_SAVED_PROMPTS) {
            alert(`Du kan spara högst ${MAX_SAVED_PROMPTS} instruktioner av det här slaget. Ta bort någon först.`);
            return;
        }
        list.push({ name, text });
        list.sort((a, b) => a.name.localeCompare(b.name, "sv"));
    }
    if (storeSavedPrompts(key, list)) {
        lastPickedSavedName = name;
        refreshSavedPrompts(name);
    }
}

// The menu shows a name only while the field holds exactly that saved text.
// Once the text is reset, cleared or edited, the menu goes back to its
// placeholder, so the same name can be picked again in one step - picking
// the option already shown would not fire a change.
function releaseSavedPromptSelection() {
    const select = document.getElementById("savedPromptSelect");
    if (!select.value || !activeEditorKey) return;
    const entry = savedPromptsFor(activeEditorKey).find(e => e.name === select.value);
    const text = document.getElementById("promptEditorText").value;
    if (!entry || entry.text !== text) {
        select.value = "";
        document.getElementById("deleteSavedPrompt").hidden = true;
    }
}

function loadSelectedSavedPrompt() {
    const name = document.getElementById("savedPromptSelect").value;
    document.getElementById("deleteSavedPrompt").hidden = name === "";
    if (!name) return;
    const entry = savedPromptsFor(activeEditorKey).find(e => e.name === name);
    if (!entry) return;
    const textarea = document.getElementById("promptEditorText");
    textarea.value = entry.text;
    lastPickedSavedName = entry.name;
    refreshEditorReset();
    textarea.focus();
}

function deleteSelectedSavedPrompt() {
    const name = document.getElementById("savedPromptSelect").value;
    if (!name || !confirm(`Ta bort den sparade instruktionen ”${name}”? Texten i fältet ändras inte.`)) return;
    storeSavedPrompts(activeEditorKey, savedPromptsFor(activeEditorKey).filter(e => e.name !== name));
    refreshSavedPrompts();
}

// --- Transfer saved instructions -------------------------------------------
// This file format deliberately contains only named prompts, not active
// editor text, API keys, app settings or other localStorage entries.
function savedPromptExportData() {
    const prompts = {};
    for (const key of Object.keys(SAVED_PROMPT_TYPES)) {
        prompts[key] = savedPromptsFor(key).map(entry => ({ name: entry.name, text: entry.text }));
    }
    return { format: PROMPT_EXPORT_FORMAT, version: PROMPT_EXPORT_VERSION, prompts };
}

function refreshPromptTransferControls() {
    document.getElementById("exportSavedPrompts").disabled =
        !Object.keys(SAVED_PROMPT_TYPES).some(key => savedPromptsFor(key).length);
}

function setPromptTransferStatus(kind, message = "") {
    const status = document.getElementById("promptTransferStatus");
    status.textContent = message;
    status.hidden = !message;
    status.setAttribute("data-kind", kind);
}

function exportSavedPrompts() {
    const data = savedPromptExportData();
    const count = Object.values(data.prompts).reduce((sum, list) => sum + list.length, 0);
    if (!count) return;
    try {
        const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = "transkriberingshjalpen-promptinstruktioner.json";
        link.style.display = "none";
        document.body.appendChild(link);
        try {
            link.click();
            setPromptTransferStatus("success", `Exporten av ${count} sparade instruktioner har startats.`);
        } finally {
            link.remove();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        }
    } catch (err) {
        setPromptTransferStatus("error", "Kunde inte exportera instruktionerna.");
    }
}

function parsePromptImport(text) {
    let data;
    try {
        data = JSON.parse(text);
    } catch (err) {
        throw new Error("Filen innehåller inte giltig JSON.");
    }
    if (!data || data.format !== PROMPT_EXPORT_FORMAT || data.version !== PROMPT_EXPORT_VERSION
        || !data.prompts || typeof data.prompts !== "object" || Array.isArray(data.prompts)) {
        throw new Error("Filen har inte ett format eller en version som stöds.");
    }
    const imported = {};
    for (const [key, entries] of Object.entries(data.prompts)) {
        if (!Object.prototype.hasOwnProperty.call(SAVED_PROMPT_TYPES, key)) {
            throw new Error("Filen innehåller en okänd instruktionstyp.");
        }
        if (!Array.isArray(entries) || entries.length > MAX_SAVED_PROMPTS) {
            throw new Error(`Ogiltig lista eller fler än ${MAX_SAVED_PROMPTS} instruktioner för ${SAVED_PROMPT_TYPES[key]}.`);
        }
        const names = new Set();
        imported[key] = entries.map(entry => {
            if (!entry || typeof entry.name !== "string" || typeof entry.text !== "string") {
                throw new Error("En instruktion saknar giltigt namn eller text.");
            }
            const name = entry.name.trim();
            const text = entry.text.trim();
            if (!name || name.length > MAX_SAVED_PROMPT_NAME || !text || text.length > summaryPromptMaxLength) {
                throw new Error(`Ett namn eller en instruktion är tom eller överskrider tillåten längd (${MAX_SAVED_PROMPT_NAME}/${summaryPromptMaxLength} tecken).`);
            }
            if (names.has(name)) throw new Error("Filen innehåller flera instruktioner med samma namn inom en typ.");
            names.add(name);
            return { name, text };
        });
    }
    return imported;
}

function mergePromptImport(imported) {
    // Read all lists and check capacity before writing anything.
    const lists = {};
    const conflicts = [];
    for (const [key, entries] of Object.entries(imported)) {
        const existing = savedPromptsFor(key);
        if (new Set([...existing, ...entries].map(entry => entry.name)).size > MAX_SAVED_PROMPTS) {
            throw new Error(`Importen skulle ge fler än ${MAX_SAVED_PROMPTS} instruktioner för ${SAVED_PROMPT_TYPES[key]}. Ta bort någon först.`);
        }
        lists[key] = existing.map(entry => ({ name: entry.name, text: entry.text }));
        for (const entry of entries) {
            if (existing.some(old => old.name === entry.name && old.text !== entry.text)) {
                conflicts.push(`${SAVED_PROMPT_TYPES[key]}: ${entry.name}`);
            }
        }
    }
    const replace = conflicts.length > 0 && confirm(
        `${conflicts.length} sparade instruktioner har samma namn men annan text:\n\n`
        + conflicts.slice(0, 8).join("\n")
        + (conflicts.length > 8 ? `\n… och ${conflicts.length - 8} till` : "")
        + "\n\nOK ersätter dem; Avbryt behåller befintliga. Nya namn importeras i båda fallen."
    );

    let added = 0, replaced = 0, skipped = 0;
    for (const [key, entries] of Object.entries(imported)) {
        const list = lists[key];
        let newCount = 0, replacedCount = 0;
        for (const entry of entries) {
            const old = list.find(item => item.name === entry.name);
            if (!old) {
                list.push(entry);
                newCount++;
            } else if (old.text !== entry.text && replace) {
                old.text = entry.text;
                replacedCount++;
            } else {
                skipped++;
            }
        }
        if (newCount || replacedCount) {
            list.sort((a, b) => a.name.localeCompare(b.name, "sv"));
            if (!storeSavedPrompts(key, list)) {
                throw new Error(`Kunde inte spara alla instruktioner i webbläsaren. ${added} nya och ${replaced} ersatta sparades före felet.`);
            }
            added += newCount;
            replaced += replacedCount;
        }
    }
    return { added, replaced, skipped };
}

async function importSavedPromptsFile() {
    const input = document.getElementById("importSavedPromptsFile");
    const file = input.files?.[0];
    input.value = ""; // Permit selecting the same file again.
    if (!file || !activeEditorKey) return;
    const generation = promptEditorGeneration;
    const button = document.getElementById("importSavedPrompts");
    button.disabled = true;
    setPromptTransferStatus("info", "Läser instruktioner…");

    try {
        if (file.size > MAX_PROMPT_IMPORT_BYTES) throw new Error("Importfilen är för stor (max 12 MB).");
        let text;
        try {
            text = await file.text();
        } catch (err) {
            throw new Error("Kunde inte läsa importfilen.");
        }
        // Do not write anything if the editor was closed while reading.
        if (generation !== promptEditorGeneration) return;
        const result = mergePromptImport(parsePromptImport(text));
        setPromptTransferStatus("success", `Import klar: ${result.added} nya, ${result.replaced} ersatta, ${result.skipped} oförändrade.`);
    } catch (err) {
        if (generation !== promptEditorGeneration) return;
        setPromptTransferStatus("error", err.message || "Importen misslyckades.");
    } finally {
        if (generation === promptEditorGeneration) {
            // Refresh the menu, but never replace the text in the editor or
            // automatically apply an imported instruction.
            const name = document.getElementById("savedPromptSelect").value;
            refreshSavedPrompts(name);
            releaseSavedPromptSelection();
            refreshCustomOptions();
            button.disabled = false;
        }
    }
}

// --- Floating editor ---------------------------------------------------------
// The instruction is edited in a <dialog> so that showing it never changes the
// height of the page. Native showModal() is used for the focus trap, the
// backdrop and Esc; only its default centring is overridden, because that
// centres on the iframe's own viewport rather than what the user can see.

let activeEditorTarget = null;      // the entry of editorTargets being edited
let activeEditorKey = null;         // its key: summary, questions, speakers, custom
let latestParentPageInfo = null;    // from iframe-resizer, when embedded

function trackParentPageInfo() {
    // getPageInfo reports the parent's scroll position and viewport, so the
    // editor can open where the user is actually looking. Absent or silent
    // when not embedded, in which case the trigger anchor is used alone.
    try {
        if (window.parentIFrame && typeof window.parentIFrame.getPageInfo === "function") {
            window.parentIFrame.getPageInfo(info => { latestParentPageInfo = info; });
        }
    } catch (err) {
        console.warn("Kunde inte läsa förälderns sidinformation:", err);
    }
}

function positionPromptEditor(trigger) {
    // Called after the dialog is shown, so its real height can be measured.
    const dialog = document.getElementById("promptEditor");
    const dialogHeight = dialog.offsetHeight || 460;
    const info = latestParentPageInfo;

    // Fallback: anchor above the control the user just clicked. It is on
    // screen by definition, so this is safe when nothing else is known.
    let top = trigger.getBoundingClientRect().top + window.scrollY - 120;

    if (info && typeof info.scrollTop === "number" && typeof info.offsetTop === "number") {
        // Embedded, and the parent has reported its scroll position: centre on
        // the part of the iframe the user can actually see.
        const visibleTop = info.scrollTop - info.offsetTop;
        const visibleHeight = info.clientHeight || info.windowHeight || 0;
        if (visibleHeight > 0) {
            top = visibleTop + (visibleHeight - dialogHeight) / 2;
        }
    } else if (!window.parentIFrame) {
        // Standalone: innerHeight is the real window, so centre on it.
        top = window.scrollY + (window.innerHeight - dialogHeight) / 2;
    }

    dialog.style.top = `${Math.round(Math.max(8, top))}px`;
}

function refreshEditorReset() {
    const target = activeEditorTarget;
    const reset = document.getElementById("resetPromptEditor");
    if (!target) return;
    const textarea = document.getElementById("promptEditorText");
    reset.textContent = target.resetLabel;
    reset.hidden = textarea.value.trim() === target.standard().trim();
}

function openPromptEditor(key) {
    const target = editorTargets[key];
    const dialog = document.getElementById("promptEditor");
    const textarea = document.getElementById("promptEditorText");

    promptEditorGeneration++;
    document.getElementById("importSavedPrompts").disabled = false;
    setPromptTransferStatus("success");
    activeEditorTarget = target;
    activeEditorKey = key;
    lastPickedSavedName = "";
    document.getElementById("promptEditorTitle").textContent = target.title;

    const subtitle = document.getElementById("promptEditorSubtitle");
    subtitle.textContent = target.subtitle();
    subtitle.hidden = subtitle.textContent === "";

    const prefix = document.getElementById("promptEditorPrefix");
    prefix.textContent = target.prefix();
    prefix.hidden = prefix.textContent === "";

    textarea.maxLength = summaryPromptMaxLength;
    textarea.value = target.text();
    refreshEditorReset();
    const selectedName = key === "custom" ? matchingCustomPromptName(customPromptName) : "";
    lastPickedSavedName = selectedName;
    refreshSavedPrompts(selectedName);

    if (typeof dialog.showModal === "function") {
        dialog.showModal();
    } else {
        dialog.setAttribute("open", "");   // very old browsers: no modality
    }
    positionPromptEditor(target.trigger());
    textarea.focus();
    textarea.setSelectionRange(0, 0);
    textarea.scrollTop = 0;
}

function closePromptEditor(apply) {
    const dialog = document.getElementById("promptEditor");
    const textarea = document.getElementById("promptEditorText");
    const target = activeEditorTarget;
    promptEditorGeneration++;
    activeEditorTarget = null;
    activeEditorKey = null;

    // Cancel (including Esc and the backdrop) leaves the applied text and
    // selection untouched. Named saves/deletions can still change its label.
    if (target && apply) target.apply(textarea.value);
    if (target === editorTargets.custom) refreshCustomOptions();

    if (dialog.open && typeof dialog.close === "function") {
        dialog.close();
    } else {
        dialog.removeAttribute("open");
    }
}

function setUpPromptEditorDialog() {
    const dialog = document.getElementById("promptEditor");
    const textarea = document.getElementById("promptEditorText");

    document.getElementById("openSummaryEditor")
        .addEventListener("click", () => openPromptEditor("summary"));
    document.getElementById("openQuestionsEditor")
        .addEventListener("click", () => openPromptEditor("questions"));
    document.getElementById("openSpeakersEditor")
        .addEventListener("click", () => openPromptEditor("speakers"));
    document.getElementById("openCustomEditor")
        .addEventListener("click", () => openPromptEditor("custom"));
    document.getElementById("applyPromptEditor")
        .addEventListener("click", () => closePromptEditor(true));
    document.getElementById("cancelPromptEditor")
        .addEventListener("click", () => closePromptEditor(false));

    document.getElementById("savePromptAs").addEventListener("click", saveCurrentPromptAs);
    document.getElementById("savedPromptSelect").addEventListener("change", loadSelectedSavedPrompt);
    document.getElementById("deleteSavedPrompt").addEventListener("click", deleteSelectedSavedPrompt);
    document.getElementById("exportSavedPrompts").addEventListener("click", exportSavedPrompts);
    document.getElementById("importSavedPrompts").addEventListener("click", () => {
        document.getElementById("importSavedPromptsFile").click();
    });
    document.getElementById("importSavedPromptsFile").addEventListener("change", importSavedPromptsFile);

    document.getElementById("resetPromptEditor").addEventListener("click", () => {
        if (!activeEditorTarget) return;
        textarea.value = activeEditorTarget.standard();
        refreshEditorReset();
        releaseSavedPromptSelection();
        textarea.focus();
    });

    textarea.addEventListener("input", () => {
        if (textarea.value.length > summaryPromptMaxLength) {
            textarea.value = textarea.value.slice(0, summaryPromptMaxLength);
        }
        refreshEditorReset();
        releaseSavedPromptSelection();
    });

    // Esc means the same here as everywhere else: discard and close.
    dialog.addEventListener("cancel", event => {
        event.preventDefault();
        closePromptEditor(false);
    });

    // Clicking the backdrop is treated as Avbryt.
    dialog.addEventListener("click", event => {
        if (event.target === dialog) closePromptEditor(false);
    });

    trackParentPageInfo();
}

function setUpAnalysisPrompts() {
    customPromptText = readStored(CUSTOM_PROMPT_STORAGE_KEY).trim();
    customPromptName = readStored(CUSTOM_PROMPT_NAME_STORAGE_KEY);
    refreshCustomOptions();

    fetch("/analysis_prompts")
        .then(res => res.json())
        .then(data => {
            analysisDefaults = data;
            if (data.max_length) summaryPromptMaxLength = data.max_length;
            // A stored text equal to the standard text is not an edit.
            questionsPromptText = editedOrEmpty(readStored(QUESTIONS_PROMPT_STORAGE_KEY), data.follow_up_questions);
            speakersPromptText = editedOrEmpty(readStored(SPEAKERS_PROMPT_STORAGE_KEY), data.speaker_diarization);
            refreshAnalysisPromptStates();
        })
        .catch(err => {
            console.warn("Kunde inte hämta standardtexter för analyserna:", err);
            questionsPromptText = readStored(QUESTIONS_PROMPT_STORAGE_KEY).trim();
            speakersPromptText = readStored(SPEAKERS_PROMPT_STORAGE_KEY).trim();
            refreshAnalysisPromptStates();
        });
}

function setUpSummaryPromptEditor() {
    const select = document.getElementById("summaryStyle");

    setUpPromptEditorDialog();
    setUpAnalysisPrompts();

    // Remembered so the selection can be restored if the user cancels.
    let previousStyle = null;

    select.addEventListener("focus", () => { previousStyle = select.value; });

    select.addEventListener("change", () => {
        const newStyle = select.value;
        const edited = !matchesAnySummaryDefault(summaryPromptText) && summaryPromptText.trim() !== "";

        if (edited) {
            const proceed = confirm(
                `Din egen text ersätts av standardtexten för ${summaryStyleLabel(newStyle)}. Vill du fortsätta?`
            );
            if (!proceed) {
                if (previousStyle !== null) select.value = previousStyle;
                refreshSummaryStyleDescription();
                refreshSummaryPromptState();
                return;
            }
        }

        previousStyle = newStyle;
        applySummaryDefault(newStyle);
    });

    fetch("/summary_prompts")
        .then(res => res.json())
        .then(data => {
            summaryOptions = Array.isArray(data.options) ? data.options : [];
            summaryPromptMaxLength = data.max_length || summaryPromptMaxLength;
            summaryOptionsLoaded = summaryOptions.length > 0;

            if (!summaryOptionsLoaded) {
                refreshSummaryPromptState();
                return;
            }

            populateSummaryStyleSelect();

            let savedStyle = localStorage.getItem(SUMMARY_STYLE_STORAGE_KEY);
            if (savedStyle && LEGACY_SUMMARY_STYLE_IDS[savedStyle]) {
                savedStyle = LEGACY_SUMMARY_STYLE_IDS[savedStyle];
            }
            if (savedStyle && summaryOptionById(savedStyle)) {
                select.value = savedStyle;
            }
            previousStyle = select.value;

            // A stored text that matches one of the defaults is not a custom
            // instruction; it is just the default the user last looked at.
            const savedPrompt = localStorage.getItem(SUMMARY_PROMPT_STORAGE_KEY);
            const hasCustomText =
                savedPrompt !== null &&
                savedPrompt.trim() !== "" &&
                !matchesAnySummaryDefault(savedPrompt);

            summaryPromptText = hasCustomText ? savedPrompt : defaultSummaryPromptFor(select.value);

            refreshSummaryStyleDescription();
            refreshSummaryPromptState();
        })
        .catch(err => {
            console.warn("Kunde inte hämta standardtexter för sammanfattning:", err);
            summaryOptionsLoaded = false;
            refreshSummaryPromptState();
        });
}

// Version, commit och miljö under rubriken, t.ex. "Version 1.1.0 · a1b2c3d (dev)".
// Commit länkar till GitHub när adressen är känd. Texten sätts som ren text.
function showVersion(version) {
  const line = document.getElementById("versionDisplay");
  if (!line || !version || !version.version) return;
  line.textContent = `Version ${version.version}`;
  if (version.commit_short) {
    line.append(" · ");
    if (version.commit_url) {
      const link = document.createElement("a");
      link.href = version.commit_url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = version.commit_short;
      link.title = `Commit ${version.commit}${version.branch ? " på grenen " + version.branch : ""}`;
      line.append(link);
    } else {
      line.append(version.commit_short);
    }
  }
  line.append(` (${version.environment})`);
  line.hidden = false;
}

// The model menu comes from policy/model_prices.json through /config, so a
// model can only be offered if it has a price. The menu shows the model names
// only; the prices are used by the server for the cost in the document.
const MODEL_STORAGE_KEY = "jbg_model";
const ACCURACY_STORAGE_KEY = "jbg_transcription_accuracy";
const FAST_ENGINE_STORAGE_KEY = "jbg_fast_engine";
const TRANSCRIPTION_FORMAT_STORAGE_KEY = "jbg_transcription_format";

function fillModelMenu(models, defaultModel) {
  const select = document.getElementById("modelSelect");
  if (!select || !Array.isArray(models) || !models.length) return;
  const savedModel = readStored(MODEL_STORAGE_KEY);
  // Never restore a model that the server no longer offers.
  const selectedModel = models.includes(savedModel) ? savedModel
    : models.includes(defaultModel) ? defaultModel : models[0];
  select.replaceChildren(...models.map(name => {
    const option = document.createElement("option");
    option.value = name;
    option.textContent = name;
    option.selected = name === selectedModel;
    return option;
  }));
}

fetch("/config")
  .then(res => res.json())
  .then(data => {
    document.title = data.title;
    document.getElementById("app-title").innerText = data.title;
    showVersion(data.version);
    if (Array.isArray(data.audio_extensions) && data.audio_extensions.length) {
      supportedAudioExtensions = data.audio_extensions;
      document.getElementById("audioFile").accept = supportedAudioExtensions.join(",");
    }
    if (data.max_upload_mb > 0) {
      maxUploadMb = data.max_upload_mb;
    }
    refreshFileInfo();
    fillModelMenu(data.models, data.default_model);
    const checkbox = document.getElementById('enableEncryption');
    if (data.encryption_is_optional === "1") {
      checkbox.disabled = false;
    } else {
      checkbox.checked = true;
      checkbox.disabled = true;
    }
  });

// Opening an editor/settings panel is independent of selecting the analysis.
let expandedAnalysis = "";
const analysisSections = [
    { key: "summary", selection: "optSummary", panel: "summaryOptions", toggle: "toggleSummaryOptions", editor: "openSummaryEditor" },
    { key: "questions", selection: "optQuestions", panel: "questionsOptions", toggle: "toggleQuestionsOptions", editor: "openQuestionsEditor" },
    { key: "custom", selection: "optCustom", panel: "customOptions", toggle: "toggleCustomOptions", editor: "openCustomEditor" },
    { key: "speakers", selection: "formatSpeakers", panel: "speakersOptions", toggle: "toggleSpeakersOptions", editor: "openSpeakersEditor" },
];

function refreshAnalysisOptions() {
    if (!analysisSections.some(section => {
        const selection = document.getElementById(section.selection);
        return section.key === expandedAnalysis && selection.checked && !selection.disabled;
    })) expandedAnalysis = "";

    analysisSections.forEach(section => {
        const selection = document.getElementById(section.selection);
        const available = selection.checked && !selection.disabled;
        const open = available && expandedAnalysis === section.key;
        const toggle = document.getElementById(section.toggle);
        const panel = document.getElementById(section.panel);
        panel.hidden = !open;
        // A closing panel remains briefly visible for its CSS transition,
        // but must stop accepting focus and interaction immediately.
        panel.inert = !open;
        document.getElementById(section.editor).disabled = !open;
        // The name remains visible even with no key or during processing.
        // Toggling the name must never rewrite the custom prompt label.
        toggle.disabled = selection.disabled;
        toggle.setAttribute("aria-expanded", String(open));
        if (section.key === "summary") document.getElementById("summaryStyle").disabled = !open;
    });
}

function setUpAnalysisSections() {
    analysisSections.forEach(section => {
        const selection = document.getElementById(section.selection);
        const toggle = document.getElementById(section.toggle);
        // Selecting another analysis opens its options, but does not uncheck
        // or reset the analysis that was open before it.
        selection.addEventListener("change", () => {
            if (selection.checked) expandedAnalysis = section.key;
            else if (expandedAnalysis === section.key) expandedAnalysis = "";
            refreshCustomOptions();
        });
        toggle.addEventListener("click", () => {
            if (selection.disabled) return;
            // Clicking an unselected name still selects it as a label did.
            // Clicking a selected name only expands/collapses its settings.
            if (!selection.checked) {
                selection.click();
                return;
            }
            expandedAnalysis = expandedAnalysis === section.key ? "" : section.key;
            refreshAnalysisOptions();
        });
    });
    // Selecting a different format unchecks the speaker radio natively.
    document.querySelectorAll('input[name="transcriptionFormat"]').forEach(radio => {
        if (radio.id !== "formatSpeakers") radio.addEventListener("change", () => {
            refreshAnalysisOptions();
            refreshUploadAvailability();
        });
    });
}

// Only advertise a saved name when its text still matches the applied
// instruction. Prefer the actual chosen name; old stored texts have no name.
function matchingCustomPromptName(preferred = "") {
    if (!customPromptText) return "";
    const matches = savedPromptsFor("custom").filter(entry => entry.text === customPromptText);
    return matches.find(entry => entry.name === preferred)?.name || matches[0]?.name || "";
}

function refreshCustomOptions() {
    const checkbox = document.getElementById("optCustom");
    const name = matchingCustomPromptName(customPromptName);
    const characters = Array.from(name);
    const shortName = characters.length > 30 ? characters.slice(0, 29).join("") + "…" : name;
    const label = document.getElementById("customAnalysisLabel");
    label.textContent = "Anpassad: " + (shortName || (customPromptText ? "Egen instruktion" : "Ingen instruktion vald"));
    label.title = name;

    // An empty selection is allowed for editing, but not for submission.
    const missing = checkbox.checked && !customPromptText;
    document.getElementById("customPromptWarning").hidden = !missing;
    refreshAnalysisOptions();
    refreshUploadAvailability();
}

// A non-empty key enables model-dependent choices; it is not a validation
// of the key with OpenAI. With no key, discard only selections, not prompts.
function setUpApiKeyOptions() {
    const apiKeyInput = document.getElementById("apiKey");
    const summaryCheckbox = document.getElementById("optSummary");
    const questionsCheckbox = document.getElementById("optQuestions");
    const customCheckbox = document.getElementById("optCustom");
    const checkboxes = [summaryCheckbox, questionsCheckbox, customCheckbox];
    const modelFormatRadios = ["marked", "speakers"].map(
        value => document.querySelector(`input[name="transcriptionFormat"][value="${value}"]`)
    );
    const rawFormatRadio = document.querySelector('input[name="transcriptionFormat"][value="raw"]');

    const refresh = () => {
        const hasKey = apiKeyInput.value.trim().length > 0;
        document.getElementById("apiKeyHint").hidden = hasKey;
        document.getElementById("modelSelect").disabled = !hasKey;
        checkboxes.forEach(box => {
            box.disabled = !hasKey;
            if (!hasKey) box.checked = false;
        });
        modelFormatRadios.forEach(radio => {
            radio.disabled = !hasKey;
            if (!hasKey && radio.checked) rawFormatRadio.checked = true;
        });

        refreshCustomOptions();
    };

    apiKeyInput.addEventListener("input", refresh);
    apiKeyInput.addEventListener("change", refresh);
    setUpAnalysisSections();
    refresh();
}

// Restore only ordinary preferences. No encryption or analysis checkbox
// is persisted here. The API key gating runs first, so a saved format
// requiring a key cannot be selected when that key is absent.
function setUpUserPreferences() {
    const accuracySelect = document.getElementById("accuracySelect");
    const savedAccuracy = readStored(ACCURACY_STORAGE_KEY);
    if (Array.from(accuracySelect.options).some(option => option.value === savedAccuracy)) {
        accuracySelect.value = savedAccuracy;
    }
    accuracySelect.addEventListener("change", () => {
        writeStored(ACCURACY_STORAGE_KEY, accuracySelect.value);
    });

    const fastEngine = document.getElementById("fastEngine");
    const savedEngine = readStored(FAST_ENGINE_STORAGE_KEY);
    if (savedEngine === "true" || savedEngine === "false") {
        fastEngine.checked = savedEngine === "true";
    }
    fastEngine.addEventListener("change", () => {
        writeStored(FAST_ENGINE_STORAGE_KEY, String(fastEngine.checked));
    });

    const modelSelect = document.getElementById("modelSelect");
    modelSelect.addEventListener("change", () => {
        if (modelSelect.value) writeStored(MODEL_STORAGE_KEY, modelSelect.value);
    });

    const formats = Array.from(document.querySelectorAll('input[name="transcriptionFormat"]'));
    const savedFormat = readStored(TRANSCRIPTION_FORMAT_STORAGE_KEY);
    const availableFormat = formats.find(radio => radio.value === savedFormat && !radio.disabled);
    if (availableFormat) availableFormat.checked = true;
    // Do not open the speaker settings or run a change handler during restore.
    // If a key is missing, keep raw text for marked/speaker presentations.
    // Omission remains selectable, but cannot upload without an analysis.
    refreshAnalysisOptions();
    refreshUploadAvailability();

    formats.forEach(radio => radio.addEventListener("change", () => {
        if (radio.checked && !radio.disabled) writeStored(TRANSCRIPTION_FORMAT_STORAGE_KEY, radio.value);
    }));
}

document.addEventListener("DOMContentLoaded", () => {
    const savedKey = readStored("openai_api_key");
    if (savedKey) {
        document.getElementById("apiKey").value = savedKey;
    }

    setUpApiKeyOptions();
    setUpUserPreferences();
    document.getElementById("audioFile").addEventListener("change", () => refreshFileInfo());
    refreshFileInfo();

    setUpSummaryPromptEditor();

    // Show currently logged-in Azure AD user (if available)
    fetch("/me")
    .then(res => res.json())
    .then(data => {
        const userLabel = document.getElementById("userDisplay");
        if (data.user && userLabel) {
            userLabel.textContent = `Inloggad som: ${data.user}`;
        }
    })
    .catch(err => {
        console.warn("Kunde inte hämta användarinformation:", err);
    });
});

// The timer covers preparation, upload, transcription, analysis and download.
// Keep live status outside the busy fieldsets so assistive technology can read it.
let processingTimer = null;
let processingActive = false;

// Only a completed job can be downloaded again. The id, filename and existing
// encryption key stay in this page's memory, never in localStorage. The key
// is sent to the server only in POST form data, as before.
let completedResult = null;

// File selection and upload use the same local checks. The server still
// checks the upload; an approved extension does not prove valid audio.
function formatFileNumber(number) {
    return number.toLocaleString("sv-SE", { maximumFractionDigits: 1 });
}

function formatAudioSize(bytes) {
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${formatFileNumber(bytes / 1024)} kB`;
    return `${formatFileNumber(bytes / (1024 * 1024))} MB`;
}

function validateAudioFile(file) {
    if (!file) return "Välj en ljudfil.";
    // MIME types reported by browsers vary, so check the extension instead.
    const dot = file.name.lastIndexOf(".");
    const extension = dot >= 0 ? file.name.slice(dot).toLowerCase() : "";
    if (!supportedAudioExtensions.includes(extension)) return "Filformatet stöds inte.";
    if (file.size === 0) return "Ljudfilen är tom.";
    if (file.size > maxUploadMb * 1024 * 1024) return "Filen är större än den maximalt tillåtna filstorleken.";
    return "";
}

function missingAnalysisForOmittedTranscription() {
    return document.querySelector('input[name="transcriptionFormat"]:checked')?.value === "omit"
        && !["optSummary", "optQuestions", "optCustom"].some(id => document.getElementById(id).checked);
}

function refreshUploadAvailability() {
    const input = document.getElementById("audioFile");
    const file = input.files?.[0];
    const missingCustomPrompt = document.getElementById("optCustom").checked && !customPromptText.trim();
    const missingAnalysis = missingAnalysisForOmittedTranscription();
    document.getElementById("omittedTranscriptionWarning").hidden = !missingAnalysis;
    // The disabled file input also records the existing one-job-per-page lock.
    document.getElementById("button").disabled =
        input.disabled || missingCustomPrompt || missingAnalysis || Boolean(file && validateAudioFile(file));
}

function refreshFileInfo(showMissing = false) {
    const input = document.getElementById("audioFile");
    const file = input.files?.[0];
    const allowed = supportedAudioExtensions.map(ext => ext.slice(1)).join(", ");
    document.getElementById("fileRequirements").textContent =
        `Tillåtna format: ${allowed}. Maximal filstorlek: ${formatFileNumber(maxUploadMb)} MB.`;
    input.title = `Ladda upp en ljudfil: ${allowed}`;

    const feedback = document.getElementById("fileFeedback");
    const error = file || showMissing ? validateAudioFile(file) : "";
    const filename = document.getElementById("fileNameDisplay");
    filename.textContent = file ? file.name : "Ingen fil vald";
    filename.title = file ? file.name : "";
    const size = document.getElementById("fileSizeDisplay");
    size.textContent = file ? `(${formatAudioSize(file.size)})` : "";
    size.hidden = !file;
    feedback.textContent = error;
    feedback.hidden = !feedback.textContent;
    feedback.setAttribute("data-kind", error ? "error" : "info");
    if (error) input.setAttribute("aria-invalid", "true");
    else input.removeAttribute("aria-invalid");

    refreshUploadAvailability();
}

function setStatus(kind, message = "") {
    const status = document.getElementById("status");
    status.textContent = message;
    status.hidden = !message;
    status.setAttribute("data-kind", kind);
}

function updateProcessingStatus(message) {
    const detail = document.getElementById("processingDetail");
    if (detail.textContent !== message) detail.textContent = message;
}

function startProcessing() {
    processingActive = true;
    const started = performance.now();
    const accuracy = document.getElementById("accuracySelect");
    const label = accuracy.selectedOptions[0]?.textContent || accuracy.value;
    document.getElementById("processingAccuracy").textContent =
        `Vald noggrannhet: ${label}`;
    completedResult = null;
    document.getElementById("retryDownload").hidden = true;
    setStatus("info");
    document.getElementById("spinner-container").hidden = false;
    document.querySelectorAll("#wrapper fieldset").forEach(panel => {
        panel.inert = true;
        panel.setAttribute("aria-busy", "true");
    });
    updateProcessingStatus("Förbereder ljudfilen…");
    function tick() {
        const seconds = Math.floor((performance.now() - started) / 1000);
        document.getElementById("processingElapsed").textContent =
            `${String(Math.floor(seconds / 60)).padStart(2, "0")}:${String(seconds % 60).padStart(2, "0")}`;
    }
    tick();
    processingTimer = setInterval(tick, 1000);
}

function stopProcessing() {
    if (processingTimer !== null) clearInterval(processingTimer);
    processingTimer = null;
    processingActive = false;
    document.getElementById("spinner-container").hidden = true;
    // Replace the upload button only once a job is known to be complete.
    document.getElementById("button").hidden = completedResult !== null;
    document.getElementById("retryDownload").hidden = completedResult === null;
    document.querySelectorAll("#wrapper fieldset").forEach(panel => {
        panel.inert = false;
        panel.removeAttribute("aria-busy");
    });
}

// A known preflight rejection means the server did not start a job.
const openAIPreflightMessages = {
    openai_key_missing: "Ange en OpenAI API-nyckel för den valda analysen.",
    openai_key_rejected: "OpenAI godkände inte API-nyckeln. Kontrollera nyckeln.",
    openai_model_unavailable: "OpenAI gav inte åtkomst till vald modell eller modellinformationen. Kontrollera nyckelns behörighet eller välj en annan modell.",
    openai_quota: "OpenAI-kontots tillgängliga kvot är förbrukad. Kontrollera kontots fakturering och budget.",
    openai_rate_limit: "OpenAI begränsar antalet anrop just nu. Försök igen om en stund.",
    openai_connection: "Kunde inte nå OpenAI i tid. Försök igen om en stund.",
    openai_unavailable: "OpenAI är tillfälligt otillgängligt. Försök igen om en stund.",
    openai_check_failed: "Kunde inte kontrollera API-nyckeln och modellen. Kontrollera inställningarna och försök igen.",
};

async function readOpenAIPreflightMessage(response) {
    if (![400, 429, 503].includes(response.status)) return "";
    try {
        const code = (await response.json())?.detail?.code;
        // Never display arbitrary detail from a server or upstream response.
        return typeof code === "string" && Object.prototype.hasOwnProperty.call(openAIPreflightMessages, code)
            ? openAIPreflightMessages[code] : "";
    } catch (err) {
        return "";
    }
}

// ✅ Upload handler
async function uploadFile() {
    if (processingActive || document.getElementById("button").disabled) return;
    if (document.getElementById("optCustom").checked && !customPromptText.trim()) return;
    if (missingAnalysisForOmittedTranscription()) {
        refreshUploadAvailability();
        return;
    }

    const fileInput = document.getElementById("audioFile");
    const file = fileInput.files?.[0];
    if (validateAudioFile(file)) {
        refreshFileInfo(true);
        return;
    }

    // Preserve the one-job-per-page lock, but remember each previous state
    // so an explicit rejection before job creation can be corrected in place.
    const controls = [
        ...["audioFile", "enableEncryption", "apiKey", "modelSelect",
            "optSummary", "openSummaryEditor", "summaryStyle", "accuracySelect",
            "fastEngine", "optQuestions", "openQuestionsEditor", "openSpeakersEditor",
            "optCustom", "openCustomEditor", "button"].map(id => document.getElementById(id)),
        ...document.querySelectorAll('input[name="transcriptionFormat"]'),
    ];
    const previousStates = controls.map(control => [control, control.disabled]);
    let preflightRejected = false;
    startProcessing();
    controls.forEach(control => control.disabled = true);
    expandedAnalysis = "";
    refreshAnalysisOptions();

    try {
        // Prepare data to send for backend
        let formData = new FormData();

        // Should we use encryption or not?
        const encryptEnabled = document.getElementById("enableEncryption").checked;
        if (encryptEnabled) {
            updateProcessingStatus("Krypterar ljudfilen…");
            // 🔑 Generera AES-nyckel
            const key = await window.crypto.subtle.generateKey(
                { name: "AES-GCM", length: 256 },
                true,
                ["encrypt", "decrypt"]
            );

            // 🔄 Konvertera nyckel till base64 för att skicka till backend
            const rawKey = await crypto.subtle.exportKey("raw", key);
            const keyBase64 = btoa(String.fromCharCode(...new Uint8Array(rawKey)));

            // 🔐 Kryptera filinnehåll
            const iv = window.crypto.getRandomValues(new Uint8Array(12));
            const arrayBuffer = await file.arrayBuffer();
            const encrypted = await crypto.subtle.encrypt(
                { name: "AES-GCM", iv: iv },
                key,
                arrayBuffer
            );

            // Skapa ny Blob för krypterad fil
            const encryptedBlob = new Blob([iv, encrypted], { type: "application/octet-stream" });

            formData.append("file", encryptedBlob, file.name + ".enc");
            formData.append("encryption_key", keyBase64);
            globalEncryptionKeyBase64 = keyBase64;

        } else {
            formData.append("file", file);
            formData.append("encryption_key", "");
            globalEncryptionKeyBase64 = "";
        }

        formData.append("api_key", document.getElementById("apiKey").value.trim());
        formData.append("model", document.getElementById("modelSelect").value);
        const summarizeChecked = document.getElementById("optSummary").checked;
        formData.append("summarize", summarizeChecked);
        formData.append("summary_style", currentSummaryStyle());
        // Empty means "use the server-side default for the chosen style".
        formData.append(
            "summary_prompt",
            summarizeChecked ? summaryPromptText.trim() : ""
        );
        formData.append("transcription_accuracy", document.getElementById("accuracySelect").value);
        formData.append("fast_engine", document.getElementById("fastEngine").checked);
        formData.append(
            "transcription_format",
            document.querySelector('input[name="transcriptionFormat"]:checked')?.value || "raw"
        );
        const questionsChecked = document.getElementById("optQuestions").checked;
        // Speaker identification is a presentation of the text, chosen above.
        const speakersChecked =
            document.querySelector('input[name="transcriptionFormat"]:checked')?.value === "speakers";
        const customChecked = document.getElementById("optCustom").checked;
        formData.append("questions", questionsChecked);
        // Empty means the standard text; only an edited text is sent.
        formData.append("questions_prompt", questionsChecked ? questionsPromptText : "");
        formData.append("speakers_prompt", speakersChecked ? speakersPromptText : "");
        // Only what follows the fixed opening; the server adds the opening.
        formData.append("custom_analysis", customChecked);
        formData.append("custom_prompt", customChecked ? customPromptText : "");


        // Check Formdata for errors.
        //
        // Fälten loggas för felsökning, men innehållet får inte skrivas ut rakt av:
        // formuläret innehåller API-nyckeln och krypteringsnyckeln, och
        // webbläsarkonsolen sparas, klistras in i felrapporter och syns för den som
        // sitter bredvid. Hemligheter visas därför bara med längd, och
        // promptinstruktionen bara med teckenantal.
        const SECRET_FIELDS = ["api_key", "encryption_key"];
        const BULKY_FIELDS = ["summary_prompt"];
        for (const [key, value] of formData.entries()) {
            if (value instanceof Blob) {
                console.log(`${key}: [Blob] filename=${value.name}, type=${value.type}, size=${value.size}`);
            } else if (SECRET_FIELDS.includes(key)) {
                console.log(`${key}: [dolt, ${String(value).length} tecken]`);
            } else if (BULKY_FIELDS.includes(key)) {
                console.log(`${key}: [${String(value).length} tecken]`);
            } else {
                console.log(`${key}: ${value}`);
            }
        }

        // Store API key locally
        localStorage.setItem("openai_api_key", document.getElementById("apiKey").value.trim());

        const needsOpenAI = summarizeChecked || questionsChecked || customChecked
            || ["marked", "speakers"].includes(formData.get("transcription_format"));
        updateProcessingStatus(needsOpenAI
            ? "Laddar upp ljudfilen och kontrollerar API-nyckeln och modellen…"
            : "Laddar upp ljudfilen…");
        let response = await fetch("/upload/", {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            const preflightMessage = await readOpenAIPreflightMessage(response);
            if (preflightMessage) {
                preflightRejected = true;
                setStatus("error", preflightMessage + " Ingen transkribering startades.");
                return;
            }
            setStatus("error", response.status === 413
                ? "Uppladdningen misslyckades (413). Servern tog inte emot filen eftersom den var för stor."
                : `Uppladdningen misslyckades (statuskod ${response.status}).`);
            return;
        }
        const result = await response.json();
        if (!result || typeof result.file_id !== "string" || !result.file_id) {
            throw new Error("Invalid upload response");
        }
        updateProcessingStatus("Fil uppladdad. Väntar på transkribering…");
        await checkStatus(result.file_id);
    } catch (err) {
        setStatus("warning",
            "Kunde inte förbereda eller skicka ljudfilen, eller läsa uppladdningssvaret. Bearbetningen kan fortfarande pågå på servern.");
    } finally {
        stopProcessing();
        if (preflightRejected) {
            globalEncryptionKeyBase64 = "";
            previousStates.forEach(([control, disabled]) => control.disabled = disabled);
            refreshAnalysisOptions();
            refreshUploadAvailability();
        }
    }
}

// Turns a failed download into something that can be acted on without opening
// the developer console, which is the only place the status was visible before.
function describeDownloadFailure(error) {
    const status = error && error.status;
    if (!status) {
        // The request or response body did not complete successfully.
        return " (nedladdningen kunde inte slutföras).";
    }
    const reasons = {
        400: "nyckeln för kryptering saknades",
        404: "resultatfilen hittades inte på servern",
        500: "servern kunde inte läsa resultatfilen",
        502: "servern svarade inte i tid",
        503: "tjänsten var inte tillgänglig",
        504: "servern svarade inte i tid",
    };
    const reason = reasons[status];
    return reason ? ` (${status}: ${reason}).` : ` (statuskod ${status}).`;
}

async function downloadResult(file_id, filename) {
    const formData = new FormData();
    formData.append("encryption_key", globalEncryptionKeyBase64 || "");

    const response = await fetch(`/download/${file_id}`, {
        method: "POST",
        body: formData
    });

    if (!response.ok) {
        const text = await response.text().catch(() => "");
        const error = new Error(`Nedladdningen misslyckades (${response.status}): ${text}`);
        // Kept separately so the status can be shown in the GUI without the
        // body, which may contain details that do not belong on screen.
        error.status = response.status;
        throw error;
    }

    // The server decrypts encrypted results only in memory and returns the DOCX.
    const blob = await response.blob();
    const blobUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = blobUrl;
    link.download = filename || "transkribering.docx";
    link.style.display = "none";
    document.body.appendChild(link);
    link.click();
    link.remove();
    setTimeout(() => URL.revokeObjectURL(blobUrl), 1000);
}

// Use only fixed, safe descriptions for known job/analysis failure codes.
const analysisFailureReasons = {
    openai_key_rejected: "OpenAI godkände inte API-nyckeln.",
    openai_model_unavailable: "OpenAI gav inte åtkomst till vald modell eller det begärda anropet.",
    openai_quota: "OpenAI-kontots tillgängliga kvot är förbrukad.",
    openai_rate_limit: "OpenAI begränsade antalet anrop.",
    openai_connection: "Anslutningen till OpenAI misslyckades eller tog för lång tid.",
    openai_unavailable: "OpenAI var tillfälligt otillgängligt.",
    openai_request_rejected: "OpenAI avvisade analysanropet.",
    analysis_failed: "Ett tekniskt fel uppstod under analysen.",
    analysis_no_result: "Analysen gav inget användbart resultat.",
    analysis_incomplete: "Analysen returnerade inte tillräckligt av den ursprungliga texten.",
};
const jobFailureReasons = {
    job_decryption: "Ljudfilen kunde inte dekrypteras.",
    job_memory: "Servern hade inte tillräckligt med minne.",
    job_result: "Resultatdokumentet kunde inte skapas eller sparas.",
    job_setup: "Ljudfilen eller transkriberingsmotorn kunde inte förberedas.",
    job_transcription: "Transkriberingen misslyckades. Kontrollera ljudfilen och försök igen.",
};

function knownFailureReason(reasons, code) {
    return typeof code === "string" && Object.prototype.hasOwnProperty.call(reasons, code)
        ? reasons[code] : "";
}

function analysisWarning(failures) {
    if (!Array.isArray(failures) || !failures.length) return "";
    const names = new Set(["Markering av misstänkta fel", "Talaranalys", "Sammanfattning",
        "Uppföljningsfrågor", "Anpassad analys"]);
    const failed = new Set(), skipped = new Set(), reasons = new Set();
    for (const failure of failures) {
        if (!failure || !names.has(failure.task)) continue;
        (failure.skipped === true ? skipped : failed).add(failure.task);
        reasons.add(knownFailureReason(analysisFailureReasons, failure.code)
            || "Ett tekniskt fel uppstod under analysen.");
    }
    const parts = ["Transkriberingen är klar, men alla analyser kunde inte genomföras."];
    if (failed.size) parts.push("Misslyckades: " + [...failed].join(", ") + ".");
    if (skipped.size) parts.push("Hoppades över: " + [...skipped].join(", ") + ".");
    parts.push(...reasons);
    return parts.join(" ");
}

// The same download attempt serves both the automatic and manual paths.
async function attemptResultDownload(automatic) {
    const button = document.getElementById("retryDownload");
    if (!completedResult || button.disabled) return;

    button.disabled = true;
    setStatus("info", "Hämtar resultatfilen…");
    try {
        await downloadResult(completedResult.fileId, completedResult.filename);
        const warning = completedResult.warning || "";
        setStatus(warning ? "warning" : "success",
            (warning || "Transkribering och analys avslutad.") + " Nedladdning sker automatiskt. "
            + "Du kan ladda ner resultatet igen manuellt så länge du inte laddar om sidan.");
        button.textContent = "Ladda ner igen";
    } catch (err) {
        setStatus("warning", (completedResult.warning ? completedResult.warning + " " : "")
            + "Resultatet är klart, men "
            + (automatic ? "den automatiska nedladdningen" : "nedladdningen")
            + " misslyckades" + describeDownloadFailure(err)
            + (err && err.status === 404
                ? " Resultatfilen kan ha tagits bort vid den tidsstyrda städningen."
                : " Du kan försöka igen utan att transkribera på nytt så länge resultatfilen finns kvar.")
            + " Ladda inte om sidan – då förloras informationen som behövs för en ny nedladdning.");
        button.textContent = "Försök ladda ner igen";
    } finally {
        button.disabled = false;
    }
}

async function retryDownloadResult() {
    // No second upload, status request or simultaneous download.
    if (processingActive) return;
    await attemptResultDownload(false);
}

// Await each status request and the download; never overlap requests.
async function checkStatus(file_id) {
    let consecutiveFailures = 0;
    while (true) {
        await new Promise(resolve => setTimeout(resolve, 5000));
        let result;
        try {
            const response = await fetch(`/transcription/${file_id}`);
            if (!response.ok) {
                let reason = "";
                try {
                    const failure = await response.json();
                    if (failure?.done === true) reason = knownFailureReason(jobFailureReasons, failure.error);
                } catch (err) {
                    // Unknown gateway/HTML response: keep the generic status.
                }
                setStatus("error", reason || `Serverfel (${response.status}). Ett fel uppstod vid transkriberingen.`);
                return;
            }
            result = await response.json();
            if (!result || typeof result.done !== "boolean") {
                throw new Error("Invalid status response");
            }
            consecutiveFailures = 0;
        } catch (err) {
            if (++consecutiveFailures >= 3) {
                setStatus("warning",
                    "Kunde inte hämta status. Bearbetningen kan fortfarande pågå på servern. Ladda inte om sidan – då kan krypteringsnyckeln i minnet gå förlorad.");
                return;
            }
            updateProcessingStatus("Tekniskt fel vid statuskontroll. Försöker igen…");
            continue;
        }
        if (result.error) {
            setStatus("error", knownFailureReason(jobFailureReasons, result.error)
                || "Ett fel uppstod vid transkriberingen.");
            return;
        }
        if (!result.done) {
            updateProcessingStatus(result.status || "Transkribering pågår…");
            continue;
        }
        completedResult = { fileId: file_id, filename: result.download_filename,
            warning: analysisWarning(result.analysis_failures) };
        updateProcessingStatus("Hämtar resultatfilen…");
        await attemptResultDownload(true);
        return;
    }
}
