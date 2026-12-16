// Run with: node --test tests/test_processing_overlay.js
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../static/javascript/script.js'), 'utf8');
const lifecycle = source.slice(source.indexOf('// The timer covers preparation'));
const analysisHelpers = source.slice(source.indexOf('let expandedAnalysis ='), source.indexOf('// Only advertise a saved name'));
const fileHelpers = source.slice(source.indexOf('function formatFileNumber('), source.indexOf('function updateProcessingStatus('));

function setup(responses, { encrypted = false, missingFile = false, cryptoFailure = false } = {}) {
    const nodes = new Map();
    function node(id) {
        if (!nodes.has(id)) nodes.set(id, { textContent: '', value: '', checked: false,
            disabled: false, hidden: false, attrs: {}, style: {},
            setAttribute(k, v) { this.attrs[k] = v; },
            removeAttribute(k) { delete this.attrs[k]; }, remove() {}, click() {} });
        return nodes.get(id);
    }
    const file = new Blob(['audio']);
    file.name = 'test.wav';
    node('audioFile').files = missingFile ? [] : [file];
    node('enableEncryption').checked = encrypted;
    node('accuracySelect').selectedOptions = [{ textContent: 'medel' }];
    node('accuracySelect').value = 'medel';
    node('spinner-container').hidden = true;
    node('retryDownload').hidden = true;
    const panel = node('panel');
    const calls = [], timers = new Map(), alerts = [], filenames = [];
    let now = 1000, nextTimer = 0, downloads = 0;
    const crypto = cryptoFailure ? { subtle: { generateKey: async () => { throw Error('crypto'); } } } : require('node:crypto').webcrypto;
    const context = vm.createContext({
        document: { getElementById: node, querySelectorAll: s => s.includes('fieldset') ? [panel] : [node('radio'), node('formatSpeakers'), node('formatOmit')],
            querySelector: () => ({ value: node('formatOmit').checked ? 'omit' : node('formatSpeakers').checked ? 'speakers' : 'raw' }), body: { appendChild() {} },
            createElement: () => ({ style: {}, click() { downloads++; filenames.push(this.download); }, remove() {} }) },
        performance: { now: () => now }, setInterval: fn => { timers.set(++nextTimer, fn); return nextTimer; },
        clearInterval: id => timers.delete(id), setTimeout: fn => { queueMicrotask(fn); },
        FormData, Blob, Uint8Array, btoa, crypto, window: { crypto },
        URL: { createObjectURL: () => 'blob:test', revokeObjectURL() {} },
        console: { log() {} }, localStorage: { setItem() {} }, alert: m => alerts.push(m),
        supportedAudioExtensions: ['.wav'], maxUploadMb: 1024, globalEncryptionKeyBase64: '',
        currentSummaryStyle: () => '', summaryPromptText: '', questionsPromptText: '', speakersPromptText: '', customPromptText: '',
        fetch: async (url, opts) => {
            calls.push({ url, opts, detail: node('processingDetail').textContent, hidden: node('spinner-container').hidden });
            if (node('spinner-container').hidden) {
                assert.match(url, /^\/download\//);
                assert.equal(timers.size, 0);
                assert.equal(node('retryDownload').disabled, true);
            } else {
                assert.equal(timers.size, 1);
                assert.equal(node('retryDownload').hidden, true);
            }
            const response = responses.shift();
            assert.ok(response, 'unexpected fetch');
            if (response instanceof Error) throw response;
            if (response.wait) await response.wait;
            return { ok: response.status < 400, status: response.status,
                json: async () => { if (response.badJson) throw Error('JSON'); return response.data; },
                blob: async () => { if (response.badBlob) throw Error('body'); return new Blob(['docx']); }, text: async () => '' };
        },
    });
    vm.runInContext(analysisHelpers + lifecycle, context);
    return { node, panel, calls, timers, alerts, filenames, context, refreshFile: () => vm.runInContext('refreshFileInfo()', context), retry: () => vm.runInContext('retryDownloadResult()', context), upload: () => vm.runInContext('uploadFile()', context),
        tick: ms => { now += ms; for (const fn of timers.values()) fn(); }, downloads: () => downloads };
}
const uploaded = () => ({ status: 200, data: { file_id: 'job' } });
const pending = () => ({ status: 202, data: { done: false, status: 'Analyserar texten' } });
const done = () => ({ status: 200, data: { done: true, download_filename: 'resultat.docx' } });
function clean(s) {
    assert.equal(s.node('spinner-container').hidden, true);
    assert.equal(s.timers.size, 0);
    assert.equal(s.panel.inert, false);
    assert.equal(s.panel.attrs['aria-busy'], undefined);
}
test('overlay, elapsed time, live status, duplicate submission, encrypted download', async () => {
    let release;
    const wait = new Promise(r => { release = r; });
    const s = setup([uploaded(), pending(), done(), { status: 200, wait }], { encrypted: true });
    const work = s.upload();
    await s.upload();
    await s.retry();
    assert.equal(s.node('retryDownload').hidden, true);
    assert.equal(s.node('button').hidden, false);
    assert.equal(s.node('processingAccuracy').textContent, 'Vald noggrannhet: medel');
    assert.equal(s.panel.attrs['aria-busy'], 'true');
    s.tick(84000);
    assert.equal(s.node('processingElapsed').textContent, '01:24');
    // WebCrypto runs asynchronously, so wait for the mocked download request.
    for (let i = 0; s.calls.length < 4 && i < 1000; i++) await new Promise(r => setImmediate(r));
    assert.deepEqual(s.calls.map(c => c.url), ['/upload/', '/transcription/job', '/transcription/job', '/download/job']);
    assert.equal(s.calls[2].detail, 'Analyserar texten');
    assert.equal(s.calls[3].detail, 'Hämtar resultatfilen…');
    const key = s.calls[0].opts.body.get('encryption_key');
    assert.ok(key);
    assert.equal(s.calls[3].opts.method, 'POST');
    assert.equal(s.calls[3].opts.body.get('encryption_key'), key);
    assert.equal(s.node('spinner-container').hidden, false);
    release(); await work;
    assert.equal(s.downloads(), 1); clean(s);
    assert.equal(s.node('retryDownload').hidden, false);
    assert.equal(s.node('button').hidden, true);
    assert.equal(s.node('retryDownload').textContent, 'Ladda ner igen');
    assert.equal(s.node('status').attrs['data-kind'], 'success');
    assert.equal(s.node('status').textContent,
        'Transkribering och analys avslutad. Nedladdning sker automatiskt. Du kan ladda ner resultatet igen manuellt så länge du inte laddar om sidan.');
});
test('validation does not start overlay', async () => {
    const s = setup([], { missingFile: true }); await s.upload();
    await s.retry();
    assert.equal(s.node('retryDownload').hidden, true);
    assert.equal(s.node('button').hidden, false);
    assert.equal(s.alerts.length, 0); assert.equal(s.calls.length, 0);
    assert.equal(s.node('fileFeedback').textContent, 'Välj en ljudfil.');
    assert.equal(s.node('fileFeedback').attrs['data-kind'], 'error');
    assert.equal(s.node('audioFile').attrs['aria-invalid'], 'true');
    assert.equal(s.node('spinner-container').hidden, true); assert.equal(s.timers.size, 0);
});
for (const [name, responses, opts, expected] of [
    ['crypto failure', [], { encrypted: true, cryptoFailure: true }, /Kunde inte/],
    ['upload HTTP error', [{ status: 413 }], {}, /413/],
    ['invalid upload JSON', [{ status: 200, badJson: true }], {}, /Kunde inte/],
    ['missing job id', [{ status: 200, data: {} }], {}, /Kunde inte/],
    ['status HTTP error', [uploaded(), { status: 500 }], {}, /500/],
    ['three failed polls', [uploaded(), Error('network'), Error('network'), Error('network')], {}, /fortfarande pågå/],
    ['download HTTP error', [uploaded(), done(), { status: 502 }], {}, /502/],
]) test(name, async () => {
    const s = setup(responses, opts); await s.upload(); clean(s);
    assert.match(s.node('status').textContent, expected); assert.equal(s.downloads(), 0);
    assert.equal(s.node('status').hidden, false);
    assert.equal(s.node('status').attrs['data-kind'],
        name === 'upload HTTP error' || name === 'status HTTP error' ? 'error' : 'warning');
    assert.equal(s.node('retryDownload').hidden, name !== 'download HTTP error');
    assert.equal(s.node('button').hidden, name === 'download HTTP error');
    if (name !== 'download HTTP error') {
        const count = s.calls.length;
        await s.retry();
        assert.equal(s.calls.length, count);
    }
});
test('preflight rejection restores controls, keeps choices and allows a second encrypted upload', async () => {
    const s = setup([
        { status: 400, data: { detail: { code: 'openai_key_rejected', message: 'do not display this' } } },
        uploaded(), done(), { status: 200 },
    ], { encrypted: true });
    s.node('apiKey').value = 'bad-key';
    s.node('optSummary').checked = true;
    s.node('modelSelect').value = 'test-model';
    s.node('enableEncryption').disabled = true; // Required by server policy.
    await s.upload(); clean(s);
    assert.deepEqual(s.calls.map(c => c.url), ['/upload/']);
    assert.match(s.calls[0].detail, /kontrollerar API-nyckeln/);
    assert.match(s.node('status').textContent, /godkände inte API-nyckeln.*Ingen transkribering startades/);
    assert.doesNotMatch(s.node('status').textContent, /do not display|bad-key/);
    for (const id of ['audioFile', 'apiKey', 'modelSelect', 'optSummary', 'button']) {
        assert.equal(s.node(id).disabled, false, id);
    }
    assert.equal(s.node('enableEncryption').disabled, true);
    assert.equal(s.node('optSummary').checked, true);
    assert.equal(s.node('modelSelect').value, 'test-model');
    assert.equal(s.node('retryDownload').hidden, true);
    assert.equal(vm.runInContext('globalEncryptionKeyBase64', s.context), '');
    s.node('apiKey').value = 'corrected-key';
    await s.upload(); clean(s);
    assert.equal(s.downloads(), 1);
    assert.equal(s.calls[1].opts.body.get('api_key'), 'corrected-key');
    assert.equal(s.node('button').hidden, true);
    assert.notEqual(s.calls[0].opts.body.get('encryption_key'),
        s.calls[1].opts.body.get('encryption_key'));
});

test('each recognized preflight code explains failure and unlocks the form', async () => {
    for (const [status, code, message] of [
        [400, 'openai_key_missing', /Ange en OpenAI/],
        [400, 'openai_model_unavailable', /åtkomst till vald modell/],
        [429, 'openai_quota', /kvot är förbrukad/],
        [429, 'openai_rate_limit', /begränsar antalet anrop/],
        [503, 'openai_connection', /Kunde inte nå OpenAI/],
        [503, 'openai_unavailable', /tillfälligt otillgängligt/],
        [503, 'openai_check_failed', /Kunde inte kontrollera/],
    ]) {
        const s = setup([{ status, data: { detail: { code, message: 'untrusted' } } }]);
        await s.upload(); clean(s);
        assert.match(s.node('status').textContent, message);
        assert.doesNotMatch(s.node('status').textContent, /untrusted/);
        assert.equal(s.node('audioFile').disabled, false);
        assert.equal(s.node('button').disabled, false);
    }
});

test('unknown or malformed error response does not imply a safe retry', async () => {
    for (const response of [
        { status: 503, data: { detail: { code: '__proto__', message: 'untrusted' } } },
        { status: 400, badJson: true },
        { status: 502, data: { detail: { code: 'openai_key_rejected' } } },
    ]) {
        const s = setup([response]);
        await s.upload(); clean(s);
        assert.match(s.node('status').textContent, /Uppladdningen misslyckades/);
        assert.equal(s.node('audioFile').disabled, true);
        assert.equal(s.node('button').disabled, true);
    }
});

test('analysis failures keep a warning after automatic and repeated downloads', async () => {
    const status = done();
    status.data.analysis_failures = [
        { task: 'Sammanfattning', code: 'openai_quota', skipped: false },
        { task: 'Anpassad analys', code: 'openai_quota', skipped: true },
    ];
    const s = setup([uploaded(), status, { status: 200 }, { status: 502 }, { status: 200 }]);
    await s.upload(); clean(s);
    assert.equal(s.downloads(), 1);
    assert.equal(s.node('status').attrs['data-kind'], 'warning');
    assert.match(s.node('status').textContent, /Misslyckades: Sammanfattning/);
    assert.match(s.node('status').textContent, /Hoppades över: Anpassad analys/);
    assert.match(s.node('status').textContent, /kvot är förbrukad/);
    assert.equal(s.node('retryDownload').hidden, false);
    await s.retry();
    assert.match(s.node('status').textContent, /kvot är förbrukad/);
    assert.match(s.node('status').textContent, /502/);
    await s.retry();
    assert.equal(s.downloads(), 2);
    assert.equal(s.node('status').attrs['data-kind'], 'warning');
    assert.match(s.node('status').textContent, /kvot är förbrukad/);
});

test('failed job displays safe stage message but does not download', async () => {
    const s = setup([uploaded(), { status: 500,
        data: { done: true, error: 'job_result', status: 'sensitive-path' } }]);
    await s.upload(); clean(s);
    assert.equal(s.node('status').attrs['data-kind'], 'error');
    assert.match(s.node('status').textContent, /Resultatdokumentet kunde inte skapas/);
    assert.doesNotMatch(s.node('status').textContent, /sensitive-path/);
    assert.equal(s.downloads(), 0);
    assert.equal(s.node('retryDownload').hidden, true);
});

test('unknown analysis or fatal error details are not printed', async () => {
    const partial = done();
    partial.data.analysis_failures = [{task: 'Sammanfattning', code: '__proto__', message: 'secret'}];
    const s = setup([uploaded(), partial, { status: 200 }]);
    await s.upload(); clean(s);
    assert.match(s.node('status').textContent, /tekniskt fel/);
    assert.doesNotMatch(s.node('status').textContent, /secret|__proto__/);
    const failed = setup([uploaded(), { status: 500, data: { done: true, error: 'secret', status: 'secret' } }]);
    await failed.upload(); clean(failed);
    assert.match(failed.node('status').textContent, /Serverfel/);
    assert.doesNotMatch(failed.node('status').textContent, /secret/);
});

test('successful poll resets failure counter', async () => {
    const s = setup([uploaded(), Error('network'), Error('network'), pending(), Error('network'), done(), { status: 200 }]);
    await s.upload(); clean(s); assert.equal(s.downloads(), 1);
});

test('encrypted automatic failure and manual retry reuse the job, filename and key', async () => {
    const s = setup([uploaded(), done(), { status: 502 }, { status: 200 }], { encrypted: true });
    await s.upload(); clean(s);
    assert.equal(s.node('retryDownload').hidden, false);
    assert.equal(s.node('retryDownload').textContent, 'Försök ladda ner igen');
    assert.match(s.node('status').textContent, /502/);
    await s.retry(); clean(s);
    assert.equal(s.downloads(), 1);
    assert.deepEqual(s.filenames, ['resultat.docx']);
    assert.deepEqual(s.calls.map(c => c.url), ['/upload/', '/transcription/job', '/download/job', '/download/job']);
    const key = s.calls[0].opts.body.get('encryption_key');
    assert.ok(key);
    for (const call of s.calls.slice(2)) {
        assert.equal(call.opts.method, 'POST');
        assert.equal(call.opts.body.get('encryption_key'), key);
    }
    assert.equal(s.node('retryDownload').textContent, 'Ladda ner igen');
});

test('manual repeat after success prevents concurrent downloads, then allows another', async () => {
    let release;
    const wait = new Promise(r => { release = r; });
    const s = setup([uploaded(), done(), { status: 200 }, { status: 200, wait }, { status: 200 }]);
    await s.upload(); clean(s);
    const repeat = s.retry();
    assert.equal(s.node('retryDownload').disabled, true);
    assert.match(s.node('status').textContent, /Hämtar/);
    assert.equal(s.node('status').attrs['data-kind'], 'info');
    await s.retry();
    assert.equal(s.calls.length, 4);
    release(); await repeat;
    assert.equal(s.node('retryDownload').disabled, false);
    await s.retry(); clean(s);
    assert.deepEqual(s.filenames, ['resultat.docx', 'resultat.docx', 'resultat.docx']);
    assert.deepEqual(s.calls.map(c => c.url), ['/upload/', '/transcription/job', '/download/job', '/download/job', '/download/job']);
    for (const call of s.calls.slice(2)) assert.equal(call.opts.body.get('encryption_key'), '');
});

test('failed manual attempts leave retry available, including missing result and interrupted body', async () => {
    const s = setup([uploaded(), done(), { status: 200 }, Error('network'), { status: 200, badBlob: true },
        { status: 404 }, { status: 200 }]);
    await s.upload(); clean(s);
    for (let i = 0; i < 3; i++) {
        await s.retry(); clean(s);
        assert.equal(s.node('retryDownload').hidden, false);
        assert.equal(s.node('retryDownload').disabled, false);
        assert.equal(s.node('retryDownload').textContent, 'Försök ladda ner igen');
        assert.equal(s.downloads(), 1);
        assert.match(s.node('status').textContent, /misslyckades/);
    }
    assert.match(s.node('status').textContent, /404.*städningen/);
    await s.retry(); clean(s);
    assert.equal(s.downloads(), 2);
    assert.equal(s.node('retryDownload').textContent, 'Ladda ner igen');
    assert.equal(s.node('status').textContent,
        'Transkribering och analys avslutad. Nedladdning sker automatiskt. Du kan ladda ner resultatet igen manuellt så länge du inte laddar om sidan.');
});

// The API-key controls are independent of network requests and the prompt
// editor's stored texts. Exercise the same setup function used on page load.
function setupKeyOptions(key = '', customPromptText = '', storedPreferences = null) {
    const storage = new Map(Object.entries(storedPreferences || {}));
    const nodes = new Map();
    function node(id) {
        if (!nodes.has(id)) nodes.set(id, {
            checked: false, disabled: false, hidden: false, value: '',
            events: {}, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; }, addEventListener(event, callback) { (this.events[event] ||= []).push(callback); },
            fire(event) { for (const callback of this.events[event] || []) callback(); },
            replaceChildren(...options) {
                this.options = options;
                this.value = (options.find(option => option.selected) || options[0])?.value || '';
            },
            click() {
                if (this.disabled) return;
                this.checked = this.id === 'formatSpeakers' ? true : !this.checked;
                this.fire('change');
            },
        });
        return nodes.get(id);
    }
    const radios = ['raw', 'timestamps', 'marked', 'speakers', 'omit'].map(value => {
        const radio = node(value);
        radio.value = value;
        radio.id = value === 'speakers' ? 'formatSpeakers' : value;
        let checked = false;
        // Match native radio group behaviour when changing .checked.
        Object.defineProperty(radio, 'checked', {
            get() { return checked; },
            set(next) {
                checked = next;
                if (next) for (const other of radios) if (other !== radio) other.checked = false;
            },
        });
        return radio;
    });
    node('raw').checked = true;
    node('apiKey').value = key;
    node('accuracySelect').options = ['hog', 'medel', 'bas'].map(value => ({ value }));
    node('accuracySelect').value = 'medel';
    node('fastEngine').checked = true;
    node('enableEncryption').checked = true;
    const context = vm.createContext({ customPromptText, customPromptName: '', savedPromptsFor: () => [], console,
        localStorage: {
            getItem: key => storage.get(key) ?? null,
            setItem: (key, value) => storage.set(key, value),
            removeItem: key => storage.delete(key),
        }, document: {
        getElementById: id => node(id === 'formatSpeakers' ? 'speakers' : id),
        querySelectorAll: () => radios,
        createElement: () => ({}),
        querySelector(selector) {
            if (selector.endsWith(':checked')) return radios.find(r => r.checked) || null;
            return node(selector.match(/value="([^"]+)"/)[1]);
        },
    } });
    const setupSource = source.slice(source.indexOf('function matchingCustomPromptName('),
        source.indexOf('document.addEventListener("DOMContentLoaded"'));
    vm.runInContext(analysisHelpers + fileHelpers + setupSource + '\nsetUpApiKeyOptions();', context);
    if (storedPreferences !== null) {
        const storageHelpers = source.slice(source.indexOf('function readStored('), source.indexOf('function currentSummaryStyle('));
        const modelHelpers = source.slice(source.indexOf('const MODEL_STORAGE_KEY'), source.indexOf('fetch("/config")'));
        vm.runInContext(storageHelpers + modelHelpers + '\nsetUpUserPreferences();', context);
        node.storage = storage;
        node.fillModelMenu = (models, defaultModel) => {
            context.models = models;
            context.defaultModel = defaultModel;
            vm.runInContext('fillModelMenu(models, defaultModel);', context);
        };
    }
    return node;
}

test('no API key disables all model-dependent choices at initial load', () => {
    const node = setupKeyOptions('   ');
    for (const id of ['optSummary', 'optQuestions', 'optCustom', 'modelSelect', 'marked', 'speakers',
        'summaryStyle', 'openSummaryEditor', 'openQuestionsEditor', 'openSpeakersEditor', 'openCustomEditor']) {
        assert.equal(node(id).disabled, true, id);
    }
    for (const id of ['raw', 'timestamps']) assert.equal(node(id).disabled, false);
    for (const id of ['summaryOptions', 'questionsOptions', 'speakersOptions', 'customOptions']) assert.equal(node(id).hidden, true);
    assert.equal(node('apiKeyHint').hidden, false);
});

test('saved API key and adding/removing a key update selections and editor visibility', () => {
    const node = setupKeyOptions('sk-test');
    const aiIds = ['optSummary', 'optQuestions', 'optCustom', 'modelSelect', 'marked', 'speakers'];
    for (const id of aiIds) assert.equal(node(id).disabled, false, id);
    assert.equal(node('apiKeyHint').hidden, true);
    node('optSummary').checked = true;
    node('optSummary').fire('change');
    assert.equal(node('summaryOptions').hidden, false);
    node('optQuestions').checked = true;
    node('optQuestions').fire('change');
    assert.equal(node('summaryOptions').hidden, true);
    assert.equal(node('questionsOptions').hidden, false);
    node('optCustom').checked = true;
    node('optCustom').fire('change');
    assert.equal(node('questionsOptions').hidden, true);
    assert.equal(node('customOptions').hidden, false);
    node('speakers').checked = true;
    node('speakers').fire('change');
    assert.equal(node('customOptions').hidden, true);
    assert.equal(node('speakersOptions').hidden, false);
    for (const id of ['optSummary', 'optQuestions', 'optCustom', 'speakers']) assert.equal(node(id).checked, true);
    assert.equal(node('openSpeakersEditor').disabled, false);
    for (const id of ['summaryStyle', 'openSummaryEditor', 'openQuestionsEditor', 'openCustomEditor']) {
        assert.equal(node(id).disabled, true);
    }
    node('apiKey').value = ' ';
    node('apiKey').fire('input');
    for (const id of aiIds) assert.equal(node(id).disabled, true, id);
    for (const id of ['optSummary', 'optQuestions', 'optCustom', 'speakers']) assert.equal(node(id).checked, false);
    assert.equal(node('raw').checked, true);
    for (const id of ['summaryOptions', 'questionsOptions', 'speakersOptions', 'customOptions']) assert.equal(node(id).hidden, true);
    for (const id of ['summaryStyle', 'openSummaryEditor', 'openQuestionsEditor', 'openSpeakersEditor', 'openCustomEditor']) {
        assert.equal(node(id).disabled, true);
    }
    node('apiKey').value = 'sk-test';
    node('apiKey').fire('change');
    for (const id of aiIds) assert.equal(node(id).disabled, false, id);
    for (const id of ['optSummary', 'optQuestions', 'optCustom']) assert.equal(node(id).checked, false);
    assert.equal(node('apiKeyHint').hidden, true);
});

test('omitting transcription requires at least one analysis, including questions alone', () => {
    const node = setupKeyOptions('sk-test', 'Lista beslut');
    node('omit').checked = true;
    node('omit').fire('change');
    assert.equal(node('omittedTranscriptionWarning').hidden, false);
    assert.equal(node('button').disabled, true);
    for (const id of ['optSummary', 'optQuestions', 'optCustom']) {
        node(id).checked = true;
        node(id).fire('change');
        assert.equal(node('button').disabled, false, id);
        assert.equal(node('omittedTranscriptionWarning').hidden, true, id);
        node(id).checked = false;
        node(id).fire('change');
        assert.equal(node('button').disabled, true, id);
    }
    node('raw').checked = true;
    node('raw').fire('change');
    assert.equal(node('button').disabled, false);
    assert.equal(node('omittedTranscriptionWarning').hidden, true);
});

test('omission stays selected on key removal and is restored safely without analyses', () => {
    const node = setupKeyOptions('sk-test', '', { jbg_transcription_format: 'omit' });
    assert.equal(node('omit').checked, true);
    assert.equal(node('button').disabled, true);
    node('optQuestions').checked = true;
    node('optQuestions').fire('change');
    assert.equal(node('button').disabled, false);
    node('apiKey').value = '';
    node('apiKey').fire('input');
    assert.equal(node('omit').checked, true);
    assert.equal(node('optQuestions').checked, false);
    assert.equal(node('button').disabled, true);
    assert.equal(node('omittedTranscriptionWarning').hidden, false);
    const noKey = setupKeyOptions('', '', { jbg_transcription_format: 'omit' });
    assert.equal(noKey('omit').checked, true);
    assert.equal(noKey('button').disabled, true);
});

test('omit upload rechecks analysis selection and posts the correct format', async () => {
    const s = setup([uploaded(), done(), { status: 200 }]);
    s.node('formatOmit').checked = true;
    await s.upload();
    assert.equal(s.calls.length, 0);
    assert.equal(s.node('button').disabled, true);
    assert.equal(s.node('omittedTranscriptionWarning').hidden, false);
    s.node('optQuestions').checked = true;
    s.refreshFile();
    assert.equal(s.node('button').disabled, false);
    await s.upload();
    assert.equal(s.calls[0].opts.body.get('transcription_format'), 'omit');
    assert.equal(s.calls[0].opts.body.get('questions'), 'true');
    assert.equal(s.calls[0].opts.body.get('summarize'), 'false');
});

test('omission does not bypass the missing custom instruction guard', () => {
    const node = setupKeyOptions('sk-test');
    node('omit').checked = true;
    node('omit').fire('change');
    node('optCustom').checked = true;
    node('optCustom').fire('change');
    assert.equal(node('customPromptWarning').hidden, false);
    assert.equal(node('button').disabled, true);
});

test('removing the key preserves timestamps but switches marked text to raw', () => {
    const node = setupKeyOptions('sk-test');
    node('timestamps').checked = true;
    node('apiKey').value = '';
    node('apiKey').fire('input');
    assert.equal(node('timestamps').checked, true);
    node('apiKey').value = 'sk-test';
    node('apiKey').fire('input');
    node('marked').checked = true;
    node('apiKey').value = '';
    node('apiKey').fire('input');
    assert.equal(node('marked').checked, false);
    assert.equal(node('raw').checked, true);
});

// Run the actual prompt editor and custom-selection handlers in a minimal DOM.
function setupCustomEditor(savedText = '', savedList = [], savedName = '', { replaceConflicts = false, failKey = '' } = {}) {
    const nodes = new Map(), storage = new Map();
    const exports = [], confirmations = [];
    let exportBlob;
    if (savedText) storage.set('jbg_custom_prompt', savedText);
    if (savedName) storage.set('jbg_custom_prompt_name', savedName);
    if (savedList.length) storage.set('jbg_saved_prompts_custom', JSON.stringify(savedList));
    function node(id) {
        if (!nodes.has(id)) nodes.set(id, {
            checked: false, disabled: false, hidden: false, value: '', style: {}, events: {}, attrs: {},
            setAttribute(k, v) { this.attrs[k] = v; },
            addEventListener(event, callback) { this.events[event] = callback; },
            fire(event, data = {}) { return this.events[event](data); },
            click() {},
            replaceChildren() {}, focus() {}, setSelectionRange() {},
            getBoundingClientRect() { return { top: 200 }; },
            open: false, showModal() { this.open = true; }, close() { this.open = false; },
        });
        return nodes.get(id);
    }
    const context = vm.createContext({
        document: {
            getElementById: node, querySelectorAll: () => [], querySelector: () => null,
            body: { appendChild() {} },
            createElement: () => ({
                style: {}, remove() {},
                click() { exports.push({ filename: this.download, blob: exportBlob }); },
            }),
        },
        Blob, URL: { createObjectURL(blob) { exportBlob = blob; return 'blob:export'; }, revokeObjectURL() {} },
        setTimeout: queueMicrotask,
        confirm(message) { confirmations.push(message); return replaceConflicts; },
        window: { scrollY: 0, innerHeight: 800 }, console,
        localStorage: {
            getItem: key => storage.get(key) ?? null,
            setItem: (key, value) => { if (key === failKey) throw new Error("Quota"); storage.set(key, value); },
            removeItem: key => storage.delete(key),
        },
    });
    // The setup functions themselves do not need the startup network requests.
    const editorSource = source.slice(0, source.indexOf('fetch("/config")'));
    const refreshSource = source.slice(source.indexOf('function matchingCustomPromptName('),
        source.indexOf('function setUpApiKeyOptions()'));
    vm.runInContext(editorSource + analysisHelpers + refreshSource + fileHelpers + '\ncustomPromptText = readStored(CUSTOM_PROMPT_STORAGE_KEY).trim(); customPromptName = readStored(CUSTOM_PROMPT_NAME_STORAGE_KEY);'
        + '\nsetUpPromptEditorDialog(); setUpAnalysisSections(); refreshCustomOptions();', context);
    const checkbox = node('optCustom');
    const link = node('openCustomEditor');
    const text = node('promptEditorText');
    const dialog = node('promptEditor');
    return {
        node, checkbox, link, text, dialog, storage, exports, confirmations,
        exportPrompts() { node('exportSavedPrompts').fire('click'); },
        importFile(file) {
            node('importSavedPromptsFile').files = [file];
            node('importSavedPromptsFile').value = 'file.json';
            return node('importSavedPromptsFile').fire('change');
        },
        toggle() { checkbox.checked = !checkbox.checked; checkbox.fire('change'); },
        edit() { assert.equal(link.disabled, false); link.fire('click'); },
        apply() { node('applyPromptEditor').fire('click'); },
        cancel() { node('cancelPromptEditor').fire('click'); },
        esc() { dialog.fire('cancel', { preventDefault() {} }); },
        backdrop() { dialog.fire('click', { target: dialog }); },
        appliedText() { return vm.runInContext('customPromptText', context); },
        select(name) { node('savedPromptSelect').value = name; node('savedPromptSelect').fire('change'); },
    };
}

test('custom selection reveals editor link without opening dialog', () => {
    const s = setupCustomEditor('Tidigare instruktion');
    assert.equal(s.checkbox.checked, false);
    assert.equal(s.node('customOptions').hidden, true);
    assert.equal(s.link.disabled, true);
    assert.equal(s.node('customAnalysisLabel').textContent, 'Anpassad: Egen instruktion');
    s.toggle();
    assert.equal(s.dialog.open, false);
    assert.equal(s.checkbox.checked, true);
    assert.equal(s.node('customOptions').hidden, false);
    assert.equal(s.node('button').disabled, false);
    s.edit();
    assert.equal(s.dialog.open, true);
    assert.equal(s.text.value, 'Tidigare instruktion');
    assert.notEqual(s.node('promptEditorPrefix').textContent, '');
    s.text.value = 'Förkastad ändring';
    s.cancel();
    assert.equal(s.dialog.open, false);
    assert.equal(s.checkbox.checked, true);
    assert.equal(s.appliedText(), 'Tidigare instruktion');
    assert.equal(s.storage.get('jbg_custom_prompt'), 'Tidigare instruktion');
});

test('missing custom instruction blocks upload only while selected', () => {
    const savedList = [{ name: 'Sparad men inte vald', text: 'En text' }];
    const s = setupCustomEditor('', savedList);
    assert.equal(s.node('customAnalysisLabel').textContent, 'Anpassad: Ingen instruktion vald');
    assert.equal(s.node('button').disabled, false);
    s.toggle();
    assert.equal(s.dialog.open, false);
    assert.equal(s.node('customPromptWarning').hidden, false);
    assert.equal(s.node('button').disabled, true);
    s.edit();
    s.cancel();
    assert.equal(s.checkbox.checked, true);
    assert.equal(s.node('button').disabled, true);
    s.toggle();
    assert.equal(s.node('customPromptWarning').hidden, true);
    assert.equal(s.node('button').disabled, false);
    s.node('audioFile').disabled = true;
    s.toggle();
    s.toggle();
    assert.equal(s.node('button').disabled, true);
});

test('custom link edits selected prompt; all cancel paths retain applied selection', () => {
    const s = setupCustomEditor();
    s.toggle();
    s.edit();
    s.text.value = 'Sammanställ beslut';
    s.apply();
    assert.equal(s.checkbox.checked, true);
    assert.equal(s.node('customOptions').hidden, false);
    assert.equal(s.link.disabled, false);
    assert.equal(s.node('button').disabled, false);
    for (const cancel of [s.cancel, s.esc, s.backdrop]) {
        s.edit();
        assert.equal(s.dialog.open, true);
        assert.equal(s.text.value, 'Sammanställ beslut');
        assert.equal(s.checkbox.checked, true);
        s.text.value = 'Förkastad ändring';
        cancel();
        assert.equal(s.dialog.open, false);
        assert.equal(s.checkbox.checked, true);
        assert.equal(s.node('customOptions').hidden, false);
        assert.equal(s.link.disabled, false);
        assert.equal(s.appliedText(), 'Sammanställ beslut');
        assert.equal(s.storage.get('jbg_custom_prompt'), 'Sammanställ beslut');
    }
    s.edit();
    s.text.value = '  Lista beslut och ansvariga  ';
    s.apply();
    assert.equal(s.checkbox.checked, true);
    assert.equal(s.appliedText(), 'Lista beslut och ansvariga');
    assert.equal(s.storage.get('jbg_custom_prompt'), 'Lista beslut och ansvariga');
});

test('custom deselection retains text; applying empty text keeps selection but blocks upload', () => {
    const s = setupCustomEditor('Tidigare instruktion');
    s.toggle();
    s.toggle();
    assert.equal(s.dialog.open, false);
    assert.equal(s.checkbox.checked, false);
    assert.equal(s.node('customOptions').hidden, true);
    assert.equal(s.link.disabled, true);
    assert.equal(s.appliedText(), 'Tidigare instruktion');
    assert.equal(s.storage.get('jbg_custom_prompt'), 'Tidigare instruktion');
    s.toggle();
    s.edit();
    s.text.value = '  ';
    s.apply();
    assert.equal(s.appliedText(), '');
    assert.equal(s.storage.has('jbg_custom_prompt'), false);
    assert.equal(s.checkbox.checked, true);
    assert.equal(s.node('customOptions').hidden, false);
    assert.equal(s.link.disabled, false);
    assert.equal(s.node('customPromptWarning').hidden, false);
    assert.equal(s.node('button').disabled, true);
});

test('saved custom name is matched, truncated, and retained by name across reload', () => {
    const longName = 'En väldigt lång instruktion om beslut och ansvariga';
    const list = [{ name: 'Beslut', text: 'Lista beslut' }, { name: longName, text: 'Lista beslut' }];
    const s = setupCustomEditor('Lista beslut', list);
    assert.equal(s.node('customAnalysisLabel').textContent, 'Anpassad: Beslut');
    s.toggle();
    s.edit();
    assert.equal(s.node('savedPromptSelect').value, 'Beslut');
    s.select(longName);
    // Choosing in the editor is not yet applying.
    assert.equal(s.node('customAnalysisLabel').textContent, 'Anpassad: Beslut');
    s.apply();
    assert.equal(s.node('customAnalysisLabel').textContent, 'Anpassad: ' + longName.slice(0, 29) + '…');
    assert.equal(s.node('customAnalysisLabel').title, longName);
    assert.equal(s.storage.get('jbg_custom_prompt_name'), longName);
    const reloaded = setupCustomEditor('Lista beslut', list, longName);
    assert.equal(reloaded.node('customAnalysisLabel').title, longName);
    assert.equal(reloaded.checkbox.checked, false);
    reloaded.toggle();
    reloaded.edit();
    assert.equal(reloaded.node('savedPromptSelect').value, longName);
    reloaded.text.value = 'Ändrad text';
    reloaded.text.fire('input');
    reloaded.apply();
    assert.equal(reloaded.node('customAnalysisLabel').textContent, 'Anpassad: Egen instruktion');
    assert.equal(reloaded.storage.has('jbg_custom_prompt_name'), false);
});

test('removing API key unblocks an empty custom analysis selection', () => {
    const node = setupKeyOptions('sk-test');
    node('optCustom').checked = true;
    node('optCustom').fire('change');
    assert.equal(node('button').disabled, true);
    node('apiKey').value = '';
    node('apiKey').fire('input');
    assert.equal(node('optCustom').checked, false);
    assert.equal(node('button').disabled, false);
    assert.equal(node('customPromptWarning').hidden, true);
});

test('upload does not start when custom analysis is selected with no instruction', async () => {
    const s = setup([]);
    s.node('optCustom').checked = true;
    await s.upload();
    assert.equal(s.calls.length, 0);
    assert.equal(s.node('spinner-container').hidden, true);
});

test('file details use configured formats and size limit and accept uppercase extensions', () => {
    const s = setup([]);
    s.context.supportedAudioExtensions = ['.wav', '.m4a'];
    s.context.maxUploadMb = 25.5;
    s.node('audioFile').files = [{ name: 'Intervju.M4A', size: 25.5 * 1024 * 1024 }];
    s.refreshFile();
    assert.match(s.node('fileRequirements').textContent, /wav, m4a.*25,5 MB/);
    assert.equal(s.node('fileNameDisplay').textContent, 'Intervju.M4A');
    assert.equal(s.node('fileNameDisplay').title, 'Intervju.M4A');
    assert.equal(s.node('fileSizeDisplay').textContent, '(25,5 MB)');
    assert.equal(s.node('fileSizeDisplay').hidden, false);
    assert.equal(s.node('fileFeedback').textContent, '');
    assert.equal(s.node('fileFeedback').hidden, true);
    assert.equal(s.node('fileFeedback').attrs['data-kind'], 'info');
    assert.equal(s.node('audioFile').attrs['aria-invalid'], undefined);
    assert.equal(s.node('button').disabled, false);
});

test('invalid file is identified before upload and replacing or clearing it removes the error', async () => {
    const s = setup([]);
    s.context.maxUploadMb = 1;
    for (const [file, expected] of [
        [{ name: 'text.txt', size: 50 }, /Filformatet stöds inte/],
        [{ name: 'tom.wav', size: 0 }, /Ljudfilen är tom/],
        [{ name: 'stor.wav', size: 1024 * 1024 + 1 }, /större än/],
    ]) {
        s.node('audioFile').files = [file];
        s.refreshFile();
        assert.match(s.node('fileFeedback').textContent, expected);
        assert.equal(s.node('fileNameDisplay').textContent, file.name);
        assert.equal(s.node('fileSizeDisplay').hidden, false);
        assert.ok(!s.node('fileFeedback').textContent.includes(file.name));
        assert.equal(s.node('fileFeedback').attrs['data-kind'], 'error');
        assert.equal(s.node('audioFile').attrs['aria-invalid'], 'true');
        assert.equal(s.node('button').disabled, true);
        await s.upload();
        assert.equal(s.calls.length, 0);
    }
    s.node('audioFile').files = [{ name: 'grans.wav', size: 1024 * 1024 }];
    s.refreshFile();
    assert.equal(s.node('button').disabled, false);
    assert.equal(s.node('fileFeedback').attrs['data-kind'], 'info');
    assert.equal(s.node('audioFile').attrs['aria-invalid'], undefined);
    s.node('audioFile').files = [];
    s.refreshFile();
    assert.equal(s.node('fileFeedback').hidden, true);
    assert.equal(s.node('fileNameDisplay').textContent, 'Ingen fil vald');
    assert.equal(s.node('fileNameDisplay').title, '');
    assert.equal(s.node('fileSizeDisplay').textContent, '');
    assert.equal(s.node('fileSizeDisplay').hidden, true);
    assert.equal(s.node('button').disabled, false);
});

test('file validation combines custom prompt and existing one-job lock', () => {
    const s = setup([]);
    s.node('audioFile').files = [{ name: 'wrong.txt', size: 100 }];
    s.node('optCustom').checked = true;
    s.refreshFile();
    assert.equal(s.node('button').disabled, true);
    s.context.customPromptText = 'Lista beslut';
    s.refreshFile();
    assert.equal(s.node('button').disabled, true);
    s.node('audioFile').files = [{ name: 'ok.wav', size: 100 }];
    s.context.customPromptText = '';
    s.refreshFile();
    assert.equal(s.node('button').disabled, true);
    s.node('optCustom').checked = false;
    s.refreshFile();
    assert.equal(s.node('button').disabled, false);
    s.node('audioFile').disabled = true;
    s.refreshFile();
    assert.equal(s.node('button').disabled, true);
});

test('upload rechecks a file even without a selection change event', async () => {
    const s = setup([]);
    s.node('audioFile').files = [{ name: 'wrong.txt', size: 100 }];
    await s.upload();
    assert.match(s.node('fileFeedback').textContent, /Filformatet stöds inte/);
    assert.equal(s.calls.length, 0);
    assert.equal(s.node('button').disabled, true);
    assert.equal(s.node('spinner-container').hidden, true);
});

test('selected analysis settings can reopen and collapse independently of selections', () => {
    const node = setupKeyOptions('sk-test', 'Lista beslut');
    for (const id of ['summaryOptions', 'questionsOptions', 'customOptions', 'speakersOptions']) {
        assert.equal(node(id).inert, true, id);
    }
    for (const id of ['optSummary', 'optQuestions', 'optCustom']) {
        node(id).checked = true;
        node(id).fire('change');
    }
    assert.equal(node('customOptions').hidden, false);
    assert.equal(node('customOptions').inert, false);
    assert.equal(node('summaryOptions').hidden, true);
    assert.equal(node('summaryOptions').inert, true);
    assert.equal(node('questionsOptions').hidden, true);
    assert.equal(node('questionsOptions').inert, true);
    node('toggleSummaryOptions').fire('click');
    assert.equal(node('summaryOptions').hidden, false);
    assert.equal(node('summaryOptions').inert, false);
    assert.equal(node('toggleSummaryOptions').attrs['aria-expanded'], 'true');
    assert.equal(node('customOptions').hidden, true);
    assert.equal(node('customOptions').inert, true);
    assert.equal(node('toggleCustomOptions').attrs['aria-expanded'], 'false');
    node('toggleSummaryOptions').fire('click');
    assert.equal(node('summaryOptions').hidden, true);
    assert.equal(node('summaryOptions').inert, true);
    assert.equal(node('toggleSummaryOptions').attrs['aria-expanded'], 'false');
    for (const id of ['optSummary', 'optQuestions', 'optCustom']) assert.equal(node(id).checked, true);
    node('toggleQuestionsOptions').fire('click');
    node('optQuestions').checked = false;
    node('optQuestions').fire('change');
    assert.equal(node('questionsOptions').hidden, true);
    assert.equal(node('questionsOptions').inert, true);
    assert.equal(node('toggleQuestionsOptions').hidden, false);
    assert.equal(node('toggleQuestionsOptions').disabled, false);
    assert.equal(node('optSummary').checked, true);
    assert.equal(node('optCustom').checked, true);
});

test('missing custom instruction stays visible when another panel opens', () => {
    const node = setupKeyOptions('sk-test');
    node('optCustom').checked = true;
    node('optCustom').fire('change');
    node('optSummary').checked = true;
    node('optSummary').fire('change');
    assert.equal(node('customOptions').hidden, true);
    assert.equal(node('customPromptWarning').hidden, false);
    assert.equal(node('button').disabled, true);
});

test('starting upload collapses all settings but keeps selected analyses in POST', async () => {
    const s = setup([uploaded(), done(), { status: 200 }]);
    s.context.customPromptText = 'Lista beslut';
    s.context.currentSummaryStyle = () => 'enkel';
    s.context.summaryPromptText = 'Sammanfatta tydligt';
    for (const id of ['optSummary', 'optQuestions', 'optCustom', 'formatSpeakers']) s.node(id).checked = true;
    vm.runInContext('expandedAnalysis = "summary"; refreshAnalysisOptions();', s.context);
    assert.equal(s.node('summaryOptions').hidden, false);
    await s.upload();
    for (const id of ['summaryOptions', 'questionsOptions', 'customOptions', 'speakersOptions']) {
        assert.equal(s.node(id).hidden, true, id);
        assert.equal(s.node(id).inert, true, id);
    }
    for (const id of ['toggleSummaryOptions', 'toggleQuestionsOptions', 'toggleCustomOptions', 'toggleSpeakersOptions']) {
        assert.equal(s.node(id).hidden, false, id);
        assert.equal(s.node(id).disabled, true, id);
        assert.equal(s.node(id).attrs['aria-expanded'], 'false', id);
    }
    for (const id of ['optSummary', 'optQuestions', 'optCustom', 'formatSpeakers']) assert.equal(s.node(id).checked, true);
    const body = s.calls[0].opts.body;
    assert.equal(body.get('summarize'), 'true');
    assert.equal(body.get('summary_style'), 'enkel');
    assert.equal(body.get('summary_prompt'), 'Sammanfatta tydligt');
    assert.equal(body.get('transcription_format'), 'speakers');
    assert.equal(body.get('questions'), 'true');
    assert.equal(body.get('custom_analysis'), 'true');
    assert.equal(body.get('custom_prompt'), 'Lista beslut');
});

test('clicking analysis names selects unchecked options and toggles only settings once checked', () => {
    const node = setupKeyOptions('sk-test', 'Lista beslut');
    node('toggleSummaryOptions').fire('click');
    assert.equal(node('optSummary').checked, true);
    assert.equal(node('summaryOptions').hidden, false);
    node('toggleCustomOptions').fire('click');
    assert.equal(node('optCustom').checked, true);
    assert.equal(node('customOptions').hidden, false);
    assert.equal(node('summaryOptions').hidden, true);
    node('toggleSummaryOptions').fire('click');
    assert.equal(node('optSummary').checked, true);
    assert.equal(node('optCustom').checked, true);
    assert.equal(node('summaryOptions').hidden, false);
    node('toggleSummaryOptions').fire('click');
    assert.equal(node('optSummary').checked, true);
    assert.equal(node('summaryOptions').hidden, true);
    node('optSummary').click();
    assert.equal(node('optSummary').checked, false);
    assert.equal(node('summaryOptions').hidden, true);
    assert.equal(node('optCustom').checked, true);
    node('toggleSpeakersOptions').fire('click');
    assert.equal(node('speakers').checked, true);
    assert.equal(node('raw').checked, false);
    assert.equal(node('speakersOptions').hidden, false);
    node('toggleSpeakersOptions').fire('click');
    assert.equal(node('speakers').checked, true);
    assert.equal(node('speakersOptions').hidden, true);
    node('apiKey').value = '';
    node('apiKey').fire('input');
    assert.equal(node('toggleSummaryOptions').disabled, true);
    node('toggleSummaryOptions').fire('click');
    assert.equal(node('optSummary').checked, false);
});

test('ordinary preferences restore in the browser without selecting optional analyses', () => {
    const node = setupKeyOptions('sk-test', '', {
        jbg_model: 'model-b',
        jbg_fast_engine: 'false',
        jbg_transcription_accuracy: 'hog',
        jbg_transcription_format: 'speakers',
        jbg_encryption: 'false',
        jbg_summary: 'true',
    });
    node.fillModelMenu(['model-a', 'model-b'], 'model-a');
    assert.equal(node('modelSelect').value, 'model-b');
    assert.equal(node('accuracySelect').value, 'hog');
    assert.equal(node('fastEngine').checked, false);
    assert.equal(node('speakers').checked, true);
    assert.equal(node('raw').checked, false);
    assert.equal(node('speakersOptions').hidden, true);
    assert.equal(node('toggleSpeakersOptions').attrs['aria-expanded'], 'false');
    assert.equal(node('enableEncryption').checked, true);
    for (const id of ['optSummary', 'optQuestions', 'optCustom']) assert.equal(node(id).checked, false);
});

test('removed model and invalid stored settings use current defaults', () => {
    const node = setupKeyOptions('sk-test', '', {
        jbg_model: 'removed',
        jbg_fast_engine: 'unknown',
        jbg_transcription_accuracy: 'unknown',
        jbg_transcription_format: 'retired',
    });
    node.fillModelMenu(['model-a', 'model-b'], 'model-b');
    assert.equal(node('modelSelect').value, 'model-b');
    assert.equal(node('accuracySelect').value, 'medel');
    assert.equal(node('fastEngine').checked, true);
    assert.equal(node('raw').checked, true);
    node.fillModelMenu(['model-a', 'model-b'], 'not-in-menu');
    assert.equal(node('modelSelect').value, 'model-a');
});

test('stored model-dependent formats require a key and do not auto-select when it is entered', () => {
    for (const format of ['marked', 'speakers']) {
        const node = setupKeyOptions('', '', { jbg_transcription_format: format });
        assert.equal(node('raw').checked, true);
        assert.equal(node(format).checked, false);
        assert.equal(node(format).disabled, true);
        assert.equal(node.storage.get('jbg_transcription_format'), format);
        node('apiKey').value = 'sk-test';
        node('apiKey').fire('input');
        assert.equal(node(format).checked, false);
        assert.equal(node(format).disabled, false);
        node(format).checked = true;
        node(format).fire('change');
        assert.equal(node.storage.get('jbg_transcription_format'), format);
        node('apiKey').value = '';
        node('apiKey').fire('input');
        assert.equal(node('raw').checked, true);
        assert.equal(node.storage.get('jbg_transcription_format'), format);
    }
    const node = setupKeyOptions('', '', { jbg_transcription_format: 'timestamps' });
    assert.equal(node('timestamps').checked, true);
});

test('changing preferences saves them and new page restores the same values', () => {
    const node = setupKeyOptions('sk-test', '', {});
    node.fillModelMenu(['model-a', 'model-b'], 'model-a');
    node('modelSelect').value = 'model-b';
    node('modelSelect').fire('change');
    node('accuracySelect').value = 'bas';
    node('accuracySelect').fire('change');
    node('fastEngine').checked = false;
    node('fastEngine').fire('change');
    node('toggleSpeakersOptions').fire('click');
    assert.equal(node.storage.get('jbg_transcription_format'), 'speakers');
    node('timestamps').checked = true;
    node('timestamps').fire('change');
    assert.deepEqual(Object.fromEntries(node.storage), {
        jbg_model: 'model-b',
        jbg_transcription_accuracy: 'bas',
        jbg_fast_engine: 'false',
        jbg_transcription_format: 'timestamps',
    });
    const reloaded = setupKeyOptions('sk-test', '', Object.fromEntries(node.storage));
    reloaded.fillModelMenu(['model-a', 'model-b'], 'model-a');
    assert.equal(reloaded('modelSelect').value, 'model-b');
    assert.equal(reloaded('accuracySelect').value, 'bas');
    assert.equal(reloaded('fastEngine').checked, false);
    assert.equal(reloaded('timestamps').checked, true);
});

function promptTransferFile(prompts, version = 1) {
    return new Blob([JSON.stringify({ format: 'jbg-saved-prompts', version, prompts })]);
}
function storedPrompts(s, key) {
    return JSON.parse(s.storage.get('jbg_saved_prompts_' + key) || '[]');
}

test('export contains all named prompt types only and round-trips into an empty editor', async () => {
    const s = setupCustomEditor('Current draft');
    const prompts = {};
    for (const key of ['summary', 'questions', 'speakers', 'custom']) {
        prompts[key] = [{ name: 'Test åäö', text: key + ' text' }];
        s.storage.set('jbg_saved_prompts_' + key, JSON.stringify(prompts[key]));
    }
    s.storage.set('jbg_api_key', 'not included');
    s.storage.set('jbg_model', 'not included');
    s.toggle(); s.edit();
    s.text.value = 'Unsaved edits';
    assert.equal(s.node('exportSavedPrompts').disabled, false);
    s.exportPrompts();
    assert.equal(s.exports.length, 1);
    const { filename, blob } = s.exports[0];
    assert.equal(filename, 'transkriberingshjalpen-promptinstruktioner.json');
    assert.equal(blob.type, 'application/json');
    assert.deepEqual(JSON.parse(await blob.text()), { format: 'jbg-saved-prompts', version: 1, prompts });

    const destination = setupCustomEditor();
    destination.toggle(); destination.edit();
    assert.equal(destination.node('exportSavedPrompts').disabled, true);
    assert.equal(destination.node('importSavedPrompts').disabled, false);
    await destination.importFile(blob);
    for (const key of Object.keys(prompts)) assert.deepEqual(storedPrompts(destination, key), prompts[key]);
    assert.equal(destination.node('exportSavedPrompts').disabled, false);
    assert.equal(destination.node('promptEditorSaved').hidden, false);
    assert.equal(destination.node('importSavedPromptsFile').value, '');
    assert.equal(destination.appliedText(), '');
    assert.equal(destination.text.value, '');
    assert.equal(destination.checkbox.checked, true);
    assert.equal(destination.node('button').disabled, true);
    destination.select('Test åäö'); destination.apply();
    assert.equal(destination.appliedText(), 'custom text');
});

for (const replaceConflicts of [false, true]) {
    test('import merges named prompts with overwrite choice ' + replaceConflicts, async () => {
        const s = setupCustomEditor('Original', [
            { name: 'Existing', text: 'Original' },
            { name: 'Identical', text: 'Same' },
        ], 'Existing', { replaceConflicts });
        s.toggle(); s.edit();
        const file = promptTransferFile({
            custom: [
                { name: 'Existing', text: 'Changed' },
                { name: 'Identical', text: 'Same' },
                { name: 'New', text: 'New text' },
            ],
            summary: [{ name: 'Existing', text: 'Other type' }],
        });
        await s.importFile(file);
        assert.equal(s.confirmations.length, 1);
        assert.match(s.confirmations[0], /Anpassad analys: Existing/);
        assert.deepEqual(storedPrompts(s, 'custom'), [
            { name: 'Existing', text: replaceConflicts ? 'Changed' : 'Original' },
            { name: 'Identical', text: 'Same' },
            { name: 'New', text: 'New text' },
        ]);
        assert.deepEqual(storedPrompts(s, 'summary'), [{ name: 'Existing', text: 'Other type' }]);
        assert.equal(s.appliedText(), 'Original');
        assert.equal(s.text.value, 'Original');
        assert.equal(s.node('savedPromptSelect').value, replaceConflicts ? '' : 'Existing');
        assert.match(s.node('promptTransferStatus').textContent, replaceConflicts ? /2 nya, 1 ersatta, 1 oförändrade/ : /2 nya, 0 ersatta, 2 oförändrade/);
        if (replaceConflicts) {
            await s.importFile(file);
            assert.equal(s.confirmations.length, 1);
            assert.match(s.node('promptTransferStatus').textContent, /0 nya, 0 ersatta, 4 oförändrade/);
        }
    });
}

test('malformed, unsupported, duplicate, excessive or unreadable imports leave storage unchanged', async () => {
    const s = setupCustomEditor('Current', [{ name: 'Existing', text: 'Original' }]);
    s.toggle(); s.edit();
    const before = [...s.storage];
    const valid = [{ name: 'Valid', text: 'Text' }];
    const invalidLists = [
        null, [{ name: 'A', text: '' }], [{ name: ' ', text: 'X' }],
        [{ name: 'A', text: 123 }], [{ name: 'x'.repeat(61), text: 'X' }],
        [{ name: 'A', text: 'x'.repeat(20001) }],
        [{ name: 'A', text: 'X' }, { name: ' A ', text: 'Y' }],
        Array.from({ length: 21 }, (_, i) => ({ name: 'N' + i, text: 'X' })),
        Array.from({ length: 20 }, (_, i) => ({ name: 'N' + i, text: 'X' })),
    ];
    const files = [
        new Blob(['not JSON']),
        promptTransferFile({ custom: valid }, 2),
        promptTransferFile({ custom: valid, unknown: valid }),
        ...invalidLists.map(custom => promptTransferFile({ summary: valid, custom })),
        { size: 13 * 1024 * 1024, text: async () => assert.fail('must not read oversized file') },
        { size: 10, text: async () => { throw new Error('read error'); } },
    ];
    for (const file of files) {
        await s.importFile(file);
        assert.equal(s.node('promptTransferStatus').attrs['data-kind'], 'error');
        assert.equal(s.node('importSavedPrompts').disabled, false);
        assert.deepEqual([...s.storage], before);
        assert.equal(s.appliedText(), 'Current');
    }
    assert.equal(s.confirmations.length, 0);
});

test('closing editor during file read prevents delayed import', async () => {
    const s = setupCustomEditor();
    s.toggle(); s.edit();
    let finish;
    const pending = s.importFile({ size: 1, text: () => new Promise(resolve => { finish = resolve; }) });
    s.cancel(); s.edit();
    finish(await promptTransferFile({ custom: [{ name: 'New', text: 'Text' }] }).text());
    await pending;
    assert.deepEqual(storedPrompts(s, 'custom'), []);
    assert.equal(s.node('importSavedPrompts').disabled, false);
    assert.equal(s.node('promptTransferStatus').hidden, true);
});

test('storage quota error reports partial import and refreshes available saved prompts', async () => {
    const s = setupCustomEditor('', [], '', { failKey: 'jbg_saved_prompts_custom' });
    s.toggle(); s.edit();
    const list = [{ name: 'New', text: 'Text' }];
    await s.importFile(promptTransferFile({ summary: list, custom: list }));
    assert.deepEqual(storedPrompts(s, 'summary'), list);
    assert.deepEqual(storedPrompts(s, 'custom'), []);
    assert.equal(s.node('promptTransferStatus').attrs['data-kind'], 'error');
    assert.match(s.node('promptTransferStatus').textContent, /1 nya och 0 ersatta sparades före felet/);
    assert.equal(s.node('exportSavedPrompts').disabled, false);
});
