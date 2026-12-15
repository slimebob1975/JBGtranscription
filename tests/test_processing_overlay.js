// Run with: node --test tests/test_processing_overlay.js
const { test } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const source = fs.readFileSync(path.join(__dirname, '../static/javascript/script.js'), 'utf8');
const lifecycle = source.slice(source.indexOf('// The timer covers preparation'));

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
        document: { getElementById: node, querySelectorAll: s => s.includes('fieldset') ? [panel] : [node('radio')],
            querySelector: () => ({ value: 'raw' }), body: { appendChild() {} },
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
    vm.runInContext(lifecycle, context);
    return { node, panel, calls, timers, alerts, filenames, context, retry: () => vm.runInContext('retryDownloadResult()', context), upload: () => vm.runInContext('uploadFile()', context),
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
});
test('validation does not start overlay', async () => {
    const s = setup([], { missingFile: true }); await s.upload();
    await s.retry();
    assert.equal(s.node('retryDownload').hidden, true);
    assert.equal(s.node('button').hidden, false);
    assert.equal(s.alerts.length, 1); assert.equal(s.calls.length, 0);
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
    assert.equal(s.node('retryDownload').hidden, name !== 'download HTTP error');
    assert.equal(s.node('button').hidden, name === 'download HTTP error');
    if (name !== 'download HTTP error') {
        const count = s.calls.length;
        await s.retry();
        assert.equal(s.calls.length, count);
    }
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
});

// The API-key controls are independent of network requests and the prompt
// editor's stored texts. Exercise the same setup function used on page load.
function setupKeyOptions(key = '') {
    const nodes = new Map();
    function node(id) {
        if (!nodes.has(id)) nodes.set(id, {
            checked: false, disabled: false, hidden: false, value: '',
            events: {}, addEventListener(event, callback) { this.events[event] = callback; },
            fire(event) { this.events[event](); },
        });
        return nodes.get(id);
    }
    const radios = ['raw', 'timestamps', 'marked', 'speakers'].map(value => {
        const radio = node(value);
        radio.value = value;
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
    const context = vm.createContext({ document: {
        getElementById: node,
        querySelectorAll: () => radios,
        querySelector(selector) {
            if (selector.endsWith(':checked')) return radios.find(r => r.checked) || null;
            return node(selector.match(/value="([^"]+)"/)[1]);
        },
    } });
    const setupSource = source.slice(source.indexOf('function setUpApiKeyOptions()'),
        source.indexOf('document.addEventListener("DOMContentLoaded"'));
    vm.runInContext(setupSource + '\nsetUpApiKeyOptions();', context);
    return node;
}

test('no API key disables all model-dependent choices at initial load', () => {
    const node = setupKeyOptions('   ');
    for (const id of ['optSummary', 'optQuestions', 'optCustom', 'modelSelect', 'marked', 'speakers',
        'summaryStyle', 'openSummaryEditor', 'openQuestionsEditor', 'openSpeakersEditor']) {
        assert.equal(node(id).disabled, true, id);
    }
    for (const id of ['raw', 'timestamps']) assert.equal(node(id).disabled, false);
    for (const id of ['summaryOptions', 'questionsOptions', 'speakersOptions']) assert.equal(node(id).hidden, true);
    assert.equal(node('apiKeyHint').hidden, false);
});

test('saved API key and adding/removing a key update selections and editor visibility', () => {
    const node = setupKeyOptions('sk-test');
    const aiIds = ['optSummary', 'optQuestions', 'optCustom', 'modelSelect', 'marked', 'speakers'];
    for (const id of aiIds) assert.equal(node(id).disabled, false, id);
    assert.equal(node('apiKeyHint').hidden, true);
    node('optSummary').checked = true;
    node('optSummary').fire('change');
    node('optQuestions').checked = true;
    node('optQuestions').fire('change');
    node('optCustom').checked = true;
    node('speakers').checked = true;
    node('speakers').fire('change');
    for (const id of ['summaryOptions', 'questionsOptions', 'speakersOptions']) assert.equal(node(id).hidden, false);
    for (const id of ['summaryStyle', 'openSummaryEditor', 'openQuestionsEditor', 'openSpeakersEditor']) {
        assert.equal(node(id).disabled, false);
    }
    node('apiKey').value = ' ';
    node('apiKey').fire('input');
    for (const id of aiIds) assert.equal(node(id).disabled, true, id);
    for (const id of ['optSummary', 'optQuestions', 'optCustom', 'speakers']) assert.equal(node(id).checked, false);
    assert.equal(node('raw').checked, true);
    for (const id of ['summaryOptions', 'questionsOptions', 'speakersOptions']) assert.equal(node(id).hidden, true);
    for (const id of ['summaryStyle', 'openSummaryEditor', 'openQuestionsEditor', 'openSpeakersEditor']) {
        assert.equal(node(id).disabled, true);
    }
    node('apiKey').value = 'sk-test';
    node('apiKey').fire('change');
    for (const id of aiIds) assert.equal(node(id).disabled, false, id);
    for (const id of ['optSummary', 'optQuestions', 'optCustom']) assert.equal(node(id).checked, false);
    assert.equal(node('apiKeyHint').hidden, true);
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
