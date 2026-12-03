"""Swipe suggestion load failures are visible + recoverable, never the "no suggestions" empty state."""
import json
import pathlib
import re
import shutil
import subprocess

import jinja2
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent / 'media_manager'
TEMPLATES = ROOT / 'templates'
STATIC = ROOT / 'static'

# The swallow pattern: a failed response turned into an empty card list, or a catch that
# launches an empty stack. Any of these hides a server error as "nothing left to review".
SWALLOW_PATTERNS = (
    'r.ok ? r.json() : { cards: [] }',
    'r.ok ? r.json() : {cards: []}',
    'r.ok ? r.json() : {cards: []}',
    '{ cards: [] }',
    '{cards: []}',
    'launchStack([]);\n  }',
    '.catch(function() { launchStack([]); })',
)

SWIPE_PAGES = ['set_detail.html', 'location_detail.html', 'feed.html', 'find_person.html',
               'search.html', 'category_detail.html', 'studio_detail.html', 'cleanup_person.html',
               'split_person.html', 'find_person_body.html']


def _src(name):
    return (TEMPLATES / name).read_text() if (TEMPLATES / name).exists() else (STATIC / name).read_text()


@pytest.mark.parametrize('name', SWIPE_PAGES + ['../static/swipe-core.js', '../static/app.js'])
def test_no_swallow_pattern(name):
    src = _src(name)
    for pat in SWALLOW_PATTERNS:
        assert pat not in src, f'{name} still swallows a failed suggestions load: {pat!r}'


@pytest.mark.parametrize('name', ['set_detail.html', 'location_detail.html'])
def test_self_fetching_pages_use_shared_helpers(name):
    src = _src(name)
    assert 'window.swipeFetchJson(' in src
    assert 'window.swipeShowLoadError(' in src and 'window.swipeReportLoadError(err)' in src
    # the failed first load retries the same fetch, it does not launch an empty stack
    assert 'swipeShowLoadError(document.getElementById(' in src


def test_set_detail_failure_is_error_not_empty_state():
    src = _src('set_detail.html')
    start = src.index('function fetchAndLaunch()')
    body = src[start:start + 700]
    assert 'emptyStateHtml' not in body
    assert 'launchStack([])' not in body
    assert "'set-swipe-stack'" in body and 'fetchAndLaunch' in body


def test_feed_prompt_stream_uses_shared_helper():
    src = _src('feed.html')
    assert 'window.swipeFetchJson(' in src and 'swipeReportLoadError' in src
    assert "Failed: ' + e.message" in src


def test_find_person_calibration_shows_error_in_stack():
    src = _src('find_person.html')
    assert 'window.swipeFetchJson(idBase() + \'/calibration-batch' in src
    assert "window.swipeShowLoadError(document.getElementById('calib-swipe-stack'), err, runRound)" in src


def test_swipe_core_handles_load_errors():
    src = _src('swipe-core.js')
    assert 'window.swipeFetchJson(url' in src
    assert 'window.swipeReportLoadError(failed)' in src
    assert 'window.swipeShowLoadError(stackEl, loadError, retryLoad)' in src
    # a failed refill with cards on screen must not clear them
    assert 'queue = []' not in src.split('function retryLoad')[1].split('function sendRequest')[0]


def test_app_js_defines_shared_helpers():
    src = _src('app.js')
    for name in ('window.swipeFetchJson = ', 'window.swipeReportLoadError = ', 'window.swipeShowLoadError = '):
        assert src.count(name) == 1


@pytest.mark.parametrize('page', ['set_detail.html', 'location_detail.html', 'feed.html', 'find_person.html'])
def test_touched_pages_render_via_jinja_parse(page):
    jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES))).get_template(page)


@pytest.mark.skipif(not shutil.which('node'), reason='node not installed')
@pytest.mark.parametrize('page', ['set_detail.html', 'location_detail.html', 'feed.html', 'find_person.html'])
def test_touched_inline_scripts_parse(page, tmp_path):
    src = _src(page)
    # inline (no src=) script bodies; Jinja expressions are replaced by a JS literal
    blocks = re.findall(r'<script>(.*?)</script>', src, flags=re.S)
    assert blocks
    for i, body in enumerate(blocks):
        body = re.sub(r'\{%.*?%\}', '', body, flags=re.S)
        body = re.sub(r'\{\{.*?\}\}', '0', body, flags=re.S)
        f = tmp_path / f'{page}.{i}.js'
        f.write_text(body)
        r = subprocess.run(['node', '--check', str(f)], capture_output=True, text=True, timeout=30)
        assert r.returncode == 0, f'{page} inline script {i}: {r.stderr}'


@pytest.mark.skipif(not shutil.which('node'), reason='node not installed')
def test_swipe_helpers_and_stack_in_node(tmp_path):
    js = r"""
const fs = require('fs');
const appSrc = fs.readFileSync(process.argv[2], 'utf8');
const coreSrc = fs.readFileSync(process.argv[3], 'utf8');
const a = appSrc.indexOf('window.swipeFetchJson = async function');
const b = appSrc.indexOf('// Shared swipe-card metadata line');
global.window = global;
new Function(appSrc.slice(a, b))();
const errors = []; console.error = (...args) => errors.push(args);
const toasts = [];
window.showToast = (msg, type) => toasts.push([String(msg), type]);

function mkEl(tag) {
  return {
    tagName: String(tag).toUpperCase(), children: [], style: {}, dataset: {}, className: '', listeners: {},
    textContent: '', _html: '', attrs: {}, disabled: false, type: '',
    get innerHTML() { return this._html; },
    set innerHTML(v) { this._html = String(v); this.children = []; },
    appendChild(c) { this.children.push(c); return c; },
    setAttribute(k, v) { this.attrs[k] = v; },
    addEventListener(t, f) { (this.listeners[t] = this.listeners[t] || []).push(f); },
    querySelector() { return null; }, querySelectorAll() { return []; },
    setPointerCapture() {}, releasePointerCapture() {}, remove() {},
  };
}
const els = {};
els.stack = mkEl('div'); els.confirm = mkEl('button'); els.reject = mkEl('button');
global.document = {
  getElementById: (id) => els[id === 'sw' ? 'stack' : id] || null,
  createElement: (t) => mkEl(t), addEventListener() {}, body: mkEl('body'), activeElement: null,
};
global.CSS = { escape: (s) => String(s) };

let script = [];
const calls = [];
global.fetch = async (url, opts) => {
  calls.push(url);
  const s = script.shift();
  if (s === 'NETWORK') throw new TypeError('Failed to fetch');
  return { ok: s.status >= 200 && s.status < 300, status: s.status,
           json: async () => { if (s.body === undefined) throw new SyntaxError('Unexpected end of JSON'); return s.body; } };
};

const tick = () => new Promise((r) => setImmediate(r));
async function settle() { for (let i = 0; i < 20; i++) await tick(); }
const errBox = () => els.stack.children.find((c) => String(c.className).includes('swipe-load-error')) || null;
const cardCount = () => els.stack.children.filter((c) => String(c.className).includes('swipe-card')).length;
const boxText = (box) => box.children.map((c) => c.textContent).join('|');
function clickRetry() {
  const btn = errBox().children.find((c) => c.tagName === 'BUTTON');
  (btn.listeners.click || []).forEach((f) => f({}));
}

const coreSrcStr = coreSrc;
new Function(coreSrcStr)();
function makeStack(initialCards) {
  return window.initSwipeStack({
    stackElId: 'sw', confirmBtnId: 'confirm', rejectBtnId: 'reject',
    initialCards: initialCards || [], autoStart: true, bufferSize: 10,
    fetchMoreUrl: (known, bk, ba, need) => '/api/suggest?limit=' + need,
    renderCard: (c) => ({ imageUrl: '/t/' + c.ref, questionHtml: 'q', scoreText: '', metaHtml: '', originalUrl: null }),
    onConfirm: () => null, onReject: () => null, onUndo: () => null,
    emptyStateHtml: (el) => { el.innerHTML = '<div class="swipe-empty">EMPTY</div>'; },
  });
}

(async () => {
  const out = {};
  // helper: success returns the parsed body unchanged
  script = [{ status: 200, body: { cards: [1] } }];
  const ok = await window.swipeFetchJson('/x', { method: 'POST' });
  out.helperSuccess = JSON.stringify(ok) === JSON.stringify({ cards: [1] });
  // helper: HTTP error carries status + JSON detail
  script = [{ status: 500, body: { detail: 'boom' } }];
  try { await window.swipeFetchJson('/x'); out.helper500 = false; }
  catch (e) { out.helper500 = e.message === "Couldn't load suggestions (HTTP 500)" && e.status === 500 && e.detail === 'boom'; }
  // helper: HTTP error with a non-JSON body has an empty detail
  script = [{ status: 404 }];
  try { await window.swipeFetchJson('/x'); out.helper404 = false; }
  catch (e) { out.helper404 = e.status === 404 && e.detail === '' && e.message.includes('HTTP 404'); }
  // helper: network failure is an error with status 0
  script = ['NETWORK'];
  try { await window.swipeFetchJson('/x'); out.helperNetwork = false; }
  catch (e) { out.helperNetwork = e.status === 0 && e.message.includes('network error'); }

  // stack: a failed first load shows the error + Retry, reports once, never the empty state
  calls.length = 0;
  script = [{ status: 500, body: { detail: 'boom' } }, { status: 200, body: { cards: [{ ref: 'r1' }] } },
            'NETWORK'];
  makeStack([]);
  await settle();
  out.initialErrorBox = !!errBox();
  out.initialNotEmptyState = !els.stack._html.includes('EMPTY');
  out.initialText = !!errBox() && boxText(errBox()).includes('HTTP 500') && boxText(errBox()).includes('boom');
  out.toastedOnce = toasts.length === 1 && toasts[0][1] === 'error' && toasts[0][0].includes('HTTP 500');
  out.loggedOnce = errors.length === 1;
  // Retry refetches; the success then shows the card, and its refill fails as a second failure
  clickRetry();
  await settle();
  out.retryFetched = calls.length === 3;
  out.retryShowsCard = cardCount() === 1 && !errBox();
  // a failed refill keeps the card on screen: no error box, one more toast, one more log
  out.refillKeepsCard = cardCount() === 1 && !errBox() && toasts.length === 2 && errors.length === 2;

  // stack: a successful empty response is the normal empty state, not an error
  els.stack = mkEl('div');
  toasts.length = 0; errors.length = 0;
  script = [{ status: 200, body: { cards: [] } }];
  makeStack([]);
  await settle();
  out.zeroIsEmptyState = els.stack._html.includes('EMPTY') && !errBox() && toasts.length === 0 && errors.length === 0;
  console.log(JSON.stringify(out));
})().catch((e) => { console.error(e); process.exit(1); });
"""
    f = tmp_path / 'swipe_load.js'
    f.write_text(js)
    r = subprocess.run(['node', str(f), str(STATIC / 'app.js'), str(STATIC / 'swipe-core.js')],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert all(out.values()), out
