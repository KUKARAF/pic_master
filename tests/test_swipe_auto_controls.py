"""Shared swipe-stack controls: buffer-size slider + auto-approve (macro + app.js helper)."""
import json
import pathlib
import shutil
import subprocess

import jinja2
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent / 'media_manager'
TEMPLATES = ROOT / 'templates'


def _render(prefix='tag', thr=0.65):
    env = jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES)))
    tpl = env.from_string("{% import '_macros.html' as m %}{{ m.swipe_controls(prefix, thr) }}")
    return tpl.render(prefix=prefix, thr=thr)


def test_macro_renders_both_controls_off_by_default():
    html = _render('tag')
    for suffix in ('buffer-size-slider', 'buffer-size-value', 'auto-approve-toggle',
                   'auto-approve-threshold', 'auto-approve-note', 'auto-approve-countdown'):
        assert f'id="tag-{suffix}"' in html
    assert 'value="0.65"' in html
    # the toggle must never be rendered pre-checked
    assert 'id="tag-auto-approve-toggle" checked' not in html and 'checked' not in html
    # "Skip timeout" is rendered, unticked and disabled (enabled only while auto-approve is on)
    assert 'id="tag-skip-timeout-toggle"' in html
    assert 'id="tag-skip-timeout-label"' in html
    assert 'id="tag-skip-timeout-toggle" checked' not in html
    assert 'id="tag-skip-timeout-toggle" disabled' in html
    assert 'Approve matches instantly instead of after a 3 s countdown' in html


@pytest.mark.parametrize('page,prefix', [('search.html', 'tag'), ('set_detail.html', 'set'),
                                         ('category_detail.html', 'category'),
                                         ('location_detail.html', 'location'),
                                         ('studio_detail.html', 'studio')])
def test_pages_use_shared_controls(page, prefix):
    src = (TEMPLATES / page).read_text()
    assert f"macros.swipe_controls('{prefix}', 0.65)" in src
    assert f"prefix: '{prefix}'" in src and 'wireSwipeAutoControls' in src
    assert 'swipeCtl.onTopCardChange' in src and 'swipeCtl.bufferSize()' in src


@pytest.mark.parametrize('page', ['search.html', 'set_detail.html', 'category_detail.html',
                                  'location_detail.html', 'studio_detail.html'])
def test_pages_render_via_jinja_parse(page):
    jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES))).get_template(page)


@pytest.mark.parametrize('page,call,prefix,kind,auto', [
    ('cleanup_person.html', "macros.swipe_controls('cl', 0.65, buffer=True, auto=False)", 'cl', 'cleanup_person', False),
    ('split_person.html', "macros.swipe_controls('split', 0.65, buffer=True, auto=False)", 'split', 'split_person', False),
    ('find_person_body.html', "macros.swipe_controls('find-body', 0.65)", 'find-body', 'find_person_body', True),
])
def test_person_swipe_pages_use_shared_controls(page, call, prefix, kind, auto):
    src = (TEMPLATES / page).read_text()
    assert call in src
    assert f"prefix: '{prefix}', kind: '{kind}'" in src
    assert 'swipeCtl.onTopCardChange' in src and 'swipeCtl.bufferSize()' in src
    assert 'wireBufferSizeSlider' not in src  # the macro owns the buffer slider ids now
    assert ('auto=False' not in call) is auto  # mutating pages must opt out of auto-approve


def test_mutating_person_pages_never_auto_approve():
    for page in ('cleanup_person.html', 'split_person.html'):
        src = (TEMPLATES / page).read_text()
        assert 'auto-approve-toggle' not in src and 'getScore' not in src


@pytest.mark.parametrize('page', ['cleanup_person.html', 'split_person.html', 'find_person_body.html'])
def test_person_pages_render_via_jinja_parse(page):
    jinja2.Environment(loader=jinja2.FileSystemLoader(str(TEMPLATES))).get_template(page)


def test_set_detail_member_check_uses_real_sets_field():
    src = (TEMPLATES / 'set_detail.html').read_text()
    assert 'card.is_member' not in src and 'already_member' not in src and 'card.in_set' not in src
    assert 'card.sets' in src


@pytest.mark.skipif(not shutil.which('node'), reason='node not installed')
def test_helper_safety_behaviour_in_node(tmp_path):
    js = r"""
const fs = require('fs');
const els = {};
function el(id, extra) { const e = Object.assign({id, style:{}, listeners:{}, value:'', checked:false,
  textContent:'', innerHTML:'', firstChild:null, min:'10', max:'200', tagName:'INPUT', type:'text',
  addEventListener(t, f){ (this.listeners[t] = this.listeners[t]||[]).push(f); },
  querySelector(){ return null; }}, extra||{}); els[id]=e; return e; }
['buffer-size-slider','buffer-size-value','auto-approve-toggle','auto-approve-threshold',
 'auto-approve-note','auto-approve-countdown'].forEach(n => el('p-'+n));
els['p-auto-approve-toggle'].type='checkbox'; els['p-auto-approve-threshold'].type='number';
els['p-auto-approve-threshold'].value='0.65'; els['p-auto-approve-toggle'].checked = true; // must be reset
global.document = { getElementById: id => els[id] || null, activeElement: null };
global.localStorage = { _d:{}, getItem(k){return this._d[k]??null;}, setItem(k,v){this._d[k]=String(v);} };
global.window = global;
let timers = [];
global.setTimeout = (f, ms) => { timers.push(f); return timers.length; };
global.clearTimeout = (h) => { timers[h-1] = null; };
global.setInterval = () => 0; global.clearInterval = () => {};
const src = fs.readFileSync(process.argv[2], 'utf8');
const a = src.indexOf('window.wireSwipeAutoControls = function');
const b = src.indexOf('// A plain <input type="range"> mirroring', a);
new Function(src.slice(a, b))();
let decided = 0; let top = null;
const stack = { decide: () => { decided++; }, getTopCard: () => top, setBufferSize(){} };
const ctl = window.wireSwipeAutoControls({ prefix:'p', kind:'t', getStack: () => stack,
  isMember: c => !!c.member });
const out = {};
out.toggleResetOff = els['p-auto-approve-toggle'].checked === false;
const fire = (card) => { timers = []; top = card; ctl.onTopCardChange(card); const f = timers.filter(Boolean).pop(); if (f) f(); return decided; };
// toggle off -> nothing
out.offNoFire = fire({score:0.9}) === 0;
els['p-auto-approve-toggle'].checked = true;
out.above = fire({score:0.9}) === 1;
out.below = fire({score:0.5}) === 1;
out.noScore = fire({}) === 1;
out.member = fire({score:0.9, member:true}) === 1;
document.activeElement = { tagName:'INPUT', type:'text' };
out.focused = fire({score:0.9}) === 1;
document.activeElement = null;
// hard cap
decided = 0;
for (let i = 0; i < 60; i++) fire({score:0.9});
out.cap = decided === 49;
out.capToggleOff = els['p-auto-approve-toggle'].checked === false;
console.log(JSON.stringify(out));
"""
    f = tmp_path / 't.js'
    f.write_text(js)
    r = subprocess.run(['node', str(f), str(ROOT / 'static' / 'app.js')],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert all(out.values()), out


@pytest.mark.skipif(not shutil.which('node'), reason='node not installed')
def test_helper_skip_timeout_in_node(tmp_path):
    js = r"""
const fs = require('fs');
const els = {};
function el(id, extra) { const e = Object.assign({id, style:{}, listeners:{}, value:'', checked:false,
  disabled:false, textContent:'', innerHTML:'', firstChild:null, min:'10', max:'200', tagName:'INPUT', type:'text',
  addEventListener(t, f){ (this.listeners[t] = this.listeners[t]||[]).push(f); },
  querySelector(){ return null; }}, extra||{}); els[id]=e; return e; }
['buffer-size-slider','buffer-size-value','auto-approve-toggle','auto-approve-threshold',
 'auto-approve-note','auto-approve-countdown','skip-timeout-toggle','skip-timeout-label'].forEach(n => el('p-'+n));
els['p-auto-approve-toggle'].type='checkbox'; els['p-skip-timeout-toggle'].type='checkbox';
els['p-auto-approve-threshold'].type='number'; els['p-auto-approve-threshold'].value='0.65';
els['p-auto-approve-toggle'].checked = true; // must be reset on load
els['p-skip-timeout-toggle'].checked = true; // must be reset on load
global.document = { getElementById: id => els[id] || null, activeElement: null };
global.localStorage = { _d:{}, getItem(k){return this._d[k]??null;}, setItem(k,v){this._d[k]=String(v);} };
global.window = global;
let timers = [];
global.setTimeout = (f, ms) => { timers.push({f, ms}); return timers.length; };
global.clearTimeout = (h) => { if (timers[h-1]) timers[h-1].f = null; };
global.setInterval = () => 0; global.clearInterval = () => {};
const src = fs.readFileSync(process.argv[2], 'utf8');
const a = src.indexOf('window.wireSwipeAutoControls = function');
const b = src.indexOf('// A plain <input type="range"> mirroring', a);
new Function(src.slice(a, b))();
let decided = 0; let top = null;
const stack = { decide: () => { decided++; }, getTopCard: () => top, setBufferSize(){} };
const ctl = window.wireSwipeAutoControls({ prefix:'p', kind:'t', getStack: () => stack,
  isMember: c => !!c.member });
const flush = async () => { for (let i = 0; i < 5; i++) await Promise.resolve(); };
const live = () => timers.filter(t => t.f);
const out = {};
out.skipResetOff = els['p-skip-timeout-toggle'].checked === false && els['p-skip-timeout-toggle'].disabled === true;
out.labelHiddenOff = els['p-skip-timeout-label'].style.display === 'none';
async function run(card) { timers = []; top = card; ctl.onTopCardChange(card); await flush(); return live(); }
(async () => {
  // auto-approve on, skip off -> countdown timer of 3000 ms, nothing decided yet
  els['p-auto-approve-toggle'].checked = true;
  els['p-skip-timeout-toggle'].disabled = false;
  let l = await run({score:0.9});
  out.offUsesTimer = l.length === 1 && l[0].ms === 3000 && decided === 0;
  const fired = l.length ? (l[0].f(), decided) : -1;
  out.offFiresAfterTimer = fired === 1;
  // skip on -> approve without any timer
  decided = 0;
  els['p-skip-timeout-toggle'].checked = true;
  l = await run({score:0.9});
  out.skipNoTimer = l.length === 0 && decided === 1;
  out.skipNoCountdownEl = els['p-auto-approve-countdown'].style.display !== '';
  // guards still apply with skip on
  decided = 0;
  await run({score:0.5}); await run({}); await run({score:0.9, member:true});
  document.activeElement = { tagName:'INPUT', type:'text' };
  await run({score:0.9}); document.activeElement = null;
  out.skipGuards = decided === 0;
  // skip on with auto-approve off -> never fires
  els['p-auto-approve-toggle'].checked = false;
  await run({score:0.9});
  out.autoOffNoFire = decided === 0;
  els['p-auto-approve-toggle'].checked = true;
  // cap trips with skip on: both toggles untick
  decided = 0;
  els['p-auto-approve-toggle'].listeners.change.forEach(f => f()); // real change handler resets the streak
  for (let i = 0; i < 60; i++) await run({score:0.9});
  out.capTrips = decided === 50;
  out.capUnticksBoth = els['p-auto-approve-toggle'].checked === false && els['p-skip-timeout-toggle'].checked === false;
  out.capHidesSkip = els['p-skip-timeout-label'].style.display === 'none';
  console.log(JSON.stringify(out));
})();
"""
    f = tmp_path / 'skip.js'
    f.write_text(js)
    r = subprocess.run(['node', str(f), str(ROOT / 'static' / 'app.js')],
                       capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert all(out.values()), out
