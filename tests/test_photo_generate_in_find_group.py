"""The 🙌 generate-from-photo button is a normal member of the bottom-left find
split pill (not a separately floated stage button). Template/CSS string guards,
same style as the other front-end guards: markup and stylesheet are read from disk.
"""
from pathlib import Path

from media_manager import web

TEMPLATES = Path(web.__file__).parent / 'templates'
STATIC = Path(web.__file__).parent / 'static'


def _read(p):
    return p.read_text(encoding='utf-8')


def test_generate_button_lives_inside_find_split_pill():
    html = _read(TEMPLATES / 'photo.html')
    assert html.count('id="photo-generate-btn"') == 1
    pill_start = html.index('class="stage-pod-btn stage-pod-split find-split"')
    # The pill closes right before the hidden hybrid-search form that follows it.
    pill_end = html.index('<form id="find-by-text-form"')
    btn = html.index('id="photo-generate-btn"')
    assert pill_start < btn < pill_end
    # Rendered as a split segment like its siblings, not a floating stage button.
    assert 'class="split-seg" id="photo-generate-btn"' in html
    assert 'stage-generate' not in html
    assert 'stage-btn-accent' not in html[btn - 200:btn + 200]


def test_floating_generate_css_removed():
    css = _read(STATIC / 'style.css')
    assert '.stage-generate' not in css
