"""Nav search is ONE unified query bar: it calls POST /api/search/unified and no
longer carries the old two-engine UI (tag palette with facet chips + the
SigLIP semantic mode toggle). Template/JS string assertions, same style as the
other front-end guards: the markup and the script are read straight from disk.
"""
from pathlib import Path

from media_manager import web

TEMPLATES = Path(web.__file__).parent / 'templates'
STATIC = Path(web.__file__).parent / 'static'


def _read(p):
    return p.read_text(encoding='utf-8')


def test_nav_bar_markup_has_one_input_and_syntax_hint():
    html = _read(TEMPLATES / 'base.html')
    assert 'id="nav-search-btn"' in html
    assert html.count('id="palette-input"') == 1
    # Syntax hint in the placeholder and the footer.
    assert 'placeholder="@person #tag category:x set:x not' in html
    assert 'set:"x y" · not / - excludes' in html
    # Result paging and the interpretation/notice slots the JS fills.
    assert 'id="palette-more-btn"' in html
    assert 'id="palette-applied"' in html
    assert 'id="palette-notice"' in html


def test_old_two_engine_markup_removed_from_nav_search():
    html = _read(TEMPLATES / 'base.html')
    for gone in ('palette-mode-btn', 'palette-semantic-note', 'palette-suggestions',
                 'palette-hasloc-btn', 'palette-viewall', 'palette-body', 'palette-left'):
        assert gone not in html, gone
    assert 'Tab switch tags/semantic' not in html


def test_nav_search_js_uses_unified_endpoint_only():
    js = _read(STATIC / 'app.js')
    assert "fetch('/api/search/unified'" in js
    # The old palette/semantic paths are gone from the nav search.
    for gone in ('/api/search-palette', '/api/search-ids', '/api/search/siglip-text',
                 'paletteCandidates', 'semanticMode', "'/semantic?q='", 'nav-search-input',
                 'openSemanticAsQueue', 'computeSuggestions'):
        assert gone not in js, gone


def test_nav_search_js_opens_queue_from_loaded_results():
    js = _read(STATIC / 'app.js')
    # Results are paged: Load more appends with the server's offset cursor.
    assert "offset: current.nextOffset" in js
    assert "palette-more-btn" in js
    # Clicking a result opens the viewer on the loaded list (no second round trip).
    assert "sessionStorage.setItem('photoQueue'" in js
    assert 'e.stopPropagation();' in js
