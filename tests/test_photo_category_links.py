"""Category chips on the /photo/{id} view link to the category's own page
(/categories/<id>), not to /search?category=<name>. Tag/set/person links are
unaffected, and /search?category= itself is still served for other pages."""
import os
import re

import pytest
from fastapi.testclient import TestClient

from media_manager.web import create_app


@pytest.fixture
def env(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    cs = 'c' * 40
    fid = db.upsert_file_path('beach.jpg', cs, size=10)
    cat_id = manual.create_category('Beach Trips')
    manual.add_file_category(cs, cat_id)
    db.conn.commit()
    return app, fid, cat_id, TestClient(app)


def test_photo_page_category_chip_links_to_category_page(env):
    _app, fid, cat_id, client = env
    r = client.get(f'/photo/{fid}')
    assert r.status_code == 200, r.text[:500]
    block = re.search(r'<div id="category-current">(.*?)</div>\s*<button', r.text, re.S)
    assert block, 'category-current block missing'
    assert f'href="/categories/{cat_id}"' in block.group(1)
    assert '/search?category=' not in block.group(1)


def test_search_category_route_still_served(env):
    _app, _fid, _cat_id, client = env
    assert client.get('/search', params={'category': 'Beach Trips'}).status_code == 200


def test_app_js_category_chip_builder_uses_category_page():
    js = open(os.path.join(os.path.dirname(__file__), '..', 'media_manager', 'static', 'app.js'),
              encoding='utf-8').read()
    start = js.index('function buildCategoryChip(category)')
    body = js[start:start + 800]
    assert "'/categories/'" in body
    assert "'/search?category='" in body  # fallback only when no id
