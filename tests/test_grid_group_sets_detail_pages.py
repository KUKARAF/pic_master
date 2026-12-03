"""Display 'Group sets' on the category and location photo grids (mirrors
tests/test_grid_group_sets.py, which covers the tag page)."""
import os
import re

import pytest
from fastapi.testclient import TestClient

from media_manager.web import create_app


def _cs(name):
    return (name * 12)[:40].ljust(40, 'x')


@pytest.fixture
def env(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    ids = {}

    def add(name):
        cs = _cs(name)
        fid = db.upsert_file_path(name + '.jpg', cs, size=10)
        ids[name] = (fid, cs)

    for n in ('c1', 'c2', 'c3', 'solo'):
        add(n)
    db.conn.commit()
    sa = manual.create_set('Set A', 'Studio A')
    for n in ('c1', 'c2', 'c3'):          # set A has three photos; c3 is not in the category/location
        manual.assign_file_to_set(ids[n][1], sa)
    cat = manual.create_category('Plants')
    loc = manual.create_location('Garden')
    return app, db, manual, ids, sa, cat, loc, TestClient(app)


def _assign(manual, ids, names, cat=None, loc=None):
    for n in names:
        if cat is not None:
            manual.add_file_category(ids[n][1], cat)
        if loc is not None:
            manual.add_file_location(ids[n][1], loc)


def _grid_parts(html, grid_id):
    """(plain grid html, grouped grid html) of a page that renders both renderings."""
    plain = html.split(f'id="{grid_id}"')[1].split('id="results-grid-grouped"')[0]
    grouped = html.split('id="results-grid-grouped"')[1]
    return plain, grouped


# ---- category page ----------------------------------------------------------

def test_category_checkbox_checked_by_default_and_grouped_grid(env):
    _app, _db, manual, ids, sa, cat, _loc, client = env
    _assign(manual, ids, ['c1', 'c2', 'solo'], cat=cat)
    html = client.get(f'/categories/{cat}').text
    assert 'id="category-grid-group-sets" checked' in html
    plain, grouped = _grid_parts(html, 'results-grid')
    # plain grid: every category photo; grouped grid: set A card (c1+c2), solo as a photo
    assert f'data-file-id="{ids["c1"][0]}"' in plain and f'data-file-id="{ids["c2"][0]}"' in plain
    assert f'href="/sets/{sa}"' in grouped and '2 of 3 photo(s)' in grouped
    assert f'data-file-id="{ids["solo"][0]}"' in grouped
    assert f'data-file-id="{ids["c1"][0]}"' not in grouped and f'data-file-id="{ids["c2"][0]}"' not in grouped
    # ticked by default -> the plain grid is the hidden one
    assert re.search(r'id="results-grid"[^>]*\bhidden\b', html)
    # the set card carries no selection checkbox
    card = grouped.split('grid-set-card')[1].split('</div>\n</div>')[0]
    assert 'card-select-checkbox' not in card


def test_category_without_sets_has_no_grouped_grid_or_toggle(env):
    _app, _db, manual, ids, _sa, cat, _loc, client = env
    _assign(manual, ids, ['solo'], cat=cat)          # one photo, no set with >= 2 members here
    html = client.get(f'/categories/{cat}').text
    assert 'id="results-grid-grouped"' not in html
    assert 'category-grid-group-sets' not in html
    assert f'data-file-id="{ids["solo"][0]}"' in html


def test_category_grid_helper_wiring(env):
    _app, _db, manual, ids, _sa, cat, _loc, client = env
    _assign(manual, ids, ['c1', 'c2'], cat=cat)
    html = client.get(f'/categories/{cat}').text
    assert "window.wireGridGroupSets({ prefix: 'category', kind: 'category'" in html
    assert 'getElementById(\'results-grid-grouped\')' in html
    # the swipe 'Group sets' box keeps its own id, separate from the grid box
    assert 'id="category-group-sets"' in html


# ---- location page ----------------------------------------------------------

def test_location_checkbox_checked_by_default_and_grouped_grid(env):
    _app, _db, manual, ids, sa, _cat, loc, client = env
    _assign(manual, ids, ['c1', 'c2', 'solo'], loc=loc)
    html = client.get(f'/locations/{loc}').text
    assert 'id="location-grid-group-sets" checked' in html
    plain, grouped = _grid_parts(html, 'results-grid')
    assert f'data-file-id="{ids["c1"][0]}"' in plain and f'data-file-id="{ids["c2"][0]}"' in plain
    assert f'href="/sets/{sa}"' in grouped and '2 of 3 photo(s)' in grouped
    assert f'data-file-id="{ids["solo"][0]}"' in grouped
    assert f'data-file-id="{ids["c1"][0]}"' not in grouped
    assert re.search(r'id="results-grid"[^>]*\bhidden\b', html)
    card = grouped.split('grid-set-card')[1].split('</div>\n</div>')[0]
    assert 'card-select-checkbox' not in card


def test_location_without_sets_has_no_grouped_grid_or_toggle(env):
    _app, _db, manual, ids, _sa, _cat, loc, client = env
    _assign(manual, ids, ['solo'], loc=loc)
    html = client.get(f'/locations/{loc}').text
    assert 'id="results-grid-grouped"' not in html
    assert 'location-grid-group-sets' not in html


def test_location_grid_helper_wiring(env):
    _app, _db, manual, ids, _sa, _cat, loc, client = env
    _assign(manual, ids, ['c1', 'c2'], loc=loc)
    html = client.get(f'/locations/{loc}').text
    assert "window.wireGridGroupSets({ prefix: 'location', kind: 'location'" in html
    assert 'id="location-group-sets"' in html


# ---- bulk selection unaffected ---------------------------------------------

@pytest.mark.parametrize('page', ['category', 'location'])
def test_detail_grids_have_no_selection_checkboxes(env, page):
    """These grids have no bulk selection: no photo card renders a select checkbox, so a
    grouped view can never hand a hidden photo to a bulk action."""
    _app, _db, manual, ids, _sa, cat, loc, client = env
    if page == 'category':
        _assign(manual, ids, ['c1', 'c2', 'solo'], cat=cat)
        html = client.get(f'/categories/{cat}').text
    else:
        _assign(manual, ids, ['c1', 'c2', 'solo'], loc=loc)
        html = client.get(f'/locations/{loc}').text
    assert 'class="card-select-checkbox"' not in html
    assert 'select-many-btn' not in html
