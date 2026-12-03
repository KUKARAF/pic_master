"""/person/{name} 'Group sets' checkbox is ticked by default (template-level)."""
import os

from fastapi.testclient import TestClient

from media_manager.web import create_app


def test_person_group_sets_checked_by_default(tmp_path):
    os.makedirs(tmp_path / '.media')
    app = create_app(str(tmp_path))
    db, _errors, manual = app.state.dbs
    cs = 'a' * 40
    fid = db.upsert_file_path('alex.jpg', cs, size=10)
    manual.assign_identity_to_photo(cs, 'Alex')
    client = TestClient(app)
    html = client.get('/person/Alex').text
    assert 'id="person-collapse-toggle" checked' in html
    assert 'Group sets' in html and 'Collapse to set' not in html
    # the page's first photo fetch sends collapse=true
    assert 'var collapse = true;' in html
