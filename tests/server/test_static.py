from fastapi.testclient import TestClient

from figgie.server.app import create_app


def test_index_served():
    r = TestClient(create_app()).get("/")
    assert r.status_code == 200 and "Figgie" in r.text and "app.js" in r.text


def test_static_assets_served():
    c = TestClient(create_app())
    for f in ("app.js", "table.js", "style.css"):
        assert c.get(f"/static/{f}").status_code == 200
