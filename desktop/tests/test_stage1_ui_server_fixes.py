"""Stage 1 UI/server batch regressions: engagement list carries files,
slash commands persist to chat history, desktop external-link route,
startup title refresh, delegated report links, closed-engagement reopen."""
import os
import re

import pytest
from fastapi.testclient import TestClient

from server.app import app as server_app

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _index_html() -> str:
    with open(os.path.join(_ROOT, "server", "static", "index.html"), encoding="utf-8") as f:
        return f.read()


@pytest.fixture
def client():
    with TestClient(server_app) as c:
        yield c


def test_engagements_list_includes_files(client):
    eng = client.post("/engagements", json={
        "client_name": "List Files Co", "engagement_name": "Files List",
    }).json()
    up = client.post("/upload", data={"engagement_id": eng["id"]},
                     files={"file": ("policy.txt", b"Password policy: rotate every 90 days.", "text/plain")})
    assert up.status_code == 200, up.text
    listed = client.get("/engagements").json()
    entry = next(e for e in listed if e["id"] == eng["id"])
    assert entry["files"] == ["policy.txt"]


def test_slash_command_persisted_to_history(client):
    eng = client.post("/engagements", json={
        "client_name": "Slash Persist Co", "engagement_name": "Persist",
    }).json()
    client.post("/engagements/active", json={"user_id": "local", "engagement_id": eng["id"]})
    try:
        r = client.post("/api/command", json={"text": "/whoami"})
        assert r.status_code == 200
        turns = client.get(f"/chat/history/{eng['id']}").json()["turns"]
        contents = [(t["role"], t["content"]) for t in turns]
        assert ("user", "/whoami") in contents
        assert any(role == "assistant" and "Active engagement" in content
                   for role, content in contents)
    finally:
        client.delete("/engagements/active/local")


def test_desktop_external_link_uses_api_route():
    with open(os.path.join(_ROOT, "desktop", "app.py"), encoding="utf-8") as f:
        src = f.read()
    assert "/api/open-external" in src
    assert "fetch('/open-external'" not in src


def test_index_refreshes_files_on_startup_load():
    html = _index_html()
    m = re.search(r"async function loadEngagements\(\) \{(.*?)\n\}", html, re.DOTALL)
    assert m, "loadEngagements not found"
    assert "refreshFiles()" in m.group(1)


def test_index_report_links_delegated_and_reopen_present():
    html = _index_html()
    assert 'a[href^="/report/download/"]' in html
    assert "closest(" in html
    assert "Reopen engagement" in html
    assert "eng.status === 'closed'" in html or 'eng.status === "closed"' in html
