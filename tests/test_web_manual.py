"""The local manual must work without scripts, a CDN or a client-side fetch."""

import re

import pytest
from fastapi.testclient import TestClient

from gmxbuilder import VERSION
from gmxbuilder.web.server import app


@pytest.mark.parametrize(
    ("url", "language", "title", "chapter"),
    [
        ("/docs", "en", "User manual", "1. Introduction"),
        ("/docs?lang=zh-CN", "zh-CN", "用户手册", "1. 认识 GMXBUILDER"),
        ("/docs?lang=en", "en", "User manual", "1. Introduction"),
        ("/redoc", "en", "User manual", "1. Introduction"),
    ],
)
def test_manual_content_under_site_csp(url, language, title, chapter):
    client = TestClient(app)
    response = client.get(url)
    assert response.status_code == 200
    assert "script-src 'self'" in response.headers["content-security-policy"]
    text = response.text
    assert f'<html lang="{language}">' in text
    assert f"<title>GMXBUILDER {VERSION} · {title}</title>" in text
    assert f'src="/static/assets/gmxbuilder-logo-200.webp?v={VERSION}"' in text
    assert 'alt="GMXBUILDER"' in text
    switch = "/docs?lang=zh-CN" if language == "en" else "/docs"
    assert f'href="{switch}"' in text
    assert chapter in text and "<table>" in text
    assert '<h2 id="api">5. HTTP API</h2>' in text
    assert "/api/build/$TASK_ID/queue-status" in text
    assert 'href="/openapi.json"' in text
    assert "<script" not in text and "cdn.jsdelivr.net" not in text
    anchors = re.findall(r'href="#([^"]+)"', text)
    assert len(set(anchors)) >= 9
    for anchor in set(anchors):
        assert text.count(f'id="{anchor}"') == 1
    assert client.get(f"/static/manual.css?v={VERSION}").status_code == 200
    assert client.head(url).status_code == 200


def test_docs_do_not_change_api_discovery_or_accept_file_paths():
    client = TestClient(app)
    schema = client.get("/openapi.json").json()
    assert schema["info"]["version"] == VERSION
    assert "post" in schema["paths"]["/api/build"]
    assert {"/docs", "/redoc"}.isdisjoint(schema["paths"])
    assert client.get("/docs", params={"lang": "../../Private/notes.md"}).status_code == 422
