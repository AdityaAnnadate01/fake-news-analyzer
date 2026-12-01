import pytest
import requests

from app import guardian

PAYLOAD = {
    "response": {
        "results": [
            {
                "id": "politics/2026/nov/29/example",
                "webTitle": "An example headline",
                "webUrl": "https://www.theguardian.com/politics/2026/nov/29/example",
                "webPublicationDate": "2026-11-29T10:30:00Z",
                "sectionName": "Politics",
                "fields": {"bodyText": "Some article text."},
            },
            {"id": "no-body", "webTitle": "No body", "fields": {}},
            {"webTitle": "No id", "fields": {"bodyText": "text"}},
        ]
    }
}


def test_parse_results_keeps_only_items_with_id_and_body():
    articles = guardian.parse_results(PAYLOAD)
    assert len(articles) == 1
    a = articles[0]
    assert a["external_id"] == "politics/2026/nov/29/example"
    assert a["title"] == "An example headline"
    assert a["section"] == "Politics"
    assert a["published_at"].year == 2026 and a["published_at"].tzinfo is None


def test_parse_results_handles_empty_or_odd_payloads():
    assert guardian.parse_results({}) == []
    assert guardian.parse_results({"response": {"results": None}}) == []


class _FakeResponse:
    def __init__(self, status=200, payload=None):
        self.status_code = status
        self._payload = payload or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError("boom for url ...api-key=SECRET123", response=self)

    def json(self):
        return self._payload


def test_fetch_articles_returns_parsed_articles(monkeypatch):
    seen = {}

    def fake_get(url, params, timeout):
        seen.update(params)
        return _FakeResponse(payload=PAYLOAD)

    monkeypatch.setattr(guardian.requests, "get", fake_get)
    articles = guardian.fetch_articles("politics", 5, "KEY")
    assert len(articles) == 1
    assert seen["show-fields"] == "bodyText" and seen["page-size"] == 5


def test_http_error_message_does_not_leak_api_key(monkeypatch):
    monkeypatch.setattr(guardian.requests, "get", lambda url, params, timeout: _FakeResponse(status=403))
    with pytest.raises(guardian.GuardianError) as info:
        guardian.fetch_articles("politics", 5, "SECRET123")
    assert "SECRET123" not in str(info.value)
    assert "403" in str(info.value)
