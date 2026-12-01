"""Fetch articles from the Guardian Open Platform (content API).

The Guardian returns the full article body (field `bodyText`), which is why we
use it: many news APIs only return a short snippet, and a model trained on
full articles cannot be judged fairly on snippets.
"""
from datetime import datetime, timezone

import requests

SEARCH_URL = "https://content.guardianapis.com/search"


class GuardianError(RuntimeError):
    """Raised when the Guardian API cannot be reached or returns an error."""


def _parse_date(value):
    if not value:
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt.astimezone(timezone.utc).replace(tzinfo=None)


def parse_results(payload: dict) -> list[dict]:
    """Turn the API's JSON into simple dicts. Skips items without a body."""
    results = (payload.get("response") or {}).get("results") or []
    articles = []
    for item in results:
        body = (item.get("fields") or {}).get("bodyText")
        if not item.get("id") or not body:
            continue
        articles.append(
            {
                "external_id": item["id"],
                "url": item.get("webUrl", ""),
                "title": item.get("webTitle", ""),
                "body": body,
                "published_at": _parse_date(item.get("webPublicationDate")),
                "section": item.get("sectionName"),
            }
        )
    return articles


def fetch_articles(query: str, limit: int, api_key: str, timeout: int = 15) -> list[dict]:
    params = {
        "q": query,
        "page-size": limit,
        "order-by": "newest",
        "show-fields": "bodyText",
        "api-key": api_key,
    }
    try:
        response = requests.get(SEARCH_URL, params=params, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except requests.HTTPError as exc:
        status = exc.response.status_code if exc.response is not None else "unknown"
        # Do NOT include str(exc): it contains the request URL, which contains the API key.
        raise GuardianError(f"Guardian API returned HTTP {status}") from None
    except (requests.RequestException, ValueError):
        raise GuardianError("Could not reach the Guardian API or read its response") from None
    return parse_results(payload)
