from app.preprocess import clean_text


def test_removes_reuters_dateline():
    text = "WASHINGTON (Reuters) - The Senate passed the bill on Tuesday."
    assert clean_text(text) == "The Senate passed the bill on Tuesday."


def test_removes_urls_and_extra_spaces():
    assert clean_text("See   https://example.com/a?b=1  for details") == "See for details"


def test_removes_reuters_word_elsewhere():
    assert "reuters" not in clean_text("Officials told Reuters that talks continue.").lower()


def test_non_string_returns_empty():
    assert clean_text(None) == ""
    assert clean_text(123) == ""
