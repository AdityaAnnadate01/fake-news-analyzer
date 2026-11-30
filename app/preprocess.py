"""Text cleaning.

We keep this deliberately small. TF-IDF (in the model pipeline) already
lowercases text, splits it into words and removes English stop words, so we
do not need NLTK or spaCy for that.

What we DO remove are "tells": bits of text that give away which dataset an
article came from rather than whether it is fake. In the popular ISOT dataset
nearly every real article starts with "CITY (Reuters) - ". A model can reach
~99% accuracy just by learning that, which tells you nothing about truth.
"""
import re

_SPACES = re.compile(r"\s+")
_URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
# e.g. "WASHINGTON/NEW YORK (Reuters) - " at the very start of a text
_DATELINE = re.compile(r"^.{0,80}?\(reuters\)\s*[-\u2013\u2014:]*\s*", re.IGNORECASE)
_SOURCE_TELL = re.compile(r"\breuters\b", re.IGNORECASE)


def clean_text(text) -> str:
    """Return a cleaned copy of `text`. Non-strings become an empty string."""
    if not isinstance(text, str):
        return ""
    text = _SPACES.sub(" ", text).strip()
    text = _DATELINE.sub("", text, count=1)
    text = _URL.sub(" ", text)
    text = _SOURCE_TELL.sub(" ", text)
    return _SPACES.sub(" ", text).strip()
