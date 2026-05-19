"""Text-cleaning utilities used by the classical models.

The transformer pipeline relies on the model's own WordPiece/BPE tokenizer
and therefore deliberately bypasses lemmatisation and stop-word removal.
"""
from __future__ import annotations
import html
import re
import string
from functools import lru_cache
from typing import Iterable, List

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


# -----------------------------------------------------------------------------
_HTML_TAG  = re.compile(r"<[^>]+>")
_URL_RE    = re.compile(r"https?://\S+|www\.\S+")
_NON_ALPHA = re.compile(r"[^a-z0-9'\s]")
_WS_RE     = re.compile(r"\s+")

CONTRACTIONS = {
    "won't": "will not", "can't": "can not", "n't": " not",
    "'re": " are", "'s": " is", "'d": " would", "'ll": " will",
    "'t": " not", "'ve": " have", "'m": " am",
}


def _ensure_nltk() -> None:
    """Download required NLTK resources once."""
    for pkg, path in [
        ("stopwords", "corpora/stopwords"),
        ("wordnet",   "corpora/wordnet"),
        ("punkt",     "tokenizers/punkt"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(pkg, quiet=True)


@lru_cache(maxsize=1)
def _stopwords() -> set[str]:
    _ensure_nltk()
    return set(stopwords.words("english"))


@lru_cache(maxsize=1)
def _lemmatizer() -> WordNetLemmatizer:
    _ensure_nltk()
    return WordNetLemmatizer()


# -----------------------------------------------------------------------------
def expand_contractions(text: str) -> str:
    for k, v in CONTRACTIONS.items():
        text = text.replace(k, v)
    return text


def clean(text: str) -> str:
    """Lower-case, strip HTML, URLs, punctuation and collapse whitespace."""
    text = html.unescape(text).lower()
    text = _HTML_TAG.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    text = expand_contractions(text)
    text = _NON_ALPHA.sub(" ", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


def tokenize(text: str) -> List[str]:
    """Word-level tokeniser."""
    return text.split()


def remove_stopwords(tokens: Iterable[str]) -> List[str]:
    sw = _stopwords()
    return [t for t in tokens if t not in sw and len(t) > 1]


def lemmatize(tokens: Iterable[str]) -> List[str]:
    lemma = _lemmatizer()
    return [lemma.lemmatize(t) for t in tokens]


def preprocess(text: str, *, lemmatize_tokens: bool = True) -> str:
    """Full classical pipeline; returns a space-joined cleaned string."""
    toks = tokenize(clean(text))
    toks = remove_stopwords(toks)
    if lemmatize_tokens:
        toks = lemmatize(toks)
    return " ".join(toks)


# -----------------------------------------------------------------------------
if __name__ == "__main__":
    demo = (
        "<b>This MOVIE</b> was truly AMAZING!!! "
        "I can't believe how good it was -- 10/10. https://imdb.com/title/foo"
    )
    print("Raw      :", demo)
    print("Cleaned  :", clean(demo))
    print("Pipeline :", preprocess(demo))
