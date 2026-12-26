"""Tokenization, n-gram generation, and stop-word filtering utilities.

All algorithms are implemented directly in Python using regular expressions,
lists, sets, and tuples to keep the NLP engine transparent and dependency-free.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, Sequence

# Preserves language tokens (c++, c#, .net, node.js, next.js), hyphenated terms
# (step-by-step, depth-first), apostrophe contractions, numbers, and symbols.
TOKEN_PATTERN = re.compile(
    r"""
    (?:c\+\+|c\#|f\#|\.net|node\.js|next\.js|vue\.js|react\.js|scikit-learn)
    | (?:[a-z]+(?:-[a-z]+)+)
    | (?:[a-z0-9]+(?:'[a-z]+)?)
    | (?:[a-z]+_[a-z0-9_]+)
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Words that must never be dropped during stop-word filtering even if edited in data.
PROTECTED_CONTENT_TOKENS: frozenset[str] = frozenset(
    {
        "what", "why", "how", "when", "where", "who", "whom", "whose", "which",
        "not", "no", "never", "none", "nope", "nah", "yes", "yeah", "yep",
        "more", "less", "simple", "simpler", "simply", "easy", "easier",
        "short", "shorter", "brief", "long", "longer", "detail", "detailed",
        "again", "repeat", "continue", "next", "more", "another", "other",
        "example", "examples", "sample", "change", "switch", "new", "reset",
        "clear", "restart", "wrong", "incorrect", "mistake", "correct",
        "explain", "define", "compare", "summarize", "describe", "elaborate",
        "help", "hi", "hello", "hey", "bye", "goodbye", "thanks", "thank",
        "sorry", "apologize", "joke", "python", "java", "c", "c++", "c#",
        "code", "debug", "bug", "error", "algorithm", "step", "steps",
        "difference", "versus", "vs", "mean", "means", "meaning",
        "can", "you", "name", "work", "works", "understand",
    }
)


def load_stopwords(filepath: Path) -> frozenset[str]:
    """Load stop words from a plain-text file (one word per line, '#' comments)."""
    words: set[str] = set()
    if not filepath.exists():
        return frozenset()
    for raw_line in filepath.read_text(encoding="utf-8").splitlines():
        word = raw_line.strip().lower()
        if not word or word.startswith("#"):
            continue
        if word not in PROTECTED_CONTENT_TOKENS:
            words.add(word)
    return frozenset(words)


class Tokenizer:
    """Domain-aware tokenizer with stop-word filtering and n-gram generation."""

    def __init__(self, stopwords: Iterable[str] | None = None) -> None:
        raw_sw = set(w.lower() for w in (stopwords or ()))
        self.stopwords: frozenset[str] = frozenset(raw_sw - PROTECTED_CONTENT_TOKENS)

    def tokenize(self, text: str) -> list[str]:
        """Extract lowercased tokens while keeping tech names like c++ and c# intact.

        Time complexity: O(n) in character length of text.
        Space complexity: O(n).
        """
        if not text:
            return []
        tokens = [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]
        return tokens

    def filter_stopwords(
        self,
        tokens: Sequence[str],
        *,
        preserve_minimum: bool = True,
        extra_protected: Iterable[str] | None = None,
    ) -> list[str]:
        """Remove stop words while optionally keeping original tokens if all get filtered."""
        protected = set(extra_protected) if extra_protected else set()
        filtered = [
            tok for tok in tokens
            if tok not in self.stopwords or tok in protected
        ]
        if preserve_minimum and not filtered and tokens:
            return list(tokens)
        return filtered

    def remove_filler_tokens(
        self,
        tokens: Sequence[str],
        filler_words: frozenset[str],
    ) -> list[str]:
        """Drop purely conversational filler tokens without emptying short greetings."""
        cleaned = [tok for tok in tokens if tok not in filler_words]
        return cleaned if cleaned else list(tokens)

    @staticmethod
    def word_ngrams(tokens: Sequence[str], n: int = 2) -> list[tuple[str, ...]]:
        """Generate contiguous word n-grams as tuples.

        Time complexity: O(k * n) where k = len(tokens).
        Space complexity: O(k * n).
        """
        if n <= 0 or len(tokens) < n:
            return []
        return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]

    @staticmethod
    def char_ngrams(text: str, n: int = 3) -> list[str]:
        """Generate boundary-padded character n-grams across words."""
        if not text or n <= 0:
            return []
        padded = f" {text.strip()} "
        if len(padded) < n:
            return [padded]
        return [padded[i : i + n] for i in range(len(padded) - n + 1)]
