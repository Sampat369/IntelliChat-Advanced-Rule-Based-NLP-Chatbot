"""Typo-tolerant spelling correction powered by a pure-Python BK-Tree.

Algorithms & Data Structures:
- BK-Tree (Burkhard-Keller Tree): Metric tree over Damerau-Levenshtein distance.
  Triangle inequality allows pruning branches where |d(query, node) - dist| > max_dist,
  making fuzzy lookup substantially faster than brute-force linear scans.
- Protected terms & proper-noun guards ensure technical identifiers, acronyms,
  numbers, and user names are NEVER blindly corrupted.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Iterable, Mapping

from chatbot.similarity import damerau_levenshtein_distance, levenshtein_distance


@dataclass(frozen=True)
class SpellCorrection:
    """Record of a single typo correction applied to a token."""

    original: str
    corrected: str
    distance: int
    similarity: float


class _BKNode:
    """Node in a Burkhard-Keller metric tree."""

    __slots__ = ("word", "children")

    def __init__(self, word: str) -> None:
        self.word: str = word
        self.children: dict[int, _BKNode] = {}


class BKTree:
    """BK-Tree metric index supporting fast fuzzy string search.

    Average build time: O(V log V) * edit_cost
    Average query time: sub-linear pruning for small max_dist (1 or 2).
    Space complexity: O(V) nodes storing unique vocabulary strings.
    """

    def __init__(self, distance_fn=damerau_levenshtein_distance) -> None:
        self._distance_fn = distance_fn
        self.root: _BKNode | None = None
        self._size: int = 0

    def __len__(self) -> int:
        return self._size

    def add(self, word: str) -> None:
        """Insert a word into the BK-Tree."""
        if not word:
            return
        if self.root is None:
            self.root = _BKNode(word)
            self._size = 1
            return

        node = self.root
        while True:
            dist = self._distance_fn(word, node.word)
            if dist == 0:
                return
            child = node.children.get(dist)
            if child is None:
                node.children[dist] = _BKNode(word)
                self._size += 1
                return
            node = child

    def search(self, query: str, max_distance: int) -> list[tuple[str, int]]:
        """Find all vocabulary words within `max_distance` using triangle pruning."""
        if self.root is None or max_distance < 0:
            return []

        results: list[tuple[str, int]] = []
        # Iterative stack avoids recursion limits on deep trees.
        stack: list[_BKNode] = [self.root]
        while stack:
            node = stack.pop()
            dist = self._distance_fn(query, node.word)
            if dist <= max_distance:
                results.append((node.word, dist))
            low = dist - max_distance
            high = dist + max_distance
            for edge_dist, child in node.children.items():
                if low <= edge_dist <= high:
                    stack.append(child)
        return results


class SpellChecker:
    """Domain-aware, conservative spell checker using BK-Tree + edit distance."""

    def __init__(
        self,
        vocabulary: Iterable[str] | Mapping[str, int],
        protected_terms: Iterable[str] | None = None,
        priority_terms: Iterable[str] | None = None,
    ) -> None:
        if isinstance(vocabulary, Mapping):
            self.word_freq: Counter[str] = Counter({k.lower(): int(v) for k, v in vocabulary.items() if k})
        else:
            self.word_freq = Counter(w.lower() for w in vocabulary if w)

        self.protected_terms: frozenset[str] = frozenset(w.lower() for w in (protected_terms or ()))
        self.priority_terms: frozenset[str] = frozenset(w.lower() for w in (priority_terms or ()))
        self.vocab_set: set[str] = set(self.word_freq.keys()) | set(self.protected_terms) | set(self.priority_terms)

        # Populate BK-Tree with alpha words length >= 3 suitable as correction targets.
        self.tree = BKTree(distance_fn=damerau_levenshtein_distance)
        for word in sorted(self.vocab_set):
            if len(word) >= 3 and word.isalpha():
                self.tree.add(word)

    @staticmethod
    def _max_allowed_distance(word: str) -> int:
        length = len(word)
        if length <= 2:
            return 0
        if length <= 4:
            return 1
        if length <= 8:
            return 2
        return 2

    def _is_unsafe_to_correct(
        self,
        token: str,
        raw_token: str | None = None,
        is_sentence_start: bool = False,
    ) -> bool:
        """Skip numbers, identifiers, technical tokens, short tokens, and proper names."""
        if len(token) <= 2:
            return True
        if token in self.vocab_set or token in self.protected_terms:
            return True
        if not token.isalpha():
            # Contains digits, underscores, +, #, hyphens, dots (code/math/tech identifiers).
            return True
        if raw_token:
            # Skip camelCase/PascalCase identifiers like "myVar" or "QuickSort".
            if any(ch.isupper() for ch in raw_token[1:]):
                return True
            # Skip ALL_CAPS acronyms (e.g., "HTTP", "JSON", "UCLA").
            if raw_token.isupper() and len(raw_token) >= 2:
                return True
            # Skip mid-sentence capitalized unknown words (likely personal names/places).
            if not is_sentence_start and raw_token[0].isupper() and raw_token[1:].islower():
                return True
        return False

    def correct_token(
        self,
        token: str,
        *,
        raw_token: str | None = None,
        is_sentence_start: bool = False,
    ) -> SpellCorrection | None:
        """Return the best conservative typo correction for a single token, or None."""
        lower = token.lower()
        if self._is_unsafe_to_correct(lower, raw_token=raw_token, is_sentence_start=is_sentence_start):
            return None

        max_dist = self._max_allowed_distance(lower)
        if max_dist == 0:
            return None

        candidates = self.tree.search(lower, max_dist)
        if not candidates:
            return None

        best_candidate: tuple[float, int, str, float] | None = None
        for cand, dl_dist in candidates:
            if dl_dist == 0:
                return None
            # Reject overly distant matches on short words (e.g., "cat" -> "can" too risky? dist=1 len=3 sim=0.66).
            max_len = max(len(lower), len(cand))
            sim = 1.0 - (dl_dist / max_len)
            min_sim = 0.65 if len(lower) <= 4 else 0.62
            if sim < min_sim:
                continue
            # Also guard length disparity so unrelated short/long words don't collide.
            if abs(len(lower) - len(cand)) > (1 if len(lower) <= 5 else 2):
                continue

            # Tie-break & ranking score:
            # 1) Smaller edit distance dominates
            # 2) Same first letter (or first-2 transposition like "ehllo" -> "hello")
            # 3) Standard Levenshtein tie-break
            # 4) Intent/domain priority & corpus frequency
            same_first = 1 if cand[0] == lower[0] else 0
            first_swap = (
                1
                if len(lower) >= 2 and len(cand) >= 2 and cand[0] == lower[1] and cand[1] == lower[0]
                else 0
            )
            std_lev = levenshtein_distance(lower, cand)
            in_priority = 1 if cand in self.priority_terms else 0
            freq = self.word_freq.get(cand, 1)

            # Avoid changing first letter of short 3-4 char words unless exact swap or dist=1 priority vowel.
            if len(lower) <= 4 and not same_first and not first_swap:
                continue

            rank = (
                -dl_dist * 100.0
                + same_first * 18.0
                + first_swap * 14.0
                + in_priority * 10.0
                + sim * 8.0
                - std_lev * 2.0
                + min(freq, 200) * 0.12
            )
            if best_candidate is None or rank > best_candidate[0]:
                best_candidate = (rank, dl_dist, cand, sim)

        if best_candidate is None:
            return None

        _, dist, corrected, sim = best_candidate
        return SpellCorrection(
            original=lower,
            corrected=corrected,
            distance=dist,
            similarity=round(sim, 4),
        )

    def correct_text(
        self,
        text: str,
        raw_text: str | None = None,
    ) -> tuple[str, list[SpellCorrection]]:
        """Correct misspellings across a normalized sentence while recording edits."""
        tokens = text.split()
        if not tokens:
            return text, []

        # Map lowercase raw tokens so mid-sentence capitalized proper nouns stay safe.
        raw_lookup: dict[str, tuple[str, bool]] = {}
        if raw_text:
            raw_parts = raw_text.split()
            for idx, part in enumerate(raw_parts):
                stripped = part.strip(".,!?;:\"'()[]{}")
                if stripped:
                    key = stripped.lower()
                    if key not in raw_lookup:
                        raw_lookup[key] = (stripped, idx == 0)

        corrected_tokens: list[str] = []
        corrections: list[SpellCorrection] = []
        for idx, tok in enumerate(tokens):
            raw_tok, was_start = raw_lookup.get(tok, (None, idx == 0))
            correction = self.correct_token(
                tok,
                raw_token=raw_tok,
                is_sentence_start=(idx == 0 or was_start),
            )
            if correction is not None:
                corrected_tokens.append(correction.corrected)
                corrections.append(correction)
            else:
                corrected_tokens.append(tok)

        return " ".join(corrected_tokens), corrections
