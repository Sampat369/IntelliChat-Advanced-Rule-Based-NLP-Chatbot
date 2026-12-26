"""Configurable synonym and canonical phrase mapping engine.

Uses a longest-match-first Trie/dictionary strategy for multi-word phrases
followed by single-word canonicalization so expressions like "elaborate on",
"tell me about", and "describe" map cleanly to the canonical token "explain".
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping, Sequence


class _PhraseTrieNode:
    """Trie node storing word-level transitions for multi-word phrase matching."""

    __slots__ = ("children", "canonical")

    def __init__(self) -> None:
        self.children: dict[str, _PhraseTrieNode] = {}
        self.canonical: str | None = None


class SynonymManager:
    """Loads synonym resources and performs Trie-based phrase canonicalization."""

    def __init__(
        self,
        canonical_phrases: Mapping[str, str] | None = None,
        word_synonyms: Mapping[str, str] | None = None,
        filler_words: Sequence[str] | None = None,
    ) -> None:
        self.canonical_phrases: dict[str, str] = {
            k.lower().strip(): v.lower().strip()
            for k, v in (canonical_phrases or {}).items()
            if k.strip()
        }
        self.word_synonyms: dict[str, str] = {
            k.lower().strip(): v.lower().strip()
            for k, v in (word_synonyms or {}).items()
            if k.strip()
        }
        self.filler_words: frozenset[str] = frozenset(
            w.lower().strip() for w in (filler_words or ()) if w.strip()
        )
        self._trie_root = _PhraseTrieNode()
        self._build_phrase_trie()

    def _build_phrase_trie(self) -> None:
        """Build word-level Trie for O(k) longest-match phrase replacement.

        Time complexity: O(sum of words across all phrases).
        Space complexity: O(sum of words across all phrases).
        """
        for phrase, canonical in self.canonical_phrases.items():
            words = phrase.split()
            if not words:
                continue
            node = self._trie_root
            for word in words:
                if word not in node.children:
                    node.children[word] = _PhraseTrieNode()
                node = node.children[word]
            node.canonical = canonical

    def canonicalize_tokens(self, tokens: Sequence[str]) -> tuple[list[str], list[tuple[str, str]]]:
        """Map multi-word phrases and single-word synonyms to canonical tokens.

        Returns:
            (canonical_tokens, mappings_applied) where mappings_applied records
            each (source_phrase_or_word, canonical_target) substitution.

        Time complexity: O(k * h) where k = len(tokens), h = max phrase length.
        Space complexity: O(k).
        """
        output: list[str] = []
        mappings: list[tuple[str, str]] = []
        i = 0
        n = len(tokens)

        while i < n:
            # 1. Greedy longest-match phrase lookup in the word Trie.
            node = self._trie_root
            best_canonical: str | None = None
            best_end = i
            j = i
            while j < n and tokens[j] in node.children:
                node = node.children[tokens[j]]
                j += 1
                if node.canonical is not None:
                    best_canonical = node.canonical
                    best_end = j

            if best_canonical is not None and best_end > i:
                src_phrase = " ".join(tokens[i:best_end])
                canon_words = best_canonical.split()
                output.extend(canon_words)
                if src_phrase != best_canonical:
                    mappings.append((src_phrase, best_canonical))
                i = best_end
                continue

            # 2. Single-word synonym canonicalization.
            word = tokens[i]
            canon_word = self.word_synonyms.get(word, word)
            output.append(canon_word)
            if canon_word != word:
                mappings.append((word, canon_word))
            i += 1

        return output, mappings

    def canonicalize_text(self, text: str) -> str:
        """Convenience wrapper returning space-joined canonical text."""
        tokens = text.lower().split()
        canon_tokens, _ = self.canonicalize_tokens(tokens)
        return " ".join(canon_tokens)

    @classmethod
    def load_resources(cls, filepath: Path) -> dict:
        """Load the raw synonyms/normalization JSON resource bundle."""
        with filepath.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"Expected JSON object in {filepath}")
        return data
