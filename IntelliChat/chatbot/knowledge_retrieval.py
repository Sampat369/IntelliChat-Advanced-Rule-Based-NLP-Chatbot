"""Local static JSON knowledge base with inverted-index & similarity retrieval.

Algorithms & Data Structures:
- Hash-map Inverted Index: `token -> set[entry_index]` for fast candidate narrowing.
- Corpus IDF Weights: Emphasizes rare discriminative topic terms over generic ones.
- Hybrid Entry Ranking: Exact alias/title phrase hit + IDF weighted token score
  + character similarity + keyword coverage + entity/language boost.
- Zero database: loads read-only JSON into memory once at startup.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from chatbot.similarity import (
    character_similarity,
    compute_idf_weights,
    jaccard_similarity,
    weighted_token_similarity,
)
from chatbot.tokenizer import Tokenizer


@dataclass
class KBEntry:
    """In-memory representation of a single curated knowledge base record."""

    id: str
    title: str
    category: str
    aliases: list[str]
    keywords: list[str]
    summary: str
    standard: str
    simple: str = ""
    detailed: str = ""
    examples: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    why: str = ""
    how: str = ""
    who: str = ""
    when: str = ""
    where: str = ""
    yes_no: str = ""
    comparison_pair: tuple[str, str] | None = None
    follow_ups: list[str] = field(default_factory=list)
    search_tokens: list[str] = field(default_factory=list)
    keyword_set: frozenset[str] = frozenset()
    title_tokens: list[str] = field(default_factory=list)


@dataclass
class KBMatch:
    """Result of querying the local knowledge base."""

    entry: KBEntry
    score: float
    matched_alias: str | None = None
    match_reason: str = ""


class KnowledgeBase:
    """Inverted-index + weighted-similarity retriever over static JSON knowledge."""

    def __init__(self, entries: Sequence[KBEntry], tokenizer: Tokenizer) -> None:
        self.entries: list[KBEntry] = list(entries)
        self.by_id: dict[str, KBEntry] = {entry.id: entry for entry in self.entries}
        self.tokenizer = tokenizer
        self.inverted_index: dict[str, set[int]] = defaultdict(set)
        self.alias_map: dict[str, str] = {}
        self.idf_weights: dict[str, float] = {}
        self._build_indexes()

    def _build_indexes(self) -> None:
        """Build hash-map inverted index, alias map, and IDF table.

        Time complexity: O(sum of tokens across all KB entries).
        Space complexity: O(sum of unique (token, entry) postings).
        """
        docs: list[list[str]] = []
        for idx, entry in enumerate(self.entries):
            alias_tokens: list[str] = []
            for alias in [entry.title, *entry.aliases]:
                norm_alias = " ".join(self.tokenizer.tokenize(alias))
                if norm_alias:
                    self.alias_map[norm_alias] = entry.id
                    alias_tokens.extend(norm_alias.split())
            kw_tokens = [tok for kw in entry.keywords for tok in self.tokenizer.tokenize(kw)]
            entry.title_tokens = self.tokenizer.filter_stopwords(
                self.tokenizer.tokenize(entry.title), preserve_minimum=True
            )
            entry.keyword_set = frozenset(kw_tokens + alias_tokens)
            # Duplicate title/alias tokens lightly so title identity dominates retrieval.
            entry.search_tokens = entry.title_tokens + alias_tokens + kw_tokens
            docs.append(list(set(entry.search_tokens)))
            for tok in set(entry.search_tokens):
                self.inverted_index[tok].add(idx)

        self.idf_weights = compute_idf_weights(docs)

    @classmethod
    def from_json(cls, filepath: Path, tokenizer: Tokenizer) -> "KnowledgeBase":
        """Load curated KB JSON file into memory (read-only, no database)."""
        with filepath.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        raw_entries = payload.get("entries", []) if isinstance(payload, dict) else []
        entries: list[KBEntry] = []
        for raw in raw_entries:
            comp = raw.get("comparison_pair")
            comp_pair = (str(comp[0]), str(comp[1])) if isinstance(comp, list) and len(comp) == 2 else None
            entries.append(
                KBEntry(
                    id=str(raw["id"]),
                    title=str(raw["title"]),
                    category=str(raw.get("category", "general")),
                    aliases=[str(a) for a in raw.get("aliases", [])],
                    keywords=[str(k) for k in raw.get("keywords", [])],
                    summary=str(raw.get("summary", "")),
                    standard=str(raw.get("standard", raw.get("summary", ""))),
                    simple=str(raw.get("simple", "")),
                    detailed=str(raw.get("detailed", "")),
                    examples=[str(e) for e in raw.get("examples", [])],
                    steps=[str(s) for s in raw.get("steps", [])],
                    why=str(raw.get("why", "")),
                    how=str(raw.get("how", "")),
                    who=str(raw.get("who", "")),
                    when=str(raw.get("when", "")),
                    where=str(raw.get("where", "")),
                    yes_no=str(raw.get("yes_no", "")),
                    comparison_pair=comp_pair,
                    follow_ups=[str(f) for f in raw.get("follow_ups", [])],
                )
            )
        return cls(entries, tokenizer)

    def get(self, entry_id: str | None) -> KBEntry | None:
        if not entry_id:
            return None
        return self.by_id.get(entry_id)

    def get_topic_alias_map(self) -> dict[str, str]:
        """Expose alias -> entry title map so EntityExtractor stays synced with KB."""
        return {
            alias: self.by_id[eid].title
            for alias, eid in self.alias_map.items()
            if eid in self.by_id
        }

    def suggested_topics(self, limit: int = 6) -> list[str]:
        """Return representative valid topics for honest fallback suggestions."""
        picks = [
            "Python loops",
            "Binary Search",
            "Stack vs Queue",
            "Recursion",
            "Levenshtein Distance",
            "Dijkstra's Algorithm",
            "OOP",
            "Photosynthesis",
        ]
        return picks[:limit]

    def search(
        self,
        query_text: str,
        query_tokens: Sequence[str],
        *,
        languages: Sequence[str] = (),
        min_score: float = 0.34,
        limit: int = 3,
    ) -> list[KBMatch]:
        """Retrieve best-matching KB entries using inverted-index pruning + hybrid scoring."""
        q_clean = " ".join(self.tokenizer.tokenize(query_text))
        q_content = [
            tok for tok in query_tokens
            if tok not in {"explain", "define", "describe", "tell", "give", "show", "what", "why",
                           "how", "when", "where", "who", "which", "is", "are", "does", "do",
                           "can", "summarize", "summary", "example", "examples", "step-by-step",
                           "steps", "walk", "help", "learn", "teach", "me", "please", "compare",
                           "difference", "versus", "vs", "about", "more", "simple", "simply"}
        ]
        if not q_content:
            q_content = list(query_tokens)

        if not q_clean and not q_content:
            return []

        # Strip generic command words from phrase matching so "explain stack vs queue"
        # cleanly matches alias "stack vs queue".
        stripped_phrase = " ".join(q_content)
        padded_full = f" {q_clean} "
        padded_stripped = f" {stripped_phrase} "

        # 1. Inverted index narrows candidates to entries sharing at least one token
        #    (or fuzzy alias fallback if a token had an unusual spelling).
        candidate_indices: set[int] = set()
        for tok in q_content:
            candidate_indices.update(self.inverted_index.get(tok, ()))

        # Also pull any exact alias match directly.
        exact_alias_hits: dict[str, str] = {}
        for alias, entry_id in sorted(self.alias_map.items(), key=lambda kv: -len(kv[0])):
            if len(alias) == 1:
                # Single-letter "c" requires explicit programming-language signal.
                if alias == "c" and "c" not in languages:
                    continue
            if (
                f" {alias} " in padded_full
                or alias == stripped_phrase
                or f" {alias} " in padded_stripped
            ):
                if entry_id not in exact_alias_hits:
                    exact_alias_hits[entry_id] = alias

        if exact_alias_hits:
            for idx, entry in enumerate(self.entries):
                if entry.id in exact_alias_hits:
                    candidate_indices.add(idx)

        # If inverted index returned nothing, fall back to full scan only for char similarity.
        if not candidate_indices:
            candidate_indices = set(range(len(self.entries)))

        q_set = set(q_content)
        is_comparison_query = bool(
            re.search(r"\b(?:vs|versus|compare|difference|differences|contrast)\b", q_clean)
        )

        # Check coverage: avoid matching "What is the capital of France?" to anything random.
        matches: list[KBMatch] = []
        for idx in candidate_indices:
            entry = self.entries[idx]
            alias_hit = exact_alias_hits.get(entry.id)

            tok_sim = weighted_token_similarity(q_content, entry.search_tokens, self.idf_weights)
            jacc_kw = jaccard_similarity(q_set, entry.keyword_set)
            # Measure how much of the user's *content* tokens are explained by this entry.
            matched_q = sum(1 for t in q_set if t in entry.keyword_set)
            query_coverage = matched_q / len(q_set) if q_set else 0.0

            # Character similarity against entry title & best alias.
            best_alias_char = max(
                (character_similarity(stripped_phrase or q_clean, a) for a in [entry.title, *entry.aliases]),
                default=0.0,
            )

            # Bonus when a longer, more specific alias hits (e.g., "python loops" > "python").
            alias_bonus = 0.0
            if alias_hit:
                alias_len_ratio = len(alias_hit.split()) / max(len(q_content), 1)
                alias_bonus = 0.28 + 0.22 * min(1.0, alias_len_ratio) + 0.06 * min(len(alias_hit.split()), 4)
                # Penalize broad 1-word alias slightly if a comparison pair exists in query.
                if is_comparison_query and entry.comparison_pair is None:
                    alias_bonus -= 0.16
                # If query is clearly asking about a multi-word topic and alias is only 1 word
                # while query contains unmatched foreign nouns, dampen slightly.
                if len(alias_hit.split()) == 1 and query_coverage < 0.45 and len(q_set) >= 3:
                    alias_bonus -= 0.20

            # Comparison entry bonus when query asks to compare and matches both sides.
            comp_bonus = 0.0
            if is_comparison_query and entry.comparison_pair is not None:
                p0 = set(self.tokenizer.tokenize(entry.comparison_pair[0]))
                p1 = set(self.tokenizer.tokenize(entry.comparison_pair[1]))
                if (p0 & q_set) and (p1 & q_set):
                    comp_bonus = 0.32

            # Language alignment nudge (e.g., user mentions python -> prefer python_loops over prog_loops).
            lang_bonus = 0.0
            if languages:
                if entry.category in languages or (entry.category == "c_programming" and "c" in languages):
                    lang_bonus = 0.10
                elif entry.id.startswith("python_") and "python" in languages:
                    lang_bonus = 0.10

            raw_score = (
                0.35 * tok_sim
                + 0.20 * jacc_kw
                + 0.20 * query_coverage
                + 0.25 * best_alias_char
                + alias_bonus
                + comp_bonus
                + lang_bonus
            )
            score = min(1.0, max(0.0, raw_score))

            # Guard against unrelated factual queries with tiny coverage and no alias hit.
            if not alias_hit and comp_bonus == 0.0:
                if query_coverage < 0.34 and best_alias_char < 0.68:
                    continue
                if matched_q == 0 and best_alias_char < 0.72:
                    continue

            if score >= min_score:
                reason = f"alias='{alias_hit}'" if alias_hit else f"coverage={query_coverage:.2f}, char={best_alias_char:.2f}"
                matches.append(
                    KBMatch(
                        entry=entry,
                        score=round(score, 4),
                        matched_alias=alias_hit,
                        match_reason=reason,
                    )
                )

        # Tie-break equal/near-equal scores by alias specificity (more words, then more chars).
        matches.sort(
            key=lambda m: (
                m.score,
                len(m.matched_alias.split()) if m.matched_alias else 0,
                len(m.matched_alias) if m.matched_alias else 0,
            ),
            reverse=True,
        )
        return matches[:limit]

    def format_entry(
        self,
        entry: KBEntry,
        *,
        detail_level: str = "standard",
        intent: str = "",
        example_idx: int = 0,
    ) -> str:
        """Render a KB entry tailored to the requested detail level or WH-question type."""
        header = f"**{entry.title}**"

        # Specific WH / yes-no answers take priority when the entry provides them.
        if intent == "question_why" and entry.why:
            return f"{header}\n\n{entry.why}"
        if intent == "question_who" and entry.who:
            return f"{header}\n\n{entry.who}"
        if intent == "question_when" and entry.when:
            return f"{header}\n\n{entry.when}"
        if intent == "question_where" and entry.where:
            return f"{header}\n\n{entry.where}"
        if intent == "question_how" and entry.how:
            body = entry.how
            if entry.steps:
                steps_txt = "\n".join(f"{i}. {s}" for i, s in enumerate(entry.steps, start=1))
                body += f"\n\n**Steps:**\n{steps_txt}"
            return f"{header}\n\n{body}"
        if intent == "question_yes_no" and entry.yes_no:
            return f"{header}\n\n{entry.yes_no}"

        if detail_level == "short":
            return f"{header}: {entry.summary}"

        if detail_level == "simple":
            body = entry.simple or entry.summary
            return f"{header} *(simple explanation)*\n\n{body}"

        if detail_level == "detailed":
            parts = [header, entry.standard]
            if entry.detailed and entry.detailed != entry.standard:
                parts.append(entry.detailed)
            elif entry.why:
                parts.append(f"**Why it matters:** {entry.why}")
            if entry.where:
                parts.append(f"**Where it's used:** {entry.where}")
            return "\n\n".join(parts)

        if detail_level == "steps":
            if entry.steps:
                steps_txt = "\n".join(f"{i}. {s}" for i, s in enumerate(entry.steps, start=1))
                return f"{header} *(step-by-step)*\n\n{steps_txt}"
            return f"{header}\n\n{entry.standard}"

        if detail_level == "example":
            if entry.examples:
                chosen = entry.examples[example_idx % len(entry.examples)]
                label = (
                    f"example { (example_idx % len(entry.examples)) + 1 } of {len(entry.examples)}"
                    if len(entry.examples) > 1
                    else "example"
                )
                return f"{header} *({label})*\n\n{chosen}"
            return f"{header}\n\n{entry.summary}\n\n*(I don't have a separate code/worked example stored for this topic yet.)*"

        # Default "standard" view combines crisp summary/standard + optional first short example.
        parts = [header, entry.standard]
        if intent == "programming_examples" and entry.examples:
            parts.append(entry.examples[example_idx % len(entry.examples)])
        elif intent in {"definition_request", "summarization_request"}:
            return f"{header}\n\n{entry.summary}"
        return "\n\n".join(parts)

    def compare_two_entries(self, entry_a: KBEntry, entry_b: KBEntry) -> str:
        """Synthesize an honest side-by-side comparison from two separate KB entries."""
        if entry_a.id == entry_b.id:
            return self.format_entry(entry_a, detail_level="standard")
        return (
            f"**{entry_a.title} vs {entry_b.title}**\n\n"
            f"| Aspect | {entry_a.title} | {entry_b.title} |\n"
            f"|---|---|---|\n"
            f"| Category | {entry_a.category.replace('_', ' ').title()} | {entry_b.category.replace('_', ' ').title()} |\n"
            f"| Summary | {entry_a.summary} | {entry_b.summary} |\n\n"
            f"Ask *\"Explain {entry_a.title}\"* or *\"Explain {entry_b.title}\"* to dive into either one."
        )
