"""Rule- and dictionary-based entity and keyword extractor (zero pretrained models).

Uses regular expressions, curated dictionaries, longest-phrase matching, and
token filtering to extract:
- Programming languages
- Technologies & frameworks
- Domain topics (synced from knowledge_base.json aliases/titles!)
- Comparison pairs ("X vs Y", "compare X and Y", "difference between X and Y")
- Numbers, dates, and times
- Academic subjects
- Math expressions & code snippets (preserved by TextNormalizer)
- Discriminative keywords
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

from chatbot.normalizer import NormalizedText

LANGUAGE_ALIASES: dict[str, str] = {
    "python": "python",
    "py": "python",
    "java": "java",
    "c": "c",
    "c programming": "c",
    "c language": "c",
    "c++": "c++",
    "cpp": "c++",
    "c#": "c#",
    "javascript": "javascript",
    "js": "javascript",
    "typescript": "typescript",
    "ts": "typescript",
    "sql": "sql",
    "html": "html",
    "css": "css",
    "rust": "rust",
    "go": "go",
}

TECHNOLOGY_TERMS: frozenset[str] = frozenset(
    {
        "jvm", "jdk", "jre", "git", "github", "http", "https", "tcp", "udp",
        "dns", "ip", "api", "rest", "json", "xml", "yaml", "cpu", "ram", "rom",
        "ssd", "hdd", "os", "linux", "windows", "macos", "streamlit", "pytest",
        "numpy", "pandas", "flask", "django", "fastapi", "react", "node.js",
        "next.js", "docker", "nosql", "gcc", "ide", "cli", "gui", "pep8",
    }
)

SUBJECT_KEYWORDS: dict[str, frozenset[str]] = {
    "programming": frozenset({"programming", "coding", "code", "syntax", "oop", "loop", "loops", "function", "variable", "recursion", "pointer", "debug", "compiler", "interpreter"}),
    "data_structures": frozenset({"array", "arrays", "linked list", "stack", "queue", "hash table", "hashmap", "tree", "bst", "heap", "graph", "trie", "data structure", "data structures"}),
    "algorithms": frozenset({"algorithm", "algorithms", "sort", "sorting", "search", "bfs", "dfs", "dijkstra", "dynamic programming", "greedy", "backtracking", "big-o", "complexity", "levenshtein", "jaccard", "bk-tree"}),
    "computer_science": frozenset({"operating system", "network", "networks", "http", "https", "tcp", "udp", "database", "cybersecurity", "binary", "turing", "boolean", "cpu", "ram"}),
    "mathematics": frozenset({"math", "mathematics", "quadratic", "pythagoras", "prime", "fibonacci", "probability", "matrix", "matrices", "calculus", "derivative", "integral", "linear equation", "logarithm", "modular", "gcd", "lcm"}),
    "science": frozenset({"science", "physics", "biology", "newton", "photosynthesis", "dna", "rna", "matter", "ohm", "water cycle", "atom", "molecule", "gravity", "light"}),
    "education": frozenset({"study", "studying", "exam", "exams", "revision", "pomodoro", "recall", "spaced repetition", "viva"}),
}

# Regex patterns for structured literal entities.
DATE_RE = re.compile(
    r"""
    \b(?:
        \d{4}-\d{1,2}-\d{1,2}
        | \d{1,2}[/-]\d{1,2}[/-]\d{2,4}
        | (?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|
             jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)
          \s+\d{1,2}(?:,?\s+\d{4})?
        | today|tomorrow|yesterday
    )\b
    """,
    re.VERBOSE | re.IGNORECASE,
)
TIME_RE = re.compile(
    r"\b(?:[01]?\d|2[0-3]):[0-5]\d(?:\s?(?:am|pm))?\b|\b(?:1[0-2]|[1-9])\s?(?:am|pm)\b",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(r"(?<![a-zA-Z0-9_])[-+]?\d+(?:\.\d+)?(?![a-zA-Z0-9_])")

# Extracts "X vs Y", "difference between X and Y", "compare X and Y", "contrast X with Y".
COMPARISON_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"\b(?:difference(?:s)?\s+between|compare|contrast|distinguish(?:\s+between)?)\s+([a-z0-9+#\-\s]{1,30}?)\s+(?:and|with|from|to|vs\.?|versus)\s+([a-z0-9+#\-\s]{1,30})",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b([a-z0-9+#\-]+(?:\s+[a-z0-9+#\-]+)?)\s+(?:vs\.?|versus)\s+([a-z0-9+#\-]+(?:\s+[a-z0-9+#\-]+)?)",
        re.IGNORECASE,
    ),
]

# Filler phrases stripped from the ends of captured comparison sides.
_COMP_TRAIL_RE = re.compile(
    r"\s+(?:difference|differences|please|explain|summary|overview|in\s+detail|step-by-step|for\s+me)$",
    re.IGNORECASE,
)
_COMP_LEAD_RE = re.compile(
    r"^(?:what\s+is\s+the\s+|the\s+|a\s+|an\s+|can\s+you\s+|please\s+)",
    re.IGNORECASE,
)


@dataclass
class ExtractedEntities:
    """Structured entity bundle extracted from a single user message."""

    languages: list[str] = field(default_factory=list)
    technologies: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    subjects: list[str] = field(default_factory=list)
    numbers: list[str] = field(default_factory=list)
    dates: list[str] = field(default_factory=list)
    times: list[str] = field(default_factory=list)
    comparison_pair: tuple[str, str] | None = None
    code_snippets: list[str] = field(default_factory=list)
    math_expressions: list[str] = field(default_factory=list)
    keywords: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        """Return a clean non-empty dictionary representation for UI diagnostics."""
        result: dict = {}
        if self.languages:
            result["languages"] = self.languages
        if self.technologies:
            result["technologies"] = self.technologies
        if self.topics:
            result["topics"] = self.topics
        if self.subjects:
            result["subjects"] = self.subjects
        if self.comparison_pair:
            result["comparison_pair"] = list(self.comparison_pair)
        if self.numbers:
            result["numbers"] = self.numbers
        if self.dates:
            result["dates"] = self.dates
        if self.times:
            result["times"] = self.times
        if self.code_snippets:
            result["code_snippets"] = self.code_snippets
        if self.math_expressions:
            result["math_expressions"] = self.math_expressions
        if self.keywords:
            result["keywords"] = self.keywords
        return result

    @property
    def primary_technology(self) -> str | None:
        if self.languages:
            return self.languages[0]
        if self.technologies:
            return self.technologies[0]
        return None


def _dedupe_preserve(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


class EntityExtractor:
    """Extracts structured entities and discriminative keywords using rules & hash maps."""

    def __init__(self, topic_aliases: Mapping[str, str] | None = None) -> None:
        # Map lowercase alias -> canonical topic title/id, sorted longest-first.
        raw_aliases = {k.lower().strip(): v for k, v in (topic_aliases or {}).items() if k.strip()}
        self._topic_patterns: list[tuple[re.Pattern[str], str, str]] = [
            (
                re.compile(rf"(?<![a-z0-9]){re.escape(alias)}(?![a-z0-9])", re.IGNORECASE),
                alias,
                canon,
            )
            for alias, canon in sorted(raw_aliases.items(), key=lambda kv: (-len(kv[0]), kv[0]))
            if len(alias) >= 2 or alias == "c"
        ]

    def _extract_languages(self, text: str, tokens: Sequence[str]) -> list[str]:
        found: list[str] = []
        # Check multi-word "c programming" / "c language" first.
        if re.search(r"\bc\s+(?:programming|language|code|program|syntax|struct|structs|pointer|pointers)\b", text, re.IGNORECASE):
            found.append("c")
        if re.search(r"\bin\s+c\b", text, re.IGNORECASE):
            found.append("c")
        if re.search(r"\b(?:learn|teach|explain|compare|what is|vs|versus)\s+c\b", text, re.IGNORECASE):
            found.append("c")

        for tok in tokens:
            if tok == "c":
                # Avoid false positives on stray 'c' unless clearly a language context.
                if re.search(r"(?:^|\s)(?:c\+\+|c#|c\s+(?:programming|language|code|vs|and)|vs\s+c|and\s+c)(?:$|\s)", text, re.IGNORECASE):
                    found.append("c")
                continue
            if tok in LANGUAGE_ALIASES:
                found.append(LANGUAGE_ALIASES[tok])
        return _dedupe_preserve(found)

    @staticmethod
    def _extract_comparison(text: str) -> tuple[str, str] | None:
        for pattern in COMPARISON_PATTERNS:
            match = pattern.search(text)
            if match:
                left = _COMP_TRAIL_RE.sub("", _COMP_LEAD_RE.sub("", match.group(1).strip())).strip(" ?.,")
                right = _COMP_TRAIL_RE.sub("", _COMP_LEAD_RE.sub("", match.group(2).strip())).strip(" ?.,")
                # Filter out generic pronoun pairs like "both of these" or trivial noise.
                stop_sides = {"this", "that", "it", "them", "these", "those", "both", "one", "other"}
                if left and right and left.lower() not in stop_sides and right.lower() not in stop_sides:
                    return (left, right)
        return None

    def extract(
        self,
        normalized: NormalizedText,
        corrected_text: str,
        tokens_full: Sequence[str],
        tokens_content: Sequence[str],
    ) -> ExtractedEntities:
        """Run all rule-based entity extractors on a preprocessed utterance."""
        text_for_match = corrected_text or normalized.expanded or normalized.raw_text
        raw_lower = normalized.raw_text.lower()

        languages = self._extract_languages(text_for_match, tokens_full)
        technologies = _dedupe_preserve(
            tok for tok in tokens_full if tok in TECHNOLOGY_TERMS or tok in ("c++", "c#")
        )

        # Longest-match topic recognition against KB titles/aliases.
        # Single-letter "c" requires language context so variables don't false-trigger.
        matched_topics: list[str] = []
        matched_spans: list[tuple[int, int]] = []
        for pattern, alias, canon in self._topic_patterns:
            if alias == "c" and "c" not in languages:
                continue
            if alias == "c" and re.search(r"c\s*=\s*\d", raw_lower):
                continue
            m = pattern.search(text_for_match)
            if not m:
                continue
            span = m.span()
            # Skip sub-matches fully covered by a longer already-matched alias.
            if any(s <= span[0] and span[1] <= e for s, e in matched_spans):
                continue
            matched_spans.append(span)
            matched_topics.append(canon)

        topics = _dedupe_preserve(matched_topics)

        # Academic subject detection.
        subjects: list[str] = []
        padded = f" {text_for_match} "
        for subj, cue_set in SUBJECT_KEYWORDS.items():
            if any((f" {cue} " in padded) if " " in cue else (cue in tokens_full) for cue in cue_set):
                subjects.append(subj)

        dates = _dedupe_preserve(m.group(0) for m in DATE_RE.finditer(normalized.raw_text))
        times = _dedupe_preserve(m.group(0) for m in TIME_RE.finditer(normalized.raw_text))
        # Avoid capturing numbers inside timestamps/dates redundantly if trivial, else keep them.
        numbers = _dedupe_preserve(m.group(0) for m in NUMBER_RE.finditer(normalized.raw_text))

        comp_pair = self._extract_comparison(text_for_match)

        # Keywords: content tokens excluding pure conversational greetings/fillers.
        skip_kw = {"hello", "hi", "hey", "please", "thanks", "thank", "can", "you", "what", "why", "how", "when", "where", "who", "which", "is", "are"}
        keywords = _dedupe_preserve(tok for tok in tokens_content if tok not in skip_kw and len(tok) > 1)
        if not keywords:
            keywords = _dedupe_preserve(tokens_content)

        return ExtractedEntities(
            languages=languages,
            technologies=technologies,
            topics=topics,
            subjects=subjects,
            numbers=numbers,
            dates=dates,
            times=times,
            comparison_pair=comp_pair,
            code_snippets=list(normalized.code_snippets),
            math_expressions=list(normalized.math_expressions),
            keywords=keywords,
        )
