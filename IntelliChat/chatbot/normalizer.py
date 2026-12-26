"""Multi-stage text normalization pipeline preserving code, math, and numbers.

The original raw message is ALWAYS preserved. Code blocks, inline code, URLs,
math expressions, and special tech tokens (C++, C#, .NET, Node.js, Big-O) are
temporarily masked before punctuation folding and contraction expansion so
meaning is never destroyed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Mapping

# Smart quotes, dashes, and mathematical operator symbols folded to ASCII.
UNICODE_REPLACEMENTS: dict[str, str] = {
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u00d7": "*",
    "\u00f7": "/",
    "\u00a0": " ",
    "\u200b": "",
    "\ufeff": "",
}

FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")
INLINE_CODE_RE = re.compile(r"`[^`\n]+`")
URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
# Recognizes arithmetic/algebraic expressions like "12 * (5 + 3)", "2x + 3 = 7",
# "sqrt(16)", "25% of 200", "3/4 + 1/2", "x^2 - 4".
MATH_EXPR_RE = re.compile(
    r"""
    (?<![a-zA-Z0-9_])
    (?:
        \d+(?:\.\d+)?\s*%\s*of\s*\d+(?:\.\d+)?
        | (?:sqrt|sin|cos|tan|log|ln|abs)\s*\(\s*[-+\d\s.*/^()x]+\s*\)
        | [-+(]*\d+(?:\.\d+)?(?:\s*[*xX])?(?:\s*[\^+\-*/%]\s*[-+(]*\d*(?:\.\d+)?[a-zA-Z]?(?:\s*\^?\s*\d+)?\)*)+(?:\s*=\s*[-+\d.]+)?
        | \d*[a-zA-Z]\s*(?:\^\s*\d+)?\s*[+\-]\s*\d+(?:\.\d+)?\s*=\s*[-+\d.]+
    )
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Tokens whose punctuation is syntactically meaningful.
SPECIAL_TECH_RE = re.compile(
    r"\b(?:c\+\+|c#|f#|\.net|node\.js|next\.js|vue\.js|react\.js|pep\s?8|o\(\s*[n1log\s^2*+]+\s*\))",
    re.IGNORECASE,
)

# Trigger words following "ur" that indicate "you are" rather than "your".
UR_ARE_FOLLOWERS: frozenset[str] = frozenset(
    {
        "awesome", "great", "good", "cool", "nice", "smart", "clever", "helpful",
        "amazing", "funny", "dumb", "stupid", "bad", "slow", "wrong", "right",
        "correct", "useless", "brilliant", "fantastic", "wonderful", "best",
        "worst", "kind", "sweet", "welcome", "a", "an", "the", "so", "very",
        "too", "really", "not", "doing", "being", "going", "making", "working",
        "pretty", "quite", "super", "totally", "actually", "cute", "talented",
    }
)

# Repeated characters of length >= 3 (e.g., "brooo", "hiiiii", "hellooo").
REPEAT_3PLUS_RE = re.compile(r"([a-z])\1{2,}")
# Punctuation stripped during matching (apostrophes handled separately).
STRIP_PUNCT_RE = re.compile(r"[^a-z0-9\s\+\#\.\-_']")
WHITESPACE_RE = re.compile(r"\s+")


@dataclass
class NormalizedText:
    """Structured output of the text normalization pipeline."""

    raw_text: str
    cleaned: str
    expanded: str
    has_question_mark: bool = False
    has_exclamation: bool = False
    has_ellipsis: bool = False
    code_snippets: list[str] = field(default_factory=list)
    math_expressions: list[str] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    protected_tokens_seen: list[str] = field(default_factory=list)
    normalizations_applied: list[str] = field(default_factory=list)


def _collapse_repeated_chars(
    word: str,
    known_vocab: frozenset[str],
    elongation_overrides: Mapping[str, str],
) -> str:
    """Collapse expressive character elongations without breaking real double letters.

    Examples:
        "brooo"  -> "bro"
        "hiiiii" -> "hi"
        "hellooo" -> "hello" (keeps legitimate double 'l')
        "looop"  -> "loop"  (keeps legitimate double 'o')
        "plzzz"  -> "plz"
    """
    if word in elongation_overrides:
        return elongation_overrides[word]
    if word in known_vocab or not any(ch.isalpha() for ch in word):
        return word

    if REPEAT_3PLUS_RE.search(word):
        # First collapse runs of 3+ down to 2 (preserves 'hello', 'loop', 'good').
        two_char = REPEAT_3PLUS_RE.sub(r"\1\1", word)
        if two_char in elongation_overrides:
            return elongation_overrides[two_char]
        if two_char in known_vocab:
            return two_char
        # Next collapse runs of 3+ down to 1 (handles 'brooo' -> 'bro', 'hiii' -> 'hi').
        one_char = REPEAT_3PLUS_RE.sub(r"\1", word)
        if one_char in elongation_overrides:
            return elongation_overrides[one_char]
        if one_char in known_vocab:
            return one_char
        # Prefer the single-char reduction for stretched endings like 'hellooo' -> check tail.
        tail_trimmed = re.sub(r"([a-z])\1$", r"\1", two_char)
        if tail_trimmed in known_vocab:
            return tail_trimmed
        if tail_trimmed in elongation_overrides:
            return elongation_overrides[tail_trimmed]
        return one_char

    # Handle 2-char stretched endings not in vocab (e.g., 'heyy', 'byee', 'noo').
    if len(word) >= 3 and word[-1] == word[-2] and word.isalpha():
        trimmed = word[:-1]
        if trimmed in elongation_overrides:
            return elongation_overrides[trimmed]
        if trimmed in known_vocab and word not in known_vocab:
            return trimmed

    return word


class TextNormalizer:
    """Comprehensive, meaning-preserving text preprocessor for IntelliChat."""

    def __init__(
        self,
        contractions: Mapping[str, str] | None = None,
        abbreviations: Mapping[str, str] | None = None,
        phrase_abbreviations: Mapping[str, str] | None = None,
        elongation_overrides: Mapping[str, str] | None = None,
        known_vocab: frozenset[str] | None = None,
    ) -> None:
        self.contractions = {k.lower(): v.lower() for k, v in (contractions or {}).items()}
        self.abbreviations = {k.lower(): v.lower() for k, v in (abbreviations or {}).items()}
        # Sort multi-word phrase abbreviations longest-first for greedy matching.
        raw_phrases = {k.lower(): v.lower() for k, v in (phrase_abbreviations or {}).items()}
        self._phrase_patterns: list[tuple[re.Pattern[str], str, str]] = [
            (
                re.compile(rf"(?<![a-z0-9]){re.escape(src)}(?![a-z0-9])"),
                src,
                dst,
            )
            for src, dst in sorted(raw_phrases.items(), key=lambda kv: (-len(kv[0]), kv[0]))
        ]
        self.elongation_overrides = {
            k.lower(): v.lower() for k, v in (elongation_overrides or {}).items()
        }
        self.known_vocab: frozenset[str] = known_vocab or frozenset()

    def update_vocab(self, vocab: frozenset[str]) -> None:
        """Update the vocabulary used during elongation collapsing."""
        self.known_vocab = vocab

    @staticmethod
    def _fold_unicode(text: str) -> str:
        """Apply NFKC Unicode normalization and fold curly quotes/operators."""
        normalized = unicodedata.normalize("NFKC", text)
        for src, dst in UNICODE_REPLACEMENTS.items():
            if src in normalized:
                normalized = normalized.replace(src, dst)
        return normalized

    @staticmethod
    def _extract_spans(text: str) -> tuple[str, list[str], list[str], list[str], list[str]]:
        """Extract and replace code, URLs, math expressions, and special tech terms."""
        code_snippets: list[str] = []
        urls: list[str] = []
        math_expressions: list[str] = []
        tech_tokens: list[str] = []

        def mask_code(match: re.Match[str]) -> str:
            idx = len(code_snippets)
            code_snippets.append(match.group(0))
            return f" __CODE_{idx}__ "

        def mask_url(match: re.Match[str]) -> str:
            idx = len(urls)
            urls.append(match.group(0))
            return f" __URL_{idx}__ "

        def mask_tech(match: re.Match[str]) -> str:
            raw = match.group(0).lower().replace(" ", "")
            idx = len(tech_tokens)
            tech_tokens.append(raw)
            return f" __TECH_{idx}__ "

        def mask_math(match: re.Match[str]) -> str:
            expr = match.group(0).strip()
            # Filter out trivial bare words or hyphenated dates/words (e.g., "2026-12-26").
            if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", expr):
                return expr
            if re.fullmatch(r"\d{1,2}:\d{2}", expr):
                return expr
            if not any(op in expr for op in ("+", "-", "*", "/", "%", "^", "=", "(")):
                return expr
            if re.fullmatch(r"[a-zA-Z\-]+", expr):
                return expr
            # Guard against English ranges/compounds like "step-by-step" or "well-known".
            if re.search(r"[a-z]{2,}-[a-z]{2,}", expr, re.IGNORECASE):
                return expr
            idx = len(math_expressions)
            math_expressions.append(expr)
            return f" __MATH_{idx}__ "

        masked = FENCED_CODE_RE.sub(mask_code, text)
        masked = INLINE_CODE_RE.sub(mask_code, masked)
        masked = URL_RE.sub(mask_url, masked)
        masked = SPECIAL_TECH_RE.sub(mask_tech, masked)
        masked = MATH_EXPR_RE.sub(mask_math, masked)
        return masked, code_snippets, math_expressions, urls, tech_tokens

    def _expand_contextual_ur(self, tokens: list[str]) -> tuple[list[str], bool]:
        """Resolve 'ur' into 'you are' vs 'your' using the following word."""
        changed = False
        result: list[str] = []
        for idx, tok in enumerate(tokens):
            if tok == "ur":
                next_tok = tokens[idx + 1] if idx + 1 < len(tokens) else ""
                if next_tok in UR_ARE_FOLLOWERS:
                    result.extend(["you", "are"])
                else:
                    result.append("your")
                changed = True
            else:
                result.append(tok)
        return result, changed

    @staticmethod
    def _is_placeholder(token: str) -> bool:
        return token.startswith("__") and token.endswith("__")

    def normalize(self, text: str) -> NormalizedText:
        """Run the full normalization pipeline while keeping `raw_text` intact.

        Time complexity: O(L + P * L) where L is input length and P is number of
        phrase abbreviation patterns (bounded constant).
        Space complexity: O(L).
        """
        raw_text = text if isinstance(text, str) else str(text or "")
        applied: list[str] = []

        if not raw_text.strip():
            return NormalizedText(raw_text=raw_text, cleaned="", expanded="")

        has_q = "?" in raw_text
        has_excl = "!" in raw_text
        has_ellipsis = "..." in raw_text or "\u2026" in raw_text

        folded = self._fold_unicode(raw_text)
        if folded != raw_text:
            applied.append("unicode_fold")

        masked, code_snippets, math_exprs, urls, tech_tokens = self._extract_spans(folded)
        if code_snippets:
            applied.append("preserved_code")
        if math_exprs:
            applied.append("preserved_math")
        if tech_tokens:
            applied.append("preserved_tech_tokens")

        lowered = masked.lower().strip()
        if lowered != masked:
            applied.append("lowercase")

        # Keep placeholder uppercase markers recognizable during punctuation cleanup.
        # Replace sentence punctuation with spaces, keeping apostrophes for contractions.
        cleaned_chars = re.sub(r"[!?.,;:()\[\]{}\"/\\|~]+", " ", lowered)
        # Convert standalone hyphens (not inside step-by-step or negative numbers).
        cleaned_chars = re.sub(r"(?<!\w)-|-(?!\w)", " ", cleaned_chars)
        cleaned_chars = WHITESPACE_RE.sub(" ", cleaned_chars).strip()

        # Restore tech token placeholders directly into cleaned text (lowercase canonical).
        def restore_tech_and_clean(s: str) -> str:
            for idx, tok in enumerate(tech_tokens):
                s = s.replace(f"__tech_{idx}__", tok)
            return s

        # Split raw tokens preserving apostrophes for contraction matching.
        raw_tokens = cleaned_chars.split()
        collapsed_tokens: list[str] = []
        elongation_hit = False
        for tok in raw_tokens:
            if tok.startswith("__") and tok.endswith("__"):
                collapsed_tokens.append(tok)
                continue
            # Keep original tech words like c++ or c# untouched.
            if any(ch in tok for ch in ("+", "#")):
                collapsed_tokens.append(tok)
                continue
            reduced = _collapse_repeated_chars(
                tok,
                self.known_vocab,
                self.elongation_overrides,
            )
            if reduced != tok:
                elongation_hit = True
            collapsed_tokens.append(reduced)

        if elongation_hit:
            applied.append("elongation_collapse")

        # Contraction expansion (handles apostrophe and apostrophe-free variants).
        contraction_hit = False
        expanded_tokens: list[str] = []
        for tok in collapsed_tokens:
            if tok in self.contractions:
                expanded_tokens.extend(self.contractions[tok].split())
                contraction_hit = True
            else:
                # Strip any leftover leading/trailing apostrophes.
                bare = tok.strip("'")
                if bare in self.contractions:
                    expanded_tokens.extend(self.contractions[bare].split())
                    contraction_hit = True
                elif bare:
                    expanded_tokens.append(bare)

        if contraction_hit:
            applied.append("contractions_expanded")

        cleaned_text = restore_tech_and_clean(" ".join(expanded_tokens))

        # Phrase abbreviation expansion (e.g., "how r u" -> "how are you").
        phrase_text = " ".join(expanded_tokens)
        phrase_hit = False
        for pattern, _src, dst in self._phrase_patterns:
            if pattern.search(phrase_text):
                new_text = pattern.sub(dst, phrase_text)
                if new_text != phrase_text:
                    phrase_text = new_text
                    phrase_hit = True
        if phrase_hit:
            applied.append("phrase_abbreviations")

        # Single-word abbreviation expansion (preserving placeholders).
        step_tokens = phrase_text.split()
        step_tokens, ur_hit = self._expand_contextual_ur(step_tokens)
        if ur_hit:
            applied.append("contextual_ur")

        final_tokens: list[str] = []
        abbrev_hit = False
        for idx, tok in enumerate(step_tokens):
            if tok.startswith("__") and tok.endswith("__"):
                final_tokens.append(tok)
                continue
            # Avoid turning Python keyword `def` into `definition` when code-like.
            if tok == "def" and idx + 1 < len(step_tokens) and "_" in step_tokens[idx + 1]:
                final_tokens.append(tok)
                continue
            # Protect "c" as programming language, and avoid converting "n" in "o(n)".
            if tok == "n" and ("big" in step_tokens or "complexity" in step_tokens or "time" in step_tokens):
                final_tokens.append(tok)
                continue
            if tok in self.abbreviations:
                final_tokens.extend(self.abbreviations[tok].split())
                abbrev_hit = True
            else:
                final_tokens.append(tok)

        if abbrev_hit:
            applied.append("abbreviations_expanded")

        # Re-hydrate tech tokens into final expanded string; strip code/math/url
        # placeholders from matching text while retaining them in structured fields.
        visible_cleaned_tokens = [
            tok for tok in restore_tech_and_clean(" ".join(expanded_tokens)).split()
            if not re.fullmatch(r"__(?:code|math|url)_\d+__", tok)
        ]
        visible_expanded_tokens: list[str] = []
        for tok in final_tokens:
            m_tech = re.fullmatch(r"__tech_(\d+)__", tok)
            if m_tech:
                visible_expanded_tokens.append(tech_tokens[int(m_tech.group(1))])
            elif re.fullmatch(r"__(?:code|math|url)_\d+__", tok):
                continue
            else:
                visible_expanded_tokens.append(tok)

        # Clean stray lone apostrophes and collapse whitespace.
        final_cleaned = WHITESPACE_RE.sub(" ", " ".join(visible_cleaned_tokens)).strip()
        final_expanded = WHITESPACE_RE.sub(" ", " ".join(visible_expanded_tokens)).strip()

        return NormalizedText(
            raw_text=raw_text,
            cleaned=final_cleaned,
            expanded=final_expanded,
            has_question_mark=has_q,
            has_exclamation=has_excl,
            has_ellipsis=has_ellipsis,
            code_snippets=code_snippets,
            math_expressions=math_exprs,
            urls=urls,
            protected_tokens_seen=tech_tokens,
            normalizations_applied=applied,
        )
