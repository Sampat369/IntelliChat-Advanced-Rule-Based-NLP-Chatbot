"""Multi-layer hybrid intent recognition & guarded multi-intent parsing engine.

Pipeline executed per message (or per split clause):
1. Text normalization (preserving code, math, URLs, and tech tokens)
2. BK-Tree Damerau-Levenshtein spell checking (skipping technical/proper nouns)
3. Trie-based multi-word phrase & single-word synonym canonicalization
4. Rule-based entity & keyword extraction
5. 5-factor hybrid scoring against every intent's curated patterns:
       score = w_tok * token_sim + w_chr * char_sim + w_phr * phrase_sim
             + w_syn * synonym_sim + w_ctx * context_sim
6. Ambiguity detection & confidence tier assignment (HIGH / MEDIUM / LOW)
7. Guarded multi-intent clause splitting (never splits "compare X and Y"!)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

from chatbot.config import EngineConfig, ScoringWeights
from chatbot.context_manager import ContextManager
from chatbot.entity_extraction import EntityExtractor, ExtractedEntities
from chatbot.normalizer import NormalizedText, TextNormalizer
from chatbot.similarity import (
    ScoreBreakdown,
    char_ngram_profile,
    compute_hybrid_score_fast,
    compute_idf_weights,
    weighted_token_profile,
)
from chatbot.spell_checker import SpellChecker, SpellCorrection
from chatbot.synonym_manager import SynonymManager
from chatbot.tokenizer import Tokenizer

# Conjunctions / punctuation that may separate multiple intents in one turn.
_MULTI_SPLIT_RE = re.compile(
    r"""
    (?:\s*;\s*)
    | (?:\s*[.?!]+\s+(?=[a-z]))
    | (?:\s*,?\s+\band\s+then\b\s+)
    | (?:\s*,?\s+\bthen\s+also\b\s+)
    | (?:\s*,?\s+\bafter\s+that\b\s+)
    | (?:\s*,?\s+\balso\b\s+)
    | (?:\s*,?\s+\bfurthermore\b\s+)
    | (?:\s*,?\s+\band\b\s+(?=(?:what|who|when|where|why|how|which|can\s+you|could\s+you|tell\s+me|explain|show|give|make|repeat|help|describe|compare|summarize|define|please\s+explain|please\s+help|i\s+need|i\s+want|also|thank|thanks|bye|goodbye)\b))
    | (?:^(hi|hello|hey|hey\s+there|good\s+morning|good\s+afternoon|good\s+evening|thanks|thank\s+you|thx|ok|okay|sorry|yes|no|bye|goodbye)\s*,\s+)
    """,
    re.VERBOSE | re.IGNORECASE,
)

# Patterns where "and" belongs inside a single intent (MUST NOT split).
_NO_SPLIT_GUARD_RE = re.compile(
    r"\b(?:compare|comparison|difference|differences|between|contrast|distinguish|pros\s+and\s+cons|time\s+and\s+space|both|either|neither|syntax\s+and|lists?\s+and\s+dict|loops?\s+and\s+function|classes?\s+and\s+object|structs?\s+and|malloc\s+and\s+free|gcd\s+and\s+lcm|dna\s+and|atoms?\s+and|derivatives?\s+and)\b",
    re.IGNORECASE,
)

# Pure question starters to detect if a short phrase is a valid standalone intent cue.
_MATH_STRONG_RE = re.compile(
    r"(?:^\s*(?:calculate|compute|evaluate|solve)?\s*[-+(]*\d+(?:\.\d+)?(?:\s*[*xX/\-+\^%]\s*[-+(]*\d*(?:\.\d+)?[a-zA-Z]?\)?)+)"
    r"|(?:\d+\s*%\s*of\s*\d+)"
    r"|(?:\d*[a-zA-Z]\s*[+\-]\s*\d+(?:\.\d+)?\s*=\s*[-+\d.]+)"
    r"|(?:(?:sqrt|sin|cos|tan|log|ln|factorial|gcd|lcm)\s*\()",
    re.IGNORECASE,
)


@dataclass
class _CompiledPattern:
    raw: str
    tokens_full: list[str]
    tokens_content: list[str]
    canon_text: str
    canon_tokens: list[str]
    # Precomputed algorithm profiles for fast scoring without rebuilding Counters/norms.
    tok_set: frozenset[str] = frozenset()
    tok_counts: Any = None
    tok_wvec: dict[str, float] = field(default_factory=dict)
    tok_norm: float = 0.0
    canon_set: frozenset[str] = frozenset()
    canon_counts: Any = None
    canon_wvec: dict[str, float] = field(default_factory=dict)
    canon_norm: float = 0.0
    bigrams: frozenset[tuple[str, str]] = frozenset()
    char_tri: Any = None
    char_tri_norm: float = 0.0
    char_bi: Any = None
    char_bi_norm: float = 0.0


@dataclass
class IntentDefinition:
    """Loaded definition of one intent plus its pre-tokenized patterns."""

    tag: str
    category: str
    description: str
    priority: float
    keywords: list[str]
    patterns: list[str]
    responses: list[str]
    compiled_patterns: list[_CompiledPattern] = field(default_factory=list)
    keyword_set: frozenset[str] = frozenset()
    canon_keyword_set: frozenset[str] = frozenset()


@dataclass
class IntentCandidate:
    """Scored intent candidate returned in ranked order."""

    intent: str
    description: str
    category: str
    score: float
    breakdown: ScoreBreakdown
    raw_pattern_score: float


@dataclass
class RecognitionResult:
    """Full diagnostic output from recognizing a single message or clause."""

    raw_text: str
    normalized: NormalizedText
    corrected_text: str
    canonical_text: str
    tokens_full: list[str]
    tokens_content: list[str]
    canon_tokens: list[str]
    spell_corrections: list[SpellCorrection]
    synonym_mappings: list[tuple[str, str]]
    entities: ExtractedEntities
    intent: str
    confidence: float
    confidence_tier: str  # "HIGH" | "MEDIUM" | "LOW"
    is_ambiguous: bool
    candidates: list[IntentCandidate]
    sub_results: list["RecognitionResult"] = field(default_factory=list)
    is_multi_intent: bool = False
    context_snapshot: dict[str, Any] = field(default_factory=dict)

    @property
    def all_intents(self) -> list[str]:
        if self.is_multi_intent and self.sub_results:
            return [r.intent for r in self.sub_results]
        return [self.intent]


class IntentRecognizer:
    """Hybrid algorithmic intent classifier supporting typos, synonyms, and multi-intent."""

    def __init__(
        self,
        intents: Sequence[IntentDefinition],
        normalizer: TextNormalizer,
        tokenizer: Tokenizer,
        spell_checker: SpellChecker,
        synonym_manager: SynonymManager,
        entity_extractor: EntityExtractor,
        config: EngineConfig,
    ) -> None:
        self.intents: list[IntentDefinition] = list(intents)
        self.intent_map: dict[str, IntentDefinition] = {it.tag: it for it in self.intents}
        self.normalizer = normalizer
        self.tokenizer = tokenizer
        self.spell_checker = spell_checker
        self.synonym_manager = synonym_manager
        self.entity_extractor = entity_extractor
        self.config = config
        self.idf_weights: dict[str, float] = {}
        self.canon_idf_weights: dict[str, float] = {}
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        """Pre-tokenize, normalize, and canonicalize all intent patterns once at load."""
        raw_docs: list[list[str]] = []
        canon_docs: list[list[str]] = []

        for intent_def in self.intents:
            compiled: list[_CompiledPattern] = []
            kw_tokens: set[str] = set()
            canon_kw_tokens: set[str] = set()
            for kw in intent_def.keywords:
                norm_kw = self.normalizer.normalize(kw)
                toks = self.tokenizer.tokenize(norm_kw.expanded or kw)
                ctoks, _ = self.synonym_manager.canonicalize_tokens(toks)
                kw_tokens.update(toks)
                canon_kw_tokens.update(ctoks)
            intent_def.keyword_set = frozenset(kw_tokens)
            intent_def.canon_keyword_set = frozenset(canon_kw_tokens)

            for pattern in intent_def.patterns:
                norm = self.normalizer.normalize(pattern)
                base_str = norm.expanded or pattern.lower()
                # Preserve a sentinel token when compiling math patterns so
                # "what is 12 * 5" never reduces to bare ["what"]!
                if norm.math_expressions and intent_def.tag == "math_expression":
                    base_str = f"{base_str} mathexpr".strip()
                toks_full = self.tokenizer.tokenize(base_str)
                toks_content = self.tokenizer.filter_stopwords(toks_full, preserve_minimum=True)
                toks_clean = self.tokenizer.remove_filler_tokens(
                    toks_full, self.synonym_manager.filler_words
                )
                canon_toks, _ = self.synonym_manager.canonicalize_tokens(toks_clean)
                canon_toks_filtered = self.tokenizer.filter_stopwords(
                    canon_toks, preserve_minimum=True
                )
                canon_str = " ".join(canon_toks_filtered)
                tri_c, tri_n = char_ngram_profile(canon_str or base_str, 3)
                bi_c, bi_n = char_ngram_profile(canon_str or base_str, 2)
                bigrams = frozenset(
                    (canon_toks_filtered[i], canon_toks_filtered[i + 1])
                    for i in range(len(canon_toks_filtered) - 1)
                )
                compiled.append(
                    _CompiledPattern(
                        raw=base_str,
                        tokens_full=toks_full,
                        tokens_content=toks_content,
                        canon_text=canon_str,
                        canon_tokens=canon_toks_filtered,
                        tok_set=frozenset(toks_content),
                        canon_set=frozenset(canon_toks_filtered),
                        bigrams=bigrams,
                        char_tri=tri_c,
                        char_tri_norm=tri_n,
                        char_bi=bi_c,
                        char_bi_norm=bi_n,
                    )
                )
                raw_docs.append(toks_content)
                canon_docs.append(canon_toks_filtered)

            intent_def.compiled_patterns = compiled

        self.idf_weights = compute_idf_weights(raw_docs)
        self.canon_idf_weights = compute_idf_weights(canon_docs)

        # Populate IDF-weighted token vectors once IDF tables are computed.
        for intent_def in self.intents:
            for pat in intent_def.compiled_patterns:
                pat.tok_counts, pat.tok_wvec, pat.tok_norm = weighted_token_profile(
                    pat.tokens_content, self.idf_weights
                )
                pat.canon_counts, pat.canon_wvec, pat.canon_norm = weighted_token_profile(
                    pat.canon_tokens, self.canon_idf_weights
                )

    @classmethod
    def load_intents(cls, filepath: Path) -> list[IntentDefinition]:
        """Load raw intent definitions from static JSON."""
        with filepath.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        raw_intents = payload.get("intents", []) if isinstance(payload, dict) else []
        return [
            IntentDefinition(
                tag=str(item["tag"]),
                category=str(item.get("category", "general")),
                description=str(item.get("description", item["tag"])),
                priority=float(item.get("priority", 1.0)),
                keywords=[str(k) for k in item.get("keywords", [])],
                patterns=[str(p) for p in item.get("patterns", [])],
                responses=[str(r) for r in item.get("responses", [])],
            )
            for item in raw_intents
        ]

    def _preprocess(self, text: str) -> tuple[
        NormalizedText,
        str,
        str,
        list[str],
        list[str],
        list[str],
        list[SpellCorrection],
        list[tuple[str, str]],
        ExtractedEntities,
    ]:
        norm = self.normalizer.normalize(text)
        expanded = norm.expanded

        # Spell checking (skip if disabled or empty).
        corrections: list[SpellCorrection] = []
        corrected_text = expanded
        if self.config.enable_spell_check and expanded:
            corrected_text, corrections = self.spell_checker.correct_text(
                expanded, raw_text=norm.raw_text
            )
            # Re-run light abbreviation pass only for corrected chat slang tokens.
            re_toks: list[str] = []
            for tok in corrected_text.split():
                if tok in self.normalizer.abbreviations:
                    re_toks.extend(self.normalizer.abbreviations[tok].split())
                else:
                    re_toks.append(tok)
            corrected_text = " ".join(re_toks)

        tokens_full = self.tokenizer.tokenize(corrected_text)
        tokens_no_filler = self.tokenizer.remove_filler_tokens(
            tokens_full, self.synonym_manager.filler_words
        )
        tokens_content = self.tokenizer.filter_stopwords(tokens_no_filler, preserve_minimum=True)

        # Canonicalize on filler-trimmed full tokens so multi-word phrases stay intact
        # (e.g., "tell me about", "what is your name", "make it shorter").
        canon_full, syn_mappings = self.synonym_manager.canonicalize_tokens(tokens_no_filler)
        canon_tokens = self.tokenizer.filter_stopwords(canon_full, preserve_minimum=True)
        canonical_text = " ".join(canon_tokens)

        entities = self.entity_extractor.extract(norm, corrected_text, tokens_full, tokens_content)
        return (
            norm,
            corrected_text,
            canonical_text,
            tokens_full,
            tokens_content,
            canon_tokens,
            corrections,
            syn_mappings,
            entities,
        )

    @staticmethod
    def _is_pure_math_query(raw_text: str, norm: NormalizedText) -> bool:
        if norm.code_snippets:
            return False
        if norm.math_expressions:
            # Verify the message isn't mainly asking to *explain* a concept/formula.
            stripped = norm.expanded.lower()
            if not re.search(r"\b(?:explain|define|compare|history|who\s+invented)\b", stripped):
                return True
        return bool(_MATH_STRONG_RE.search(raw_text.strip()))

    def _apply_structural_bonuses(
        self,
        intent_def: IntentDefinition,
        base_score: float,
        norm: NormalizedText,
        corrected_text: str,
        tokens_full: Sequence[str],
        canon_tokens: Sequence[str],
        entities: ExtractedEntities,
    ) -> float:
        """Apply light, interpretable structural rule nudges to disambiguate close intents."""
        tag = intent_def.tag
        score = base_score
        tok_set = set(tokens_full)
        canon_set = set(canon_tokens)

        # Code snippets strongly signal code explanation or debugging.
        if entities.code_snippets:
            if tag == "code_debugging" and (tok_set & {"error", "bug", "fix", "debug", "crash", "exception", "traceback", "wrong", "issue"}):
                score += 0.22
            elif tag == "code_explanation" and not (tok_set & {"error", "bug", "fix", "debug", "crash"}):
                score += 0.18

        # Pure mathematical expression detection.
        if tag == "math_expression" and self._is_pure_math_query(norm.raw_text, norm):
            score = max(score, 0.90)

        # Explicit keyword cues for crisp tie-breaking across overlapping question types.
        if tag == "comparison_request":
            if entities.comparison_pair or (tok_set & {"compare", "vs", "versus", "difference", "differences", "contrast"}):
                score += 0.14
        elif tag == "step_by_step_request":
            if "step-by-step" in canon_set or "step-by-step" in tok_set or "step by step" in corrected_text or "walk me through" in corrected_text:
                score += 0.24
        elif tag == "summarization_request":
            if canon_set & {"summarize"} or tok_set & {"summary", "summarize", "tldr", "recap"}:
                if "last" not in tok_set and "previous" not in tok_set and "answer" not in tok_set:
                    score += 0.12
        elif tag == "definition_request":
            if (tok_set & {"define", "definition"}) or "meaning of" in corrected_text:
                score += 0.16
            elif "what" in tok_set and not (tok_set & {"define", "definition", "meaning", "mean"}):
                # Avoid stealing plain "what is X" questions away from question_what.
                score *= 0.80
        elif tag == "explanation_request":
            if (tok_set & {"explain", "describe", "elaborate"}) or "tell me about" in corrected_text:
                if not (tok_set & {"more", "simpler", "simply", "shorter", "longer", "again", "step-by-step", "code", "snippet"}):
                    if "how you work" not in corrected_text and "architecture" not in tok_set:
                        score += 0.08
        elif tag == "control_simplify":
            if "simplify" in canon_set or "simpler" in tok_set or "eli5" in corrected_text or "what do you mean" in corrected_text:
                score += 0.14
        elif tag == "control_shorter":
            if "shorter" in canon_set or "brief" in tok_set or "concise" in tok_set:
                score += 0.14
        elif tag == "control_longer":
            if "longer" in canon_set and not (tok_set & {"tell", "explain"}):
                score += 0.12
        elif tag == "control_explain_more":
            if "tell me more" in corrected_text or "explain more" in corrected_text or "more detail" in corrected_text or "more details" in corrected_text:
                score += 0.16
        elif tag == "control_repeat":
            if "repeat" in canon_set:
                score += 0.18
        elif tag == "control_continue":
            if "continue" in canon_set or "other one" in corrected_text or "other one" in " ".join(canon_tokens):
                score += 0.14
        elif tag == "control_new_conversation":
            if "new conversation" in " ".join(canon_tokens) or "new chat" in corrected_text or "start over" in corrected_text or "clear chat" in corrected_text:
                score += 0.18
        elif tag == "control_change_topic":
            if "change topic" in " ".join(canon_tokens) or "different topic" in corrected_text or "something else" in corrected_text:
                score += 0.18
        elif tag == "control_correct_previous":
            if "correct previous" in " ".join(canon_tokens) or "wrong" in tok_set or "incorrect" in tok_set:
                if "not" in tok_set or "answer" in tok_set or "you" in tok_set or "that" in tok_set or "correct" in tok_set or "mistake" in tok_set:
                    score += 0.15
        elif tag == "control_give_example":
            if ("example" in canon_set or "examples" in tok_set) and not entities.topics and not entities.languages:
                score += 0.14
        elif tag == "examples_request":
            if ("example" in canon_set or "examples" in tok_set) and (entities.topics or entities.languages):
                if not (tok_set & {"code", "program", "snippet", "script"}):
                    score += 0.18
        elif tag == "programming_examples":
            if ("example" in canon_set or "examples" in tok_set) and (tok_set & {"code", "program", "snippet", "script"}):
                score += 0.18
            elif not (tok_set & {"code", "program", "snippet", "script", "write"}):
                score *= 0.78
        elif tag == "question_why":
            if tokens_full and tokens_full[0] in {"why"}:
                score += 0.12
        elif tag == "question_who":
            if tokens_full and tokens_full[0] == "who" and "who are you" not in corrected_text:
                score += 0.12
        elif tag == "question_when":
            if tokens_full and tokens_full[0] == "when":
                score += 0.12
        elif tag == "question_where":
            if tokens_full and tokens_full[0] == "where":
                score += 0.12
        elif tag == "question_which":
            if tokens_full and tokens_full[0] == "which" and not (tok_set & {"subjects", "topics", "questions"} and "you" in tok_set):
                score += 0.12
        elif tag == "question_yes_no":
            if (
                norm.has_question_mark
                and tokens_full
                and tokens_full[0] in {"is", "are", "does", "do", "can", "will", "should", "was", "were"}
                and not (tok_set & {"your", "you", "help", "explain", "repeat", "simplify", "shorten"})
            ):
                score += 0.10
        elif tag == "question_what":
            if tokens_full and tokens_full[0] == "what" and not (tok_set & {"your", "you", "difference", "mean", "meaning", "definition", "up"}):
                score += 0.08
                if entities.topics or entities.languages:
                    score += 0.10
        elif tag == "question_how":
            if tokens_full and tokens_full[0] == "how" and "how are you" not in corrected_text and "how do you work" not in corrected_text:
                score += 0.08
        elif tag == "greeting":
            if (tok_set & {"hello", "hi", "hey", "howdy", "yo", "hola", "namaste"}) or "what is up" in corrected_text:
                score += 0.10
        elif tag == "tell_joke":
            if "joke" in canon_set:
                score += 0.16
        elif tag == "ask_identity":
            if "what is your name" in corrected_text or "who are you" in corrected_text:
                score += 0.15
        elif tag == "ask_capabilities":
            if "what can you do" in corrected_text or "capabilities" in tok_set or ("you" in tok_set and (tok_set & {"subjects", "topics", "features", "abilities", "skills"})):
                score += 0.18
        elif tag == "ask_how_it_works":
            if "how do you work" in corrected_text or "how you work" in corrected_text or "rule based" in corrected_text or "architecture" in tok_set:
                score += 0.18
            elif ("you" in tok_set) and (tok_set & {"openai", "chatgpt", "gpt", "gemini", "claude", "ollama", "llm", "api", "database", "internet", "offline"}):
                score += 0.34
        elif tag == "compliment":
            if ("awesome" in canon_set or "clever" in tok_set or "great job" in corrected_text or "good job" in corrected_text) and not ("i feel" in corrected_text or "i am" in corrected_text):
                score += 0.20
        elif tag == "disagreement":
            if "doubt" in tok_set and "myself" not in tok_set and "i" in tok_set:
                score += 0.30
        elif tag == "ask_encouragement":
            if "doubt" in tok_set and "myself" not in tok_set:
                score *= 0.65
            elif "encourage" in canon_set:
                score += 0.15
        elif tag == "emotion_excitement":
            if tok_set & {"thrilled", "excited", "stoked", "pumped", "hyped"}:
                score += 0.14
        elif tag == "programming_python" and "python" in entities.languages and not (tok_set & {"vs", "versus", "compare", "difference", "explain", "what", "why", "when", "where", "who", "is", "code"}):
            score += 0.10
        elif tag == "programming_java" and "java" in entities.languages and not (tok_set & {"vs", "versus", "compare", "difference", "explain", "what", "why", "when", "where", "who", "is", "code"}):
            score += 0.10
        elif tag == "programming_c" and "c" in entities.languages and not (tok_set & {"vs", "versus", "compare", "difference", "explain", "what", "why", "when", "where", "who", "is", "code"}):
            score += 0.10
        elif tag == "algorithm_explanation":
            if "step-by-step" in tok_set or "step-by-step" in canon_set or "step by step" in corrected_text:
                score *= 0.85
            elif "algorithms" in entities.subjects and (tok_set & {"explain", "teach", "algorithm", "algorithms", "sort", "search", "levenshtein", "jaccard", "dijkstra", "bfs", "dfs", "quicksort", "mergesort"}):
                if not (tok_set & {"compare", "vs", "versus", "difference", "summarize", "example", "examples"}):
                    score += 0.18

        # Mild dampening for bare generic WH-question intents when NO intent keyword
        # matches and the input looks completely unrelated/gibberish.
        if intent_def.category == "question" and not (tok_set & intent_def.keyword_set) and not (canon_set & intent_def.canon_keyword_set):
            if not entities.topics and not entities.languages:
                score *= 0.80

        # Subtle intent priority multiplier (kept tight so scores stay faithful).
        score *= 0.94 + 0.06 * min(intent_def.priority, 1.25)
        return min(1.0, max(0.0, score))

    def _score_single(
        self,
        text: str,
        context: ContextManager | None = None,
        weights: ScoringWeights | None = None,
    ) -> RecognitionResult:
        """Score one text segment against every configured intent."""
        active_weights = weights or self.config.weights
        (
            norm,
            corrected_text,
            canonical_text,
            tokens_full,
            tokens_content,
            canon_tokens,
            corrections,
            syn_mappings,
            entities,
        ) = self._preprocess(text)

        ctx_snapshot = context.snapshot() if context else {}

        if not tokens_full and not norm.math_expressions and not norm.code_snippets:
            return RecognitionResult(
                raw_text=text,
                normalized=norm,
                corrected_text=corrected_text,
                canonical_text=canonical_text,
                tokens_full=[],
                tokens_content=[],
                canon_tokens=[],
                spell_corrections=corrections,
                synonym_mappings=syn_mappings,
                entities=entities,
                intent="unknown",
                confidence=0.0,
                confidence_tier="LOW",
                is_ambiguous=False,
                candidates=[],
                context_snapshot=ctx_snapshot,
            )

        candidates: list[IntentCandidate] = []
        input_for_char = canonical_text or corrected_text
        tok_count = len(tokens_full)

        # Precompute query profiles ONCE (eliminates ~940 redundant Counter/norm builds).
        in_tok_set = frozenset(tokens_content)
        in_tok_counts, in_tok_wvec, in_tok_norm = weighted_token_profile(tokens_content, self.idf_weights)
        in_canon_set = frozenset(canon_tokens)
        in_canon_counts, in_canon_wvec, in_canon_norm = weighted_token_profile(canon_tokens, self.canon_idf_weights)
        in_bigrams = frozenset((canon_tokens[i], canon_tokens[i + 1]) for i in range(len(canon_tokens) - 1))
        in_tri, in_tri_norm = char_ngram_profile(input_for_char, 3)
        in_bi, in_bi_norm = char_ngram_profile(input_for_char, 2)

        for intent_def in self.intents:
            ctx_score = (
                context.compute_context_score(intent_def.tag, tok_count)
                if context is not None
                else 0.0
            )
            best_breakdown: ScoreBreakdown | None = None
            pattern_scores: list[float] = []

            for pat in intent_def.compiled_patterns:
                breakdown = compute_hybrid_score_fast(
                    input_tok_set=in_tok_set,
                    input_tok_counts=in_tok_counts,
                    input_tok_wvec=in_tok_wvec,
                    input_tok_norm=in_tok_norm,
                    pat_tok_set=pat.tok_set,
                    pat_tok_counts=pat.tok_counts,
                    pat_tok_wvec=pat.tok_wvec,
                    pat_tok_norm=pat.tok_norm,
                    input_canon_seq=canon_tokens,
                    input_canon_set=in_canon_set,
                    input_canon_counts=in_canon_counts,
                    input_canon_wvec=in_canon_wvec,
                    input_canon_norm=in_canon_norm,
                    input_bigrams=in_bigrams,
                    pat_canon_seq=pat.canon_tokens,
                    pat_canon_set=pat.canon_set,
                    pat_canon_counts=pat.canon_counts,
                    pat_canon_wvec=pat.canon_wvec,
                    pat_canon_norm=pat.canon_norm,
                    pat_bigrams=pat.bigrams,
                    input_text=input_for_char,
                    pat_text=pat.canon_text or pat.raw,
                    input_tri=in_tri,
                    input_tri_norm=in_tri_norm,
                    input_bi=in_bi,
                    input_bi_norm=in_bi_norm,
                    pat_tri=pat.char_tri,
                    pat_tri_norm=pat.char_tri_norm,
                    pat_bi=pat.char_bi,
                    pat_bi_norm=pat.char_bi_norm,
                    idf_weights=self.idf_weights,
                    canon_idf_weights=self.canon_idf_weights,
                    context_score=ctx_score,
                    weights=active_weights,
                    matched_pattern=pat.raw,
                )
                pattern_scores.append(breakdown.total_score)
                if best_breakdown is None or breakdown.total_score > best_breakdown.total_score:
                    best_breakdown = breakdown

            if best_breakdown is None:
                continue

            # Blend max pattern score (0.88) with mean of top-3 patterns (0.12) for stability.
            top_sorted = sorted(pattern_scores, reverse=True)
            top3 = top_sorted[:3]
            blended_raw = 0.88 * top_sorted[0] + 0.12 * (sum(top3) / len(top3))

            final_score = self._apply_structural_bonuses(
                intent_def=intent_def,
                base_score=blended_raw,
                norm=norm,
                corrected_text=corrected_text,
                tokens_full=tokens_full,
                canon_tokens=canon_tokens,
                entities=entities,
            )

            # Safeguard against very weak matches receiving a high context-only score.
            content_signal = max(
                best_breakdown.token_score,
                best_breakdown.phrase_score,
                best_breakdown.synonym_score,
            )
            if content_signal < 0.18 and best_breakdown.char_score < 0.40 and not self._is_pure_math_query(norm.raw_text, norm):
                final_score = min(final_score, 0.32)

            candidates.append(
                IntentCandidate(
                    intent=intent_def.tag,
                    description=intent_def.description,
                    category=intent_def.category,
                    score=round(final_score, 4),
                    breakdown=best_breakdown,
                    raw_pattern_score=round(blended_raw, 4),
                )
            )

        candidates.sort(key=lambda c: c.score, reverse=True)
        top_k = candidates[: self.config.top_k_candidates]
        thresholds = self.config.thresholds

        if not candidates:
            return RecognitionResult(
                raw_text=text,
                normalized=norm,
                corrected_text=corrected_text,
                canonical_text=canonical_text,
                tokens_full=tokens_full,
                tokens_content=tokens_content,
                canon_tokens=canon_tokens,
                spell_corrections=corrections,
                synonym_mappings=syn_mappings,
                entities=entities,
                intent="unknown",
                confidence=0.0,
                confidence_tier="LOW",
                is_ambiguous=False,
                candidates=[],
                context_snapshot=ctx_snapshot,
            )

        best = candidates[0]
        second = candidates[1] if len(candidates) > 1 else None

        is_ambiguous = bool(
            second is not None
            and best.score >= thresholds.medium_confidence
            and (best.score - second.score) < thresholds.ambiguity_margin
            and second.score >= thresholds.medium_confidence
            # Do not flag harmless synonym-pair ties like greeting/small_talk? Actually keep honest!
        )

        if best.score >= thresholds.high_confidence:
            tier = "HIGH"
            chosen_intent = best.intent
        elif best.score >= thresholds.medium_confidence:
            tier = "MEDIUM"
            chosen_intent = best.intent
        else:
            tier = "LOW"
            chosen_intent = "unknown"

        return RecognitionResult(
            raw_text=text,
            normalized=norm,
            corrected_text=corrected_text,
            canonical_text=canonical_text,
            tokens_full=tokens_full,
            tokens_content=tokens_content,
            canon_tokens=canon_tokens,
            spell_corrections=corrections,
            synonym_mappings=syn_mappings,
            entities=entities,
            intent=chosen_intent,
            confidence=best.score,
            confidence_tier=tier,
            is_ambiguous=is_ambiguous,
            candidates=top_k,
            context_snapshot=ctx_snapshot,
        )

    def _split_multi_intent(self, raw_text: str) -> list[str]:
        """Split a multi-request message into ordered clauses without breaking whole phrases."""
        text = raw_text.strip()
        if not text or "```" in text:
            return [text]

        # Protect comparison/compound phrases like "compare Python and Java".
        if _NO_SPLIT_GUARD_RE.search(text) and not re.search(r"[;?!]\s+\w|\band\s+then\b|\balso\b", text, re.IGNORECASE):
            return [text]

        # Iterative split preserving captured leading greeting prefixes like "Hello, ...".
        parts: list[str] = []
        cursor = 0
        for match in _MULTI_SPLIT_RE.finditer(text):
            start, end = match.span()
            if match.group(1):
                # Leading greeting/gratitude before comma: keep group(1) as its own clause.
                prefix = match.group(1).strip()
                if prefix:
                    parts.append(prefix)
                cursor = end
                continue
            chunk = text[cursor:start].strip(" ,;.")
            if chunk:
                parts.append(chunk)
            cursor = end
        tail = text[cursor:].strip(" ,;.")
        if tail:
            parts.append(tail)

        # Clean empty/tiny noise clauses.
        cleaned = [p for p in parts if len(p) >= 2]
        return cleaned if len(cleaned) >= 2 else [text]

    def recognize(
        self,
        text: str,
        context: ContextManager | None = None,
        weights: ScoringWeights | None = None,
    ) -> RecognitionResult:
        """Recognize user intent(s) from raw input with optional multi-intent parsing."""
        if not isinstance(text, str):
            text = str(text or "")
        text = text.strip()[: self.config.max_input_length]

        single = self._score_single(text, context=context, weights=weights)

        if not self.config.enable_multi_intent:
            return single

        clauses = self._split_multi_intent(text)
        if len(clauses) < 2:
            return single

        # Never split if whole sentence is a single clear comparison request with no ";"/ "and then".
        if single.intent == "comparison_request" and single.confidence >= 0.72:
            if not re.search(r"[;?!]\s+\w|\band\s+then\b|\balso\b", text, re.IGNORECASE):
                return single

        sub_results: list[RecognitionResult] = []
        seen_intents: set[str] = set()
        min_conf = self.config.thresholds.min_multi_intent_confidence

        for clause in clauses:
            res = self._score_single(clause, context=context, weights=weights)
            if res.confidence >= min_conf and res.intent != "unknown":
                # Keep distinct intents in original order.
                if res.intent not in seen_intents:
                    seen_intents.add(res.intent)
                    sub_results.append(res)

        if len(sub_results) >= 2:
            # Attach multi-intent results onto the full-utterance recognition trace.
            primary = sub_results[0]
            return RecognitionResult(
                raw_text=single.raw_text,
                normalized=single.normalized,
                corrected_text=single.corrected_text,
                canonical_text=single.canonical_text,
                tokens_full=single.tokens_full,
                tokens_content=single.tokens_content,
                canon_tokens=single.canon_tokens,
                spell_corrections=single.spell_corrections,
                synonym_mappings=single.synonym_mappings,
                entities=single.entities,
                intent=primary.intent,
                confidence=round(sum(r.confidence for r in sub_results) / len(sub_results), 4),
                confidence_tier="HIGH" if all(r.confidence >= self.config.thresholds.high_confidence for r in sub_results) else "MEDIUM",
                is_ambiguous=False,
                candidates=single.candidates,
                sub_results=sub_results,
                is_multi_intent=True,
                context_snapshot=single.context_snapshot,
            )

        return single
