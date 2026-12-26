"""Tests for text normalization, spell checking, and synonym canonicalization."""

from __future__ import annotations

import pytest

from chatbot.config import EngineConfig
from chatbot.response_engine import IntelliChatEngine


@pytest.fixture(scope="module")
def engine() -> IntelliChatEngine:
    return IntelliChatEngine(EngineConfig())


def test_raw_text_preserved(engine: IntelliChatEngine) -> None:
    raw = "HOW ARE YOU??"
    res = engine.normalizer.normalize(raw)
    assert res.raw_text == raw
    assert res.expanded == "how are you"
    assert res.has_question_mark is True


def test_elongation_and_informal_language(engine: IntelliChatEngine) -> None:
    assert "what is up" in engine.normalizer.normalize("whats up brooo").expanded
    assert engine.normalizer.normalize("u r awesome").expanded == "you are awesome"
    assert engine.normalizer.normalize("plz hlp me").expanded == "please help me"
    assert "hello" in engine.normalizer.normalize("hiiiii").expanded or "hi" in engine.normalizer.normalize("hiiiii").expanded
    assert "good morning" in engine.normalizer.normalize("gud morng").expanded


def test_double_letters_not_destroyed(engine: IntelliChatEngine) -> None:
    for word in ("loop", "class", "tree", "good", "hello", "recursion", "algorithm"):
        assert engine.normalizer.normalize(word).expanded == word


def test_code_and_math_preserved(engine: IntelliChatEngine) -> None:
    code_msg = "Explain `for i in range(10): print(i)`"
    res_code = engine.normalizer.normalize(code_msg)
    assert res_code.raw_text == code_msg
    assert len(res_code.code_snippets) == 1
    assert "for i in range(10): print(i)" in res_code.code_snippets[0]

    math_msg = "What is 12 * (5 + 3)?"
    res_math = engine.normalizer.normalize(math_msg)
    assert len(res_math.math_expressions) >= 1
    assert "12 * (5 + 3)" in res_math.math_expressions[0]

    tech_msg = "Compare C++ and C# performance"
    res_tech = engine.normalizer.normalize(tech_msg)
    assert "c++" in res_tech.expanded
    assert "c#" in res_tech.expanded


def test_contextual_ur(engine: IntelliChatEngine) -> None:
    assert engine.normalizer.normalize("wht is ur name").expanded == "what is your name"
    assert engine.normalizer.normalize("ur awesome").expanded == "you are awesome"


def test_unicode_folding(engine: IntelliChatEngine) -> None:
    res = engine.normalizer.normalize("What’s 6 × 7 − 2?")
    assert "what is" in res.expanded
    assert res.math_expressions and "6 * 7 - 2" in res.math_expressions[0]


def test_spell_checker_fixes_typos_and_protects_terms(engine: IntelliChatEngine) -> None:
    corrected, edits = engine.spell_checker.correct_text("pytohn algorthm recusrion")
    assert "python" in corrected
    assert "algorithm" in corrected
    assert "recursion" in corrected
    assert len(edits) == 3

    # Technical acronyms and mid-sentence proper nouns must stay untouched.
    safe_text, safe_edits = engine.spell_checker.correct_text(
        "explain bst dfs bfs oop",
        raw_text="Explain bst dfs bfs oop",
    )
    assert safe_text == "explain bst dfs bfs oop"
    assert safe_edits == []

    name_text, name_edits = engine.spell_checker.correct_text(
        "my name is aarav",
        raw_text="My name is Aarav",
    )
    assert name_text == "my name is aarav"
    assert name_edits == []


def test_synonym_trie_phrase_canonicalization(engine: IntelliChatEngine) -> None:
    tokens, mappings = engine.synonym_manager.canonicalize_tokens("tell me about python".split())
    assert tokens[0] == "explain"
    assert "python" in tokens
    assert mappings

    tokens2, _ = engine.synonym_manager.canonicalize_tokens("much appreciated".split())
    assert "thank" in tokens2

    tokens3, _ = engine.synonym_manager.canonicalize_tokens("make it shorter".split())
    assert "shorter" in tokens3
