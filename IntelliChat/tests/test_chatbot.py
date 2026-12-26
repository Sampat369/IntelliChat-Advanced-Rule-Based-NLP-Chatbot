"""End-to-end integration tests for IntelliChatEngine, math, code, and honesty."""

from __future__ import annotations

import pytest

from chatbot.config import EngineConfig
from chatbot.response_engine import IntelliChatEngine, solve_math_expression


@pytest.fixture(scope="module")
def engine() -> IntelliChatEngine:
    return IntelliChatEngine(EngineConfig(seed=7))


def test_empty_and_whitespace_input(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    res = engine.chat("   ", ctx)
    assert res.intent == "empty_input"
    assert "message" in res.text.lower()


def test_safe_math_evaluator(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    assert "96" in engine.chat("12 * (5 + 3)", ctx).text
    assert "2" in engine.chat("solve 2x + 3 = 7", ctx).text
    assert "50" in engine.chat("what is 25% of 200", ctx).text
    assert "12" in engine.chat("sqrt(144)", ctx).text
    assert "divide by zero" in (solve_math_expression("10 / 0") or "").lower()
    # Guard against oversized exponents / unsafe code injection.
    assert solve_math_expression("__import__('os').system('echo hi')") is None


def test_static_code_explanation(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    res = engine.chat("Explain `for i in range(5): print(i)`", ctx)
    assert "for" in res.text.lower()
    assert "range(5)" in res.text


def test_honest_unknown_and_live_info_handling(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    gibberish = engine.chat("asdfghjkl qwertz", ctx)
    assert gibberish.confidence_tier == "LOW"
    assert gibberish.intent == "unknown"

    weather = engine.chat("What is the weather in Tokyo right now?", ctx)
    assert any(w in weather.text.lower() for w in ("offline", "don't have", "do not have", "cannot", "can't"))


def test_multi_intent_end_to_end_response(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    res = engine.chat("Hello, what is your name and what can you do?", ctx)
    assert "IntelliChat" in res.text
    assert "---" in res.text
    assert len(res.intents) >= 3


def test_debug_info_contains_all_required_fields(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    res = engine.chat("explane pytohn lops", ctx)
    dbg = res.debug_info
    for key in (
        "normalized_input",
        "detected_intent",
        "keywords",
        "entities",
        "candidates",
        "confidence",
        "response_source",
        "context_used",
    ):
        assert key in dbg


def test_programming_and_science_kb_answers(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    assert "Guido van Rossum" in engine.chat("Who invented Python?", ctx).text
    assert "LIFO" in engine.chat("Compare stack and queue", ctx).text
    assert "O(log n)" in engine.chat("Explain binary search", ctx).text
    assert "glucose" in engine.chat("Explain photosynthesis", ctx).text.lower()
