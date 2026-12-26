"""Tests for short-term context awareness, follow-ups, clarification, and reset."""

from __future__ import annotations

import pytest

from chatbot.config import EngineConfig
from chatbot.response_engine import IntelliChatEngine


@pytest.fixture(scope="module")
def engine() -> IntelliChatEngine:
    return IntelliChatEngine(EngineConfig(seed=42))


def test_multi_turn_python_followup_flow(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()

    r1 = engine.chat("Hi.", ctx)
    assert r1.intent == "greeting"

    r2 = engine.chat("What is Python?", ctx)
    assert ctx.active_kb_id == "python_overview"
    assert "Python" in r2.text

    r3 = engine.chat("Explain it more simply.", ctx)
    assert r3.intent == "control_simplify"
    assert "simple explanation" in r3.text.lower()
    assert "Python" in r3.text

    r4 = engine.chat("Give me an example.", ctx)
    assert r4.intent == "control_give_example"
    assert "```python" in r4.text

    r5 = engine.chat("Make it shorter.", ctx)
    assert r5.intent == "control_shorter"
    assert len(r5.text) < len(r2.text)

    r6 = engine.chat("Repeat that.", ctx)
    assert r6.intent == "control_repeat"
    assert "Python" in r6.text


def test_entity_carryover_for_python_loops(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    r1 = engine.chat("Explain Python loops", ctx)
    assert ctx.active_kb_id == "python_loops"
    assert "loop" in r1.text.lower()

    r2 = engine.chat("Give an example.", ctx)
    assert "for " in r2.text or "while " in r2.text


def test_comparison_other_one_followup(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    r1 = engine.chat("Compare stack and queue", ctx)
    assert r1.intent == "comparison_request"
    assert ctx.last_comparison_pair == ("Stack", "Queue")

    r2 = engine.chat("What about the other one?", ctx)
    assert "Queue" in r2.text


def test_incomplete_topic_resolution(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    r1 = engine.chat("Can you tell me about...", ctx)
    assert "what topic" in r1.text.lower()

    r2 = engine.chat("recursion", ctx)
    assert "Recursion" in r2.text


def test_new_conversation_resets_context(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    engine.chat("What is binary search?", ctx)
    assert ctx.active_kb_id is not None

    engine.chat("Start a new conversation", ctx)
    assert ctx.active_kb_id is None
    assert ctx.active_topic is None
    assert ctx.last_comparison_pair is None


def test_history_window_is_bounded(engine: IntelliChatEngine) -> None:
    ctx = engine.create_context()
    for _ in range(15):
        engine.chat("hello", ctx)
    assert len(ctx.history) <= engine.config.max_history_turns
