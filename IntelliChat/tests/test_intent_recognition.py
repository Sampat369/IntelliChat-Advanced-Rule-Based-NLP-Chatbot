"""Tests for intent recognition accuracy, multi-intent, typos, and OOD rejection."""

from __future__ import annotations

from pathlib import Path
import pytest

from chatbot.config import EngineConfig
from chatbot.evaluation import evaluate_engine, load_test_dataset
from chatbot.response_engine import IntelliChatEngine

TEST_DATA = Path(__file__).resolve().parent.parent / "data" / "test_dataset.json"


@pytest.fixture(scope="module")
def engine() -> IntelliChatEngine:
    return IntelliChatEngine(EngineConfig())


@pytest.mark.parametrize(
    "utterance",
    [
        "Hello", "Hi", "Hey", "Hii", "Hey there", "Good morning",
        "What's up?", "Howdy", "Yo", "Hello chatbot",
        "Hi, can you help me?", "Hey buddy", "Helo", "Hii there",
        "Hi, how are you doing?",
    ],
)
def test_greeting_variations(engine: IntelliChatEngine, utterance: str) -> None:
    res = engine.recognize(utterance, context=engine.create_context())
    assert "greeting" in res.all_intents


def test_typo_and_slang_recognition(engine: IntelliChatEngine) -> None:
    assert engine.recognize("wht is ur name").intent == "ask_identity"
    assert engine.recognize("wat can u do").intent == "ask_capabilities"
    assert engine.recognize("thnks a lot").intent == "gratitude"
    assert engine.recognize("explane pytohn lops").intent == "explanation_request"
    assert engine.recognize("gud morning").intent == "greeting"
    assert engine.recognize("hw r u").intent == "small_talk"


def test_multi_intent_and_no_over_splitting(engine: IntelliChatEngine) -> None:
    r1 = engine.recognize("Hello, what is your name and what can you do?")
    assert r1.is_multi_intent
    assert {"greeting", "ask_identity", "ask_capabilities"}.issubset(set(r1.all_intents))

    r2 = engine.recognize("Tell me a joke and then explain how you work.")
    assert r2.is_multi_intent
    assert r2.all_intents[:2] == ["tell_joke", "ask_how_it_works"]

    r3 = engine.recognize("Thanks, also help me with something.")
    assert r3.is_multi_intent
    assert {"gratitude", "ask_help"}.issubset(set(r3.all_intents))

    # Must NOT split a single comparison sentence!
    comp = engine.recognize("Compare Python and Java")
    assert not comp.is_multi_intent
    assert comp.intent == "comparison_request"


def test_entity_extraction_for_explanation(engine: IntelliChatEngine) -> None:
    res = engine.recognize("Explain Python loops")
    assert res.intent == "explanation_request"
    assert "python" in res.entities.languages
    assert any("loop" in t.lower() for t in res.entities.topics)


def test_full_dataset_evaluation_honest_metrics(engine: IntelliChatEngine) -> None:
    cases = load_test_dataset(TEST_DATA)
    assert len(cases) >= 200
    report = evaluate_engine(engine, cases)
    # Require genuinely strong algorithmic performance without claiming 100%.
    assert report.accuracy >= 0.85, report.format_summary()
    assert report.unknown_handling_rate >= 0.80, report.format_summary()
    assert report.multi_accuracy >= 0.80, report.format_summary()
