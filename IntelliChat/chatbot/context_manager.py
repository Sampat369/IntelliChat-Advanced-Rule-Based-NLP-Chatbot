"""Short-term session-scoped conversation context manager.

Maintains a bounded `collections.deque` of recent turns plus active topic,
technology, entities, response detail level, comparison pair, and pending
clarification state. Zero disk/database persistence: resets completely when
the user starts a New Chat or when the Streamlit session ends.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

# Intents that benefit from an active topic already being in conversation context.
FOLLOW_UP_CONTROL_INTENTS: frozenset[str] = frozenset(
    {
        "control_repeat",
        "control_explain_more",
        "control_simplify",
        "control_shorter",
        "control_longer",
        "control_give_example",
        "control_continue",
        "control_correct_previous",
        "question_why",
        "question_how",
    }
)


@dataclass
class ConversationTurn:
    """One recorded user or assistant message in the active session window."""

    role: str
    text: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%H:%M"))
    intent: str | None = None
    intents: list[str] = field(default_factory=list)
    topic: str | None = None
    kb_entry_id: str | None = None
    detail_level: str = "standard"
    confidence: float = 0.0
    entities: dict[str, Any] = field(default_factory=dict)
    response_source: str = ""
    debug_info: dict[str, Any] | None = None


@dataclass
class PendingClarification:
    """Stores a medium-confidence guess awaiting user yes/no confirmation."""

    proposed_intent: str
    proposed_description: str
    original_text: str
    entities: dict[str, Any] = field(default_factory=dict)
    kb_entry_id: str | None = None


class ContextManager:
    """Bounded in-memory conversational state for one chat session."""

    def __init__(self, max_turns: int = 20) -> None:
        self.max_turns = max(4, max_turns)
        self.history: deque[ConversationTurn] = deque(maxlen=self.max_turns)
        self.active_topic: str | None = None
        self.active_kb_id: str | None = None
        self.active_technology: str | None = None
        self.active_entities: dict[str, Any] = {}
        self.last_intent: str | None = None
        self.last_bot_response: str | None = None
        self.last_detail_level: str = "standard"
        self.last_comparison_pair: tuple[str, str] | None = None
        self.example_cursor: dict[str, int] = {}
        self.pending_clarification: PendingClarification | None = None
        self.awaiting_topic_intent: str | None = None
        self.recent_responses: dict[str, str] = {}

    def reset(self) -> None:
        """Completely clear session conversation context."""
        self.history.clear()
        self.active_topic = None
        self.active_kb_id = None
        self.active_technology = None
        self.active_entities = {}
        self.last_intent = None
        self.last_bot_response = None
        self.last_detail_level = "standard"
        self.last_comparison_pair = None
        self.example_cursor.clear()
        self.pending_clarification = None
        self.awaiting_topic_intent = None
        self.recent_responses.clear()

    def add_user_turn(
        self,
        text: str,
        intent: str,
        intents: list[str],
        entities: dict[str, Any],
        confidence: float,
    ) -> None:
        """Record a user turn in the bounded session deque."""
        self.history.append(
            ConversationTurn(
                role="user",
                text=text,
                intent=intent,
                intents=list(intents),
                topic=self.active_topic,
                confidence=confidence,
                entities=dict(entities),
            )
        )

    def add_bot_turn(
        self,
        text: str,
        *,
        intent: str,
        intents: list[str],
        topic: str | None = None,
        kb_entry_id: str | None = None,
        technology: str | None = None,
        detail_level: str = "standard",
        comparison_pair: tuple[str, str] | None = None,
        confidence: float = 0.0,
        response_source: str = "",
        debug_info: dict[str, Any] | None = None,
    ) -> None:
        """Record an assistant turn and refresh active conversational slots."""
        self.history.append(
            ConversationTurn(
                role="assistant",
                text=text,
                intent=intent,
                intents=list(intents),
                topic=topic or self.active_topic,
                kb_entry_id=kb_entry_id,
                detail_level=detail_level,
                confidence=confidence,
                response_source=response_source,
                debug_info=debug_info,
            )
        )
        self.last_intent = intent
        if intent != "control_repeat":
            self.last_bot_response = text
        self.last_detail_level = detail_level
        if topic:
            self.active_topic = topic
        if kb_entry_id:
            self.active_kb_id = kb_entry_id
        if technology:
            self.active_technology = technology
        if comparison_pair:
            self.last_comparison_pair = comparison_pair

    def next_example_index(self, kb_id: str, total_examples: int) -> int:
        """Cycle through multiple examples for a KB entry without repeating immediately."""
        if total_examples <= 0:
            return 0
        idx = self.example_cursor.get(kb_id, 0) % total_examples
        self.example_cursor[kb_id] = (idx + 1) % total_examples
        return idx

    def compute_context_score(self, candidate_intent: str, input_token_count: int) -> float:
        """Return a [0.0, 1.0] relevance boost used as the 10% context factor."""
        score = 0.0

        # Strongly favor yes/no confirmation when awaiting clarification reply.
        if self.pending_clarification is not None and candidate_intent in {"confirmation", "rejection"}:
            score = max(score, 0.95)

        # Boost explanation intent when bot just asked "Which topic would you like?"
        if self.awaiting_topic_intent is not None and candidate_intent == self.awaiting_topic_intent:
            score = max(score, 0.70)

        # Boost follow-up/control intents when an active topic exists (especially short queries).
        if self.active_kb_id is not None or self.last_bot_response is not None:
            if candidate_intent in FOLLOW_UP_CONTROL_INTENTS:
                score = max(score, 0.85 if input_token_count <= 5 else 0.60)

        # Slight continuity boost for matching programming topic follow-ups.
        if self.active_technology:
            tech_intent = f"programming_{self.active_technology}"
            if candidate_intent == tech_intent:
                score = max(score, 0.55)
            elif candidate_intent in {"code_debugging", "code_explanation", "programming_examples"}:
                score = max(score, 0.45)

        # Small continuity nudge after greeting -> help/identity/capabilities.
        if self.last_intent == "greeting" and candidate_intent in {
            "ask_help", "ask_capabilities", "ask_identity", "explanation_request", "small_talk"
        }:
            score = max(score, 0.35)

        return min(1.0, score)

    def snapshot(self) -> dict[str, Any]:
        """Return a JSON-serializable summary of current context for Debug Mode."""
        return {
            "turns_in_window": len(self.history),
            "active_topic": self.active_topic,
            "active_kb_id": self.active_kb_id,
            "active_technology": self.active_technology,
            "last_intent": self.last_intent,
            "last_detail_level": self.last_detail_level,
            "last_comparison_pair": list(self.last_comparison_pair) if self.last_comparison_pair else None,
            "awaiting_topic_intent": self.awaiting_topic_intent,
            "pending_clarification": (
                self.pending_clarification.proposed_intent
                if self.pending_clarification
                else None
            ),
        }
