"""Configuration dataclasses and defaults for IntelliChat.

All weights, thresholds, and limits are centralized here so they can be
adjusted programmatically, via unit tests, or interactively from the
Streamlit Developer/Debug sidebar without altering core logic.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = BASE_DIR / "data"
ASSETS_DIR: Path = BASE_DIR / "assets"


@dataclass
class ScoringWeights:
    """Weights for the five-factor hybrid intent recognition score.

    Weights are automatically normalized to sum to 1.0 when scoring so
    interactive slider edits in the UI always produce a valid [0, 1] score.
    """

    token: float = 0.28
    character: float = 0.22
    phrase: float = 0.18
    synonym: float = 0.24
    context: float = 0.08

    def normalized(self) -> "ScoringWeights":
        """Return a copy whose weights sum to 1.0 (falls back to equal weights)."""
        total = self.token + self.character + self.phrase + self.synonym + self.context
        if total <= 0.0:
            return ScoringWeights(0.2, 0.2, 0.2, 0.2, 0.2)
        return ScoringWeights(
            token=self.token / total,
            character=self.character / total,
            phrase=self.phrase / total,
            synonym=self.synonym / total,
            context=self.context / total,
        )

    def as_dict(self) -> dict[str, float]:
        """Serialize weights to a plain dictionary."""
        return {
            "token": round(self.token, 4),
            "character": round(self.character, 4),
            "phrase": round(self.phrase, 4),
            "synonym": round(self.synonym, 4),
            "context": round(self.context, 4),
        }


@dataclass
class ThresholdConfig:
    """Confidence tiers and ambiguity detection thresholds."""

    high_confidence: float = 0.62
    medium_confidence: float = 0.42
    ambiguity_margin: float = 0.06
    kb_min_score: float = 0.34
    kb_ambiguity_margin: float = 0.04
    min_multi_intent_confidence: float = 0.48


@dataclass
class EngineConfig:
    """Top-level configuration bundle for the IntelliChat engine."""

    weights: ScoringWeights = field(default_factory=ScoringWeights)
    thresholds: ThresholdConfig = field(default_factory=ThresholdConfig)
    max_history_turns: int = 20
    max_input_length: int = 2000
    enable_spell_check: bool = True
    enable_multi_intent: bool = True
    top_k_candidates: int = 5
    data_dir: Path = DATA_DIR
    seed: int | None = None
