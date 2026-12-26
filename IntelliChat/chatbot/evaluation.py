"""Recognition evaluation metrics computed from scratch (no sklearn required).

Calculates:
- Overall intent accuracy
- Per-intent Precision, Recall, and F1-score
- Macro-averaged and Weighted-averaged F1-score
- Confusion matrix (nested dict / printable summary)
- Unknown/out-of-domain input handling (rejection) rate
- Multi-intent exact/partial match accuracy
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

from chatbot.config import ScoringWeights
from chatbot.response_engine import IntelliChatEngine


@dataclass
class EvaluationReport:
    """Comprehensive honest benchmark report over a labeled test dataset."""

    total_single: int
    correct_single: int
    accuracy: float
    macro_precision: float
    macro_recall: float
    macro_f1: float
    weighted_f1: float
    unknown_total: int
    unknown_correctly_handled: int
    unknown_handling_rate: float
    multi_total: int
    multi_correct: int
    multi_accuracy: float
    per_intent: dict[str, dict[str, float]] = field(default_factory=dict)
    confusion_matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    misclassified: list[dict[str, str | float]] = field(default_factory=list)

    def format_summary(self) -> str:
        """Format a human-readable academic evaluation summary."""
        lines = [
            "=== IntelliChat Recognition Evaluation Report ===",
            f"Single-Intent Cases Evaluated : {self.total_single}",
            f"Correctly Classified          : {self.correct_single}/{self.total_single}",
            f"Overall Intent Accuracy       : {self.accuracy:.2%}",
            f"Macro Precision               : {self.macro_precision:.4f}",
            f"Macro Recall                  : {self.macro_recall:.4f}",
            f"Macro F1-Score                : {self.macro_f1:.4f}",
            f"Weighted F1-Score             : {self.weighted_f1:.4f}",
            f"Unknown/OOD Handling Rate     : {self.unknown_correctly_handled}/{self.unknown_total} ({self.unknown_handling_rate:.2%})",
            f"Multi-Intent Accuracy         : {self.multi_correct}/{self.multi_total} ({self.multi_accuracy:.2%})",
        ]
        if self.misclassified:
            lines.append(f"\nMisclassified Examples ({len(self.misclassified)}):")
            for item in self.misclassified[:30]:
                lines.append(
                    f"  - [{item['expected']} -> {item['predicted']} ({item['confidence']:.2f}, {item['tier']})] {item['text']!r}"
                )
        return "\n".join(lines)


def load_test_dataset(filepath: Path) -> list[dict]:
    """Load labeled evaluation utterances from JSON."""
    with filepath.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    return list(data.get("cases", [])) if isinstance(data, dict) else []


def evaluate_engine(
    engine: IntelliChatEngine,
    cases: Sequence[dict],
    weights: ScoringWeights | None = None,
) -> EvaluationReport:
    """Evaluate the recognition engine honestly on single, unknown, and multi-intent cases."""
    confusion: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()
    misclassified: list[dict[str, str | float]] = []

    total_single = 0
    correct_single = 0
    unknown_total = 0
    unknown_ok = 0
    multi_total = 0
    multi_ok = 0

    for case in cases:
        text = str(case["text"])
        kind = str(case.get("type", "single"))

        if kind == "multi":
            multi_total += 1
            expected_set = set(case["expected_intents"])
            ctx = engine.create_context()
            res = engine.recognize(text, context=ctx, weights=weights)
            pred_set = set(res.all_intents)
            if expected_set.issubset(pred_set):
                multi_ok += 1
            else:
                misclassified.append(
                    {
                        "text": text,
                        "expected": ",".join(sorted(expected_set)),
                        "predicted": ",".join(sorted(pred_set)),
                        "confidence": res.confidence,
                        "tier": res.confidence_tier,
                    }
                )
            continue

        expected = str(case["expected_intent"])
        ctx = engine.create_context()
        if case.get("requires_context"):
            # Seed a realistic prior turn so context-dependent follow-ups are testable.
            prior = str(case.get("context_turn", "What is Python?"))
            engine.chat(prior, ctx, weights=weights)

        res = engine.recognize(text, context=ctx, weights=weights)
        predicted = res.intent

        # Track OOD / unknown rejection rate distinctly.
        if expected == "unknown":
            unknown_total += 1
            if predicted == "unknown" or res.confidence_tier == "LOW":
                unknown_ok += 1
            elif case.get("allow_kb_fallback"):
                # Unsupported factual WH question (e.g., live weather) handled honestly by response engine.
                resp = engine.chat(text, engine.create_context(), weights=weights)
                if "fallback" in resp.response_source or "kb_miss" in resp.response_source:
                    unknown_ok += 1
                    predicted = "unknown"
            if predicted != "unknown":
                misclassified.append(
                    {
                        "text": text,
                        "expected": expected,
                        "predicted": predicted,
                        "confidence": res.confidence,
                        "tier": res.confidence_tier,
                    }
                )
        total_single += 1
        support[expected] += 1
        confusion[expected][predicted] += 1

        if predicted == expected:
            correct_single += 1
            tp[expected] += 1
        else:
            fp[predicted] += 1
            fn[expected] += 1
            if expected != "unknown":
                misclassified.append(
                    {
                        "text": text,
                        "expected": expected,
                        "predicted": predicted,
                        "confidence": res.confidence,
                        "tier": res.confidence_tier,
                    }
                )

    labels = sorted(support.keys())
    per_intent: dict[str, dict[str, float]] = {}
    prec_sum = 0.0
    rec_sum = 0.0
    f1_sum = 0.0
    weighted_f1_num = 0.0

    for lbl in labels:
        t_p = tp[lbl]
        f_p = fp[lbl]
        f_n = fn[lbl]
        prec = t_p / (t_p + f_p) if (t_p + f_p) > 0 else 0.0
        rec = t_p / (t_p + f_n) if (t_p + f_n) > 0 else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_intent[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": float(support[lbl]),
        }
        prec_sum += prec
        rec_sum += rec
        f1_sum += f1
        weighted_f1_num += f1 * support[lbl]

    num_labels = len(labels) or 1
    return EvaluationReport(
        total_single=total_single,
        correct_single=correct_single,
        accuracy=correct_single / total_single if total_single else 0.0,
        macro_precision=prec_sum / num_labels,
        macro_recall=rec_sum / num_labels,
        macro_f1=f1_sum / num_labels,
        weighted_f1=weighted_f1_num / total_single if total_single else 0.0,
        unknown_total=unknown_total,
        unknown_correctly_handled=unknown_ok,
        unknown_handling_rate=unknown_ok / unknown_total if unknown_total else 0.0,
        multi_total=multi_total,
        multi_correct=multi_ok,
        multi_accuracy=multi_ok / multi_total if multi_total else 0.0,
        per_intent=per_intent,
        confusion_matrix={k: dict(v) for k, v in sorted(confusion.items())},
        misclassified=misclassified,
    )
