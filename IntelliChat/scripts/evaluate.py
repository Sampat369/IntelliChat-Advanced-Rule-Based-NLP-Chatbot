"""Run honest evaluation benchmark and optional weight grid search."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from chatbot.config import EngineConfig, ScoringWeights  # noqa: E402
from chatbot.evaluation import evaluate_engine, load_test_dataset  # noqa: E402
from chatbot.response_engine import IntelliChatEngine  # noqa: E402


def main() -> None:
    engine = IntelliChatEngine(EngineConfig())
    cases = load_test_dataset(ROOT / "data" / "test_dataset.json")
    print(f"Loaded {len(cases)} test cases | {engine.intent_count} intents | {engine.pattern_count} patterns | {engine.kb_entry_count} KB entries\n")

    report = evaluate_engine(engine, cases)
    print(report.format_summary())

    # Compare baseline weights vs tuned candidate profiles.
    weight_profiles = [
        ("Starting (0.30/0.20/0.20/0.20/0.10)", ScoringWeights(0.30, 0.20, 0.20, 0.20, 0.10)),
        ("Tuned Default (0.28/0.22/0.18/0.24/0.08)", ScoringWeights(0.28, 0.22, 0.18, 0.24, 0.08)),
        ("Token+Phrase (0.35/0.15/0.25/0.15/0.10)", ScoringWeights(0.35, 0.15, 0.25, 0.15, 0.10)),
        ("Balanced+Ctx (0.25/0.20/0.20/0.20/0.15)", ScoringWeights(0.25, 0.20, 0.20, 0.20, 0.15)),
        ("High Syn (0.25/0.15/0.20/0.30/0.10)", ScoringWeights(0.25, 0.15, 0.20, 0.30, 0.10)),
    ]
    print("\n--- Weight Profile Comparison ---")
    for name, w in weight_profiles:
        r = evaluate_engine(engine, cases, weights=w)
        print(
            f"  {name:42s} | acc={r.accuracy:.2%} | macroF1={r.macro_f1:.4f} | "
            f"unknown={r.unknown_handling_rate:.2%} | multi={r.multi_accuracy:.2%}"
        )

    out_dir = ROOT / "reports"
    out_dir.mkdir(exist_ok=True)
    report_path = out_dir / "latest_eval.json"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "total_single": report.total_single,
                "correct_single": report.correct_single,
                "accuracy": round(report.accuracy, 4),
                "macro_precision": round(report.macro_precision, 4),
                "macro_recall": round(report.macro_recall, 4),
                "macro_f1": round(report.macro_f1, 4),
                "weighted_f1": round(report.weighted_f1, 4),
                "unknown_handling_rate": round(report.unknown_handling_rate, 4),
                "multi_accuracy": round(report.multi_accuracy, 4),
                "per_intent": report.per_intent,
                "misclassified": report.misclassified,
            },
            handle,
            indent=2,
        )
    print(f"\nSaved detailed report JSON to {report_path}")


if __name__ == "__main__":
    main()
