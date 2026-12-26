"""Structured response generation engine and top-level IntelliChat facade.

Composes natural, varied, grounded answers without generative AI or APIs:
- Safe AST-based math evaluator (arithmetic, percentages, simple linear equations)
- Pure-Python AST/heuristic code snippet explainer (zero code execution!)
- Knowledge-base retrieval across short, simple, standard, detailed, steps, and example views
- Multi-intent ordered response composition
- Conversational control handlers (repeat, simplify, shorter, longer, example, continue,
  what about the other one, change topic, correct previous, new chat)
- 3-tier confidence handling: HIGH (direct), MEDIUM (clarify/confirm), LOW (honest fallback)
- Variation rotation so identical responses are not repeated back-to-back
"""

from __future__ import annotations

import ast
import math
import operator
import random
import re
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from chatbot.config import EngineConfig, ScoringWeights
from chatbot.context_manager import ContextManager, PendingClarification
from chatbot.entity_extraction import EntityExtractor
from chatbot.intent_recognition import IntentDefinition, IntentRecognizer, RecognitionResult
from chatbot.knowledge_retrieval import KBEntry, KnowledgeBase
from chatbot.normalizer import TextNormalizer
from chatbot.spell_checker import SpellChecker
from chatbot.synonym_manager import SynonymManager
from chatbot.tokenizer import Tokenizer, load_stopwords

# Strict AST operator allow-list (ZERO eval/exec!).
_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_SAFE_MATH_FUNCS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "abs": abs,
    "sin": lambda x: math.sin(math.radians(x)),
    "cos": lambda x: math.cos(math.radians(x)),
    "tan": lambda x: math.tan(math.radians(x)),
    "log": math.log10,
    "ln": math.log,
    "factorial": lambda x: math.factorial(int(x)),
    "gcd": lambda a, b: math.gcd(int(a), int(b)),
    "lcm": lambda a, b: math.lcm(int(a), int(b)),
    "round": round,
}
_SAFE_MATH_CONSTS: dict[str, float] = {"pi": math.pi, "e": math.e}

_LINEAR_EQ_RE = re.compile(
    r"^\s*([+-]?\d*(?:\.\d+)?)\s*([a-zA-Z])\s*(?:([+-])\s*(\d+(?:\.\d+)?))?\s*=\s*([+-]?\d+(?:\.\d+)?)\s*$"
)
_PERCENT_OF_RE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+(-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)
_SQRT_WORD_RE = re.compile(r"square\s+root\s+of\s+(-?\d+(?:\.\d+)?)", re.IGNORECASE)
_FACTORIAL_WORD_RE = re.compile(r"factorial\s+of\s+(\d+)", re.IGNORECASE)
_GCD_LCM_WORD_RE = re.compile(
    r"(gcd|lcm)\s+(?:of|and)?\s*(\d+)\s*(?:,|and|\s)\s*(\d+)",
    re.IGNORECASE,
)
_ARITH_EXTRACT_RE = re.compile(
    r"(?:(?:sqrt|sin|cos|tan|log|ln|abs|factorial|gcd|lcm)\s*\([^)]+\)|[-+(]*\d+(?:\.\d+)?(?:\s*[\^+\-*/%()]\s*[-+(]*\d*(?:\.\d+)?\)*)+)",
    re.IGNORECASE,
)

# Phrases indicating an incomplete prompt like "Can you tell me about..."
_INCOMPLETE_TOPIC_RE = re.compile(
    r"^\s*(?:can\s+you\s+|could\s+you\s+|please\s+)?(?:tell\s+me\s+about|explain|define|describe|compare|summarize)(?:\s+(?:the|a|an|this|that|it|thing))?\s*[.?!…]*$",
    re.IGNORECASE,
)

# Conversational intents whose replies come directly from curated intent templates.
_TEMPLATE_INTENTS: frozenset[str] = frozenset(
    {
        "greeting", "farewell", "gratitude", "apology", "ask_help",
        "ask_identity", "ask_capabilities", "ask_how_it_works", "ask_understanding",
        "compliment", "complaint", "confirmation", "rejection", "agreement",
        "disagreement", "small_talk", "tell_joke",
        "emotion_happiness", "emotion_sadness", "emotion_frustration",
        "emotion_confusion", "emotion_excitement", "emotion_boredom",
        "ask_encouragement", "ask_motivation",
    }
)

# Question / explanation intents that query the local KB.
_KB_INTENTS: frozenset[str] = frozenset(
    {
        "question_what", "question_why", "question_how", "question_when",
        "question_where", "question_who", "question_which", "question_yes_no",
        "definition_request", "explanation_request", "comparison_request",
        "summarization_request", "examples_request", "step_by_step_request",
        "programming_python", "programming_java", "programming_c",
        "algorithm_explanation", "programming_examples",
    }
)


def _format_number(value: float | int) -> str:
    if isinstance(value, int):
        return str(value)
    if abs(value - round(value)) < 1e-10:
        return str(int(round(value)))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def _safe_eval_ast(node: ast.AST) -> float | int:
    """Safely evaluate a whitelisted arithmetic AST node with magnitude guards."""
    if isinstance(node, ast.Expression):
        return _safe_eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.Name) and node.id.lower() in _SAFE_MATH_CONSTS:
        return _SAFE_MATH_CONSTS[node.id.lower()]
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        operand = _safe_eval_ast(node.operand)
        return _UNARY_OPS[type(node.op)](operand)
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval_ast(node.left)
        right = _safe_eval_ast(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large for safe offline calculation.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ZeroDivisionError("Cannot divide by zero.")
        return _BIN_OPS[type(node.op)](left, right)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn_name = node.func.id.lower()
        if fn_name not in _SAFE_MATH_FUNCS:
            raise ValueError(f"Unsupported function: {fn_name}")
        args = [_safe_eval_ast(a) for a in node.args]
        if fn_name == "factorial" and (len(args) != 1 or args[0] < 0 or args[0] > 100 or args[0] != int(args[0])):
            raise ValueError("Factorial supports non-negative integers up to 100.")
        if fn_name == "sqrt" and (len(args) != 1 or args[0] < 0):
            raise ValueError("Square root of a negative number is not real.")
        return _SAFE_MATH_FUNCS[fn_name](*args)
    raise ValueError("Unsupported mathematical expression.")


def solve_math_expression(raw_text: str, math_expressions: Sequence[str] = ()) -> str | None:
    """Safely evaluate arithmetic, percentages, basic functions, or `ax + b = c`."""
    text = raw_text.strip().replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-")

    # 1. Percentage pattern: "25% of 200" or "25 percent of 200".
    pct_match = _PERCENT_OF_RE.search(text)
    if pct_match:
        pct = float(pct_match.group(1))
        base = float(pct_match.group(2))
        ans = (pct / 100.0) * base
        return (
            f"**Math Result**\n\n"
            f"`{_format_number(pct)}%` of `{_format_number(base)}` = `({pct}/100) × {base}` = **`{_format_number(ans)}`**"
        )

    # 2. Natural-language helpers: sqrt / factorial / gcd / lcm.
    sqrt_m = _SQRT_WORD_RE.search(text)
    if sqrt_m:
        val = float(sqrt_m.group(1))
        if val < 0:
            return "The square root of a negative number is imaginary (not a real number)."
        return f"**Math Result**\n\n`√({_format_number(val)})` = **`{_format_number(math.sqrt(val))}`**"

    fact_m = _FACTORIAL_WORD_RE.search(text)
    if fact_m:
        n = int(fact_m.group(1))
        if n > 100:
            return "I limit factorial evaluation to `n <= 100` to keep offline computation instant."
        return f"**Math Result**\n\n`{n}!` = **`{math.factorial(n)}`**"

    gl_m = _GCD_LCM_WORD_RE.search(text)
    if gl_m:
        op, a_s, b_s = gl_m.group(1).lower(), int(gl_m.group(2)), int(gl_m.group(3))
        if op == "gcd":
            return f"**Math Result**\n\n`GCD({a_s}, {b_s})` = **`{math.gcd(a_s, b_s)}`** *(via Euclidean algorithm)*"
        return f"**Math Result**\n\n`LCM({a_s}, {b_s})` = **`{math.lcm(a_s, b_s)}`**"

    # 3. Linear equation: ax + b = c.
    eq_candidate = math_expressions[0] if math_expressions and "=" in math_expressions[0] else text
    eq_clean = re.sub(r"^(?:solve|find\s+[a-zA-Z]\s+in|evaluate)\s+", "", eq_candidate, flags=re.IGNORECASE).strip(" ?.!")
    eq_m = _LINEAR_EQ_RE.match(eq_clean)
    if eq_m:
        a_str, var, sign, b_str, c_str = eq_m.groups()
        if a_str in ("", "+"):
            a = 1.0
        elif a_str == "-":
            a = -1.0
        else:
            a = float(a_str)
        b = 0.0
        if sign and b_str:
            b = float(b_str) if sign == "+" else -float(b_str)
        c = float(c_str)
        if a == 0:
            return "No unique solution: coefficient of `{var}` is `0`."
        rhs = c - b
        sol = rhs / a
        b_step = f"{_format_number(c)} {'-' if b >= 0 else '+'} {_format_number(abs(b))} = {_format_number(rhs)}"
        return (
            f"**Linear Equation Solution**\n\n"
            f"Given: `{eq_clean}`\n"
            f"1. Move the constant term: `{_format_number(a)}{var} = {b_step}`\n"
            f"2. Divide both sides by `{_format_number(a)}`: **`{var} = {_format_number(sol)}`**\n"
            f"3. Check: `{_format_number(a)}({_format_number(sol)}) + ({_format_number(b)}) = {_format_number(a * sol + b)}`"
        )

    # 4. General arithmetic expression via safe AST parsing.
    candidates: list[str] = [e.replace("^", "**").replace("×", "*").replace("÷", "/").replace("−", "-") for e in math_expressions]
    for m in _ARITH_EXTRACT_RE.finditer(text):
        candidates.append(m.group(0).strip())

    for expr in candidates:
        expr_clean = expr.strip(" ?.!")
        if not expr_clean or "=" in expr_clean:
            continue
        # Normalize implicit multiplication like "2(3+4)" -> "2*(3+4)".
        expr_clean = re.sub(r"(\d)\s*\(", r"\1*(", expr_clean)
        try:
            tree = ast.parse(expr_clean, mode="eval")
            value = _safe_eval_ast(tree)
            display = expr.replace("**", "^")
            return f"**Math Result**\n\n`{display}` = **`{_format_number(value)}`**"
        except ZeroDivisionError:
            return "Cannot divide by zero."
        except (SyntaxError, ValueError, TypeError, OverflowError):
            continue

    return None


def explain_code_snippet(snippets: Sequence[str], *, debug_mode: bool = False) -> str | None:
    """Inspect a pasted code snippet statically (Python AST + line heuristics, zero exec)."""
    if not snippets:
        return None
    raw = snippets[0].strip()
    # Strip markdown fences or inline backticks.
    if raw.startswith("```"):
        lines = raw.splitlines()
        lang_hint = lines[0].lstrip("`").strip().lower()
        body = "\n".join(lines[1:-1] if len(lines) >= 2 and lines[-1].strip().startswith("```") else lines[1:]).strip()
    else:
        lang_hint = ""
        body = raw.strip("`").strip()

    if not body:
        return None

    # Attempt static Python AST structural breakdown first.
    if lang_hint in ("", "python", "py"):
        try:
            tree = ast.parse(body)
            summary_points: list[str] = []
            for node in tree.body:
                if isinstance(node, ast.FunctionDef):
                    args = [a.arg for a in node.args.args]
                    summary_points.append(f"- Defines function **`{node.name}({', '.join(args)})`**")
                elif isinstance(node, ast.ClassDef):
                    summary_points.append(f"- Defines class **`{node.name}`**")
                elif isinstance(node, ast.For):
                    target = ast.unparse(node.target) if hasattr(ast, "unparse") else "item"
                    iter_src = ast.unparse(node.iter) if hasattr(ast, "unparse") else "iterable"
                    summary_points.append(f"- **`for` loop**: iterates `{target}` over `{iter_src}`")
                elif isinstance(node, ast.While):
                    cond = ast.unparse(node.test) if hasattr(ast, "unparse") else "condition"
                    summary_points.append(f"- **`while` loop**: repeats while `{cond}` holds true")
                elif isinstance(node, ast.If):
                    cond = ast.unparse(node.test) if hasattr(ast, "unparse") else "condition"
                    summary_points.append(f"- **Conditional (`if`)**: branches when `{cond}` is true")
                elif isinstance(node, ast.Assign):
                    targets = ", ".join(ast.unparse(t) for t in node.targets) if hasattr(ast, "unparse") else "variable"
                    summary_points.append(f"- Assigns value to **`{targets}`**")
                elif isinstance(node, ast.Import) or isinstance(node, ast.ImportFrom):
                    summary_points.append("- Imports module symbols")
                elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
                    summary_points.append(f"- Calls `{ast.unparse(node.value)}`")
                elif isinstance(node, ast.Return):
                    summary_points.append("- Returns a value from the enclosing function")

            if summary_points:
                heading = "**Static Debugging Check**" if debug_mode else "**Code Breakdown (Python AST)**"
                extra = (
                    "\n\nSyntax is **valid**! If behavior still differs from expected, check loop bounds, variable types, edge cases (empty input/zero), and print intermediate values."
                    if debug_mode
                    else "\n\n*Parsed offline via Python's `ast` module without executing your code.*"
                )
                return f"{heading}\n\n```python\n{body}\n```\n\n" + "\n".join(summary_points) + extra
        except SyntaxError as exc:
            if debug_mode or lang_hint in ("python", "py"):
                return (
                    f"**Syntax Error Detected**\n\n"
                    f"Line `{exc.lineno}`: `{exc.msg}`\n\n"
                    f"Tip: Check missing colons `:`, unmatched parentheses/quotes, or indentation on or just before line `{exc.lineno}`."
                )

    # Generic static pattern summary for C/Java/other snippets.
    notes: list[str] = []
    if "#include" in body:
        notes.append("- Uses C/C++ preprocessor `#include` header directives.")
    if "printf(" in body:
        notes.append("- Prints formatted output with `printf`.")
    if "System.out.print" in body:
        notes.append("- Prints output to console in Java.")
    if "malloc(" in body and "free(" not in body:
        notes.append("- **Memory note**: Allocates heap memory with `malloc` — ensure you call `free()` when done to prevent memory leaks.")
    if re.search(r"\bfor\s*\(", body):
        notes.append("- Contains a `for` loop for counted/indexed iteration.")
    if re.search(r"\bwhile\s*\(", body):
        notes.append("- Contains a `while` loop controlled by a boolean condition.")
    if re.search(r"\bif\s*\(", body):
        notes.append("- Contains conditional `if` branching.")
    if notes:
        return "**Static Code Analysis**\n\n" + "\n".join(notes)
    return None


@dataclass
class ChatResponse:
    """Structured response object returned to Streamlit UI or automated tests."""

    text: str
    intent: str
    intents: list[str]
    confidence: float
    confidence_tier: str
    response_source: str
    suggestions: list[str] = field(default_factory=list)
    latency_ms: float = 0.0
    debug_info: dict[str, Any] = field(default_factory=dict)


class ResponseEngine:
    """Selects, composes, and varies grounded responses based on recognition + context."""

    def __init__(
        self,
        intents: dict[str, IntentDefinition],
        kb: KnowledgeBase,
        config: EngineConfig,
    ) -> None:
        self.intents = intents
        self.kb = kb
        self.config = config
        self._rng = random.Random(config.seed)

    def _pick_variation(self, tag: str, options: Sequence[str], context: ContextManager) -> str:
        """Select a template variation while avoiding repeating the immediately previous reply."""
        if not options:
            return ""
        if len(options) == 1:
            return options[0]
        last = context.recent_responses.get(tag)
        filtered = [opt for opt in options if opt != last]
        choice = self._rng.choice(filtered or list(options))
        context.recent_responses[tag] = choice
        return choice

    def _fallback_low_confidence(self, recognition: RecognitionResult) -> tuple[str, str, list[str]]:
        """Honest, helpful fallback acknowledging unsupported questions without fabricating."""
        suggestions = self.kb.suggested_topics(limit=5)
        raw_clean = recognition.raw_text.strip()

        if _INCOMPLETE_TOPIC_RE.match(raw_clean):
            return (
                "Sure! What topic would you like me to help with? For example, you can ask about **Python loops**, **binary search**, **stack vs queue**, or **photosynthesis**.",
                "fallback_incomplete_topic",
                suggestions[:4],
            )

        if any(tok in {"weather", "forecast", "temperature", "stock", "price", "news", "score", "flight", "hotel", "pizza", "alarm", "timer", "song", "music", "translate", "email", "football", "match", "restaurant"} for tok in recognition.tokens_full):
            return (
                "I run **100% offline** with no internet, APIs, or real-time services, so I can't check live info or perform external actions. I *can* help with programming, algorithms, data structures, CS fundamentals, math calculations, basic science, and study tips!",
                "fallback_unsupported_live",
                suggestions[:4],
            )

        return (
            "I'm not quite sure I understood that, and I don't want to guess a wrong answer. Could you rephrase your question around a supported topic?\n\n"
            f"Popular topics I know well: {', '.join(f'**{s}**' for s in suggestions)}.",
            "fallback_low_confidence",
            suggestions,
        )

    def _handle_control(
        self,
        intent: str,
        recognition: RecognitionResult,
        context: ContextManager,
    ) -> tuple[str, str, str | None, str | None, str, tuple[str, str] | None]:
        """Execute conversational control intents against active session context.

        Returns: (text, source, topic, kb_id, detail_level, comparison_pair)
        """
        active_entry = self.kb.get(context.active_kb_id)

        if intent == "control_new_conversation":
            context.reset()
            return (
                "Fresh start! Conversation history and topic context have been cleared. What would you like to explore?",
                "control:new_conversation",
                None,
                None,
                "standard",
                None,
            )

        if intent == "control_change_topic":
            context.active_topic = None
            context.active_kb_id = None
            context.active_technology = None
            context.last_comparison_pair = None
            context.awaiting_topic_intent = "explanation_request"
            return (
                "Sure, let's switch gears! What new topic would you like to talk about? Try **algorithms**, **Python**, **Java**, **C**, **math**, or **science**.",
                "control:change_topic",
                None,
                None,
                "standard",
                None,
            )

        if intent == "control_repeat":
            if context.last_bot_response:
                return (
                    f"Here is my previous answer again:\n\n{context.last_bot_response}",
                    "control:repeat",
                    context.active_topic,
                    context.active_kb_id,
                    context.last_detail_level,
                    context.last_comparison_pair,
                )
            return (
                "We haven't covered an answer to repeat yet — ask me any question to get started!",
                "control:repeat_empty",
                None,
                None,
                "standard",
                None,
            )

        if intent == "control_correct_previous":
            context.pending_clarification = None
            context.awaiting_topic_intent = "explanation_request"
            return (
                "Thanks for letting me know I missed the mark! Please tell me the exact topic or question you meant (e.g., *\"Explain Python dictionaries\"* or *\"Compare BFS and DFS\"*), and I'll look it up carefully.",
                "control:correct_previous",
                context.active_topic,
                context.active_kb_id,
                "standard",
                None,
            )

        if intent == "control_continue" and re.search(r"other\s+one", recognition.corrected_text):
            if context.last_comparison_pair:
                # Pick the second side of the previous comparison and fetch its KB entry.
                other_name = context.last_comparison_pair[1]
                other_matches = self.kb.search(other_name, other_name.lower().split(), min_score=0.30, limit=1)
                if other_matches:
                    entry = other_matches[0].entry
                    # Swap pair order so repeating "other one" toggles back cleanly!
                    swapped = (context.last_comparison_pair[1], context.last_comparison_pair[0])
                    return (
                        self.kb.format_entry(entry, detail_level="standard"),
                        f"control:other_one:{entry.id}",
                        entry.title,
                        entry.id,
                        "standard",
                        swapped,
                    )
            return (
                "Which two items are you referring to? Ask something like *\"Compare stack and queue\"* first, and then *\"What about the other one?\"* works seamlessly!",
                "control:other_one_missing",
                context.active_topic,
                context.active_kb_id,
                "standard",
                None,
            )

        if active_entry is None:
            if context.last_bot_response and intent == "control_shorter":
                first_line = context.last_bot_response.split("\n")[0]
                return (first_line, "control:shorter_fallback", None, None, "short", None)
            context.awaiting_topic_intent = "explanation_request"
            return (
                "Which topic are you referring to? Tell me a topic first (for example, *\"What is Python?\"* or *\"Explain recursion\"*), and then I can simplify, shorten, expand, or show examples!",
                "control:no_active_topic",
                None,
                None,
                "standard",
                None,
            )

        if intent == "control_simplify":
            return (
                self.kb.format_entry(active_entry, detail_level="simple"),
                f"control:simplify:{active_entry.id}",
                active_entry.title,
                active_entry.id,
                "simple",
                active_entry.comparison_pair,
            )

        if intent == "control_shorter":
            return (
                self.kb.format_entry(active_entry, detail_level="short"),
                f"control:shorter:{active_entry.id}",
                active_entry.title,
                active_entry.id,
                "short",
                active_entry.comparison_pair,
            )

        if intent in {"control_longer", "control_explain_more"}:
            return (
                self.kb.format_entry(active_entry, detail_level="detailed"),
                f"control:{intent.removeprefix('control_')}:{active_entry.id}",
                active_entry.title,
                active_entry.id,
                "detailed",
                active_entry.comparison_pair,
            )

        if intent == "control_give_example":
            idx = context.next_example_index(active_entry.id, len(active_entry.examples))
            return (
                self.kb.format_entry(active_entry, detail_level="example", example_idx=idx),
                f"control:example:{active_entry.id}#{idx + 1}",
                active_entry.title,
                active_entry.id,
                "example",
                active_entry.comparison_pair,
            )

        # control_continue progression: standard -> detailed -> steps -> example
        progression = {
            "short": "standard",
            "simple": "standard",
            "standard": "detailed",
            "detailed": "steps" if active_entry.steps else "example",
            "steps": "example",
            "example": "detailed",
        }
        next_level = progression.get(context.last_detail_level, "detailed")
        idx = context.next_example_index(active_entry.id, len(active_entry.examples)) if next_level == "example" else 0
        return (
            self.kb.format_entry(active_entry, detail_level=next_level, example_idx=idx),
            f"control:continue:{active_entry.id}:{next_level}",
            active_entry.title,
            active_entry.id,
            next_level,
            active_entry.comparison_pair,
        )

    def _handle_kb_intent(
        self,
        intent: str,
        recognition: RecognitionResult,
        context: ContextManager,
    ) -> tuple[str, str, str | None, str | None, str, tuple[str, str] | None, list[str]]:
        """Answer factual, explanatory, comparison, and programming intents from KB."""
        # Incomplete prompt like "Can you tell me about..."
        if _INCOMPLETE_TOPIC_RE.match(recognition.raw_text.strip()):
            context.awaiting_topic_intent = "explanation_request"
            return (
                "Sure! What topic would you like me to explain?",
                "fallback_incomplete_topic",
                None,
                None,
                "standard",
                None,
                self.kb.suggested_topics(limit=4),
            )

        # Context follow-up bare WH question like "Why?" or "How so?"
        if intent in {"question_why", "question_how"} and len(recognition.tokens_content) <= 2 and context.active_kb_id:
            active_entry = self.kb.get(context.active_kb_id)
            if active_entry:
                detail = "standard"
                return (
                    self.kb.format_entry(active_entry, detail_level=detail, intent=intent),
                    f"kb_context:{active_entry.id}:{intent}",
                    active_entry.title,
                    active_entry.id,
                    detail,
                    active_entry.comparison_pair,
                    active_entry.follow_ups[:3],
                )

        # Check explicit comparison pairs across two separate KB entries if no combined entry hits.
        comp_pair = recognition.entities.comparison_pair
        if intent == "comparison_request" and comp_pair:
            joined = f"{comp_pair[0]} vs {comp_pair[1]}"
            direct = self.kb.search(
                joined,
                recognition.tokens_content,
                languages=recognition.entities.languages,
                min_score=self.config.thresholds.kb_min_score,
                limit=1,
            )
            if direct and direct[0].entry.comparison_pair is not None:
                entry = direct[0].entry
                return (
                    self.kb.format_entry(entry, detail_level="standard"),
                    f"kb:{entry.id} (score={direct[0].score})",
                    entry.title,
                    entry.id,
                    "standard",
                    entry.comparison_pair,
                    entry.follow_ups[:3],
                )
            left_m = self.kb.search(comp_pair[0], comp_pair[0].lower().split(), min_score=0.38, limit=1)
            right_m = self.kb.search(comp_pair[1], comp_pair[1].lower().split(), min_score=0.38, limit=1)
            if left_m and right_m and left_m[0].entry.id != right_m[0].entry.id:
                ea, eb = left_m[0].entry, right_m[0].entry
                return (
                    self.kb.compare_two_entries(ea, eb),
                    f"kb_compare:{ea.id}+{eb.id}",
                    f"{ea.title} vs {eb.title}",
                    ea.id,
                    "standard",
                    (ea.title, eb.title),
                    [f"Explain {ea.title}", f"Explain {eb.title}"],
                )

        # Build search query enriched with active technology/topic only when user omits it.
        q_text = recognition.corrected_text or recognition.normalized.expanded
        q_tokens = list(recognition.tokens_content)
        langs = list(recognition.entities.languages)
        if intent == "programming_python" and "python" not in langs:
            langs.append("python")
        elif intent == "programming_java" and "java" not in langs:
            langs.append("java")
        elif intent == "programming_c" and "c" not in langs:
            langs.append("c")

        # If user asks "Give me an example" of a topic already active in context.
        if intent in {"examples_request", "programming_examples"} and not recognition.entities.topics and context.active_kb_id:
            active_entry = self.kb.get(context.active_kb_id)
            if active_entry:
                idx = context.next_example_index(active_entry.id, len(active_entry.examples))
                return (
                    self.kb.format_entry(active_entry, detail_level="example", example_idx=idx),
                    f"kb_context_example:{active_entry.id}",
                    active_entry.title,
                    active_entry.id,
                    "example",
                    active_entry.comparison_pair,
                    active_entry.follow_ups[:3],
                )

        matches = self.kb.search(
            q_text,
            q_tokens,
            languages=langs,
            min_score=self.config.thresholds.kb_min_score,
            limit=3,
        )

        # Fallback: language-level overview for generic "teach me python/java/c".
        if not matches and intent in {"programming_python", "programming_java", "programming_c"}:
            lang_map = {"programming_python": "python_overview", "programming_java": "java_overview", "programming_c": "c_overview"}
            entry = self.kb.get(lang_map[intent])
            if entry:
                return (
                    self.kb.format_entry(entry, detail_level="standard"),
                    f"kb:{entry.id}",
                    entry.title,
                    entry.id,
                    "standard",
                    None,
                    entry.follow_ups[:3],
                )

        if not matches:
            suggestions = self.kb.suggested_topics(limit=5)
            return (
                f"I don't have verified information on that specific topic in my offline knowledge base, and I won't make up facts. "
                f"You can ask me about topics like: {', '.join(f'**{s}**' for s in suggestions)}.",
                "kb_miss_honest_fallback",
                None,
                None,
                "standard",
                None,
                suggestions,
            )

        best = matches[0].entry
        detail_map = {
            "summarization_request": "short",
            "step_by_step_request": "steps",
            "examples_request": "example",
            "programming_examples": "example",
        }
        detail_level = detail_map.get(intent, "standard")
        ex_idx = context.next_example_index(best.id, len(best.examples)) if detail_level == "example" else 0
        text = self.kb.format_entry(best, detail_level=detail_level, intent=intent, example_idx=ex_idx)
        return (
            text,
            f"kb:{best.id} (score={matches[0].score}, {matches[0].match_reason})",
            best.title,
            best.id,
            detail_level,
            best.comparison_pair,
            best.follow_ups[:3],
        )

    def _compose_single(
        self,
        recognition: RecognitionResult,
        context: ContextManager,
        *,
        skip_clarification: bool = False,
    ) -> tuple[str, str, str | None, str | None, str | None, str, tuple[str, str] | None, list[str]]:
        """Generate response tuple for one recognized intent or clause."""
        intent = recognition.intent

        # 0. Check pending yes/no clarification reply FIRST.
        if context.pending_clarification is not None and intent in {"confirmation", "rejection"}:
            pending = context.pending_clarification
            context.pending_clarification = None
            if intent == "confirmation":
                re_res = RecognitionResult(
                    **{**recognition.__dict__, "intent": pending.proposed_intent, "confidence_tier": "HIGH", "is_ambiguous": False}
                )
                return self._compose_single(re_res, context, skip_clarification=True)
            return (
                "Got it — thanks for clarifying! Could you rephrase what you wanted to ask?",
                "clarification_rejected",
                None,
                None,
                None,
                "standard",
                None,
                self.kb.suggested_topics(limit=4),
            )

        # 0b. If bot previously asked "What topic would you like?" and user supplied a short topic!
        if context.awaiting_topic_intent and len(recognition.tokens_content) <= 4 and not intent.startswith("control_"):
            topic_hits = self.kb.search(
                recognition.corrected_text or recognition.normalized.expanded,
                recognition.tokens_content,
                languages=recognition.entities.languages,
                min_score=self.config.thresholds.kb_min_score,
                limit=1,
            )
            if topic_hits and (intent == "unknown" or recognition.entities.topics):
                context.awaiting_topic_intent = None
                entry = topic_hits[0].entry
                return (
                    self.kb.format_entry(entry, detail_level="standard"),
                    f"context_topic_resolution:{entry.id}",
                    entry.title,
                    entry.id,
                    entry.category if entry.category in {"python", "java", "c"} else None,
                    "standard",
                    entry.comparison_pair,
                    entry.follow_ups[:3],
                )

        # 0c. Honest offline refusal for live/real-world action queries before MEDIUM clarification.
        live_cues = {"weather", "forecast", "temperature", "stock", "stocks", "price", "prices", "news", "flight", "flights", "hotel", "pizza", "alarm", "timer", "translate", "email", "football", "cricket", "soccer", "match", "restaurant"}
        if (set(recognition.tokens_full) & live_cues) and not recognition.entities.topics:
            text, src, sugg = self._fallback_low_confidence(recognition)
            return text, src, None, None, None, "standard", None, sugg

        # 1. LOW confidence fallback.
        if recognition.confidence_tier == "LOW" or intent == "unknown":
            text, src, sugg = self._fallback_low_confidence(recognition)
            return text, src, None, None, None, "standard", None, sugg

        # 2. Direct safe math evaluation when math intent or strong math expression present.
        if intent == "math_expression":
            solved = solve_math_expression(recognition.raw_text, recognition.entities.math_expressions)
            if solved:
                return solved, "math_ast_evaluator", "Math Calculation", None, None, "standard", None, []
            return (
                "I recognized a math request! Try typing an expression like `12 * (5 + 3)`, `25% of 200`, `sqrt(144)`, `gcd(12, 18)`, or `2x + 3 = 7`.",
                "math_help",
                None,
                None,
                None,
                "standard",
                None,
                ["12 * (5 + 3)", "solve 2x + 3 = 7", "25% of 200"],
            )

        # 3. Code explanation / debugging with pasted snippet.
        if intent in {"code_explanation", "code_debugging"}:
            code_ans = explain_code_snippet(
                recognition.entities.code_snippets,
                debug_mode=(intent == "code_debugging"),
            )
            if code_ans:
                return (
                    code_ans,
                    f"static_code_analyzer:{intent}",
                    "Code Analysis",
                    "prog_debugging" if intent == "code_debugging" else None,
                    recognition.entities.primary_technology,
                    "standard",
                    None,
                    ["Explain debugging", "Explain Python exceptions"],
                )
            if intent == "code_debugging":
                entry = self.kb.get("prog_debugging")
                if entry:
                    return (
                        self.kb.format_entry(entry, detail_level="standard"),
                        "kb:prog_debugging",
                        entry.title,
                        entry.id,
                        recognition.entities.primary_technology,
                        "standard",
                        None,
                        entry.follow_ups[:3],
                    )
            return (
                "Paste your code inside backticks (e.g., `` `for i in range(5): print(i)` ``) and I'll walk through its structure offline using static AST analysis!",
                "code_prompt_guidance",
                None,
                None,
                recognition.entities.primary_technology,
                "standard",
                None,
                [],
            )

        # 4. MEDIUM confidence or ambiguous tie -> confirm / clarify gently!
        if not skip_clarification and (recognition.confidence_tier == "MEDIUM" or (recognition.is_ambiguous and recognition.confidence < 0.78)):
            idef = self.intents.get(intent)
            desc = idef.description if idef else intent
            second_desc = None
            if recognition.is_ambiguous and len(recognition.candidates) >= 2:
                second_desc = recognition.candidates[1].description
            context.pending_clarification = PendingClarification(
                proposed_intent=intent,
                proposed_description=desc,
                original_text=recognition.raw_text,
                entities=recognition.entities.as_dict(),
            )
            if second_desc and recognition.is_ambiguous:
                prompt = (
                    f"I'm fairly sure you meant **{desc.lower()}**, though it could also be **{second_desc.lower()}**. "
                    f"Should I proceed with *{desc.lower()}*? *(Reply **yes** or **no**, or rephrase.)*"
                )
            else:
                prompt = (
                    f"Just to be sure — did you mean **{desc.lower()}**? "
                    f"*(Reply **yes** to proceed, or rephrase your question.)*"
                )
            return (
                prompt,
                f"clarification:{intent}",
                None,
                None,
                None,
                "standard",
                None,
                [],
            )

        # Clear any stale awaiting_topic once a real intent is handled.
        context.awaiting_topic_intent = None

        # 5. Conversational control intents.
        if intent.startswith("control_"):
            txt, src, topic, kb_id, detail, comp = self._handle_control(intent, recognition, context)
            return txt, src, topic, kb_id, None, detail, comp, []

        # 6. Template conversational / emotional intents.
        if intent in _TEMPLATE_INTENTS:
            idef = self.intents.get(intent)
            reply = self._pick_variation(intent, idef.responses if idef else [], context)
            return (
                reply or "How can I help you today?",
                f"template:{intent}",
                None,
                None,
                recognition.entities.primary_technology,
                "standard",
                None,
                [],
            )

        # 7. Knowledge-base factual / programming / explanation intents.
        if intent in _KB_INTENTS:
            txt, src, topic, kb_id, detail, comp, sugg = self._handle_kb_intent(intent, recognition, context)
            tech = recognition.entities.primary_technology
            if not tech and intent.startswith("programming_") and intent != "programming_examples":
                tech = intent.removeprefix("programming_")
            return txt, src, topic, kb_id, tech, detail, comp, sugg

        # Generic safety net (should rarely be reached).
        txt, src, sugg = self._fallback_low_confidence(recognition)
        return txt, src, None, None, None, "standard", None, sugg

    def respond(self, recognition: RecognitionResult, context: ContextManager) -> ChatResponse:
        """Build final `ChatResponse`, handling single or ordered multi-intent turns."""
        start_time = time.perf_counter()
        all_intents = recognition.all_intents

        if recognition.is_multi_intent and recognition.sub_results:
            parts: list[str] = []
            sources: list[str] = []
            last_topic: str | None = None
            last_kb_id: str | None = None
            last_tech: str | None = None
            last_detail = "standard"
            last_comp: tuple[str, str] | None = None
            suggestions: list[str] = []

            for sub in recognition.sub_results:
                txt, src, topic, kb_id, tech, detail, comp, sugg = self._compose_single(
                    sub, context, skip_clarification=True
                )
                parts.append(txt)
                sources.append(f"{sub.intent} -> {src}")
                if topic:
                    last_topic = topic
                if kb_id:
                    last_kb_id = kb_id
                if tech:
                    last_tech = tech
                last_detail = detail
                if comp:
                    last_comp = comp
                suggestions.extend(s for s in sugg if s not in suggestions)

            final_text = "\n\n---\n\n".join(parts)
            source_label = "multi_intent: " + " | ".join(sources)
        else:
            final_text, source_label, last_topic, last_kb_id, last_tech, last_detail, last_comp, suggestions = (
                self._compose_single(recognition, context)
            )

        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

        debug_info: dict[str, Any] = {
            "raw_input": recognition.raw_text,
            "cleaned_input": recognition.normalized.cleaned,
            "normalized_input": recognition.normalized.expanded,
            "spell_corrected": recognition.corrected_text,
            "canonical_input": recognition.canonical_text,
            "normalizations_applied": recognition.normalized.normalizations_applied,
            "spell_corrections": [
                {"original": c.original, "corrected": c.corrected, "distance": c.distance, "similarity": c.similarity}
                for c in recognition.spell_corrections
            ],
            "synonym_mappings": [
                {"from": src, "to": dst} for src, dst in recognition.synonym_mappings
            ],
            "detected_intent": recognition.intent,
            "all_intents": all_intents,
            "is_multi_intent": recognition.is_multi_intent,
            "confidence": recognition.confidence,
            "confidence_tier": recognition.confidence_tier,
            "is_ambiguous": recognition.is_ambiguous,
            "tokens_content": recognition.tokens_content,
            "keywords": recognition.entities.keywords,
            "entities": recognition.entities.as_dict(),
            "candidates": [
                {
                    "intent": c.intent,
                    "description": c.description,
                    "score": c.score,
                    "token": c.breakdown.token_score,
                    "character": c.breakdown.char_score,
                    "phrase": c.breakdown.phrase_score,
                    "synonym": c.breakdown.synonym_score,
                    "context": c.breakdown.context_score,
                    "weights": c.breakdown.weights,
                    "matched_pattern": c.breakdown.matched_pattern,
                }
                for c in recognition.candidates
            ],
            "context_used": recognition.context_snapshot,
            "response_source": source_label,
            "latency_ms": elapsed_ms,
        }

        # Record user & assistant turns in session context.
        context.add_user_turn(
            text=recognition.raw_text,
            intent=recognition.intent,
            intents=all_intents,
            entities=recognition.entities.as_dict(),
            confidence=recognition.confidence,
        )
        context.add_bot_turn(
            final_text,
            intent=recognition.intent,
            intents=all_intents,
            topic=last_topic,
            kb_entry_id=last_kb_id,
            technology=last_tech,
            detail_level=last_detail,
            comparison_pair=last_comp,
            confidence=recognition.confidence,
            response_source=source_label,
            debug_info=debug_info,
        )

        return ChatResponse(
            text=final_text,
            intent=recognition.intent,
            intents=all_intents,
            confidence=recognition.confidence,
            confidence_tier=recognition.confidence_tier,
            response_source=source_label,
            suggestions=suggestions[:5],
            latency_ms=elapsed_ms,
            debug_info=debug_info,
        )


class IntelliChatEngine:
    """Self-contained facade wiring all NLP, retrieval, and response modules."""

    def __init__(self, config: EngineConfig | None = None) -> None:
        self.config = config or EngineConfig()
        data_dir = self.config.data_dir

        # 1. Load static JSON/text resources (read-only, zero database).
        stopwords = load_stopwords(data_dir / "stopwords.txt")
        syn_res = SynonymManager.load_resources(data_dir / "synonyms.json")
        intent_defs = IntentRecognizer.load_intents(data_dir / "intents.json")

        self.tokenizer = Tokenizer(stopwords=stopwords)
        self.kb = KnowledgeBase.from_json(data_dir / "knowledge_base.json", self.tokenizer)

        # 2. Build domain vocabulary + frequency counts from curated local resources.
        vocab_freq: Counter[str] = Counter()
        priority_terms: set[str] = set()
        for word in syn_res.get("common_english_vocab", []):
            vocab_freq[word.lower()] += 5
        for word in syn_res.get("protected_terms", []):
            vocab_freq[word.lower()] += 4
            priority_terms.add(word.lower())
        for word in syn_res.get("word_synonyms", {}):
            vocab_freq[word.lower()] += 3
        for intent_def in intent_defs:
            for pat in intent_def.patterns:
                for tok in self.tokenizer.tokenize(pat):
                    vocab_freq[tok] += 3
                    priority_terms.add(tok)
            for kw in intent_def.keywords:
                for tok in self.tokenizer.tokenize(kw):
                    vocab_freq[tok] += 4
                    priority_terms.add(tok)
        for entry in self.kb.entries:
            for tok in entry.search_tokens:
                vocab_freq[tok] += 2
                priority_terms.add(tok)

        # Add contraction/abbreviation keys to vocab for elongation safety ONLY?
        # No — keep spell-checker target vocab clean (exclude typo keys like "wht", "helo").
        typo_keys = set(syn_res.get("abbreviations", {}).keys()) | set(syn_res.get("elongation_overrides", {}).keys())
        clean_vocab_freq = Counter({k: v for k, v in vocab_freq.items() if k not in typo_keys})
        protected_terms = set(w.lower() for w in syn_res.get("protected_terms", []))

        self.normalizer = TextNormalizer(
            contractions=syn_res.get("contractions", {}),
            abbreviations=syn_res.get("abbreviations", {}),
            phrase_abbreviations=syn_res.get("phrase_abbreviations", {}),
            elongation_overrides=syn_res.get("elongation_overrides", {}),
            known_vocab=frozenset(clean_vocab_freq.keys()) | frozenset(protected_terms),
        )
        self.spell_checker = SpellChecker(
            vocabulary=clean_vocab_freq,
            protected_terms=protected_terms,
            priority_terms=priority_terms - typo_keys,
        )
        self.synonym_manager = SynonymManager(
            canonical_phrases=syn_res.get("canonical_phrases", {}),
            word_synonyms=syn_res.get("word_synonyms", {}),
            filler_words=syn_res.get("filler_words", []),
        )
        self.entity_extractor = EntityExtractor(topic_aliases=self.kb.get_topic_alias_map())
        self.recognizer = IntentRecognizer(
            intents=intent_defs,
            normalizer=self.normalizer,
            tokenizer=self.tokenizer,
            spell_checker=self.spell_checker,
            synonym_manager=self.synonym_manager,
            entity_extractor=self.entity_extractor,
            config=self.config,
        )
        self.response_engine = ResponseEngine(
            intents={it.tag: it for it in intent_defs},
            kb=self.kb,
            config=self.config,
        )

    def create_context(self) -> ContextManager:
        """Create an isolated in-memory context for a single user session."""
        return ContextManager(max_turns=self.config.max_history_turns)

    def recognize(
        self,
        text: str,
        context: ContextManager | None = None,
        weights: ScoringWeights | None = None,
    ) -> RecognitionResult:
        """Run recognition pipeline without mutating conversation history."""
        return self.recognizer.recognize(text, context=context, weights=weights)

    def chat(
        self,
        user_message: str,
        context: ContextManager,
        weights: ScoringWeights | None = None,
    ) -> ChatResponse:
        """Process a user turn end-to-end and return a grounded `ChatResponse`."""
        cleaned_input = (user_message or "").strip()
        if not cleaned_input:
            return ChatResponse(
                text="Please type a message so I can help!",
                intent="empty_input",
                intents=[],
                confidence=0.0,
                confidence_tier="LOW",
                response_source="input_validation",
                suggestions=self.kb.suggested_topics(limit=4),
            )
        if len(cleaned_input) > self.config.max_input_length:
            cleaned_input = cleaned_input[: self.config.max_input_length]

        recognition = self.recognizer.recognize(cleaned_input, context=context, weights=weights)
        return self.response_engine.respond(recognition, context=context)

    @property
    def intent_count(self) -> int:
        return len(self.recognizer.intents)

    @property
    def pattern_count(self) -> int:
        return sum(len(it.patterns) for it in self.recognizer.intents)

    @property
    def kb_entry_count(self) -> int:
        return len(self.kb.entries)
