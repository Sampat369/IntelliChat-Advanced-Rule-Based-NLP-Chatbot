"""IntelliChat Streamlit Frontend.

Offline, database-free, model-free conversational UI powered exclusively by
pure-Python algorithmic NLP (`chatbot/` package). Zero external assets, CDN
fonts, or API calls are used at runtime.
"""

from __future__ import annotations

import html
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import streamlit as st

from chatbot.config import ASSETS_DIR, EngineConfig, ScoringWeights, ThresholdConfig
from chatbot.response_engine import ChatResponse, IntelliChatEngine

LOGO_PATH: Path = ASSETS_DIR / "logo.png"

SUGGESTED_PROMPTS: list[tuple[str, str]] = [
    ("Greeting", "Hey there, good morning!"),
    ("Typo Test", "wht is ur nam and wat can u do"),
    ("Python Loops", "Explain Python loops"),
    ("Compare", "Compare stack and queue"),
    ("Algorithm", "Explain Levenshtein distance step-by-step"),
    ("Multi-Intent", "Tell me a joke and then explain how you work."),
    ("Math Solver", "Solve 2x + 3 = 7"),
    ("Code Check", "Explain `for i in range(5): print(i)`"),
]


@st.cache_resource(show_spinner=False)
def load_engine() -> IntelliChatEngine:
    """Load read-only JSON knowledge, Trie, BK-Tree, and IDF tables once."""
    return IntelliChatEngine(EngineConfig())


def _theme_tokens(theme: str) -> dict[str, str]:
    if theme == "Light":
        return {
            "scheme": "light",
            "bg": "#F7F8FA",
            "surface": "#FFFFFF",
            "surface_alt": "#F1F5F9",
            "sidebar_bg": "#EEF1F5",
            "border": "#CBD5E1",
            "border_soft": "#D8DEE6",
            "text": "#0F172A",
            "muted": "#475569",
            "user_bg": "#0E7490",
            "user_text": "#FFFFFF",
            "bot_bg": "#FFFFFF",
            "bot_text": "#0F172A",
            "accent": "#0E7490",
            "accent_soft": "#E0F2FE",
            "badge_high_bg": "#DCFCE7",
            "badge_high_fg": "#166534",
            "badge_med_bg": "#FEF3C7",
            "badge_med_fg": "#92400E",
            "badge_low_bg": "#FEE2E2",
            "badge_low_fg": "#991B1B",
            "code_bg": "#F1F5F9",
            "code_text": "#0F172A",
            "code_border": "#CBD5E1",
            "table_head_bg": "#E2E8F0",
            "table_row_alt": "#F8FAFC",
            "input_bg": "#FFFFFF",
            "input_text": "#0F172A",
            "input_placeholder": "#64748B",
            "json_bg": "#F8FAFC",
            "json_text": "#0F172A",
            "json_key": "#0E7490",
            "json_str": "#166534",
            "json_num": "#9A3412",
            "shadow": "0 2px 10px rgba(15, 23, 42, 0.06)",
        }
    return {
        "scheme": "dark",
        "bg": "#0B1120",
        "surface": "#111A2E",
        "surface_alt": "#162238",
        "sidebar_bg": "#0E1626",
        "border": "#2A3B59",
        "border_soft": "#22304A",
        "text": "#E6EDF7",
        "muted": "#94A3B8",
        "user_bg": "#0E7490",
        "user_text": "#FFFFFF",
        "bot_bg": "#152036",
        "bot_text": "#E6EDF7",
        "accent": "#38BDF8",
        "accent_soft": "#162C47",
        "badge_high_bg": "#0F3D2A",
        "badge_high_fg": "#86EFAC",
        "badge_med_bg": "#3F2B0D",
        "badge_med_fg": "#FCD34D",
        "badge_low_bg": "#3F171A",
        "badge_low_fg": "#FCA5A5",
        "code_bg": "#0B1221",
        "code_text": "#E2E8F0",
        "code_border": "#22304A",
        "table_head_bg": "#1A2942",
        "table_row_alt": "#111B2E",
        "input_bg": "#111A2E",
        "input_text": "#E6EDF7",
        "input_placeholder": "#94A3B8",
        "json_bg": "#0B1221",
        "json_text": "#E2E8F0",
        "json_key": "#38BDF8",
        "json_str": "#86EFAC",
        "json_num": "#FCD34D",
        "shadow": "0 4px 16px rgba(0, 0, 0, 0.30)",
    }


def inject_css(theme: str) -> None:
    """Inject responsive, high-contrast CSS for both Dark and Light modes."""
    t = _theme_tokens(theme)
    st.markdown(
        f"""
        <style>
        /* Root & main surfaces */
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"] {{
            color-scheme: {t["scheme"]};
            background-color: {t["bg"]} !important;
            color: {t["text"]} !important;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
        }}
        header[data-testid="stHeader"] {{
            background-color: {t["bg"]} !important;
            color: {t["text"]} !important;
        }}
        header[data-testid="stHeader"] button,
        header[data-testid="stHeader"] span,
        header[data-testid="stHeader"] svg,
        [data-testid="stSidebarCollapsedControl"] button,
        [data-testid="stSidebarCollapsedControl"] svg {{
            color: {t["text"]} !important;
            fill: {t["text"]} !important;
        }}
        [data-testid="stToolbar"] button,
        [data-testid="stToolbar"] span,
        [data-testid="stToolbar"] svg {{
            color: {t["text"]} !important;
            fill: {t["text"]} !important;
        }}

        /* Sidebar */
        section[data-testid="stSidebar"] {{
            color-scheme: {t["scheme"]};
            background-color: {t["sidebar_bg"]} !important;
            border-right: 1px solid {t["border_soft"]};
            color: {t["text"]} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h1,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h2,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h3,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] h4,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] li,
        section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] label p,
        section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
        section[data-testid="stSidebar"] [data-testid="stSliderTickBarMin"],
        section[data-testid="stSidebar"] [data-testid="stSliderTickBarMax"],
        section[data-testid="stSidebar"] [data-testid="stSliderThumbValue"] {{
            color: {t["text"]} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"],
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p,
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] span {{
            color: {t["muted"]} !important;
        }}
        section[data-testid="stSidebar"] hr {{
            border-color: {t["border_soft"]} !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stIconMaterial"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-headerNoPadding"] svg {{
            color: {t["text"]} !important;
            fill: {t["text"]} !important;
        }}

        /* Main area typography (overrides Streamlit base theme text colors) */
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            max-width: 920px;
            padding-top: 3.75rem !important;
            padding-bottom: 5.5rem !important;
        }}
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h1,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h2,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h3,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h4,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h5,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] h6,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] li,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] strong,
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] em,
        [data-testid="stMain"] label,
        [data-testid="stMain"] label p {{
            color: {t["text"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stMarkdownContainer"] a {{
            color: {t["accent"]} !important;
        }}
        [data-testid="stMain"] [data-testid="stCaptionContainer"],
        [data-testid="stMain"] [data-testid="stCaptionContainer"] p,
        [data-testid="stMain"] [data-testid="stCaptionContainer"] span {{
            color: {t["muted"]} !important;
        }}
        [data-testid="stMain"] hr {{
            border-color: {t["border_soft"]} !important;
        }}

        /* Markdown tables */
        [data-testid="stMarkdownContainer"] table {{
            display: block;
            width: 100%;
            overflow-x: auto;
            border-collapse: collapse;
            margin: 0.65rem 0;
            background-color: {t["surface"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 8px;
        }}
        [data-testid="stMarkdownContainer"] th {{
            background-color: {t["table_head_bg"]} !important;
            color: {t["text"]} !important;
            border: 1px solid {t["border"]} !important;
            padding: 0.45rem 0.7rem;
            text-align: left;
            font-weight: 700;
        }}
        [data-testid="stMarkdownContainer"] td {{
            color: {t["text"]} !important;
            border: 1px solid {t["border_soft"]} !important;
            padding: 0.42rem 0.7rem;
        }}
        [data-testid="stMarkdownContainer"] tbody tr:nth-child(even) {{
            background-color: {t["table_row_alt"]} !important;
        }}

        /* Code blocks & inline code */
        code,
        pre,
        pre code,
        [data-testid="stCode"],
        [data-testid="stCodeBlock"],
        [data-testid="stCode"] pre {{
            background-color: {t["code_bg"]} !important;
            color: {t["code_text"]} !important;
        }}
        pre,
        [data-testid="stCodeBlock"] {{
            border: 1px solid {t["code_border"]} !important;
            border-radius: 10px !important;
        }}
        [data-testid="stMarkdownContainer"] p code,
        [data-testid="stMarkdownContainer"] li code,
        [data-testid="stMarkdownContainer"] td code,
        [data-testid="stCaptionContainer"] code {{
            border: 1px solid {t["code_border"]};
            border-radius: 5px;
            padding: 0.08rem 0.34rem;
            color: {t["code_text"]} !important;
        }}
        [data-testid="stCode"] button,
        [data-testid="stCode"] button svg {{
            color: {t["muted"]} !important;
            fill: {t["muted"]} !important;
        }}

        /* Custom layout components */
        .ic-topbar {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 0.65rem 1rem;
            margin-bottom: 1rem;
            border-radius: 14px;
            background: {t["surface"]};
            border: 1px solid {t["border_soft"]};
            box-shadow: {t["shadow"]};
        }}
        .ic-topbar-title {{
            font-size: 1.05rem;
            font-weight: 700;
            color: {t["text"]} !important;
        }}
        .ic-pill {{
            display: inline-block;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.02em;
            background: {t["accent_soft"]};
            color: {t["accent"]} !important;
            border: 1px solid {t["border_soft"]};
        }}
        .ic-welcome {{
            text-align: center;
            padding: 2.2rem 1.4rem 1.4rem 1.4rem;
            margin: 1rem auto 1.25rem auto;
            border-radius: 18px;
            background: {t["surface"]};
            border: 1px solid {t["border_soft"]};
            box-shadow: {t["shadow"]};
        }}
        .ic-welcome h1 {{
            margin: 0.5rem 0 0.4rem 0;
            font-size: 1.85rem;
            font-weight: 800;
            color: {t["text"]} !important;
        }}
        .ic-welcome p,
        .ic-welcome p strong {{
            color: {t["muted"]} !important;
            max-width: 620px;
            margin: 0.25rem auto 0.6rem auto;
            line-height: 1.55;
            font-size: 0.96rem;
        }}
        .ic-welcome p strong {{
            color: {t["text"]} !important;
        }}
        .ic-user-row {{
            display: flex;
            justify-content: flex-end;
            margin: 0.75rem 0 0.2rem 0;
        }}
        .ic-user-bubble {{
            max-width: 78%;
            background: {t["user_bg"]};
            color: {t["user_text"]} !important;
            padding: 0.75rem 1.05rem;
            border-radius: 18px 18px 4px 18px;
            box-shadow: {t["shadow"]};
            line-height: 1.5;
            font-size: 0.96rem;
            word-wrap: break-word;
        }}
        .ic-meta {{
            font-size: 0.74rem;
            color: {t["muted"]} !important;
            margin-bottom: 0.4rem;
            display: flex;
            align-items: center;
            gap: 0.5rem;
            flex-wrap: wrap;
        }}
        .ic-meta strong {{
            color: {t["text"]} !important;
        }}
        .ic-meta-right {{
            text-align: right;
            font-size: 0.72rem;
            color: {t["muted"]} !important;
            margin-bottom: 0.55rem;
        }}
        .ic-badge {{
            display: inline-block;
            padding: 0.12rem 0.52rem;
            border-radius: 999px;
            font-size: 0.69rem;
            font-weight: 700;
            letter-spacing: 0.03em;
        }}
        .ic-badge-HIGH {{
            background: {t["badge_high_bg"]} !important;
            color: {t["badge_high_fg"]} !important;
        }}
        .ic-badge-MEDIUM {{
            background: {t["badge_med_bg"]} !important;
            color: {t["badge_med_fg"]} !important;
        }}
        .ic-badge-LOW {{
            background: {t["badge_low_bg"]} !important;
            color: {t["badge_low_fg"]} !important;
        }}
        .ic-stat-grid {{
            display: grid;
            grid-template-columns: repeat(2, 1fr);
            gap: 0.45rem;
            margin: 0.4rem 0 0.6rem 0;
        }}
        .ic-stat-box {{
            background: {t["surface"]};
            border: 1px solid {t["border_soft"]};
            border-radius: 10px;
            padding: 0.48rem 0.6rem;
            text-align: center;
        }}
        .ic-stat-val {{
            font-size: 1.05rem;
            font-weight: 800;
            color: {t["accent"]} !important;
        }}
        .ic-stat-lbl {{
            font-size: 0.68rem;
            color: {t["muted"]} !important;
        }}

        /* Buttons (main & sidebar, including tooltip-wrapped buttons!) */
        div[data-testid="stButton"] button,
        div[data-testid="stButton"] [data-testid="stBaseButton-secondary"] {{
            border-radius: 10px !important;
            border: 1px solid {t["border"]} !important;
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
            transition: border-color 0.15s ease, background-color 0.15s ease, color 0.15s ease;
        }}
        div[data-testid="stButton"] button p,
        div[data-testid="stButton"] button span,
        div[data-testid="stButton"] button div {{
            color: {t["text"]} !important;
        }}
        div[data-testid="stButton"] button:hover {{
            border-color: {t["accent"]} !important;
            background-color: {t["surface_alt"]} !important;
        }}
        div[data-testid="stButton"] button:hover p,
        div[data-testid="stButton"] button:hover span,
        div[data-testid="stButton"] button:hover div {{
            color: {t["accent"]} !important;
        }}

        /* Expanders (collapsed & expanded headers, chevrons, nested text) */
        div[data-testid="stExpander"],
        div[data-testid="stExpander"] details,
        div[data-testid="stExpander"] details[open] {{
            border: 1px solid {t["border"]} !important;
            border-radius: 10px !important;
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
        }}
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] details[open] > summary,
        div[data-testid="stExpander"] summary:focus,
        div[data-testid="stExpander"] summary:active {{
            background-color: {t["surface"]} !important;
            color: {t["text"]} !important;
            border-radius: 10px !important;
        }}
        div[data-testid="stExpander"] details[open] > summary {{
            border-bottom-left-radius: 0 !important;
            border-bottom-right-radius: 0 !important;
        }}
        div[data-testid="stExpander"] summary:hover {{
            background-color: {t["surface_alt"]} !important;
        }}
        div[data-testid="stExpander"] summary *,
        div[data-testid="stExpanderDetails"],
        div[data-testid="stExpanderDetails"] p,
        div[data-testid="stExpanderDetails"] span,
        div[data-testid="stExpanderDetails"] li,
        div[data-testid="stExpanderDetails"] strong,
        div[data-testid="stExpanderDetails"] label {{
            color: {t["text"]} !important;
        }}
        div[data-testid="stExpander"] summary:hover,
        div[data-testid="stExpander"] summary:hover * {{
            color: {t["accent"]} !important;
        }}
        div[data-testid="stExpander"] summary svg {{
            fill: {t["text"]} !important;
            color: {t["text"]} !important;
        }}
        div[data-testid="stExpander"] summary code {{
            background-color: {t["code_bg"]} !important;
            color: {t["code_text"]} !important;
        }}
        div[data-testid="stExpanderDetails"] {{
            background-color: {t["surface"]} !important;
            border-top: 1px solid {t["border_soft"]};
        }}

        /* Radio / Toggle / Slider help icon & labels (Streamlit 1.65 react-aria DOM) */
        div[data-testid="stRadio"] [role="radiogroup"] label div,
        div[data-testid="stRadio"] [role="radiogroup"] label p,
        div[data-testid="stCheckbox"] label div,
        div[data-testid="stCheckbox"] label p {{
            color: {t["text"]} !important;
        }}
        /* Radio circle: crisp hollow ring when unchecked, accent ring when selected */
        div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child {{
            background-color: {t["surface"]} !important;
            border: 2px solid {t["muted"]} !important;
        }}
        div[data-testid="stRadio"] label[data-testid="stRadioOption"] > div > div:first-child > div {{
            background-color: transparent !important;
        }}
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child {{
            background-color: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
        }}
        div[data-testid="stRadio"] label[data-testid="stRadioOption"][data-selected="true"] > div > div:first-child > div {{
            background-color: #FFFFFF !important;
        }}
        /* Toggle pill track (st.toggle renders as div[data-testid="stCheckbox"]) */
        section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label > div:first-of-type,
        div[data-testid="stCheckbox"] label > div:first-of-type {{
            background: {t["border"]} !important;
            border: 1px solid {t["muted"]} !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type,
        div[data-testid="stCheckbox"] label[data-selected="true"] > div:first-of-type {{
            background: {t["accent"]} !important;
            border-color: {t["accent"]} !important;
        }}
        section[data-testid="stSidebar"] div[data-testid="stCheckbox"] label > div:first-of-type > div,
        div[data-testid="stCheckbox"] label > div:first-of-type > div {{
            background: #FFFFFF !important;
        }}
        div[data-testid="stTooltipIcon"] svg,
        [data-testid="stTooltipHoverTarget"] svg {{
            color: {t["muted"]} !important;
            fill: {t["muted"]} !important;
        }}

        /* JSON viewer inside Debug Mode & Active Session Context (override inner react-json-view!) */
        div[data-testid="stJson"],
        div[data-testid="stJson"] .react-json-view,
        div[data-testid="stJson"] .pretty-json-container,
        div[data-testid="stJson"] > div {{
            background-color: {t["json_bg"]} !important;
            color: {t["json_text"]} !important;
        }}
        div[data-testid="stJson"] {{
            border: 1px solid {t["border_soft"]} !important;
            border-radius: 8px;
            padding: 0.45rem;
        }}
        div[data-testid="stJson"] *,
        div[data-testid="stJson"] span {{
            color: {t["json_text"]} !important;
        }}
        div[data-testid="stJson"] .object-key,
        div[data-testid="stJson"] .object-key *,
        div[data-testid="stJson"] span[style*="rgb(203, 120, 50)"],
        div[data-testid="stJson"] span[style*="rgb(178, 107, 1)"] {{
            color: {t["json_key"]} !important;
        }}
        div[data-testid="stJson"] .string-value,
        div[data-testid="stJson"] .string-value * {{
            color: {t["json_str"]} !important;
        }}
        div[data-testid="stJson"] .variable-value span[style*="rgb(38, 139, 210)"],
        div[data-testid="stJson"] .variable-value span[style*="rgb(203, 75, 22)"] {{
            color: {t["json_num"]} !important;
        }}
        div[data-testid="stJson"] .variable-value [style*="background-color"] {{
            background-color: {t["code_bg"]} !important;
            color: {t["muted"]} !important;
            border: 1px solid {t["border_soft"]} !important;
            border-radius: 4px !important;
        }}

        /* DataFrame container CSS vars (backup in case used anywhere) */
        div[data-testid="stDataFrame"] {{
            border: 1px solid {t["border"]} !important;
            border-radius: 8px;
            overflow: hidden;
            color-scheme: {t["scheme"]};
            --gdg-bg-cell: {t["surface"]};
            --gdg-bg-header: {t["table_head_bg"]};
            --gdg-bg-header-has-focus: {t["table_head_bg"]};
            --gdg-bg-header-hovered: {t["surface_alt"]};
            --gdg-text-dark: {t["text"]};
            --gdg-text-medium: {t["muted"]};
            --gdg-text-light: {t["muted"]};
            --gdg-text-header: {t["text"]};
            --gdg-border-color: {t["border_soft"]};
        }}

        /* Bottom chat input bar & textarea */
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div,
        div[data-testid="stBottomBlockContainer"] {{
            background-color: {t["bg"]} !important;
            color: {t["text"]} !important;
        }}
        div[data-testid="stChatInput"] {{
            background-color: {t["input_bg"]} !important;
            border: 1px solid {t["border"]} !important;
            border-radius: 14px !important;
        }}
        div[data-testid="stChatInput"] > div,
        div[data-testid="stChatInput"] [data-baseweb="textarea"],
        div[data-testid="stChatInput"] [data-baseweb="base-input"] {{
            background-color: {t["input_bg"]} !important;
            color: {t["input_text"]} !important;
        }}
        div[data-testid="stChatInput"] textarea {{
            background-color: {t["input_bg"]} !important;
            color: {t["input_text"]} !important;
            caret-color: {t["accent"]} !important;
        }}
        div[data-testid="stChatInput"] textarea::placeholder {{
            color: {t["input_placeholder"]} !important;
            opacity: 1 !important;
        }}
        div[data-testid="stChatInput"] button:not(:disabled) {{
            background-color: {t["accent"]} !important;
            border-radius: 8px !important;
        }}
        div[data-testid="stChatInput"] button:not(:disabled) svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}
        div[data-testid="stChatInput"] button:disabled {{
            background-color: transparent !important;
        }}
        div[data-testid="stChatInput"] button:disabled svg {{
            color: {t["muted"]} !important;
            fill: {t["muted"]} !important;
        }}

        /* Compact score bar used in Debug Mode */
        .ic-bar-row {{
            display: flex;
            align-items: center;
            gap: 0.5rem;
            font-size: 0.78rem;
            margin: 0.18rem 0;
        }}
        .ic-bar-label {{
            width: 96px;
            color: {t["muted"]} !important;
        }}
        .ic-bar-track {{
            flex: 1;
            height: 8px;
            border-radius: 999px;
            background: {t["border_soft"]};
            overflow: hidden;
        }}
        .ic-bar-fill {{
            height: 100%;
            border-radius: 999px;
            background: {t["accent"]};
        }}
        .ic-bar-val {{
            width: 44px;
            text-align: right;
            font-variant-numeric: tabular-nums;
            color: {t["text"]} !important;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session(engine: IntelliChatEngine) -> None:
    """Initialize isolated per-session state (never persisted to disk or DB)."""
    if "context" not in st.session_state:
        st.session_state.context = engine.create_context()
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "theme" not in st.session_state:
        st.session_state.theme = "Dark"
    if "debug_mode" not in st.session_state:
        st.session_state.debug_mode = False
    if "typing_effect" not in st.session_state:
        st.session_state.typing_effect = True
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None
    if "weights" not in st.session_state:
        st.session_state.weights = ScoringWeights()
    if "high_thresh" not in st.session_state:
        st.session_state.high_thresh = 0.62
    if "med_thresh" not in st.session_state:
        st.session_state.med_thresh = 0.42


def reset_conversation(engine: IntelliChatEngine) -> None:
    """Reset session history and short-term NLP context."""
    st.session_state.messages = []
    st.session_state.context = engine.create_context()
    st.session_state.pending_prompt = None


def render_score_bars(top_cand: dict[str, Any]) -> None:
    """Render compact horizontal factor bars for the winning candidate intent."""
    weights = top_cand.get("weights", {})
    factors = [
        ("Token", top_cand.get("token", 0.0), weights.get("token", 0.30)),
        ("Character", top_cand.get("character", 0.0), weights.get("character", 0.20)),
        ("Phrase", top_cand.get("phrase", 0.0), weights.get("phrase", 0.20)),
        ("Synonym", top_cand.get("synonym", 0.0), weights.get("synonym", 0.20)),
        ("Context", top_cand.get("context", 0.0), weights.get("context", 0.10)),
    ]
    bars_html = []
    for label, val, w in factors:
        pct = max(0, min(100, int(round(val * 100))))
        bars_html.append(
            f'<div class="ic-bar-row">'
            f'<div class="ic-bar-label">{label} ({int(round(w*100))}%)</div>'
            f'<div class="ic-bar-track"><div class="ic-bar-fill" style="width:{pct}%;"></div></div>'
            f'<div class="ic-bar-val">{val:.2f}</div>'
            f"</div>"
        )
    st.markdown("".join(bars_html), unsafe_allow_html=True)


def render_debug_panel(debug: dict[str, Any]) -> None:
    """Render expandable algorithmic diagnostics for AAP demonstration."""
    tier = debug.get("confidence_tier", "LOW")
    conf = debug.get("confidence", 0.0)
    intent = debug.get("detected_intent", "unknown")
    label = f"NLP Diagnostics · intent=`{intent}` · confidence={conf:.2f} ({tier})"
    with st.expander(label, expanded=False):
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Preprocessing Pipeline**")
            st.caption(f"Raw: `{debug.get('raw_input', '')}`")
            st.caption(f"Normalized: `{debug.get('normalized_input', '')}`")
            st.caption(f"Spell-corrected: `{debug.get('spell_corrected', '')}`")
            st.caption(f"Canonical: `{debug.get('canonical_input', '')}`")
            if debug.get("spell_corrections"):
                edits = ", ".join(
                    f"`{c['original']} → {c['corrected']}` (d={c['distance']})"
                    for c in debug["spell_corrections"]
                )
                st.markdown(f"**Typos fixed:** {edits}")
            if debug.get("synonym_mappings"):
                syns = ", ".join(
                    f"`{s['from']} → {s['to']}`"
                    for s in debug["synonym_mappings"][:8]
                )
                st.markdown(f"**Synonym map:** {syns}")
        with c2:
            st.markdown("**Intent & Source**")
            intents_list = debug.get("all_intents", [intent])
            if debug.get("is_multi_intent"):
                st.markdown(f"**Multi-Intent ({len(intents_list)}):** " + ", ".join(f"`{i}`" for i in intents_list))
            else:
                st.markdown(f"**Detected Intent:** `{intent}`")
            st.markdown(
                f"**Confidence:** `{conf:.4f}` ({tier})"
                + (" · *Ambiguous*" if debug.get("is_ambiguous") else "")
            )
            st.markdown(f"**Response Source:** `{debug.get('response_source', '')}`")
            st.markdown(f"**Latency:** `{debug.get('latency_ms', 0.0)} ms`")
            if debug.get("keywords"):
                st.markdown("**Keywords:** " + ", ".join(f"`{k}`" for k in debug["keywords"]))

        if debug.get("entities"):
            st.markdown("**Extracted Entities**")
            st.json(debug["entities"], expanded=False)

        candidates = debug.get("candidates", [])
        if candidates:
            st.markdown("**Winning Intent Score Breakdown**")
            render_score_bars(candidates[0])
            st.markdown("**Top Matching Candidates**")
            table_lines = [
                "| Intent | Total | Token | Char | Phrase | Synonym | Context | Best Pattern |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
            for c in candidates:
                pat = str(c.get("matched_pattern", "")).replace("|", "\\|")
                table_lines.append(
                    f"| `{c['intent']}` | **{c['score']:.3f}** | {c['token']:.2f} | "
                    f"{c['character']:.2f} | {c['phrase']:.2f} | {c['synonym']:.2f} | "
                    f"{c['context']:.2f} | {pat} |"
                )
            st.markdown("\n".join(table_lines))

        if debug.get("context_used"):
            st.markdown("**Context Used for Classification**")
            st.json(debug["context_used"], expanded=False)


def render_sidebar(engine: IntelliChatEngine) -> tuple[ScoringWeights, ThresholdConfig]:
    """Render controls, theme switch, context viewer, and live weight tuner."""
    with st.sidebar:
        if LOGO_PATH.exists():
            col_l, col_r = st.columns([1, 3])
            with col_l:
                st.image(str(LOGO_PATH), width=56)
            with col_r:
                st.markdown("### IntelliChat")
                st.caption("Algorithmic Offline NLP")
        else:
            st.markdown("### IntelliChat")
            st.caption("Algorithmic Offline NLP")

        st.markdown(
            f'<div class="ic-stat-grid">'
            f'<div class="ic-stat-box"><div class="ic-stat-val">{engine.intent_count}</div><div class="ic-stat-lbl">Intents</div></div>'
            f'<div class="ic-stat-box"><div class="ic-stat-val">{engine.pattern_count}</div><div class="ic-stat-lbl">Patterns</div></div>'
            f'<div class="ic-stat-box"><div class="ic-stat-val">{engine.kb_entry_count}</div><div class="ic-stat-lbl">KB Topics</div></div>'
            f'<div class="ic-stat-box"><div class="ic-stat-val">{len(engine.spell_checker.tree)}</div><div class="ic-stat-lbl">BK-Tree Vocab</div></div>'
            f"</div>",
            unsafe_allow_html=True,
        )

        btn_c1, btn_c2 = st.columns(2)
        with btn_c1:
            if st.button("New Chat", width="stretch"):
                reset_conversation(engine)
                st.rerun()
        with btn_c2:
            if st.button("Clear Chat", width="stretch"):
                reset_conversation(engine)
                st.rerun()

        st.divider()
        theme_choice = st.radio(
            "Appearance",
            options=["Dark", "Light"],
            index=0 if st.session_state.theme == "Dark" else 1,
            horizontal=True,
        )
        if theme_choice != st.session_state.theme:
            st.session_state.theme = theme_choice
            st.rerun()

        st.session_state.debug_mode = st.toggle(
            "Developer / Debug Mode",
            value=st.session_state.debug_mode,
            help="Display preprocessing steps, spell corrections, extracted entities, similarity scores, and context.",
        )
        st.session_state.typing_effect = st.toggle(
            "Typing indicator",
            value=st.session_state.typing_effect,
            help="Show a brief progressive reveal when IntelliChat answers.",
        )

        with st.expander("Active Session Context", expanded=False):
            st.json(st.session_state.context.snapshot(), expanded=True)
            st.caption("Session state lives only in memory and clears on New Chat or closing the session.")

        with st.expander("Scoring Weights & Thresholds", expanded=False):
            st.caption("Tune weights live (auto-normalized to sum to 1.0):")
            w_tok = st.slider("Token similarity", 0.0, 1.0, float(st.session_state.weights.token), 0.05)
            w_chr = st.slider("Character similarity", 0.0, 1.0, float(st.session_state.weights.character), 0.05)
            w_phr = st.slider("Phrase similarity", 0.0, 1.0, float(st.session_state.weights.phrase), 0.05)
            w_syn = st.slider("Synonym matching", 0.0, 1.0, float(st.session_state.weights.synonym), 0.05)
            w_ctx = st.slider("Conversation context", 0.0, 1.0, float(st.session_state.weights.context), 0.05)
            high_t = st.slider("High confidence ≥", 0.45, 0.90, float(st.session_state.high_thresh), 0.02)
            med_t = st.slider("Medium confidence ≥", 0.25, 0.70, float(min(st.session_state.med_thresh, high_t - 0.05)), 0.02)

            if st.button("Reset defaults", width="stretch"):
                st.session_state.weights = ScoringWeights()
                st.session_state.high_thresh = 0.62
                st.session_state.med_thresh = 0.42
                st.rerun()
            else:
                st.session_state.weights = ScoringWeights(w_tok, w_chr, w_phr, w_syn, w_ctx)
                st.session_state.high_thresh = high_t
                st.session_state.med_thresh = med_t

        st.divider()
        st.caption(
            "**100% Local & Offline**\n\n"
            "No generative AI · No APIs · No pretrained models · No database."
        )

    return (
        st.session_state.weights,
        ThresholdConfig(
            high_confidence=st.session_state.high_thresh,
            medium_confidence=st.session_state.med_thresh,
        ),
    )


def render_welcome() -> None:
    """Display clean welcome card with clickable suggested prompts."""
    col_left, col_mid, col_right = st.columns([2, 1, 2])
    with col_mid:
        if LOGO_PATH.exists():
            st.image(str(LOGO_PATH), width=78)
    st.markdown(
        """
        <div class="ic-welcome">
            <h1>Welcome to IntelliChat</h1>
            <p>
                An algorithmic, rule-based NLP chatbot powered by pure Python —
                built to understand <strong>typos, slang, synonyms, multi-intent messages,
                and context follow-ups</strong> without generative AI, APIs, or databases.
            </p>
            <span class="ic-pill">BK-Tree · Trie · Levenshtein · Jaccard · IDF · Context Window</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("#### Try a prompt")
    cols = st.columns(4)
    for idx, (label, prompt) in enumerate(SUGGESTED_PROMPTS):
        with cols[idx % 4]:
            if st.button(f"{label}\n", key=f"sugg_{idx}", help=prompt, width="stretch"):
                st.session_state.pending_prompt = prompt
                st.rerun()


def render_message(msg: dict[str, Any], debug_mode: bool) -> None:
    """Render one styled chat turn with optional confidence/diagnostic inspector."""
    role = msg["role"]
    text = msg["text"]
    ts = msg.get("timestamp", "")

    if role == "user":
        safe_text = html.escape(text).replace("\n", "<br>")
        st.markdown(
            f'<div class="ic-user-row"><div class="ic-user-bubble">{safe_text}</div></div>'
            f'<div class="ic-meta-right">You · {html.escape(ts)}</div>',
            unsafe_allow_html=True,
        )
        return

    tier = msg.get("confidence_tier", "LOW")
    conf = float(msg.get("confidence", 0.0))
    intent = msg.get("intent", "unknown")
    meta_html = (
        f'<div class="ic-meta">'
        f"<strong>IntelliChat</strong> · {html.escape(ts)} "
        f'<span class="ic-badge ic-badge-{tier}">{tier} · {conf:.2f}</span>'
        f"</div>"
    )
    st.markdown(meta_html, unsafe_allow_html=True)
    with st.container():
        st.markdown(text)

    if debug_mode and msg.get("debug_info"):
        render_debug_panel(msg["debug_info"])
    elif not debug_mode and msg.get("debug_info"):
        # Minimal unobtrusive confidence note when debug mode is off.
        with st.expander(f"Confidence: {tier} ({conf:.0%})", expanded=False):
            st.caption(
                f"Matched intent: `{intent}` · Source: `{msg.get('response_source', '')}` · "
                f"Enable **Developer / Debug Mode** in the sidebar for full algorithm traces."
            )

    suggestions = msg.get("suggestions") or []
    if suggestions and msg.get("is_latest"):
        cols = st.columns(min(len(suggestions), 4))
        for i, sugg in enumerate(suggestions[:4]):
            with cols[i]:
                if st.button(sugg, key=f"followup_{msg.get('msg_id', 0)}_{i}", width="stretch"):
                    st.session_state.pending_prompt = sugg
                    st.rerun()


def handle_user_submission(
    prompt: str,
    engine: IntelliChatEngine,
    weights: ScoringWeights,
    thresholds: ThresholdConfig,
) -> None:
    """Process one submitted user prompt, animate briefly if enabled, and save turn."""
    engine.config.thresholds = thresholds
    user_ts = datetime.now().strftime("%H:%M")
    st.session_state.messages.append(
        {"role": "user", "text": prompt, "timestamp": user_ts}
    )

    response: ChatResponse = engine.chat(prompt, st.session_state.context, weights=weights)
    bot_ts = datetime.now().strftime("%H:%M")

    # Show subtle typing reveal on new turn if enabled.
    if st.session_state.typing_effect:
        with st.empty():
            st.caption("IntelliChat is analyzing...")
            time.sleep(0.16)
            words = response.text.split(" ")
            if len(words) <= 60:
                partial = ""
                step = max(3, len(words) // 8)
                for i in range(0, len(words), step):
                    partial = " ".join(words[: i + step])
                    st.markdown(partial)
                    time.sleep(0.025)
            else:
                st.markdown(response.text)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "text": response.text,
            "timestamp": bot_ts,
            "intent": response.intent,
            "intents": response.intents,
            "confidence": response.confidence,
            "confidence_tier": response.confidence_tier,
            "response_source": response.response_source,
            "suggestions": response.suggestions,
            "debug_info": response.debug_info,
            "msg_id": len(st.session_state.messages),
        }
    )


def main() -> None:
    """Entry point for the IntelliChat Streamlit application."""
    st.set_page_config(
        page_title="IntelliChat — Algorithmic NLP Chatbot",
        page_icon=str(LOGO_PATH) if LOGO_PATH.exists() else "💬",
        layout="centered",
        initial_sidebar_state="expanded",
    )

    engine = load_engine()
    init_session(engine)
    inject_css(st.session_state.theme)
    weights, thresholds = render_sidebar(engine)

    # Compact top bar.
    active_topic = st.session_state.context.active_topic
    topic_label = f"Topic: {active_topic}" if active_topic else "No active topic"
    st.markdown(
        f'<div class="ic-topbar">'
        f'<span class="ic-topbar-title">IntelliChat</span>'
        f'<span class="ic-pill">{html.escape(topic_label)} · Offline NLP</span>'
        f"</div>",
        unsafe_allow_html=True,
    )

    # Execute clicked suggestion chip before rendering updated history.
    if st.session_state.pending_prompt:
        queued = st.session_state.pending_prompt
        st.session_state.pending_prompt = None
        handle_user_submission(queued, engine, weights, thresholds)

    if not st.session_state.messages:
        render_welcome()
    else:
        total = len(st.session_state.messages)
        for idx, msg in enumerate(st.session_state.messages):
            msg_copy = dict(msg)
            msg_copy["is_latest"] = idx == total - 1
            render_message(msg_copy, debug_mode=st.session_state.debug_mode)

    prompt = st.chat_input("Ask IntelliChat anything about programming, algorithms, math, or science...")
    if prompt and prompt.strip():
        handle_user_submission(prompt.strip(), engine, weights, thresholds)
        st.rerun()


if __name__ == "__main__":
    main()
