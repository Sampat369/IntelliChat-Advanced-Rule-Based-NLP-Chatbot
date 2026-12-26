# IntelliChat — Advanced Natural Language Rule-Based Chatbot

> **Academic Project — Advanced Algorithm Programming (AAP)**
>
> A **100% offline, database-free, API-free, model-free** conversational chatbot built with pure-Python algorithmic NLP and a **Streamlit** frontend.

The application lives inside the [`IntelliChat/`](IntelliChat/) directory. See the full academic documentation (architecture, flowcharts, algorithm formulas, complexity analysis, and evaluation report) in [`IntelliChat/README.md`](IntelliChat/README.md).

---

## Project Layout

```text
aap/
├── README.md                  # Root overview & quick-start guide
├── .gitignore                 # Root Git ignore rules
└── IntelliChat/
    ├── app.py                 # Streamlit UI (Dark/Light themes, Debug Mode, live weight tuner)
    ├── requirements.txt       # Minimal dependencies
    ├── README.md              # Full AAP academic documentation
    ├── .gitignore             # Project-level Git ignore rules
    ├── assets/logo.png        # Generated brand logo
    ├── chatbot/               # Pure-Python algorithmic NLP & response engine modules
    ├── data/                  # Curated intents, synonyms, knowledge base, stopwords, test dataset
    ├── scripts/               # Logo generator & honest evaluation benchmark script
    └── tests/                 # Automated pytest suite (48 tests)
```

---

## Key Features

- **Pure-Python Algorithmic NLP:** Meaning-preserving normalization, regex tokenization, stop-word filtering, **BK-Tree** Damerau-Levenshtein spell checking, **word-level Trie** synonym canonicalization, and 5-factor hybrid similarity scoring (IDF-weighted tokens, character n-grams/edit distance, LCS/phrase overlap, synonym overlap, and context).
- **Zero External AI / DB / APIs:** No OpenAI, Gemini, Claude, Ollama, pretrained models, databases, API keys, or runtime internet required.
- **Multi-Intent & Context-Aware:** Splits compound requests safely (without breaking phrases like *"Compare Python and Java"*), tracks active topic/language/detail level via a bounded session deque, and answers follow-ups like *"Explain it more simply"*, *"Give an example"*, *"Make it shorter"*, and *"What about the other one?"*.
- **Honest 3-Tier Confidence Handling:** `HIGH` (direct reply), `MEDIUM`/ambiguous (clarification prompt), `LOW` (honest fallback with topic suggestions).
- **Safe Local Utilities:** AST-based math evaluator (arithmetic, percentages, `sqrt`, `factorial`, `gcd`/`lcm`, `ax + b = c` — zero `eval()`) and offline Python AST static code explainer.
- **Modern Streamlit UI:** Dark and Light modes, clickable prompt suggestions, confidence badges, and an expandable **Developer / Debug Mode** displaying preprocessing steps, spell corrections, entities, score bars, candidate tables, and latency.

---

## Quick Start (Windows / PowerShell)

```powershell
# 1. Move into the app directory
cd IntelliChat

# 2. (Optional) Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate

# 3. Install dependencies
python -m pip install -r requirements.txt

# 4. Run the Streamlit app
streamlit run app.py
```

### Run Tests & Evaluation Benchmark

```powershell
cd IntelliChat
python -m pytest -v
python scripts/evaluate.py
```

---

## Evaluation Snapshot

Measured on `IntelliChat/data/test_dataset.json` (**252 cases**: 246 single-intent including 15 out-of-domain/unknown cases + 6 multi-intent cases) across **57 intents / 947 patterns / 107 KB entries**:

- **Single-Intent Accuracy:** `243 / 246` (**98.78%**) with tuned default weights `(0.28 / 0.22 / 0.18 / 0.24 / 0.08)`
- **Macro F1-Score:** `0.9893` (Precision `0.9894`, Recall `0.9899`)
- **Unknown / OOD Handling Rate:** `15 / 15` (**100.00%**)
- **Multi-Intent Accuracy:** `6 / 6` (**100.00%**)
- **Pytest Suite:** `48 / 48` passed

*(Benchmark reflects this curated academic dataset, not unrestricted open-world English. See [`IntelliChat/README.md`](IntelliChat/README.md) for the full breakdown, misclassifications, and limitations.)*
