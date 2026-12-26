"""Pure-Python string, set, token, phrase, and hybrid similarity algorithms.

Implements classic Advanced Algorithm Programming (AAP) techniques from scratch:
- Levenshtein Edit Distance (dynamic programming, O(m*n) time, O(min(m,n)) space)
- Damerau-Levenshtein (Optimal String Alignment) Distance (handles transpositions)
- Jaccard and Dice Set Similarity
- Inverse Document Frequency (IDF) weighted token Cosine & Jaccard similarity
- Character n-gram multiset similarity
- Longest Common Subsequence (LCS) and contiguous phrase similarity
- Five-factor configurable hybrid intent scorer
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import AbstractSet, Mapping, Sequence

from chatbot.config import ScoringWeights


@dataclass(frozen=True)
class ScoreBreakdown:
    """Detailed component-level score produced for each candidate intent/pattern."""

    token_score: float
    char_score: float
    phrase_score: float
    synonym_score: float
    context_score: float
    total_score: float
    weights: dict[str, float]
    matched_pattern: str = ""


def levenshtein_matrix(source: str, target: str) -> list[list[int]]:
    """Build the full Levenshtein dynamic programming matrix.

    Time complexity: O(m * n)
    Space complexity: O(m * n)
    """
    m, n = len(source), len(target)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j

    for i in range(1, m + 1):
        s_char = source[i - 1]
        for j in range(1, n + 1):
            cost = 0 if s_char == target[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,       # deletion
                dp[i][j - 1] + 1,       # insertion
                dp[i - 1][j - 1] + cost # substitution
            )
    return dp


def levenshtein_distance(source: str, target: str) -> int:
    """Compute Levenshtein edit distance using two-row space optimization.

    Time complexity: O(m * n)
    Space complexity: O(min(m, n))
    """
    if source == target:
        return 0
    if not source:
        return len(target)
    if not target:
        return len(source)

    # Ensure target is the shorter string to minimize auxiliary space.
    if len(source) < len(target):
        source, target = target, source

    prev = list(range(len(target) + 1))
    curr = [0] * (len(target) + 1)

    for i, s_char in enumerate(source, start=1):
        curr[0] = i
        for j, t_char in enumerate(target, start=1):
            cost = 0 if s_char == t_char else 1
            deletion = prev[j] + 1
            insertion = curr[j - 1] + 1
            substitution = prev[j - 1] + cost
            curr[j] = deletion if deletion < insertion else insertion
            if substitution < curr[j]:
                curr[j] = substitution
        prev, curr = curr, prev

    return prev[-1]


def damerau_levenshtein_distance(source: str, target: str) -> int:
    """Compute Optimal String Alignment (restricted Damerau-Levenshtein) distance.

    Counts insertions, deletions, substitutions, and adjacent character swaps
    (e.g., 'pyhton' -> 'python' has distance 1 instead of 2).

    Time complexity: O(m * n)
    Space complexity: O(m * n) (3 rolling rows would suffice; matrix kept simple/clear)
    """
    if source == target:
        return 0
    m, n = len(source), len(target)
    if m == 0:
        return n
    if n == 0:
        return m

    prev_prev = list(range(n + 1))
    prev = list(range(n + 1))
    curr = [0] * (n + 1)

    for i in range(1, m + 1):
        curr[0] = i
        s_char = source[i - 1]
        for j in range(1, n + 1):
            t_char = target[j - 1]
            cost = 0 if s_char == t_char else 1
            best = min(
                prev[j] + 1,        # deletion
                curr[j - 1] + 1,    # insertion
                prev[j - 1] + cost, # substitution
            )
            if (
                i > 1
                and j > 1
                and s_char == target[j - 2]
                and source[i - 2] == t_char
            ):
                transposition = prev_prev[j - 2] + 1
                if transposition < best:
                    best = transposition
            curr[j] = best
        prev_prev, prev, curr = prev, curr, prev_prev

    return prev[-1]


def normalized_levenshtein_similarity(source: str, target: str) -> float:
    """Normalize Levenshtein edit distance to [0.0, 1.0]."""
    if not source and not target:
        return 1.0
    max_len = max(len(source), len(target))
    if max_len == 0:
        return 1.0
    dist = levenshtein_distance(source, target)
    return max(0.0, 1.0 - dist / max_len)


def normalized_damerau_similarity(source: str, target: str) -> float:
    """Normalize Damerau-Levenshtein edit distance to [0.0, 1.0]."""
    if not source and not target:
        return 1.0
    max_len = max(len(source), len(target))
    if max_len == 0:
        return 1.0
    dist = damerau_levenshtein_distance(source, target)
    return max(0.0, 1.0 - dist / max_len)


def jaccard_similarity(set_a: AbstractSet[str], set_b: AbstractSet[str]) -> float:
    """Compute Jaccard similarity: |A ∩ B| / |A ∪ B|.

    Time complexity: O(|A| + |B|) average via hash sets.
    Space complexity: O(1) auxiliary.
    """
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    union = len(set_a) + len(set_b) - intersection
    return intersection / union if union > 0 else 0.0


def dice_similarity(set_a: AbstractSet[str], set_b: AbstractSet[str]) -> float:
    """Compute Sørensen-Dice coefficient: 2|A ∩ B| / (|A| + |B|)."""
    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    intersection = len(set_a & set_b)
    return (2.0 * intersection) / (len(set_a) + len(set_b))


def compute_idf_weights(documents: Sequence[Sequence[str]]) -> dict[str, float]:
    """Compute smoothed Inverse Document Frequency (IDF) weights from local corpus.

    idf(t) = log((N + 1) / (df(t) + 1)) + 1.0

    No external library or pretrained data is used: document frequencies are
    counted directly across the curated intent pattern documents.
    """
    num_docs = len(documents)
    if num_docs == 0:
        return {}
    doc_freq: Counter[str] = Counter()
    for doc in documents:
        for token in set(doc):
            doc_freq[token] += 1
    return {
        token: math.log((num_docs + 1.0) / (df + 1.0)) + 1.0
        for token, df in doc_freq.items()
    }


def weighted_jaccard_similarity(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    idf_weights: Mapping[str, float] | None = None,
) -> float:
    """Compute IDF-weighted multiset Jaccard similarity between token sequences."""
    if not tokens_a and not tokens_b:
        return 1.0
    if not tokens_a or not tokens_b:
        return 0.0
    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    vocab = set(counts_a) | set(counts_b)
    default_w = 1.0
    if idf_weights:
        default_w = max(idf_weights.values(), default=1.0)

    num = 0.0
    den = 0.0
    for token in vocab:
        w = idf_weights.get(token, default_w) if idf_weights else 1.0
        ca = counts_a.get(token, 0)
        cb = counts_b.get(token, 0)
        num += w * min(ca, cb)
        den += w * max(ca, cb)
    return num / den if den > 0.0 else 0.0


def weighted_cosine_similarity(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    idf_weights: Mapping[str, float] | None = None,
) -> float:
    """Compute IDF-weighted TF-IDF cosine similarity between two token sequences."""
    if not tokens_a or not tokens_b:
        return 0.0
    counts_a = Counter(tokens_a)
    counts_b = Counter(tokens_b)
    default_w = max(idf_weights.values(), default=1.0) if idf_weights else 1.0

    # Weight rare discriminative tokens higher than common filler/template words.
    dot = 0.0
    for token in counts_a:
        if token in counts_b:
            w = idf_weights.get(token, default_w) if idf_weights else 1.0
            dot += (counts_a[token] * w) * (counts_b[token] * w)

    if dot == 0.0:
        return 0.0

    norm_a = math.sqrt(
        sum((c * (idf_weights.get(t, default_w) if idf_weights else 1.0)) ** 2 for t, c in counts_a.items())
    )
    norm_b = math.sqrt(
        sum((c * (idf_weights.get(t, default_w) if idf_weights else 1.0)) ** 2 for t, c in counts_b.items())
    )
    denom = norm_a * norm_b
    return dot / denom if denom > 0.0 else 0.0


def weighted_token_similarity(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    idf_weights: Mapping[str, float] | None = None,
) -> float:
    """Combine IDF-weighted cosine, weighted Jaccard, and plain Jaccard.

    Balances precision (cosine handles partial phrasing) with length sensitivity
    (Jaccard penalizes missing or extraneous unrelated words).
    """
    if not tokens_a or not tokens_b:
        return 0.0
    set_a, set_b = set(tokens_a), set(tokens_b)
    if set_a == set_b:
        return 1.0
    plain_jacc = jaccard_similarity(set_a, set_b)
    w_jacc = weighted_jaccard_similarity(tokens_a, tokens_b, idf_weights)
    w_cos = weighted_cosine_similarity(tokens_a, tokens_b, idf_weights)
    return 0.50 * w_cos + 0.35 * w_jacc + 0.15 * plain_jacc


def char_ngram_counts(text: str, n: int = 3) -> Counter[str]:
    """Build multiset counts of boundary-padded character n-grams."""
    cleaned = " ".join(text.lower().split())
    if not cleaned:
        return Counter()
    padded = f"<{cleaned}>"
    if len(padded) < n:
        return Counter([padded])
    return Counter(padded[i : i + n] for i in range(len(padded) - n + 1))


def character_ngram_similarity(source: str, target: str, n: int = 3) -> float:
    """Compute cosine similarity over character n-gram vectors."""
    if not source or not target:
        return 0.0
    ca = char_ngram_counts(source, n)
    cb = char_ngram_counts(target, n)
    if not ca or not cb:
        return 0.0
    dot = sum(ca[g] * cb[g] for g in ca if g in cb)
    if dot == 0:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in ca.values()))
    norm_b = math.sqrt(sum(v * v for v in cb.values()))
    denom = norm_a * norm_b
    return dot / denom if denom > 0.0 else 0.0


def character_similarity(source: str, target: str) -> float:
    """Composite character similarity resilient to typos and word-form variation."""
    if not source or not target:
        return 0.0
    s_norm = " ".join(source.lower().split())
    t_norm = " ".join(target.lower().split())
    if s_norm == t_norm:
        return 1.0
    tri = character_ngram_similarity(s_norm, t_norm, n=3)
    bi = character_ngram_similarity(s_norm, t_norm, n=2)
    dl = normalized_damerau_similarity(s_norm, t_norm)
    return 0.45 * tri + 0.25 * bi + 0.30 * dl


def lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    """Compute Longest Common Subsequence length between two token lists.

    Time complexity: O(m * n)
    Space complexity: O(min(m, n))
    """
    if not seq_a or not seq_b:
        return 0
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a

    prev = [0] * (len(seq_b) + 1)
    curr = [0] * (len(seq_b) + 1)
    for item_a in seq_a:
        for j, item_b in enumerate(seq_b, start=1):
            if item_a == item_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev, curr = curr, prev
    return prev[-1]


def _word_bigrams(tokens: Sequence[str]) -> set[tuple[str, str]]:
    if len(tokens) < 2:
        return set()
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


def _is_token_subsequence(needle: Sequence[str], haystack: Sequence[str]) -> bool:
    """Check whether `needle` appears contiguously inside `haystack`."""
    n, h = len(needle), len(haystack)
    if n == 0 or n > h:
        return False
    for start in range(h - n + 1):
        if tuple(haystack[start : start + n]) == tuple(needle):
            return True
    return False


def phrase_similarity(
    tokens_a: Sequence[str],
    tokens_b: Sequence[str],
    text_a: str | None = None,
    text_b: str | None = None,
) -> float:
    """Measure structural phrase similarity via bigrams, LCS ratio, and containment.

    Containment rewards patterns that appear intact inside a longer user input
    only proportionally to token coverage, avoiding inflated scores when a short
    generic phrase matches inside a long unrelated query.
    """
    if not tokens_a or not tokens_b:
        return 0.0
    if list(tokens_a) == list(tokens_b):
        return 1.0

    # 1. Order-preserving LCS ratio (harmonic-mean-like normalization).
    lcs = lcs_length(tokens_a, tokens_b)
    lcs_ratio = (2.0 * lcs) / (len(tokens_a) + len(tokens_b))

    # 2. Bigram Jaccard overlap (sensitive to word order).
    bi_a = _word_bigrams(tokens_a)
    bi_b = _word_bigrams(tokens_b)
    if bi_a and bi_b:
        bi_score = jaccard_similarity(bi_a, bi_b)
    else:
        # Single-word fallback uses exact word match or character similarity.
        bi_score = 1.0 if tokens_a[0] == tokens_b[0] and len(tokens_a) == 1 and len(tokens_b) == 1 else lcs_ratio

    # 3. Contiguous phrase containment (length-coverage guarded).
    contain_score = 0.0
    if len(tokens_b) >= 2 and _is_token_subsequence(tokens_b, tokens_a):
        coverage = len(tokens_b) / len(tokens_a)
        contain_score = 0.55 + 0.45 * coverage
    elif len(tokens_a) >= 2 and _is_token_subsequence(tokens_a, tokens_b):
        coverage = len(tokens_a) / len(tokens_b)
        contain_score = 0.55 + 0.45 * coverage
    elif text_a and text_b and len(tokens_a) == 1 and len(tokens_b) == 1:
        contain_score = normalized_damerau_similarity(text_a, text_b)

    base = 0.50 * lcs_ratio + 0.30 * bi_score + 0.20 * contain_score
    return min(1.0, max(base, 0.85 * contain_score if contain_score > 0 else 0.0))


def char_ngram_profile(text: str, n: int = 3) -> tuple[Counter[str], float]:
    """Return (ngram_counts, L2_norm) so patterns can be precomputed once."""
    counts = char_ngram_counts(text, n)
    if not counts:
        return counts, 0.0
    norm = math.sqrt(sum(v * v for v in counts.values()))
    return counts, norm


def cosine_from_profiles(
    ca: Counter[str],
    norm_a: float,
    cb: Counter[str],
    norm_b: float,
) -> float:
    """Fast cosine similarity using precomputed Counter and L2 norm."""
    if not ca or not cb or norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    # Iterate the smaller counter for speed.
    if len(ca) > len(cb):
        ca, cb = cb, ca
    dot = sum(val * cb[g] for g, val in ca.items() if g in cb)
    if dot == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def weighted_token_profile(
    tokens: Sequence[str],
    idf_weights: Mapping[str, float] | None = None,
) -> tuple[Counter[str], dict[str, float], float]:
    """Precompute raw counts, IDF-weighted vector, and L2 norm for fast scoring."""
    counts = Counter(tokens)
    if not counts:
        return counts, {}, 0.0
    default_w = max(idf_weights.values(), default=1.0) if idf_weights else 1.0
    wvec = {t: c * (idf_weights.get(t, default_w) if idf_weights else 1.0) for t, c in counts.items()}
    norm = math.sqrt(sum(v * v for v in wvec.values()))
    return counts, wvec, norm


def weighted_token_sim_from_profiles(
    set_a: AbstractSet[str],
    counts_a: Counter[str],
    wvec_a: Mapping[str, float],
    norm_a: float,
    set_b: AbstractSet[str],
    counts_b: Counter[str],
    wvec_b: Mapping[str, float],
    norm_b: float,
    idf_weights: Mapping[str, float] | None = None,
) -> float:
    """Fast IDF-weighted cosine + weighted Jaccard + plain Jaccard from precomputed vectors."""
    if not set_a or not set_b:
        return 0.0
    if set_a == set_b:
        return 1.0

    # Plain Jaccard
    inter = len(set_a & set_b)
    plain_jacc = inter / (len(set_a) + len(set_b) - inter)

    # Weighted cosine
    if norm_a > 0.0 and norm_b > 0.0:
        small, large = (wvec_a, wvec_b) if len(wvec_a) <= len(wvec_b) else (wvec_b, wvec_a)
        dot = sum(v * large[t] for t, v in small.items() if t in large)
        w_cos = dot / (norm_a * norm_b) if dot > 0.0 else 0.0
    else:
        w_cos = 0.0

    # Weighted Jaccard
    default_w = max(idf_weights.values(), default=1.0) if idf_weights else 1.0
    num = 0.0
    den = 0.0
    for token in (set_a | set_b):
        w = idf_weights.get(token, default_w) if idf_weights else 1.0
        ca = counts_a.get(token, 0)
        cb = counts_b.get(token, 0)
        if ca and cb:
            num += w * (ca if ca < cb else cb)
        den += w * (ca if ca > cb else cb)
    w_jacc = num / den if den > 0.0 else 0.0
    return 0.50 * w_cos + 0.35 * w_jacc + 0.15 * plain_jacc


def compute_hybrid_score_fast(
    *,
    input_tok_set: AbstractSet[str],
    input_tok_counts: Counter[str],
    input_tok_wvec: Mapping[str, float],
    input_tok_norm: float,
    pat_tok_set: AbstractSet[str],
    pat_tok_counts: Counter[str],
    pat_tok_wvec: Mapping[str, float],
    pat_tok_norm: float,
    input_canon_seq: Sequence[str],
    input_canon_set: AbstractSet[str],
    input_canon_counts: Counter[str],
    input_canon_wvec: Mapping[str, float],
    input_canon_norm: float,
    input_bigrams: AbstractSet[tuple[str, str]],
    pat_canon_seq: Sequence[str],
    pat_canon_set: AbstractSet[str],
    pat_canon_counts: Counter[str],
    pat_canon_wvec: Mapping[str, float],
    pat_canon_norm: float,
    pat_bigrams: AbstractSet[tuple[str, str]],
    input_text: str,
    pat_text: str,
    input_tri: Counter[str],
    input_tri_norm: float,
    input_bi: Counter[str],
    input_bi_norm: float,
    pat_tri: Counter[str],
    pat_tri_norm: float,
    pat_bi: Counter[str],
    pat_bi_norm: float,
    idf_weights: Mapping[str, float] | None,
    canon_idf_weights: Mapping[str, float] | None,
    context_score: float,
    weights: ScoringWeights,
    matched_pattern: str = "",
) -> ScoreBreakdown:
    """Identical math to `compute_hybrid_score`, using precomputed pattern profiles."""
    w = weights.normalized()

    tok_s = weighted_token_sim_from_profiles(
        input_tok_set, input_tok_counts, input_tok_wvec, input_tok_norm,
        pat_tok_set, pat_tok_counts, pat_tok_wvec, pat_tok_norm,
        idf_weights,
    )
    syn_s = weighted_token_sim_from_profiles(
        input_canon_set, input_canon_counts, input_canon_wvec, input_canon_norm,
        pat_canon_set, pat_canon_counts, pat_canon_wvec, pat_canon_norm,
        canon_idf_weights,
    )

    if input_text == pat_text and input_text:
        chr_s = 1.0
    elif not input_text or not pat_text:
        chr_s = 0.0
    else:
        tri = cosine_from_profiles(input_tri, input_tri_norm, pat_tri, pat_tri_norm)
        bi = cosine_from_profiles(input_bi, input_bi_norm, pat_bi, pat_bi_norm)
        # Skip expensive Damerau-Levenshtein DP when n-gram similarity is already near zero.
        if tri < 0.08 and bi < 0.14:
            dl = 0.0
        else:
            dl = normalized_damerau_similarity(input_text, pat_text)
        chr_s = 0.45 * tri + 0.25 * bi + 0.30 * dl

    # Phrase similarity reusing precomputed word bigrams.
    if not input_canon_seq or not pat_canon_seq:
        phr_s = 0.0
    elif input_canon_seq == pat_canon_seq:
        phr_s = 1.0
    elif not (input_canon_set & pat_canon_set) and len(input_canon_seq) > 1 and len(pat_canon_seq) > 1:
        phr_s = 0.0
    else:
        lcs = lcs_length(input_canon_seq, pat_canon_seq)
        lcs_ratio = (2.0 * lcs) / (len(input_canon_seq) + len(pat_canon_seq))
        if input_bigrams and pat_bigrams:
            bi_score = jaccard_similarity(input_bigrams, pat_bigrams)
        else:
            bi_score = 1.0 if (len(input_canon_seq) == 1 and len(pat_canon_seq) == 1 and input_canon_seq[0] == pat_canon_seq[0]) else lcs_ratio
        contain_score = 0.0
        if len(pat_canon_seq) >= 2 and _is_token_subsequence(pat_canon_seq, input_canon_seq):
            contain_score = 0.55 + 0.45 * (len(pat_canon_seq) / len(input_canon_seq))
        elif len(input_canon_seq) >= 2 and _is_token_subsequence(input_canon_seq, pat_canon_seq):
            contain_score = 0.55 + 0.45 * (len(input_canon_seq) / len(pat_canon_seq))
        elif len(input_canon_seq) == 1 and len(pat_canon_seq) == 1 and input_text and pat_text:
            contain_score = normalized_damerau_similarity(input_text, pat_text)
        base = 0.50 * lcs_ratio + 0.30 * bi_score + 0.20 * contain_score
        phr_s = min(1.0, max(base, 0.85 * contain_score if contain_score > 0 else 0.0))

    ctx_s = min(1.0, max(0.0, context_score))
    total = min(
        1.0,
        max(
            0.0,
            w.token * tok_s
            + w.character * chr_s
            + w.phrase * phr_s
            + w.synonym * syn_s
            + w.context * ctx_s,
        ),
    )

    return ScoreBreakdown(
        token_score=round(tok_s, 4),
        char_score=round(chr_s, 4),
        phrase_score=round(phr_s, 4),
        synonym_score=round(syn_s, 4),
        context_score=round(ctx_s, 4),
        total_score=round(total, 4),
        weights=w.as_dict(),
        matched_pattern=matched_pattern,
    )


def compute_hybrid_score(
    *,
    input_tokens: Sequence[str],
    pattern_tokens: Sequence[str],
    input_text: str,
    pattern_text: str,
    input_canon_tokens: Sequence[str],
    pattern_canon_tokens: Sequence[str],
    idf_weights: Mapping[str, float] | None,
    canon_idf_weights: Mapping[str, float] | None,
    context_score: float,
    weights: ScoringWeights,
    matched_pattern: str = "",
) -> ScoreBreakdown:
    """Compute the configurable 5-factor weighted similarity score in [0.0, 1.0]."""
    w = weights.normalized()

    tok_s = weighted_token_similarity(input_tokens, pattern_tokens, idf_weights)
    chr_s = character_similarity(input_text, pattern_text)
    phr_s = phrase_similarity(input_canon_tokens or input_tokens, pattern_canon_tokens or pattern_tokens, input_text, pattern_text)
    syn_s = weighted_token_similarity(input_canon_tokens, pattern_canon_tokens, canon_idf_weights)
    ctx_s = min(1.0, max(0.0, context_score))

    total = (
        w.token * tok_s
        + w.character * chr_s
        + w.phrase * phr_s
        + w.synonym * syn_s
        + w.context * ctx_s
    )
    total = min(1.0, max(0.0, total))

    return ScoreBreakdown(
        token_score=round(tok_s, 4),
        char_score=round(chr_s, 4),
        phrase_score=round(phr_s, 4),
        synonym_score=round(syn_s, 4),
        context_score=round(ctx_s, 4),
        total_score=round(total, 4),
        weights=w.as_dict(),
        matched_pattern=matched_pattern,
    )
