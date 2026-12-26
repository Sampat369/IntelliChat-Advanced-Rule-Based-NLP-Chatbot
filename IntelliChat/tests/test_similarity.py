"""Tests for pure-Python string, set, token, phrase, and hybrid similarity algorithms."""

from __future__ import annotations

import pytest

from chatbot.config import ScoringWeights
from chatbot.similarity import (
    character_similarity,
    compute_hybrid_score,
    compute_idf_weights,
    damerau_levenshtein_distance,
    dice_similarity,
    jaccard_similarity,
    lcs_length,
    levenshtein_distance,
    levenshtein_matrix,
    normalized_levenshtein_similarity,
    phrase_similarity,
    weighted_token_similarity,
)
from chatbot.spell_checker import BKTree


def test_levenshtein_known_values() -> None:
    assert levenshtein_distance("", "") == 0
    assert levenshtein_distance("abc", "") == 3
    assert levenshtein_distance("", "xyz") == 3
    assert levenshtein_distance("helo", "hello") == 1
    assert levenshtein_distance("kitten", "sitting") == 3
    assert levenshtein_distance("sunday", "saturday") == 3
    assert levenshtein_matrix("kitten", "sitting")[-1][-1] == 3


def test_damerau_levenshtein_transposition() -> None:
    assert damerau_levenshtein_distance("pyhton", "python") == 1
    assert levenshtein_distance("pyhton", "python") == 2
    assert damerau_levenshtein_distance("eh", "he") == 1


def test_normalized_similarity_bounds() -> None:
    assert normalized_levenshtein_similarity("python", "python") == 1.0
    assert normalized_levenshtein_similarity("abc", "xyz") == 0.0
    sim = normalized_levenshtein_similarity("helo", "hello")
    assert 0.79 <= sim <= 0.81


def test_jaccard_and_dice() -> None:
    a = {"explain", "python", "loops"}
    b = {"explain", "loops"}
    assert jaccard_similarity(a, b) == pytest.approx(2 / 3)
    assert dice_similarity(a, b) == pytest.approx(4 / 5)
    assert jaccard_similarity(set(), set()) == 1.0
    assert jaccard_similarity(a, set()) == 0.0


def test_idf_weighted_token_similarity() -> None:
    docs = [
        ["what", "is", "python"],
        ["what", "is", "java"],
        ["what", "is", "recursion"],
        ["tell", "joke", "funny"],
    ]
    idf = compute_idf_weights(docs)
    assert idf["recursion"] > idf["what"]
    assert weighted_token_similarity(["what", "recursion"], ["what", "recursion"], idf) == 1.0
    assert weighted_token_similarity(["what", "recursion"], ["what", "java"], idf) < weighted_token_similarity(
        ["what", "recursion"], ["define", "recursion"], idf
    )


def test_lcs_and_phrase_similarity() -> None:
    assert lcs_length(["a", "b", "c", "d"], ["a", "c", "d"]) == 3
    exact = phrase_similarity(["binary", "search"], ["binary", "search"])
    partial = phrase_similarity(["explain", "binary", "search"], ["binary", "search"])
    unrelated = phrase_similarity(["tell", "joke"], ["binary", "search"])
    assert exact == 1.0
    assert partial > unrelated


def test_char_and_hybrid_score_bounds() -> None:
    assert character_similarity("algorithm", "algorthm") > 0.75
    assert character_similarity("hello", "zzzzz") < 0.2

    bd = compute_hybrid_score(
        input_tokens=["explain", "python", "loops"],
        pattern_tokens=["explain", "python", "loops"],
        input_text="explain python loops",
        pattern_text="explain python loops",
        input_canon_tokens=["explain", "python", "loops"],
        pattern_canon_tokens=["explain", "python", "loops"],
        idf_weights=None,
        canon_idf_weights=None,
        context_score=0.5,
        weights=ScoringWeights(),
    )
    assert 0.0 <= bd.total_score <= 1.0
    assert bd.total_score >= 0.90


def test_bktree_matches_brute_force() -> None:
    vocab = ["hello", "help", "shell", "yellow", "python", "java", "algorithm", "recursion", "stack", "queue"]
    tree = BKTree(damerau_levenshtein_distance)
    for w in vocab:
        tree.add(w)
    for query in ("helo", "pytohn", "algorthm", "stck"):
        got = {w for w, _ in tree.search(query, 2)}
        expected = {w for w in vocab if damerau_levenshtein_distance(query, w) <= 2}
        assert got == expected
