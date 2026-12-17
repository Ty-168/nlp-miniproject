"""
Shared toy data for the tests (same 10 sentences as examples/mini_ngram_demo.py).

Everything here is built WITHOUT the team's code, so each person can test their own part
before the others are finished. Do not change it without telling the team.
"""
from collections import Counter

import pytest

from src import config
from src.counts import NGramCounts

U = config.UNK

# Raw toy corpus (sentence strings), for person 1's tests.
TOY_SENTENCES = [
    "the cat sat on the mat .",
    "the dog sat on the mat .",
    "the cat ate the fish .",
    "the dog ate the bone .",
    "a cat sat on the rug .",
    "the cat sat on the rug .",
    "the dog sat on the rug .",
    "the bird sat on the mat .",
    "the cat ate the bone .",
    "a dog ate the fish .",
]

# After split (first 7 / 1 / 2, no shuffle), tokenize, top-9 vocabulary and <UNK>.
TOY_VOCAB = {".", "ate", "cat", "dog", "mat", "on", "rug", "sat", "the", U, config.EOS}  # V = 11
TOY_TRAIN = [
    ["the", "cat", "sat", "on", "the", "mat", "."],
    ["the", "dog", "sat", "on", "the", "mat", "."],
    ["the", "cat", "ate", "the", U, "."],
    ["the", "dog", "ate", "the", U, "."],
    [U, "cat", "sat", "on", "the", "rug", "."],
    ["the", "cat", "sat", "on", "the", "rug", "."],
    ["the", "dog", "sat", "on", "the", "rug", "."],
]
TOY_VAL = [["the", U, "sat", "on", "the", "mat", "."]]
TOY_TEST = [["the", "cat", "ate", "the", U, "."], [U, "dog", "ate", "the", U, "."]]


def _reference_counts(train, vocab):
    """Independent copy of the counting rule, so LM tests do not depend on build_counts."""
    N = config.N
    ngram, hist = Counter(), Counter()
    for sent in train:
        toks = [config.BOS] * (N - 1) + sent + [config.EOS]
        for i in range(N - 1, len(toks)):
            for n in range(1, N + 1):
                h = tuple(toks[i - n + 1:i])
                ngram[h + (toks[i],)] += 1
                hist[h] += 1
    return NGramCounts(ngram, hist, set(vocab))


@pytest.fixture
def toy_sentences():
    return list(TOY_SENTENCES)


@pytest.fixture
def toy_vocab():
    return set(TOY_VOCAB)


@pytest.fixture
def toy_train():
    return [list(s) for s in TOY_TRAIN]


@pytest.fixture
def toy_val():
    return [list(s) for s in TOY_VAL]


@pytest.fixture
def toy_test():
    return [list(s) for s in TOY_TEST]


@pytest.fixture
def toy_counts():
    return _reference_counts(TOY_TRAIN, TOY_VOCAB)


@pytest.fixture
def contexts():
    """Some 3-token contexts to check models on (seen, partly seen, unseen)."""
    B = config.BOS
    return [[B, B, B], [B, B, "the"], [B, B, U], ["the", "cat", "ate"], ["mat", "mat", "mat"]]
