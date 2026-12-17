"""Person 5: pytest tests/test_generate.py -v

These tests use fake models, so they work before persons 2 and 3 are done.
"""
import pytest

from src import config
from src.generate import generate, next_word_distribution, top_k_next

B, E, U = config.BOS, config.EOS, config.UNK
VOCAB = {"the", "cat", "sat", U, E}


def chain_model(word, context):
    """Fake deterministic model: <s> -> the -> cat -> sat -> </s>."""
    nxt = {B: "the", "the": "cat", "cat": "sat", "sat": E, U: E, E: E}
    return 1.0 if word == nxt[context[-1]] else 0.0


def test_generate_follows_the_model():
    assert generate(chain_model, VOCAB, [], method="greedy") == ["the", "cat", "sat"]
    assert generate(chain_model, VOCAB, [], method="sample", seed=1) == ["the", "cat", "sat"]


def test_generate_continues_prompt():
    assert generate(chain_model, VOCAB, ["cat"], method="greedy") == ["cat", "sat"]


def test_generate_stops_at_max_len():
    always_the = lambda w, ctx: 1.0 if w == "the" else 0.0
    out = generate(always_the, VOCAB, [], max_len=5, method="greedy")
    assert out == ["the"] * 5


def test_distribution_skips_unk_and_normalizes():
    # LM1-like: numbers sum to 2, and <UNK> is the most likely
    raw = {"the": 0.4, "cat": 0.4, "sat": 0.0, U: 1.0, E: 0.2}
    dist = next_word_distribution(lambda w, ctx: raw[w], [B, B, B], VOCAB)
    assert U not in dist
    assert sum(dist.values()) == pytest.approx(1.0)
    assert dist["the"] == pytest.approx(0.4 / 1.0)


def test_top_k_next():
    raw = {"the": 0.5, "cat": 0.3, "sat": 0.1, U: 0.9, E: 0.1}
    top = top_k_next(lambda w, ctx: raw[w], [B, B, B], VOCAB, k=2)
    assert [w for w, _ in top] == ["the", "cat"]
    assert top[0][1] == pytest.approx(0.5)


def test_sampling_is_random_but_repeatable():
    coin = lambda w, ctx: 0.5 if w in ("the", "cat") else 0.0
    runs = [tuple(generate(coin, VOCAB, [], max_len=10, seed=s)) for s in range(20)]
    assert len(set(runs)) > 1                                  # different seeds differ
    assert generate(coin, VOCAB, [], max_len=10, seed=3) == list(runs[3])   # same seed, same text
    assert all(w in ("the", "cat") for run in runs for w in run)


def test_no_special_tokens_in_output():
    out = generate(chain_model, VOCAB, [], method="greedy")
    assert B not in out and E not in out and U not in out
