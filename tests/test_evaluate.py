"""Person 4: pytest tests/test_evaluate.py -v

These tests use fake models, so they work before persons 2 and 3 are done.
"""
import math

import pytest

from src import config
from src.evaluate import distribution_sum, perplexity, zero_prob_rate


def test_uniform_model_perplexity_is_V(toy_test, toy_vocab):
    V = len(toy_vocab)
    assert perplexity(toy_test, lambda w, ctx: 1 / V) == pytest.approx(V)


def test_constant_half_gives_two(toy_test):
    assert perplexity(toy_test, lambda w, ctx: 0.5) == pytest.approx(2.0)


def test_counts_eos_but_not_bos():
    # one sentence "a b" -> predicted tokens: a, b, </s>  (M = 3)
    probs = {"a": 0.5, "b": 0.25, config.EOS: 0.125}
    pp = perplexity([["a", "b"]], lambda w, ctx: probs[w])
    assert pp == pytest.approx((0.5 * 0.25 * 0.125) ** (-1 / 3))


def test_context_is_last_three_tokens():
    seen = []
    perplexity([["a", "b"]], lambda w, ctx: seen.append((w, list(ctx))) or 0.5)
    B = config.BOS
    assert seen == [("a", [B, B, B]), ("b", [B, B, "a"]), (config.EOS, [B, "a", "b"])]


def test_zero_probability_gives_infinity(toy_test):
    assert perplexity(toy_test, lambda w, ctx: 0.0 if w == "cat" else 0.5) == math.inf


def test_distribution_sum(toy_vocab):
    assert distribution_sum(lambda w, ctx: 1 / len(toy_vocab), [], toy_vocab) == pytest.approx(1.0)


def test_zero_prob_rate():
    # tokens: a, b, </s>  -> one of three is zero
    assert zero_prob_rate([["a", "b"]], lambda w, ctx: 0.0 if w == "b" else 0.5) == pytest.approx(1 / 3)
