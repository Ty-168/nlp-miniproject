"""Person 3: pytest tests/test_lm2.py -v"""
import pytest

from src import config
from src.lm2_interp import make_lm2, p_addk, p_lm2

B, U = config.BOS, config.UNK


def test_p_addk_values(toy_counts):
    # (C(h,w) + k) / (C(h) + k*V), V = 11
    assert p_addk("cat", (B, B, "the"), toy_counts, k=1) == pytest.approx((3 + 1) / (6 + 11))
    assert p_addk("dog", (), toy_counts, k=0.5) == pytest.approx((3 + 0.5) / (54 + 0.5 * 11))
    # unseen history -> uniform 1/V
    assert p_addk("cat", ("mat", "mat", "mat"), toy_counts, k=0.1) == pytest.approx(1 / 11)


@pytest.mark.parametrize("k", [0.01, 0.1, 1.0])
def test_p_addk_sums_to_one(k, toy_counts, toy_vocab):
    for h in [(), ("the",), (B, B, "the"), ("mat", "mat", "mat")]:
        assert sum(p_addk(w, h, toy_counts, k) for w in toy_vocab) == pytest.approx(1.0)


def test_p_lm2_is_weighted_sum(toy_counts):
    ctx, lambdas, k = [B, B, "the"], (0.1, 0.2, 0.3, 0.4), 0.5
    expected = (0.1 * p_addk("cat", (), toy_counts, k)
                + 0.2 * p_addk("cat", ("the",), toy_counts, k)
                + 0.3 * p_addk("cat", (B, "the"), toy_counts, k)
                + 0.4 * p_addk("cat", (B, B, "the"), toy_counts, k))
    assert p_lm2("cat", ctx, toy_counts, lambdas, k) == pytest.approx(expected)


@pytest.mark.parametrize("lambdas", [(0.25, 0.25, 0.25, 0.25), (0.1, 0.2, 0.3, 0.4)])
def test_lm2_sums_to_one_and_never_zero(lambdas, toy_counts, toy_vocab, contexts):
    for ctx in contexts:
        probs = [p_lm2(w, ctx, toy_counts, lambdas, 0.01) for w in toy_vocab]
        assert sum(probs) == pytest.approx(1.0)
        assert min(probs) > 0


def test_make_lm2_checks_lambdas(toy_counts):
    with pytest.raises(AssertionError):
        make_lm2(toy_counts, (0.5, 0.5, 0.5, 0.5), 0.1)


@pytest.mark.parametrize("bad_k", [0, -0.1])
def test_make_lm2_checks_k(bad_k, toy_counts):
    with pytest.raises(AssertionError):
        make_lm2(toy_counts, (0.25, 0.25, 0.25, 0.25), bad_k)


def test_make_lm2_matches_p_lm2(toy_counts):
    lambdas, k = (0.1, 0.2, 0.3, 0.4), 0.5
    fn = make_lm2(toy_counts, lambdas, k)
    ctx = [B, B, "the"]
    assert fn("cat", ctx) == pytest.approx(p_lm2("cat", ctx, toy_counts, lambdas, k))


def test_p_lm2_one_hot_lambdas(toy_counts):
    ctx = [B, B, "the"]
    k = 0.25
    assert p_lm2("cat", ctx, toy_counts, (1.0, 0.0, 0.0, 0.0), k) == pytest.approx(
        p_addk("cat", (), toy_counts, k)
    )
    assert p_lm2("cat", ctx, toy_counts, (0.0, 0.0, 0.0, 1.0), k) == pytest.approx(
        p_addk("cat", (B, B, "the"), toy_counts, k)
    )
