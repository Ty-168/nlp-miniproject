"""Everyone (week 2): the whole pipeline on the toy data, using everybody's real code.

Passes only when all parts are done. Numbers match examples/mini_ngram_demo.py.
"""
import pytest

from src.counts import build_counts
from src.data_prep import apply_unk, build_vocab, tokenize
from src.evaluate import perplexity
from src.generate import generate
from src.lm1_backoff import make_lm1
from src.lm2_interp import make_lm2
from src.tuning import grid_search
from tests.conftest import TOY_SENTENCES


def test_full_pipeline_on_toy_data():
    # split without shuffle so the numbers match the demo
    train_t = [tokenize(s) for s in TOY_SENTENCES[:7]]
    val_t = [tokenize(s) for s in TOY_SENTENCES[7:8]]
    test_t = [tokenize(s) for s in TOY_SENTENCES[8:]]
    vocab = build_vocab(train_t, size=9)
    train, val, test = (apply_unk(d, vocab) for d in (train_t, val_t, test_t))

    counts = build_counts(train, vocab)
    results, best = grid_search(
        val, counts,
        lambda_sets=[(0.25, 0.25, 0.25, 0.25), (0.1, 0.2, 0.3, 0.4),
                     (0.05, 0.15, 0.3, 0.5), (0.4, 0.3, 0.2, 0.1)],
        k_values=[0.01, 0.1, 0.5, 1.0])
    assert tuple(best["lambdas"]) == (0.1, 0.2, 0.3, 0.4) and best["k"] == 0.01
    assert best["pp"] == pytest.approx(3.457, abs=1e-3)

    lm1 = make_lm1(counts)
    lm2 = make_lm2(counts, best["lambdas"], best["k"])
    assert perplexity(test, lm1) == pytest.approx(1.756, abs=1e-3)
    assert perplexity(test, lm2) == pytest.approx(2.549, abs=1e-3)

    for fn in (lm1, lm2):
        out = generate(fn, vocab, ["the"], seed=0)
        assert out[0] == "the" and all(w in vocab for w in out)
