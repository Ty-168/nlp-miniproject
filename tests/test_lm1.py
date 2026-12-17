"""Person 2: pytest tests/test_lm1.py -v"""
import pytest

from src import config
from src.lm1_backoff import backoff_order, make_lm1, p_lm1

B, U = config.BOS, config.UNK


@pytest.mark.parametrize("word, context, prob, order", [
    ("the", [B, B, B], 6 / 7, 4),               # seen 4-gram
    ("cat", [B, B, "the"], 3 / 6, 4),
    ("dog", [B, B, U], 3 / 54, 1),              # backs off all the way to the unigram
    ("ate", [B, U, "dog"], 1 / 3, 2),           # 4-gram and trigram unseen -> bigram C(dog ate)/C(dog)
    ("the", [U, "dog", "ate"], 1 / 1, 3),       # trigram (dog ate the)
])
def test_p_lm1_and_order(word, context, prob, order, toy_counts):
    assert p_lm1(word, context, toy_counts) == pytest.approx(prob)
    assert backoff_order(word, context, toy_counts) == order


def test_unseen_word_gets_zero(toy_counts):
    assert p_lm1("bird", [B, B, B], toy_counts) == 0.0
    assert backoff_order("bird", [B, B, B], toy_counts) == 0


def test_lm1_is_not_a_distribution(toy_counts, toy_vocab):
    """Unsmoothed backoff: probabilities sum to MORE than 1 here (the report should say why)."""
    total = sum(p_lm1(w, [B, B, "the"], toy_counts) for w in toy_vocab)
    assert total > 1.0


def test_make_lm1(toy_counts):
    fn = make_lm1(toy_counts)
    assert fn("the", [B, B, B]) == pytest.approx(6 / 7)
