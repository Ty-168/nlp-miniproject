"""Person 2: pytest tests/test_counts.py -v"""
from src import config
from src.counts import build_counts


def test_counts_match_reference(toy_train, toy_vocab, toy_counts):
    c = build_counts(toy_train, toy_vocab)
    assert c.ngram == toy_counts.ngram
    assert c.hist == toy_counts.hist
    assert c.V == 11


def test_some_known_counts(toy_train, toy_vocab):
    c = build_counts(toy_train, toy_vocab)
    B = config.BOS
    assert c.ngram[("the", "cat", "sat", "on")] == 2
    assert c.ngram[("cat", "sat", "on")] == 3
    assert c.ngram[("sat", "on")] == 5
    assert c.ngram[("dog",)] == 3
    assert c.hist[()] == 54                       # 47 words + 7 </s>; <s> is never predicted
    assert c.hist[(B, B, B)] == 7                 # once per sentence
    assert c.hist[(B, B)] == 7                    # once per sentence, NOT twice
    assert c.ngram[(B,)] == 0                     # <s> is never a predicted token
