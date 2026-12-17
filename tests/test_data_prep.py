"""Person 1: pytest tests/test_data_prep.py -v"""
from src import config
from src.data_prep import apply_unk, build_vocab, split_corpus, tokenize
from tests.conftest import TOY_TRAIN, TOY_VOCAB


def test_tokenize_lowercases_and_splits():
    assert tokenize("The Cat sat") == ["the", "cat", "sat"]


def test_split_sizes_70_10_20():
    sents = [f"sentence {i}" for i in range(100)]
    train, val, test = split_corpus(sents)
    assert (len(train), len(val), len(test)) == (70, 10, 20)


def test_split_keeps_every_sentence_once():
    sents = [f"sentence {i}" for i in range(57)]
    train, val, test = split_corpus(sents)
    assert sorted(train + val + test) == sorted(sents)


def test_split_does_not_change_input_and_is_repeatable():
    sents = [f"sentence {i}" for i in range(50)]
    before = list(sents)
    first = split_corpus(sents, seed=7)
    assert sents == before
    assert split_corpus(sents, seed=7) == first
    assert split_corpus(sents, seed=8) != first


def test_build_vocab_top_words_plus_specials(toy_sentences):
    train_tokens = [tokenize(s) for s in toy_sentences[:7]]
    vocab = build_vocab(train_tokens, size=9)
    assert vocab == TOY_VOCAB                     # 9 words + <UNK> + </s>
    assert config.BOS not in vocab


def test_apply_unk(toy_sentences):
    train_tokens = [tokenize(s) for s in toy_sentences[:7]]
    original = [list(s) for s in train_tokens]
    out = apply_unk(train_tokens, TOY_VOCAB)
    assert out == TOY_TRAIN
    assert train_tokens == original               # returns a new dataset
    assert apply_unk([["the", "bird"]], TOY_VOCAB) == [["the", config.UNK]]
