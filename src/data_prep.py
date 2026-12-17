"""
PERSON 1: Data preparation.

corpus file -> sentences -> split 70/10/20 -> tokens -> vocabulary -> <UNK>

Contract (see README): a sentence is list[str] of lowercase tokens; a dataset is list[list[str]].
The vocabulary is built from the TRAINING set only and contains <UNK> and </s>.
"""
import pickle
import random
from collections import Counter
from pathlib import Path

from src import config


def load_corpus(path: Path) -> list[str]:
    """Read the raw corpus and return a list of sentences (plain strings, not tokenized yet).

    TODO:
      - Read the text file(s) in `path` (a file or a folder of .txt files).
      - Clean what you need (empty lines, headings, references like "[1]").
      - Split the text into sentences, e.g. nltk.sent_tokenize(text).
      - Return one string per sentence. Drop empty sentences.
    Tip: if you use Wikipedia, write in README.md which articles / dump you used.
    """
    raise NotImplementedError("Person 1: load_corpus")


def split_corpus(sentences: list[str], seed: int = config.SEED):
    """Shuffle a COPY of the sentences with `seed`, then split them 70 / 10 / 20.

    Returns (train, val, test), three lists of sentences.
    TODO:
      - Do not change the caller's list (shuffle a copy).
      - Use random.Random(seed) so the split is the same every run.
      - Sizes: train = int(0.7 * n), val = int(0.1 * n), test = the rest.
      - Every sentence goes to exactly one subset.
    """
    raise NotImplementedError("Person 1: split_corpus")


def tokenize(sentence: str) -> list[str]:
    """Turn one sentence into a list of lowercase tokens.

    TODO: lowercase, then either sentence.split() or nltk.word_tokenize(sentence).
    Explain your choice in the report (NLTK separates punctuation: "dog." -> "dog", ".").
    """
    raise NotImplementedError("Person 1: tokenize")


def build_vocab(train_tokens: list[list[str]], size: int = config.VOCAB_SIZE) -> set[str]:
    """Keep the `size` most frequent words of the TRAINING set.

    Returns a set with those words PLUS config.UNK and config.EOS
    (so len(vocab) == size + 2 when the training set has at least `size` different words).
    TODO: Counter over all training tokens, then .most_common(size).
    """
    raise NotImplementedError("Person 1: build_vocab")


def apply_unk(data: list[list[str]], vocab: set[str]) -> list[list[str]]:
    """Return a NEW dataset where every token not in `vocab` is replaced by config.UNK.

    TODO: do this for train, val and test, always with the vocabulary from training.
    """
    raise NotImplementedError("Person 1: apply_unk")


# ---------------------------------------------------------------- ready-made glue (no TODO)
def prepare(raw_path: Path = config.RAW_DIR, vocab_size: int = config.VOCAB_SIZE):
    """Full data pipeline. Returns (train, val, test, vocab) after <UNK>."""
    sentences = load_corpus(raw_path)
    train_s, val_s, test_s = split_corpus(sentences)
    train_t = [tokenize(s) for s in train_s]
    val_t = [tokenize(s) for s in val_s]
    test_t = [tokenize(s) for s in test_s]
    vocab = build_vocab(train_t, vocab_size)
    return apply_unk(train_t, vocab), apply_unk(val_t, vocab), apply_unk(test_t, vocab), vocab


def save_processed(train, val, test, vocab, folder: Path = config.PROCESSED_DIR):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "data.pkl", "wb") as f:
        pickle.dump({"train": train, "val": val, "test": test, "vocab": vocab}, f)


def load_processed(folder: Path = config.PROCESSED_DIR):
    with open(folder / "data.pkl", "rb") as f:
        d = pickle.load(f)
    return d["train"], d["val"], d["test"], d["vocab"]


def describe(train, val, test, vocab) -> str:
    """Numbers for the report's corpus section."""
    def n_tokens(data):
        return sum(len(s) for s in data)

    def unk_rate(data):
        total = n_tokens(data)
        return sum(s.count(config.UNK) for s in data) / total if total else 0.0

    lines = [f"vocabulary size V = {len(vocab)} (includes {config.UNK} and {config.EOS})"]
    for name, data in [("train", train), ("val", val), ("test", test)]:
        lines.append(f"{name:5}: {len(data):7} sentences, {n_tokens(data):9} tokens, "
                     f"{unk_rate(data):6.2%} <UNK>")
    return "\n".join(lines)
