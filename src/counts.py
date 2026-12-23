"""
PERSON 2 (part 1): count the n-grams of the training set.

Both LM1 and LM2 use the SAME counts object, so the comparison is fair.

  ngram[(w1, w2, w3, w)]  = how often this 4-gram appears        (also 3-, 2-, 1-grams)
  hist[(w1, w2, w3)]      = how often this history is followed by a predicted word
  hist[()]                = total number of predicted tokens (used by the unigram)

Why `hist` and not just ngram[history]? Because of the <s> padding: ('<s>', '<s>') appears twice
per sentence as an n-gram, but only once as a history (before the first word).
"""
import pickle
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

from src import config


def pad(sentence: list[str]) -> list[str]:
    """['the', 'cat'] -> ['<s>', '<s>', '<s>', 'the', 'cat', '</s>']   (ready-made, shared by everyone)"""
    return [config.BOS] * (config.N - 1) + list(sentence) + [config.EOS]


def history(context: list[str], n: int) -> tuple:
    """The history an n-gram uses: the last n-1 tokens of the context (n=1 -> empty tuple).

    history(['a', 'b', 'c'], 4) == ('a', 'b', 'c');  history(['a', 'b', 'c'], 2) == ('c',)
    """
    return tuple(context[len(context) - (n - 1):]) if n > 1 else ()


@dataclass
class NGramCounts:
    ngram: Counter = field(default_factory=Counter)   # tuple of 1..N tokens -> count
    hist: Counter = field(default_factory=Counter)    # tuple of 0..N-1 tokens -> count as a history
    vocab: set = field(default_factory=set)           # includes <UNK> and </s>

    @property
    def V(self) -> int:
        """Number of word types the model can predict (used by add-k)."""
        return len(self.vocab)

    def save(self, path: Path = config.MODELS_DIR / "counts.pkl"):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: Path = config.MODELS_DIR / "counts.pkl") -> "NGramCounts":
        with open(path, "rb") as f:
            return pickle.load(f)


def build_counts(train: list[list[str]], vocab: set[str]) -> NGramCounts:
    """Count every 1-, 2-, 3- and 4-gram of the training set (after <UNK>).

    TODO:
      for each sentence:
          toks = pad(sentence)
          for each position i of a PREDICTED token (i = N-1 ... len(toks)-1, so not the <s>):
              for n in 1..N:
                  h = tuple(toks[i-n+1 : i])        # the n-1 tokens before toks[i]
                  ngram[h + (toks[i],)] += 1
                  hist[h] += 1
      return NGramCounts(ngram, hist, vocab)
    """
    ngram = Counter()
    hist = Counter()
    for sentence in train:
        toks = pad(sentence)
        for i in range(config.N - 1, len(toks)):
            for n in range(1, config.N + 1):
                h = tuple(toks[i - n + 1:i])
                ngram[h + (toks[i],)] += 1
                hist[h] += 1
    return NGramCounts(ngram, hist, set(vocab))
