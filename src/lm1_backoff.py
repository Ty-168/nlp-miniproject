"""
PERSON 2 (part 2): LM1, 4-gram BACKOFF, unsmoothed.

Use the longest n-gram that was seen in training; if its count is 0, drop the oldest word:

  if C(w1 w2 w3 w) > 0:  P = C(w1 w2 w3 w) / C(w1 w2 w3)     4-gram
  elif C(w2 w3 w) > 0:   P = C(w2 w3 w)    / C(w2 w3)        trigram
  elif C(w3 w) > 0:      P = C(w3 w)       / C(w3)           bigram
  else:                  P = C(w)          / (total tokens)  unigram   (= hist[()])

Report note: with no discounting, these numbers do NOT sum to 1 over the vocabulary.
"""
from src import config
from src.counts import NGramCounts, history


def p_lm1(word: str, context: list[str], counts: NGramCounts) -> float:
    """P_LM1(word | context), context = the 3 previous tokens.

    TODO: loop n = N, N-1, ..., 1; h = history(context, n);
          if counts.ngram[h + (word,)] > 0: return counts.ngram[h + (word,)] / counts.hist[h]
          return 0.0 if the word was never seen at all.
    """
    for n in range(config.N, 0, -1):
        h = history(context, n)
        c = counts.ngram.get(h + (word,), 0)
        if c > 0:
            return c / counts.hist[h]
    return 0.0


def backoff_order(word: str, context: list[str], counts: NGramCounts) -> int:
    """Which n-gram order p_lm1 used: 4, 3, 2, 1 (0 = none). Handy for the report and demo.

    TODO: same loop as p_lm1, but return n instead of the probability.
    """
    for n in range(config.N, 0, -1):
        h = history(context, n)
        if counts.ngram.get(h + (word,), 0) > 0:
            return n
    return 0


# ---------------------------------------------------------------- ready-made (no TODO)
def make_lm1(counts: NGramCounts):
    """Turn LM1 into a prob_fn(word, context) for evaluate.py and generate.py."""
    return lambda word, context: p_lm1(word, context, counts)
