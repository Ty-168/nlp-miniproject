"""
PERSON 3 (part 1): LM2, 4-gram INTERPOLATION, each term smoothed with ADD-K.

  P_LM2(w | w1 w2 w3) = λ1·P1(w) + λ2·P2(w | w3) + λ3·P3(w | w2 w3) + λ4·P4(w | w1 w2 w3)
  with λ1 + λ2 + λ3 + λ4 = 1

  each term:  P_addk(w | h) = (C(h, w) + k) / (C(h) + k·V)
     C(h, w) = counts.ngram[h + (w,)]   C(h) = counts.hist[h]   V = counts.V   k > 0

Because every term sums to 1 over the vocabulary and the λ's sum to 1, LM2 sums to 1 too.
"""
from src import config
from src.counts import NGramCounts, history


def p_addk(word: str, h: tuple, counts: NGramCounts, k: float) -> float:
    """Add-k estimate of P(word | h). h is a tuple of 0..N-1 tokens (() = unigram).

    TODO: return (counts.ngram[h + (word,)] + k) / (counts.hist[h] + k * counts.V)
    Note: an unseen history gives C(h) = 0, so P = k / (k·V) = 1/V (uniform). That is fine.
    """
    raise NotImplementedError("Person 3: p_addk")


def p_lm2(word: str, context: list[str], counts: NGramCounts,
          lambdas: tuple, k: float) -> float:
    """P_LM2(word | context). lambdas = (λ1, λ2, λ3, λ4) for unigram ... 4-gram.

    TODO: sum over n = 1..N of lambdas[n-1] * p_addk(word, history(context, n), counts, k)
    """
    raise NotImplementedError("Person 3: p_lm2")


# ---------------------------------------------------------------- ready-made (no TODO)
def make_lm2(counts: NGramCounts, lambdas: tuple, k: float):
    """Turn LM2 (with chosen λ's and k) into a prob_fn(word, context)."""
    assert abs(sum(lambdas) - 1) < 1e-9, "the lambdas must sum to 1"
    assert k > 0, "k must be > 0"
    return lambda word, context: p_lm2(word, context, counts, lambdas, k)
