"""
PERSON 4: Part I, evaluate both models on the TEST set with perplexity.

  PP = exp( -(1/M) · Σ log P(w_i | 3 previous tokens) )

M = number of predicted tokens: every word plus </s>, but not the <s> padding.
Lower PP = better. Works for ANY model given as prob_fn(word, context).
"""
import math

from src import config
from src.counts import pad


def perplexity(data: list[list[str]], prob_fn) -> float:
    """Perplexity of a dataset (list of tokenized sentences, already with <UNK>).

    TODO:
      log_sum, M = 0.0, 0
      for each sentence: toks = pad(sentence)
          for i = N-1 ... len(toks)-1:
              p = prob_fn(toks[i], toks[i-N+1 : i])
              if p == 0: return math.inf          (one zero makes the whole PP infinite)
              log_sum += math.log(p); M += 1
      return math.exp(-log_sum / M)
    """
    raise NotImplementedError("Person 4: perplexity")


def distribution_sum(prob_fn, context: list[str], vocab: set[str]) -> float:
    """Σ over all words w in vocab of prob_fn(w, context).

    A real probability model gives 1.0. Use it in the report to show LM2 ≈ 1, LM1 > 1.
    TODO: one line.
    """
    raise NotImplementedError("Person 4: distribution_sum")


def zero_prob_rate(data: list[list[str]], prob_fn) -> float:
    """Share of predicted tokens that get probability 0 (should be 0.0 for both models with <UNK>).

    TODO: same loop as perplexity, count p == 0.
    """
    raise NotImplementedError("Person 4: zero_prob_rate")


# ---------------------------------------------------------------- ready-made (no TODO)
def evaluate_models(test: list[list[str]], models: dict) -> dict:
    """models = {"LM1": prob_fn, "LM2": prob_fn} -> {"LM1": pp, "LM2": pp}"""
    return {name: perplexity(test, fn) for name, fn in models.items()}


def text_perplexity(text: str, prob_fn, vocab: set[str]) -> float:
    """Perplexity of one raw sentence typed by a user (for the demo)."""
    from src.data_prep import apply_unk, tokenize
    return perplexity(apply_unk([tokenize(text)], vocab), prob_fn)
