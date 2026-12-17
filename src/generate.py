"""
PERSON 5: Part II, a text generator that works with EACH model.

  start:  context = <s> <s> <s> + prompt
  loop:   get P(w | last 3 tokens) for every w in the vocabulary
          remove <UNK> (prob 0), then NORMALIZE so the probabilities sum to 1
            (needed for LM1, whose numbers do not sum to 1)
          pick the next word: "sample" (random, weighted) or "greedy" (most likely)
  stop:   when </s> is picked, or after max_len new words

Report point: normalizing LM1 over the whole vocabulary lets every word that was seen at ANY level
compete with the 4-gram words, so LM1's text can look odd ("the the ."). An alternative to try and
compare: sample only from the highest order whose history was seen. Explain your choice.
"""
from __future__ import annotations

import random

from src import config


def next_word_distribution(prob_fn, context: list[str], vocab: set[str],
                           skip_unk: bool = True) -> dict:
    """{word: probability} over the vocabulary, normalized to sum to 1.

    TODO:
      - probs = {w: prob_fn(w, context) for w in vocab}
      - if skip_unk: probs[UNK] = 0
      - total = sum(probs.values()); if total == 0: return {config.EOS: 1.0}
      - return {w: p / total for w, p in probs.items() if p > 0}
    Tip: sort the words (sorted(vocab)) so sampling with a seed gives the same text every run.
    """
    raise NotImplementedError("Person 5: next_word_distribution")


def top_k_next(prob_fn, context: list[str], vocab: set[str], k: int = 5) -> list:
    """The k most likely next words: [(word, prob), ...], highest first. For the demo/report.

    TODO: sort next_word_distribution(...) by probability.
    """
    raise NotImplementedError("Person 5: top_k_next")


def generate(prob_fn, vocab: set[str], prompt: list[str] | None = None,
             max_len: int = config.MAX_GEN_LEN, method: str = "sample",
             seed: int | None = config.SEED) -> list[str]:
    """Generate text. Returns prompt tokens + new tokens, without <s> and </s>.

    prompt: already tokenized and <UNK>-ed tokens (may be empty).
    method: "sample" (random.Random(seed).choices with the weights) or "greedy" (max probability).
    max_len: maximum number of NEW tokens.
    TODO: see the loop at the top of this file. Context = last N-1 tokens of
          [BOS]*(N-1) + prompt + generated so far.
    """
    raise NotImplementedError("Person 5: generate")


# ---------------------------------------------------------------- ready-made (no TODO)
def generate_text(prob_fn, vocab: set[str], prompt_text: str = "", **kwargs) -> str:
    """Raw prompt string -> generated string (for run_all.py and the web demo)."""
    from src.data_prep import apply_unk, tokenize
    words = tokenize(prompt_text) if prompt_text.strip() else []
    prompt = apply_unk([words], vocab)[0]           # the model sees <UNK> ...
    out = generate(prob_fn, vocab, prompt, **kwargs)
    return " ".join(words + out[len(prompt):])     # ... the user sees their own words
