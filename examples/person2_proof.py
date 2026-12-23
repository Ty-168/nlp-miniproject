"""Person 2 proof: verify n-gram counts + LM1 (backoff) on the toy and real data.

Run from the project root:
    .venv/bin/python examples/person2_proof.py
Every check prints PASS/FAIL; the script exits non-zero if any check fails.
"""
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config                                            # noqa: E402
from src.counts import build_counts                              # noqa: E402
from src.lm1_backoff import backoff_order, make_lm1, p_lm1       # noqa: E402
from tests.conftest import TOY_TRAIN, TOY_VOCAB                  # noqa: E402

B, U, EOS = config.BOS, config.UNK, config.EOS
checks = 0


def check(label, condition, detail=""):
    global checks
    checks += 1
    status = "PASS" if condition else "FAIL"
    print(f"  [{status}] {label}" + (f"  ->  {detail}" if detail else ""))
    if not condition:
        raise AssertionError(label)


def approx(a, b, tol=1e-9):
    return abs(a - b) < tol


print("=== 1. Toy counts (tests/test_counts.py values) ===")
c = build_counts(TOY_TRAIN, TOY_VOCAB)
check("V == 11", c.V == 11, f"V={c.V}")
check("C(the cat sat on) == 2", c.ngram[("the", "cat", "sat", "on")] == 2,
      str(c.ngram[("the", "cat", "sat", "on")]))
check("C(cat sat on) == 3", c.ngram[("cat", "sat", "on")] == 3,
      str(c.ngram[("cat", "sat", "on")]))
check("C(sat on) == 5", c.ngram[("sat", "on")] == 5, str(c.ngram[("sat", "on")]))
check("C(dog) == 3", c.ngram[("dog",)] == 3, str(c.ngram[("dog",)]))
check("hist[()] == 54", c.hist[()] == 54, f"hist[()]={c.hist[()]}")
check("hist[(<s>,<s>,<s>)] == 7", c.hist[(B, B, B)] == 7, str(c.hist[(B, B, B)]))
check("hist[(<s>,<s>)] == 7 (not 14)", c.hist[(B, B)] == 7, str(c.hist[(B, B)]))
check("C(<s>) == 0 (never predicted)", c.ngram[(B,)] == 0, str(c.ngram[(B,)]))

print("\n=== 2. Toy LM1 worked examples (tests/test_lm1.py values) ===")
examples = [
    ("the", [B, B, B], 6 / 7, 4, "seen 4-gram"),
    ("ate", [B, U, "dog"], 1 / 3, 2, "4/3-gram unseen -> bigram"),
    ("the", [U, "dog", "ate"], 1 / 1, 3, "seen trigram"),
    ("dog", [B, B, U], 3 / 54, 1, "backs off to unigram"),
]
for word, ctx, expected, expected_order, why in examples:
    p = p_lm1(word, ctx, c)
    order = backoff_order(word, ctx, c)
    check(f"P({word!r} | {ctx}) = {expected:.4f}, order {expected_order}",
          approx(p, expected) and order == expected_order,
          f"got P={p:.4f}, order={order}  ({why})")

check("unseen word 'bird' -> P=0.0, order=0",
      p_lm1("bird", [B, B, B], c) == 0.0 and backoff_order("bird", [B, B, B], c) == 0)

total_mass = sum(p_lm1(w, [B, B, "the"], c) for w in TOY_VOCAB)
check("unsmoothed backoff sum over vocab > 1 (not a distribution)",
      total_mass > 1.0, f"sum={total_mass:.4f}")

fn = make_lm1(c)
check("make_lm1 wrapper gives same probability",
      approx(fn("the", [B, B, B]), 6 / 7))

print("\n=== 3. Real data: WikiText-2 training set ===")
from src.data_prep import load_processed                         # noqa: E402

train, val, test, vocab = load_processed()
real = build_counts(train, vocab)
n_tokens = sum(len(s) for s in train)
n_predicted = sum(len(s) + 1 for s in train)                     # + one </s> per sentence
check("vocabulary size V == 10002", real.V == 10002, f"V={real.V}")
check("train sentences == 66450", len(train) == 66450, f"sentences={len(train)}")
check("train tokens == 1677016", n_tokens == 1677016, f"tokens={n_tokens}")
check("hist[()] == total predicted tokens",
      real.hist[()] == n_predicted == 1743466,
      f"hist[()]={real.hist[()]}, expected={n_predicted}")

for n in range(1, config.N + 1):
    total = sum(cnt for gram, cnt in real.ngram.items() if len(gram) == n)
    check(f"{n}-gram counts total == hist[()]", total == n_predicted,
          f"{n}-gram total={total}, hist[()]={real.hist[()]}")

print("\n=== 4. Real data: LM1 sanity on test set (first 300 sentences) ===")
orders = Counter()
probs = []
for sent in test[:300]:
    toks = [B] * (config.N - 1) + sent + [EOS]
    for i in range(config.N - 1, len(toks)):
        ctx = toks[i - (config.N - 1):i]
        orders[backoff_order(toks[i], ctx, real)] += 1
        probs.append(p_lm1(toks[i], ctx, real))

check("all probabilities in [0, 1]", all(0.0 <= p <= 1.0 for p in probs),
      f"n={len(probs)}, min={min(probs):.3g}, max={max(probs):.3g}")
check("all four backoff orders used", set(orders) == {1, 2, 3, 4},
      ", ".join(f"order {k}: {v}" for k, v in sorted(orders.items())))
check("unseen word on real data -> 0.0", p_lm1("zzzz", [B, B, B], real) == 0.0)

print(f"\nALL {checks} PROOF CHECKS PASSED")
