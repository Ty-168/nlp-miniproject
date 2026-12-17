"""
Mini version of the NLP project: two 4-gram language models on a tiny corpus.
Same flow as the real project, only the data is small so you can follow every number.

  1. corpus  ->  2. split 70/10/20  ->  3. tokenize  ->  4. limit vocab + <UNK>
  5. count n-grams (training only)
  6. LM1 = backoff (unsmoothed)      7. LM2 = interpolation + add-k
  8. tune lambdas and k on validation
  9. compare LM1 vs LM2 with perplexity on test

Run:  python3 mini_ngram_demo.py      (standard library only)
"""
import math
from collections import Counter
from itertools import product

N = 4  # 4-gram model: predict a word from the 3 words before it

# ---------------------------------------------------------------- 1. corpus
# Real project: Wikipedia articles, an NLTK corpus, ... Here: 10 short sentences.
corpus = """the cat sat on the mat .
the dog sat on the mat .
the cat ate the fish .
the dog ate the bone .
a cat sat on the rug .
the cat sat on the rug .
the dog sat on the rug .
the bird sat on the mat .
the cat ate the bone .
a dog ate the fish ."""
sentences = corpus.split("\n")

# ---------------------------------------------------------------- 2. split 70 / 10 / 20
# Split by SENTENCE, never in the middle of one.
# Real project: shuffle first with a fixed seed (random.seed(42); random.shuffle(sentences)).
n_total = len(sentences)
n_train = int(0.7 * n_total)
n_val = int(0.1 * n_total)
train_raw = sentences[:n_train]
val_raw = sentences[n_train:n_train + n_val]
test_raw = sentences[n_train + n_val:]

print("=== Step 2: split ===")
print(f"train {len(train_raw)}, validation {len(val_raw)}, test {len(test_raw)} sentences")
for name, part in [("train", train_raw), ("val", val_raw), ("test", test_raw)]:
    for s in part:
        print(f"  {name:5} | {s}")

# ---------------------------------------------------------------- 3. tokenize
# Real project: nltk.word_tokenize(s.lower()) is better; split() is allowed too.
def tokenize(s):
    return s.lower().split()

train_tok = [tokenize(s) for s in train_raw]
val_tok = [tokenize(s) for s in val_raw]
test_tok = [tokenize(s) for s in test_raw]

# ---------------------------------------------------------------- 4. limit vocab + <UNK>
# Vocabulary is chosen from TRAINING data only. Rule here: keep words seen >= 2 times.
# (Real project: e.g. keep the 10,000 most frequent words.)
MIN_COUNT = 2
freq = Counter(w for sent in train_tok for w in sent)
vocab = {w for w, c in freq.items() if c >= MIN_COUNT}

def apply_unk(sent):
    return [w if w in vocab else "<UNK>" for w in sent]

train = [apply_unk(s) for s in train_tok]
val = [apply_unk(s) for s in val_tok]
test = [apply_unk(s) for s in test_tok]

# Words the model can predict: kept words + <UNK> + </s>
V = len(vocab) + 2

print("\n=== Step 4: vocabulary + <UNK> ===")
print("training word counts:", dict(freq.most_common()))
print("kept (count >= 2):   ", sorted(vocab))
print("replaced by <UNK>:   ", sorted(w for w in freq if w not in vocab))
print(f"V = {len(vocab)} kept words + <UNK> + </s> = {V}")
print("validation after <UNK>:", val)
print("test after <UNK>:      ", test)

# ---------------------------------------------------------------- 5. count n-grams
# Pad with 3 <s> so the first word also has a 3-word history.
def pad(sent):
    return ["<s>"] * (N - 1) + sent + ["</s>"]

ngram = Counter()  # C(history + word), e.g. ('the','cat','sat','on')
hist = Counter()   # C(history) as a history, e.g. ('the','cat','sat');  () = all tokens
for sent in train:
    toks = pad(sent)
    for i in range(N - 1, len(toks)):          # every token we predict (not the <s>)
        for n in range(1, N + 1):              # unigram, bigram, trigram, 4-gram
            h = tuple(toks[i - n + 1:i])
            ngram[h + (toks[i],)] += 1
            hist[h] += 1

def history(ctx, n):
    """Last n-1 words of the 3-word context (n=1 -> empty history)."""
    return tuple(ctx[N - n:])

print("\n=== Step 5: some counts from training ===")
for g in [("the", "cat", "sat", "on"), ("cat", "sat", "on"), ("sat", "on"), ("on",)]:
    print(f"  C{g} = {ngram[g]}")

# ---------------------------------------------------------------- 6. LM1: backoff, unsmoothed
def p_lm1(w, ctx):
    """Use the longest n-gram that was seen. Plain MLE count / count, no smoothing."""
    for n in range(N, 0, -1):                  # 4 -> 3 -> 2 -> 1
        h = history(ctx, n)
        if ngram[h + (w,)] > 0:
            return ngram[h + (w,)] / hist[h], n
    return 0.0, 0                              # only if w was never seen at all

# ---------------------------------------------------------------- 7. LM2: interpolation + add-k
def p_addk(w, h, k):
    return (ngram[h + (w,)] + k) / (hist[h] + k * V)

def p_lm2(w, ctx, lambdas, k):
    """lambdas = (l1, l2, l3, l4) for unigram ... 4-gram, sum to 1."""
    return sum(lambdas[n - 1] * p_addk(w, history(ctx, n), k) for n in range(1, N + 1))

# ---------------------------------------------------------------- perplexity
def perplexity(data, prob):
    """PP = exp(-(1/M) * sum log P), M = number of predicted tokens (words + </s>)."""
    log_sum, M = 0.0, 0
    for sent in data:
        toks = pad(sent)
        for i in range(N - 1, len(toks)):
            p = prob(toks[i], toks[i - N + 1:i])
            if p == 0:
                return math.inf
            log_sum += math.log(p)             # logs: avoid underflow on long texts
            M += 1
    return math.exp(-log_sum / M)

# ---------------------------------------------------------------- 8. tune LM2 on validation
k_values = [0.01, 0.1, 0.5, 1.0]
lambda_sets = [
    (0.25, 0.25, 0.25, 0.25),
    (0.1, 0.2, 0.3, 0.4),
    (0.05, 0.15, 0.3, 0.5),
    (0.4, 0.3, 0.2, 0.1),
]

print("\n=== Step 8: tune LM2 on VALIDATION (lower perplexity = better) ===")
print(f"{'lambdas (l1,l2,l3,l4)':26} " + " ".join(f"k={k:<6}" for k in k_values))
best = None
for lambdas in lambda_sets:
    row = []
    for k in k_values:
        pp = perplexity(val, lambda w, ctx: p_lm2(w, ctx, lambdas, k))
        row.append(pp)
        if best is None or pp < best[0]:
            best = (pp, lambdas, k)
    print(f"{str(lambdas):26} " + " ".join(f"{pp:<8.3f}" for pp in row))
best_pp, best_lambdas, best_k = best
print(f"best: lambdas={best_lambdas}, k={best_k}  (validation PP = {best_pp:.3f})")

# ---------------------------------------------------------------- 9. compare on test
print("\n=== Step 9: word-by-word on the test set ===")
names = {4: "4-gram", 3: "trigram", 2: "bigram", 1: "unigram", 0: "none"}
for sent in test:
    toks = pad(sent)
    print("sentence:", " ".join(sent))
    print(f"  {'history':24} {'word':7} {'LM1 used':9} {'LM1 P':>7} {'LM2 P':>7}")
    for i in range(N - 1, len(toks)):
        ctx, w = toks[i - N + 1:i], toks[i]
        p1, used = p_lm1(w, ctx)
        p2 = p_lm2(w, ctx, best_lambdas, best_k)
        print(f"  {' '.join(ctx):24} {w:7} {names[used]:9} {p1:7.3f} {p2:7.3f}")

pp1 = perplexity(test, lambda w, ctx: p_lm1(w, ctx)[0])
pp2 = perplexity(test, lambda w, ctx: p_lm2(w, ctx, best_lambdas, best_k))
print("\n=== Final: TEST perplexity ===")
print(f"LM1 (backoff, unsmoothed):         {pp1:.3f}")
print(f"LM2 (interpolation + add-k={best_k}): {pp2:.3f}")

# LM1's numbers are not a real probability distribution: check one history.
ctx = ["<s>", "<s>", "the"]
words = sorted(vocab) + ["<UNK>", "</s>"]
s1 = sum(p_lm1(w, ctx)[0] for w in words)
s2 = sum(p_lm2(w, ctx, best_lambdas, best_k) for w in words)
print(f"\nSum over all words of P(w | <s> <s> the):  LM1 = {s1:.3f}   LM2 = {s2:.3f}")
