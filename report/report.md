# 4-gram Language Models: Backoff vs Interpolation

**Course:** Natural Language Processing, Institute of Technology of Cambodia (GIC)
**Lecturer:** Valy Dona
**Academic year:** 2026–2027

| No. | Name of students | ID of students |
|---|---|---|
| 1 | LUY Lyhor | e20220355 |
| 2 | PHORN Sophath | e20220628 |
| 3 | LIM Kity | e20221479 |
| 4 | CHEANG Seyha | e20221098 |
| 5 | BUNNARITH Soksim | e20220473 |

Code: <https://github.com/Ty-168/nlp-miniproject>

---

## Abstract

We build two 4-gram language models on the WikiText-2 corpus (about 2.4 million tokens of English
Wikipedia) and compare them. **LM1** uses unsmoothed **backoff**: it takes the longest n-gram seen in
training. **LM2** uses **interpolation** of the 1- to 4-gram estimates, each smoothed with **add-k**.
We choose LM2's weights λ and k on a validation set: the best values are
λ = (0.15, 0.55, 0.20, 0.10) and k = 3·10⁻⁵ (validation perplexity 123.15).
On the test set, LM1 gets perplexity **66.67** and LM2 gets **125.99**. LM1 looks better, but
its probabilities are not a real distribution: they sum to between 1.2 and 2.3 for each context.
When we normalize LM1 so that it sums to 1, its perplexity becomes **141.57**, worse than LM2's
**128.03** on the same test sentences. So **LM2 is the better model**. We also use both models as
text generators. Both produce locally fluent but globally meaningless text; greedy decoding gets
stuck in loops ("the first time , and the first time …") for LM2 and stops too early for LM1.

---

## 1. Introduction

A **language model** gives a probability to a sequence of words. With the chain rule,

$$
P(w_1 \dots w_m) = \prod_{i=1}^{m} P(w_i \mid w_1 \dots w_{i-1}).
$$

The full history is too long to estimate, so an **n-gram model** keeps only the last n−1 words.
We use a **4-gram** model (N = 4): each word is predicted from the **3 words before it**,

$$
P(w_i \mid w_1 \dots w_{i-1}) \approx P(w_i \mid w_{i-3}\, w_{i-2}\, w_{i-1}).
$$

The simplest estimate is the relative frequency (maximum likelihood):

$$
P_{ML}(w \mid h) = \frac{C(h\,w)}{C(h)}.
$$

**The zero-count problem.** Most 4-grams of a new text were never seen in training. In our
data, only **27.9%** of the test tokens have their 4-gram in the training set (Section 3.3). For all
other tokens P_ML = 0, and one zero makes the probability of the whole sentence 0 and the
perplexity infinite.

We compare two classic fixes:

| | LM1: backoff | LM2: interpolation + add-k |
|---|---|---|
| Idea | use the **longest** n-gram that was seen | **mix** all four orders with weights λ |
| Smoothing | none | add-k in every term |
| Sums to 1? | **no** | **yes** |
| Parameters to tune | none | λ₁…λ₄ and k (on validation) |

Both models use **the same counts** from the same training set, so the comparison is fair.

---

## 2. Corpus and preprocessing

### 2.1 Corpus

We use **WikiText-2 (raw)** (Merity et al., 2016): good-quality English Wikipedia articles,
licence CC BY-SA. We download it from Hugging Face (`Salesforce/wikitext`, config
`wikitext-2-raw-v1`) with `scripts/download_data.py`. We join its three original parts, remove empty
lines and section headings (`= Title =`), and make **our own** split. The raw file has
**2,452,329 words**.

### 2.2 Sentence splitting and the 70 / 10 / 20 split

- WikiText writes hyphens and number separators as `@-@`, `@,@`, `@.@`. We join them back
  (`role @-@ playing` → `role-playing`).
- We cut each line into sentences after ` . `, ` ? ` or ` ! `.
- We shuffle the sentences with a fixed seed (`SEED = 42`) and split them
  **70% training, 10% validation, 20% test**. Every sentence goes to exactly one set.

The **validation set is used only to tune LM2**, and the **test set only for the final
evaluation**.

### 2.3 Tokenization

WikiText already has spaces around punctuation (`the war , the army .`), so we tokenize with
**`lower().split()`**. Every token is lowercased. Punctuation marks are tokens too, because they
help predict the end of a sentence.

### 2.4 Vocabulary and `<UNK>`

- The vocabulary is the **10,000 most frequent words of the training set only**. The validation
  and test sets are never used to build it.
- Every other word is replaced by **`<UNK>`**, in all three sets.
- The model can predict 10,000 words + `<UNK>` + `</s>`, so **V = 10,002**. The start token `<s>` is
  never predicted, so it is not counted in V.

Without `<UNK>`, any word that appears only in the test set would get probability 0 under both
models.

### 2.5 Sentence padding

Each sentence is padded with N−1 = 3 start tokens and one end token:

```
<s> <s> <s> the city is the capital of the country . </s>
```

The 3 `<s>` tokens give the first word a full 3-word history. `</s>` is predicted like a word, so
the model learns where sentences end.

### 2.6 Statistics (output of `describe()`)

| Set | Sentences | Tokens | `<UNK>` rate |
|---|---:|---:|---:|
| Training (70%) | 66,450 | 1,677,016 | 9.03% |
| Validation (10%) | 9,492 | 239,487 | 9.49% |
| Test (20%) | 18,987 | 479,663 | 9.49% |
| **Total** | **94,929** | **2,396,166** | |

The `<UNK>` rate is a little higher in validation and test because the vocabulary was chosen from
the training set. About 1 token in 10 is `<UNK>`: this is the price of a 10,000-word vocabulary.

---

## 3. N-gram counts and LM1 (backoff)

### 3.1 Counting

For every training sentence (after padding) and every predicted position i (from the first word to
`</s>`, never a `<s>`), we count:

- `ngram[(w)]`, `ngram[(w₃, w)]`, `ngram[(w₂, w₃, w)]`, `ngram[(w₁, w₂, w₃, w)]`: the 1-, 2-, 3- and
  4-gram that **ends** at position i;
- `hist[h]`: how often each history h (0 to 3 tokens) is followed by a predicted word.
  `hist[()]` is the total number of predicted tokens.

We keep `hist` separate from `ngram` because of the padding. For example, `(<s>, <s>)` appears
twice per sentence as an n-gram but only once as a history (before the first word). Using
`ngram[h]` as the denominator would give wrong probabilities at the start of sentences.

| Order | Different n-grams in training |
|---|---:|
| 1-gram | 10,002 |
| 2-gram | 378,775 |
| 3-gram | 986,566 |
| 4-gram | 1,371,109 |
| **Total** | **2,746,452** |

Checks (`results/person2_proof.txt`): `hist[()]` = 1,743,466 = 1,677,016 tokens + 66,450 `</s>`, and
the counts of each order add up to this same number.

### 3.2 The backoff formula

LM1 uses the longest n-gram that was seen in training. If its count is 0, it drops the oldest word
and tries again:

$$
P_{LM1}(w \mid w_1 w_2 w_3) =
\begin{cases}
\dfrac{C(w_1 w_2 w_3\, w)}{C(w_1 w_2 w_3)} & \text{if } C(w_1 w_2 w_3\, w) > 0 \\[2mm]
\dfrac{C(w_2 w_3\, w)}{C(w_2 w_3)} & \text{else if } C(w_2 w_3\, w) > 0 \\[2mm]
\dfrac{C(w_3\, w)}{C(w_3)} & \text{else if } C(w_3\, w) > 0 \\[2mm]
\dfrac{C(w)}{M} & \text{otherwise}
\end{cases}
$$

M = `hist[()]` is the number of training tokens. Since every vocabulary word, `<UNK>` and `</s>` was
seen at least once as a unigram, LM1 never gives probability 0 on our data (zero-probability rate
on the test set: **0.00%**).

### 3.3 Examples where it backs off

**Toy corpus** (`tests/test_lm1.py`, 7 training sentences such as "the dog sat on the mat ." and
"the dog ate the bone ."; "bone" is `<UNK>`):

| Word | Context | n-gram used | Probability |
|---|---|---|---|
| the | `<s> <s> <s>` | 4-gram (seen) | 6/7 = 0.857 |
| the | `<UNK> dog ate` | 3-gram: C(dog ate the)/C(dog ate) | 1/1 = 1.000 |
| ate | `<s> <UNK> dog` | 2-gram: C(dog ate)/C(dog) | 1/3 = 0.333 |
| dog | `<s> <s> <UNK>` | 1-gram: C(dog)/M | 3/54 = 0.056 |

In the third row, "`<s> <UNK> dog ate`" and "`<UNK> dog ate`" never appear (the only sentence
starting with `<UNK>` is "`<UNK>` cat sat …"), so LM1 drops two words and uses the bigram "dog ate".

**Real data.** The sentence "he was born in london in 1950 ." under LM1:

| Word | Context (3 previous tokens) | LM1 used | P_LM1 | P_LM2 |
|---|---|---|---:|---:|
| he | `<s> <s> <s>` | 4-gram | 0.0333 | 0.0290 |
| was | `<s> <s> he` | 4-gram | 0.1543 | 0.1313 |
| born | `<s> he was` | 4-gram | 0.0029 | 0.0061 |
| in | `he was born` | 4-gram | 0.3000 | 0.3144 |
| london | `was born in` | 4-gram | 0.0323 | 0.0108 |
| in | `born in london` | 4-gram | 0.3333 | 0.0655 |
| 1950 | `in london in` | **2-gram** | 0.0007 | 0.0004 |
| . | `london in 1950` | **3-gram** | 0.2963 | 0.1668 |
| `</s>` | `in 1950 .` | 4-gram | 1.0000 | 0.8482 |

"london in 1950" and "in 1950" never follow "in london" in training, so LM1 backs off to the bigram
C(in 1950)/C(in).

**How often each order is used on the whole test set** (498,650 predicted tokens):

| LM1 used | 4-gram | 3-gram | 2-gram | 1-gram | unseen |
|---|---:|---:|---:|---:|---:|
| Share of test tokens | 27.9% | 25.8% | 33.1% | 13.2% | 0.0% |

So **72% of test tokens need backoff**. This shows how sparse 4-gram counts are, even with 1.7
million training tokens.

### 3.4 Why LM1 does not sum to 1

For a fixed context, the 4-gram relative frequencies of the words that **were** seen after it
already sum to 1:

$$
\sum_{w:\,C(h w)>0} \frac{C(h\,w)}{C(h)} = 1.
$$

Backoff then gives **extra** probability to all the other words, taken from the lower orders. No
probability is removed from the seen words to pay for it (there is no **discounting**, unlike Katz
backoff), so the total is more than 1:

$$
\sum_{w \in V} P_{LM1}(w \mid h) = 1 + \sum_{w:\,C(h w)=0} P_{\text{lower order}}(w) > 1.
$$

The total grows with the number of words that were never seen after the context:

| Context | Σ P_LM1(w \| context) | Σ P_LM2(w \| context) |
|---|---:|---:|
| `<s> <s> <s>` | 1.223 | 1.000 |
| `<UNK> <UNK> <UNK>` | 1.352 | 1.000 |
| `of the <UNK>` | 1.425 | 1.000 |
| `the city of` | 1.952 | 1.000 |
| `he was born` | 2.111 | 1.000 |
| `in the early` | 2.290 | 1.000 |
| average over all contexts of the first 400 test sentences | **2.213** | 1.000 |

The sentence start `<s> <s> <s>` is seen 66,450 times, with many different first words, so
only a little mass is added (1.223). A rarer context such as "in the early" is followed by
few different words in training, so nearly all words back off and the sum reaches 2.29.
**LM1 is therefore not a probability distribution**, and this matters for its perplexity (Section 6).

---

## 4. LM2: interpolation with add-k smoothing

### 4.1 Formula

LM2 mixes the four orders with weights λ:

$$
P_{LM2}(w \mid w_1 w_2 w_3) = \lambda_1 P_1(w) + \lambda_2 P_2(w \mid w_3)
+ \lambda_3 P_3(w \mid w_2 w_3) + \lambda_4 P_4(w \mid w_1 w_2 w_3),
\qquad \sum_{n=1}^{4} \lambda_n = 1,\ \lambda_n \ge 0
$$

and **each term** is smoothed with add-k:

$$
P_n(w \mid h) = \frac{C(h\,w) + k}{C(h) + k\,V}
$$

where:

- h = the last n−1 tokens of the context (h = ∅ for the unigram, so C(∅) = M);
- C(h w) = `ngram[h + (w,)]`, the count of the n-gram;
- C(h) = `hist[h]`, the count of the history;
- V = 10,002, the vocabulary size;
- k > 0, the pseudo-count added to every n-gram.

If a history was never seen (C(h) = 0), the term becomes k / (kV) = 1/V, the uniform
distribution, so LM2 is defined for every context.

### 4.2 Why LM2 sums to 1

Each add-k term is a distribution over the V words:

$$
\sum_{w \in V} \frac{C(h\,w) + k}{C(h) + kV} = \frac{C(h) + kV}{C(h) + kV} = 1,
$$

because the counts C(h w) over all words w add up to C(h) (the history count is exactly the number of times a word follows h).
A weighted average of distributions whose weights sum to 1 is again a distribution:

$$
\sum_{w} P_{LM2}(w \mid h) = \sum_{n} \lambda_n \underbrace{\sum_{w} P_n(w \mid h_n)}_{=1} = \sum_n \lambda_n = 1.
$$

We check this numerically: Σ P_LM2 = 1.000 for every context in the table of Section 3.4. Every
term is > 0, so LM2 never gives a zero probability either.

---

## 5. Tuning λ and k

### 5.1 Grid search on the validation set

We try every combination of **8 λ sets × 7 values of k = 56 models** and compute each one's
perplexity on the **validation** set (`src/tuning.py`). The test set is not used here.

![Validation perplexity of LM2 vs k](../results/tuning.png)

*Figure 1. Validation perplexity of LM2 against k (log scale), one curve per λ set.*

| λ = (λ₁, λ₂, λ₃, λ₄) | k=1e-05 | k=3e-05 | k=1e-04 | k=0.001 | k=0.01 | k=0.1 | k=1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| (0.25, 0.25, 0.25, 0.25) | 134.95 | 135.03 | 136.40 | 150.91 | 196.70 | 296.87 | 458.86 |
| (0.1, 0.2, 0.3, 0.4) | 149.08 | 148.15 | 148.54 | 164.93 | 224.76 | 367.50 | 621.28 |
| (0.05, 0.15, 0.3, 0.5) | 169.51 | 167.40 | 166.82 | 185.40 | 259.82 | 445.78 | 793.11 |
| (0.1, 0.1, 0.3, 0.5) | 175.35 | 173.82 | 173.93 | 194.96 | 273.63 | 450.90 | 739.47 |
| (0.4, 0.3, 0.2, 0.1) | 133.70 | 134.11 | 135.71 | 147.93 | 184.40 | 262.58 | 384.78 |
| (0.2, 0.4, 0.3, 0.1) | 125.30 | 125.25 | 125.99 | 135.99 | 172.01 | 260.97 | 422.38 |
| (0.2, 0.5, 0.2, 0.1) | 123.65 | 123.70 | 124.53 | 133.50 | 165.17 | 246.44 | 397.96 |
| **(0.15, 0.55, 0.2, 0.1)** | 123.25 | **123.15** | 123.72 | 131.88 | 162.75 | 246.36 | 411.05 |

**Best: λ = (0.15, 0.55, 0.20, 0.10), k = 3·10⁻⁵, validation perplexity = 123.15.**

### 5.2 What the trends mean

1. **Small k is much better.** For every λ set, perplexity rises quickly when k > 10⁻⁴. With
   V = 10,002, add-k gives k·V of "fake" counts to every history. With k = 1, a history seen 50 times
   gets 10,002 fake counts against 50 real ones, so the real counts are almost erased. Interpolation
   already handles unseen n-grams (the lower orders fill the gaps), so add-k only needs to remove
   exact zeros, and a tiny k is enough. Between k = 10⁻⁵ and 10⁻⁴ the curves are almost flat.
2. **The bigram should get the most weight.** The best λ sets put 0.4–0.55 on the bigram and only
   0.1 on the 4-gram. Sets that trust the 4-gram most (λ₄ = 0.4–0.5) are the worst (149–175). This
   agrees with Section 3.3: most 4-grams and 3-grams of new text were never seen, so their
   estimates are often empty or based on very few counts, while bigram estimates are both
   available and reliable.
3. **The unigram still matters.** λ₁ = 0.15–0.2 is better than 0.05–0.1, because it gives a
   sensible fallback for words never seen after the previous word.
4. **Limits of the grid.** The best k is near the low end of the grid and the best λ set is the
   one with the most bigram weight. A finer or wider search (for example k < 10⁻⁵, λ₂ > 0.55, or
   the EM algorithm for λ) might find a slightly lower perplexity.

---

## 6. Part I: evaluation on the test set

### 6.1 Perplexity

$$
PP = \exp\left(-\frac{1}{M}\sum_{i=1}^{M} \log P(w_i \mid w_{i-3}\, w_{i-2}\, w_{i-1})\right)
$$

M counts every predicted token, including `</s>` but not `<s>`. For the test set
M = 479,663 + 18,987 = **498,650**. We add logarithms instead of multiplying probabilities to avoid
numerical underflow. Lower perplexity is better: a perplexity of 100 means the model is, on average,
as uncertain as if it had to choose uniformly among 100 words.

### 6.2 Results

| Model | Test perplexity | Zero-prob rate | Σ P(w \| `<s> <s> <s>`) |
|---|---:|---:|---:|
| LM1 (backoff) | **66.67** | 0.00% | 1.223 |
| LM2 (interp + add-k) | 125.99 | 0.00% | 1.000 |

LM2's test perplexity (125.99) is close to its validation perplexity (123.15), so the tuned
parameters were not overfitted to the validation set.

### 6.3 Why LM1 looks better, and why it is not

At first sight LM1 wins clearly (66.67 vs 125.99). But perplexity only compares models fairly if
each model's probabilities sum to 1. As shown in Section 3.4, LM1 gives on average **2.2 units of
probability** to the next word instead of 1. A model can lower its perplexity just by giving
every word more probability than a distribution allows.

To compare fairly, we **normalize** LM1 for each context:

$$
\hat P_{LM1}(w \mid h) = \frac{P_{LM1}(w \mid h)}{\sum_{v \in V} P_{LM1}(v \mid h)}.
$$

This needs a sum over all 10,002 words for every context, which is slow in Python, so we compute
it on the first 400 test sentences (10,432 predicted tokens):

| Model (400 test sentences) | Perplexity |
|---|---:|
| LM1, as defined (sum > 1) | 68.15 |
| **LM1, normalized** (sum = 1) | **141.57** |
| LM2 | **128.03** |

Once LM1 is a real distribution, **LM2 has about 10% lower perplexity**. The unnormalized LM1 on this subset
(68.15) is close to its full test value (66.67), so the subset is representative.

### 6.4 Effect of `<UNK>`

`<UNK>` is 9.13% of the predicted test tokens, and it is a very frequent "word" that is easy to
predict. If we leave out the `<UNK>` targets, the perplexities rise to **84.35 (LM1)** and **163.93
(LM2)**. A smaller vocabulary would lower perplexity further, so perplexities can only be compared
between models that use the **same vocabulary and the same test set**, as ours do.

### 6.5 Summary of Part I

- Both models give every test token a probability > 0 (zero-prob rate 0.00%), thanks to `<UNK>`
  and to the unigram level (LM1) or add-k (LM2).
- LM1's lower perplexity is an artefact of its unnormalized probabilities.
- On a fair, normalized comparison, **LM2 is the better language model**: it uses all orders at
  once and is a proper probability distribution.

---

## 7. Part II: text generation

### 7.1 How the generator works (`src/generate.py`)

1. Start with the context `<s> <s> <s>` followed by the user's prompt (with `<UNK>` for unknown
   words).
2. Compute P(w | last 3 tokens) for **every** word of the vocabulary with the chosen model.
3. Remove `<UNK>` (we do not want to print it) and **normalize** the probabilities so that they sum
   to 1. This is required for LM1, whose numbers sum to more than 1.
4. Choose the next word:
   - **sample**: pick a word at random, weighted by its probability (seeded random generator, so
     results can be repeated);
   - **greedy**: always pick the most probable word.
5. Append the word and repeat, until `</s>` is chosen or 30 new words are generated.

The same function works for both models, because each model is just a function
`prob_fn(word, context)`.

### 7.2 Examples

**Greedy decoding:**

| Prompt | LM1 (backoff) | LM2 (interp + add-k) |
|---|---|---|
| _(empty)_ | the | the first time , and the first time , and the first time , … |
| the city of | the city of burnside , and the | the city of the philippines , and the first time , and the first time , … |
| he was born in | he was born in meridian , and the | he was born in the city . |
| during the war , | during the war , the australian army would be increased by 50 % over three years from 1948 . | during the war , the first time , and the first time , and the first time , … |

**Sampling** (seed 42 for prompts; seeds 1 and 2 for the empty prompt):

| Prompt | LM1 (backoff) | LM2 (interp + add-k) |
|---|---|---|
| _(empty)_, seed 1 | after the screenplay and flanders canada for the arabic , while rich produced " boy i 've to this , ; just two innings . | almost play refer it is heavily involved removing activists " song deeper licensed " farther regional car was the 12th-century . |
| _(empty)_, seed 2 | unlike to | urania visits 1998 , the script kingdom and painted in red , illustrated by that year to leave for his 1911 ) at full load the gulf of harvard 's |
| in the, seed 2 | in the wake up , after the release of green material is not bowl eligible 2010 lines — was issued by and a . | in the voice version , a start over similar in produce meanwhile and attacked from relegation to write three hours devil , 1877 ) and food and tobacco money for condoms , |
| during the war , | during the war , port , cited as proof positive that battle if . | during the war , philosophy ( a complicated matters than the ad . |

More outputs are in `results/generated.txt`.

**Next-word distribution** after "the city of" (top 5, normalized):

| LM1 | LM2 |
|---|---|
| burnside 3.4%, london 3.4%, the 3.0%, omaha 2.9%, sarnia 2.9% | **the 22.7%**, a 2.3%, london 1.7%, burnside 1.7%, sarnia 1.4% |

### 7.3 Comparison

1. **Local fluency, no global meaning.** Both models produce short pieces that look like English
   ("the australian army would be increased by 50 % over three years from 1948"), because each word
   fits the 3 words before it. With only 3 words of memory, the sentences have no topic and often
   no grammar as a whole.
2. **LM1 copies the training text more.** When the 4-gram was seen, LM1 uses only the 4-gram
   counts. Its greedy sentence for "during the war ," reads almost like a real Wikipedia sentence.
   After "the city of", LM1 spreads its probability over specific city names seen in training.
3. **LM2 prefers frequent general words.** Most of LM2's weight is on the bigram (λ₂ = 0.55), so
   after "the city of" it predicts "the" (22.7%), driven by the very frequent bigram "of the".
4. **Greedy LM2 loops.** Greedy decoding always picks the same word in the same context. LM2 falls
   into the cycle "the first time , and the first time , and …": the 3-word context repeats, so the
   choice repeats. Sampling avoids this.
5. **Greedy LM1 stops too early.** After ", and the", LM1 chooses `</s>`. The best 4-gram word
   after this context is `<UNK>` (17.7%, removed), then "first" with only 1.7%. But `</s>` was never
   seen after ", and the", so LM1 backs off to its unigram probability C(`</s>`)/M = 66,450 /
   1,743,466 = **3.8%**, which beats every real 4-gram word. This is the side effect of normalizing
   unsmoothed backoff: words from **every** order compete with the 4-gram words, and frequent
   words from low orders can win. An alternative would be to sample only from the highest order
   whose history was seen.
6. **Sentence length.** Over 50 random seeds with an empty prompt, LM1 generates 18.1 words on
   average and LM2 generates 19.0. 17 of LM1's and 15 of LM2's sentences reach the 30-word limit.
   5 LM1 sentences and 3 LM2 sentences have 3 words or fewer (like "unlike to").

---

## 8. Conclusion

- **Which model is better?** LM2. LM1 has the lower raw test perplexity (66.67 vs 125.99), but
  only because its unsmoothed backoff probabilities sum to 1.2–2.3 per context. Normalized, LM1
  gets 141.57 and LM2 gets 128.03 on the same test sentences. LM2 is a proper probability
  distribution, never gives zero probability, and its validation and test perplexities agree.
- **Why?** 72% of the 4-grams in test text never appear in training. LM1 uses only one order per
  word, and with raw counts it trusts rare 4-grams completely. LM2 combines evidence from all
  orders and learned (λ₂ = 0.55) that the bigram is the most reliable order for this corpus size.
- **Limits.**
  - The corpus is small (1.7M training tokens) for a 4-gram model, so most high-order counts are
    sparse.
  - About 9% of tokens are `<UNK>`, which hides information and lowers perplexity.
  - Add-k is a crude smoothing method: even the best k gives every unseen n-gram the same small
    probability.
  - The λ grid is coarse, and the λ's do not depend on the context.
  - The normalized LM1 perplexity was measured on 400 test sentences only, for speed.
  - Generated text has no long-range coherence, because the model only sees 3 words.
- **What we would try next.**
  - Katz backoff or stupid backoff with discounting, so that LM1 sums to 1.
  - Kneser–Ney smoothing, the standard best n-gram method.
  - Learning λ with the EM algorithm, or making λ depend on the history count.
  - A larger corpus (WikiText-103) and other vocabulary sizes.
  - Better decoding: top-k or temperature sampling, and blocking repeated n-grams to stop greedy
    loops.
  - A neural language model as a comparison.

---

## Extra: web demo

`app.py` is a Gradio web application (`python app.py`, then open <http://127.0.0.1:7860>). It loads
the saved counts once and has five tabs:

- **Generate:** both models continue the same prompt side by side, with sample or greedy decoding,
  seed and length. Each word is coloured by the longest n-gram seen in training (green 4-gram →
  red 1-gram), so backoff can be seen directly.
- **Next word:** the top-k next words of each model for any context, with probability bars.
- **Score a sentence:** the perplexity of a typed sentence under both models, with the probability
  of every word and the n-gram order LM1 used.
- **Results:** the test results, the tuning table and Figure 1.
- **How it works:** the formulas of this report.

![Generate tab of the web demo](demo_generate.png)

*Figure 2. The Generate tab with the prompt "the city of" (sample, seed 42). Left: LM1, right: LM2.
Each word is tagged with the longest n-gram seen in training.*

---

## Appendix A: how to reproduce

```bash
python -m venv .venv
.venv\Scripts\activate             # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python scripts/download_data.py    # data/raw/wikitext2.txt
python run_all.py                  # whole pipeline: data -> results/
pytest                             # 49 tests on a toy corpus
python app.py                      # web demo
```

All random steps (the data shuffle and the sampling) use `SEED = 42`, so the results above can be
repeated exactly. The settings are in `src/config.py`.

## Appendix B: project files

| File | Content |
|---|---|
| `src/data_prep.py` | sentence splitting, 70/10/20 split, tokenization, vocabulary, `<UNK>` |
| `src/counts.py` | n-gram and history counts |
| `src/lm1_backoff.py` | LM1 (backoff) and the backoff order |
| `src/lm2_interp.py` | LM2 (interpolation + add-k) |
| `src/tuning.py` | grid search of λ and k on validation, table and chart |
| `src/evaluate.py` | perplexity, zero-probability rate, distribution sum |
| `src/generate.py` | text generator (sample and greedy) |
| `results/` | `test_results.md`, `tuning_table.md`, `tuning.png`, `generated.txt` |

## References

1. D. Jurafsky and J. H. Martin, *Speech and Language Processing*, 3rd ed. draft, Chapter 3:
   "N-gram Language Models".
2. S. Merity, C. Xiong, J. Bradbury and R. Socher, "Pointer Sentinel Mixture Models", 2016
   (WikiText-2 dataset).
3. S. M. Katz, "Estimation of probabilities from sparse data for the language model component of a
   speech recognizer", *IEEE Transactions on ASSP*, 1987.
4. S. F. Chen and J. Goodman, "An empirical study of smoothing techniques for language modeling",
   Harvard University Technical Report TR-10-98, 1998.
