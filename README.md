# 4-gram Language Models: Backoff vs Interpolation

NLP team project. We build two 4-gram language models on the same corpus, compare them with
perplexity, and use each one as a text generator.

## The task

1. Select a corpus (e.g. Wikipedia articles). Split it into **training 70%**, **validation 10%**, **test 20%**.
2. Tokenize (`split()` or the NLTK tokenizer). Limit the vocabulary size; replace other tokens with `<UNK>`.
3. Build two 4-gram language models from the training set:
   - **LM1**: backoff method (unsmoothed).
   - **LM2**: interpolation method, with every n-gram term smoothed with add-k.
     Find the best λ's and k on the validation set.
4. **I.** Evaluate both models on the test set with perplexity.
5. **II.** Create a text generator with each of the two models.

## Team and files

| Person | Owns | Files | Tests |
|---|---|---|---|
| 1 | Data preparation | `src/data_prep.py` | `tests/test_data_prep.py` |
| 2 | N-gram counts + LM1 (backoff) | `src/counts.py`, `src/lm1_backoff.py` | `tests/test_counts.py`, `tests/test_lm1.py` |
| 3 | LM2 (interpolation + add-k) + tuning | `src/lm2_interp.py`, `src/tuning.py` | `tests/test_lm2.py`, `tests/test_tuning.py` |
| 4 | Evaluation (Part I) | `src/evaluate.py` | `tests/test_evaluate.py` |
| 5 | Text generator (Part II) + web demo (Extra) | `src/generate.py`, `app.py` | `tests/test_generate.py` |

Shared (change only after telling the team): `src/config.py`, `run_all.py`, `tests/conftest.py`.

Every function you must write raises `NotImplementedError` and has a `TODO` in its docstring.
**Everyone can start on day 1**: the tests use a tiny toy corpus (built in `tests/conftest.py`),
so you do not need to wait for anyone else's code.

## Project layout

```
ngram-lm-project/
├── README.md
├── requirements.txt
├── run_all.py               # runs the whole pipeline: data → counts → tune → evaluate → generate
├── app.py                   # Extra: Gradio web demo (person 5)
├── scripts/
│   └── download_data.py     # downloads the corpus into data/raw/
├── src/
│   ├── config.py            # shared settings: N, split ratios, seed, vocab size, paths, grid
│   ├── data_prep.py         # person 1
│   ├── counts.py            # person 2
│   ├── lm1_backoff.py       # person 2
│   ├── lm2_interp.py        # person 3
│   ├── tuning.py            # person 3
│   ├── evaluate.py          # person 4
│   └── generate.py          # person 5
├── tests/                   # one test file per module, all on toy data
├── examples/
│   └── mini_ngram_demo.py   # complete toy version of the whole project (reference)
├── data/
│   ├── raw/                 # corpus from scripts/download_data.py (not committed)
│   └── processed/           # train/val/test after <UNK> (created by the data prep step, not committed)
├── models/                  # saved counts + best λ, k (created by run_all.py, not committed)
├── results/                 # tables, charts, generated text for the report
└── report/
    └── outline.md           # report sections and who writes them
```

## Setup

Needs Python 3.9 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Get the data

Run these once, from the project folder, with `.venv` turned on. You can write and test your own
part before doing this, because the tests use toy data.

**Step 1. Download the corpus** (needs internet). This creates `data/raw/wikitext2.txt` (about 13 MB):

```bash
python scripts/download_data.py
```

A warning about `HF_TOKEN` is fine: the dataset is public, so no login is needed.

**Step 2. Run the data preparation.** This splits the corpus 70/10/20, tokenizes it, builds the
vocabulary, adds `<UNK>`, and saves everything in `data/processed/data.pkl`:

```bash
python -c "from src.data_prep import *; d = prepare(); save_processed(*d); print(describe(*d))"
```

You should see exactly these numbers. If not, check that you have the latest `main`:

```
vocabulary size V = 10002 (includes <UNK> and </s>)
train:   66450 sentences,   1677016 tokens,  9.03% <UNK>
val  :    9492 sentences,    239487 tokens,  9.49% <UNK>
test :   18987 sentences,    479663 tokens,  9.49% <UNK>
```

**Step 3. Use the data in your code:**

```python
from src.data_prep import load_processed

train, val, test, vocab = load_processed()
```

Run step 2 again if `VOCAB_SIZE`, `SEED` or the split ratios change in `src/config.py`.

**Corpus source:** WikiText-2 raw (Merity et al., 2016), text from English Wikipedia, CC BY-SA licence.
Hugging Face dataset [`Salesforce/wikitext`](https://huggingface.co/datasets/Salesforce/wikitext),
config `wikitext-2-raw-v1`. We join its three parts and make our own 70/10/20 split. The text already
has spaces around punctuation, so we tokenize with `split()`.

## Run the project

Run the tests (a part fails with `NotImplementedError` until its code is written):

```bash
pytest                          # everything
pytest tests/test_lm1.py -v     # only your part
```

Run the whole project when every part is done:

```bash
python run_all.py --skip-data     # uses the data you already prepared
python run_all.py                 # also runs the data preparation again
```

## Rules everyone follows (the "contract")

These keep our parts compatible. They are also written in `src/config.py`.

- **Tokens:** lowercase strings. A sentence is `list[str]`. A dataset is `list[list[str]]`.
- **Special tokens:** `<s>` (start), `</s>` (end), `<UNK>` (unknown word). Use the names from `config.py`.
- **Padding:** each sentence becomes `<s> <s> <s> w1 … wn </s>` (N-1 = 3 start tokens, 1 end token).
- **Vocabulary:** chosen from the **training set only**. `V = len(vocab)`, where `vocab` already
  contains `<UNK>` and `</s>` (everything the model can predict, but not `<s>`).
- **A model is a function** `prob_fn(word, context) -> float`, where `context` is the list of the
  3 previous tokens. Evaluation and generation work with any `prob_fn`, so they work for both models.
- **Perplexity:** `PP = exp(-(1/M) · Σ log P)`. M counts every predicted token, including `</s>`,
  but not `<s>`. Use logs to avoid underflow.
- **Validation set** is only for tuning LM2. **Test set** is only for the final evaluation.
- Fixed random seed `config.SEED` for the shuffle and the generator, so results can be repeated.

## Git workflow

- Never push straight to `main`. Make a branch for your part: `git checkout -b p2-lm1-backoff`.
- Commit small steps. Push, then open a pull request. One teammate reviews it before merging.
- Run `pytest` before opening the pull request.
- Do not commit the corpus, `data/processed/` or `models/`: they are big and can be rebuilt
  (`.gitignore` already skips them). See "Get the data" for how to rebuild them.

## Timeline

1. **Day 1 (everyone):** read this README and `examples/mini_ngram_demo.py`. Choose the corpus.
2. **Week 1:** everyone makes their own tests pass on the toy data. Person 1 prepares the real corpus.
3. **Week 2:** switch to the real data: `python run_all.py --skip-data`. Person 3 tunes λ and k; persons 4 and 5
   use the best values. Save tables, charts and example text in `results/`.
4. **Last days:** write the report (`report/outline.md`) and practise the demo. Everyone should be
   able to explain the whole flow, not only their own part.
