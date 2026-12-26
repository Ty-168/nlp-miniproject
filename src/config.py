"""Shared settings for the whole team. Change a value only after telling everyone."""
from pathlib import Path

# ---- model
N = 4                          # 4-gram: predict a word from the 3 words before it

# ---- special tokens
BOS = "<s>"                    # sentence start (we pad with N-1 of them)
EOS = "</s>"                   # sentence end
UNK = "<UNK>"                  # any word outside the vocabulary

# ---- data split
TRAIN_RATIO = 0.7
VAL_RATIO = 0.1
TEST_RATIO = 0.2
SEED = 42                      # same shuffle and same generated text every run

# ---- vocabulary
VOCAB_SIZE = 10_000            # keep the most frequent words of the TRAINING set (try other sizes!)

# ---- LM2 tuning grid (person 3 may extend it)
K_VALUES = [0.00001, 0.00003, 0.0001, 0.001, 0.01, 0.1, 1.0]
LAMBDA_SETS = [                # (λ1 unigram, λ2 bigram, λ3 trigram, λ4 4-gram), each sums to 1
    (0.25, 0.25, 0.25, 0.25),
    (0.1, 0.2, 0.3, 0.4),
    (0.05, 0.15, 0.3, 0.5),
    (0.1, 0.1, 0.3, 0.5),
    (0.4, 0.3, 0.2, 0.1),
    (0.2, 0.4, 0.3, 0.1),      # more weight on the bigram: works best on WikiText-2
    (0.2, 0.5, 0.2, 0.1),
    (0.15, 0.55, 0.2, 0.1),
]

# ---- generation
MAX_GEN_LEN = 30               # stop after this many words if </s> never comes

# ---- paths
ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
